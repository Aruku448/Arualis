//! Optional ONNX Runtime (`--features onnx-align`) CTC Forced Alignment engine using
//! `SenseVoice-Small` (INT8 ONNX, CN/JP/EN/KR/Cantonese) with GPU-first (`ROCm` / `CUDA` /
//! `DirectML`) and automatic `CPU` fallback, plus persistent local alignment caching.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use ort::environment::Environment;
#[cfg(target_os = "windows")]
use ort::ep::DirectML;
#[cfg(target_os = "linux")]
use ort::ep::ROCm;
use ort::ep::{CPU, CUDA};
use ort::session::Session;
use ort::value::Tensor;

use super::lyrics::{LyricWord, SyncedLyrics};
use crate::audio::decoder::{DecodedTrack, PcmReader};

const TARGET_SR: usize = 16_000;
const WIN_LEN: usize = 400; // 25 ms @ 16 kHz
const HOP_LEN: usize = 160; // 10 ms @ 16 kHz
const FFT_N: usize = 512;
const NUM_MELS: usize = 80;
const LFR_M: usize = 7;
const LFR_N: usize = 6; // 60 ms per LFR frame
const LFR_DIM: usize = NUM_MELS * LFR_M; // 560
const MAX_RECORD_SECS: usize = 600; // cap streaming self-learning buffer at 10 minutes (~38 MB max)

/// Timestamp-aligned 16 kHz M/S center-boosted streaming audio buffer for "learn-while-listening":
/// PipeWire loopback writes live audio at the exact MPRIS playback position; when the track ends
/// or switches, any LRC-only track is aligned offline with SenseVoice-Small CTC and cached to disk
/// so subsequent plays can reuse the cached alignment.
#[derive(Default)]
pub struct StreamAudioRecorder {
    pub cache_key: String,
    pub track_title: String,
    pub pcm_16k: Vec<f32>,
    pub covered_secs: Vec<bool>,
    write_pos_samples: usize,
    is_playing: bool,
}

impl StreamAudioRecorder {
    /// Reset buffer for a new streaming track and return the previous track's recorded snapshot
    /// if enough audio (>= 18 seconds) was captured to be worth aligning.
    pub fn swap_track(
        &mut self,
        new_cache_key: String,
        new_title: String,
        length_sec: f64,
    ) -> Option<(String, String, Vec<f32>, Vec<bool>)> {
        let covered_cnt = self.covered_secs.iter().filter(|&&b| b).count();
        let prev = if !self.cache_key.is_empty() && covered_cnt >= 18 {
            Some((
                std::mem::take(&mut self.cache_key),
                std::mem::take(&mut self.track_title),
                std::mem::take(&mut self.pcm_16k),
                std::mem::take(&mut self.covered_secs),
            ))
        } else {
            self.pcm_16k.clear();
            self.covered_secs.clear();
            None
        };

        self.cache_key = new_cache_key;
        self.track_title = new_title;
        let alloc_secs = (length_sec.ceil() as usize + 4).clamp(60, MAX_RECORD_SECS);
        self.pcm_16k = vec![0.0_f32; alloc_secs * TARGET_SR];
        self.covered_secs = vec![false; alloc_secs];
        self.write_pos_samples = 0;
        self.is_playing = false;
        prev
    }

    /// Sync recorder write head with the monotonic MPRIS PLL clock (called every ~150 ms).
    pub fn sync_clock(&mut self, pos_sec: f64, is_playing: bool) {
        self.is_playing = is_playing;
        if pos_sec < 0.0 || self.pcm_16k.is_empty() {
            return;
        }
        let target = (pos_sec * TARGET_SR as f64).round() as usize;
        // Snap write head if drifted by > 250 ms (seek or startup)
        if target.abs_diff(self.write_pos_samples) > TARGET_SR / 4 {
            self.write_pos_samples = target.min(self.pcm_16k.len());
        }
    }

    /// Append a decimated 16 kHz M/S center-boosted chunk from the PipeWire loopback thread.
    pub fn write_16k_chunk(&mut self, chunk: &[f32]) {
        if !self.is_playing || self.pcm_16k.is_empty() || chunk.is_empty() {
            return;
        }
        let max_len = self.pcm_16k.len();
        if self.write_pos_samples >= max_len {
            return;
        }
        let end = (self.write_pos_samples + chunk.len()).min(max_len);
        let n = end - self.write_pos_samples;
        self.pcm_16k[self.write_pos_samples..end].copy_from_slice(&chunk[..n]);
        let sec0 = self.write_pos_samples / TARGET_SR;
        let sec1 = (end.saturating_sub(1)) / TARGET_SR;
        for s in sec0..=sec1.min(self.covered_secs.len().saturating_sub(1)) {
            self.covered_secs[s] = true;
        }
        self.write_pos_samples = end;
    }
}

struct OnnxModelState {
    session: Session,
    token_to_id: HashMap<String, usize>,
    neg_mean: Vec<f32>,
    inv_stddev: Vec<f32>,
    prompt_frames: usize,
}

static MODEL_CACHE: OnceLock<Option<Mutex<OnnxModelState>>> = OnceLock::new();
static ORT_ENV: OnceLock<Option<Environment>> = OnceLock::new();

/// Default model directory:
/// - Linux: `~/.local/share/arualis/models/sensevoice-small-int8`
/// - Windows: `%LOCALAPPDATA%\arualis\models\sensevoice-small-int8` (or `<exe_dir>\models\sensevoice-small-int8`)
pub fn default_model_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("ARUALIS_ONNX_MODEL_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let portable = dir.join("models").join("sensevoice-small-int8");
                if portable.is_dir() {
                    return Some(portable);
                }
            }
        }
        let local = std::env::var("LOCALAPPDATA")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("APPDATA")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })?;
        return Some(
            PathBuf::from(local)
                .join("arualis")
                .join("models")
                .join("sensevoice-small-int8"),
        );
    }
    #[cfg(not(target_os = "windows"))]
    {
        let home = std::env::var("HOME").ok()?;
        Some(PathBuf::from(home).join(".local/share/arualis/models/sensevoice-small-int8"))
    }
}

fn cache_path_for(cache_key: &str) -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        let base = std::env::var("LOCALAPPDATA")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("APPDATA")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
            .map(PathBuf::from)?;
        return Some(
            base.join("arualis")
                .join("aligned")
                .join(format!("{cache_key}.json")),
        );
    }
    #[cfg(not(target_os = "windows"))]
    {
        let base = std::env::var("XDG_CACHE_HOME")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var("HOME")
                    .ok()
                    .map(|h| PathBuf::from(h).join(".cache"))
            })?;
        Some(
            base.join("arualis/aligned")
                .join(format!("{cache_key}.json")),
        )
    }
}

/// Try loading previously aligned verbatim lyrics from `~/.cache/arualis/aligned/`.
pub fn load_cached_alignment(cache_key: &str) -> Option<SyncedLyrics> {
    let path = cache_path_for(cache_key)?;
    let raw = std::fs::read_to_string(path).ok()?;
    let parsed: SyncedLyrics = serde_json::from_str(&raw).ok()?;
    if parsed.lines.iter().any(|l| !l.words.is_empty()) {
        Some(parsed)
    } else {
        None
    }
}

/// Persist aligned verbatim lyrics atomically so repeat plays are 0 ms instant.
pub fn save_cached_alignment(cache_key: &str, lyrics: &SyncedLyrics) {
    let Some(path) = cache_path_for(cache_key) else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string(lyrics) {
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, json).is_ok() {
            // `std::fs::rename` atomically replaces an existing destination on both
            // Unix and Windows (MoveFileExW + MOVEFILE_REPLACE_EXISTING).
            let _ = std::fs::rename(&tmp, &path);
        }
    }
}

fn get_ort_env() -> Option<&'static Environment> {
    ORT_ENV
        .get_or_init(|| {
            // GPU-first execution provider chain with automatic silent CPU fallback:
            // Linux: ROCm -> CUDA -> CPU; Windows: DirectML -> CUDA -> CPU
            #[cfg(target_os = "linux")]
            let eps = vec![
                ROCm::default().build(),
                CUDA::default().build(),
                CPU::default().build(),
            ];
            #[cfg(target_os = "windows")]
            let eps = vec![
                DirectML::default().build(),
                CUDA::default().build(),
                CPU::default().build(),
            ];
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            let eps = vec![CUDA::default().build(), CPU::default().build()];

            let mut candidates: Vec<PathBuf> = Vec::new();
            if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
                if !p.trim().is_empty() {
                    candidates.push(PathBuf::from(p));
                }
            }
            #[cfg(target_os = "windows")]
            {
                if let Ok(exe) = std::env::current_exe() {
                    if let Some(dir) = exe.parent() {
                        candidates.push(dir.join("onnxruntime.dll"));
                    }
                }
                candidates.push(PathBuf::from("onnxruntime.dll"));
                if let Ok(windir) = std::env::var("WINDIR") {
                    candidates.push(
                        PathBuf::from(windir)
                            .join("System32")
                            .join("onnxruntime.dll"),
                    );
                }
            }
            #[cfg(not(target_os = "windows"))]
            {
                candidates.push(PathBuf::from("/usr/lib/libonnxruntime.so"));
                candidates.push(PathBuf::from("/usr/lib/libonnxruntime.so.1"));
                candidates.push(PathBuf::from("/usr/local/lib/libonnxruntime.so"));
            }

            for cand in candidates {
                if cand.exists() {
                    if let Ok(builder) = ort::init_from(&cand) {
                        if let Ok(env) = builder.with_execution_providers(eps.clone()).build() {
                            log::info!(
                                "ONNX Runtime loaded from {} (GPU-first EP chain -> CPU fallback)",
                                cand.display()
                            );
                            return Some(env);
                        }
                    }
                }
            }
            match ort::init().with_execution_providers(eps).build() {
                Ok(env) => Some(env),
                Err(e) => {
                    log::warn!(
                        "ONNX Runtime init failed ({e}); using Lite Prismaton bridge aligner."
                    );
                    None
                }
            }
        })
        .as_ref()
}

fn load_model_once() -> Option<&'static Mutex<OnnxModelState>> {
    MODEL_CACHE.get_or_init(|| {
        let dir = default_model_dir()?;
        let model_path = if dir.join("model.int8.onnx").is_file() {
            dir.join("model.int8.onnx")
        } else if dir.join("model.onnx").is_file() {
            dir.join("model.onnx")
        } else {
            log::info!(
                "ONNX SenseVoice model not found in {} — falling back to Lite Prismaton bridge aligner.",
                dir.display()
            );
            return None;
        };
        let tokens_path = dir.join("tokens.txt");
        if !tokens_path.is_file() {
            log::warn!(
                "Missing tokens.txt in {} — falling back to Lite aligner.",
                dir.display()
            );
            return None;
        }

        let token_to_id = parse_tokens_txt(&tokens_path).unwrap_or_default();
        if token_to_id.is_empty() {
            return None;
        }

        let env = get_ort_env()?;
        let session = (|| -> ort::Result<Session> {
            let builder = Session::builder(env)?;
            let mut builder = builder.with_intra_threads(4)?;
            builder.commit_from_file(&model_path)
        })();

        match session {
            Ok(sess) => {
                let (neg_mean, inv_stddev) = read_cmvn_from_metadata(&sess);
                log::info!(
                    "Loaded SenseVoice ONNX model from {} ({} tokens, CMVN={})",
                    model_path.display(),
                    token_to_id.len(),
                    !neg_mean.is_empty()
                );
                Some(Mutex::new(OnnxModelState {
                    session: sess,
                    token_to_id,
                    neg_mean,
                    inv_stddev,
                    prompt_frames: 4, // SenseVoice prepends [lid, emo, event, itn]
                }))
            }
            Err(e) => {
                log::warn!("Failed to initialize ONNX Runtime session ({e}); falling back to Lite aligner.");
                None
            }
        }
    }).as_ref()
}

pub(super) fn local_model_available() -> bool {
    load_model_once().is_some()
}

enum Input<'a> {
    Recorded(&'a [f32]),
    File(&'a mut LocalWindows),
}

pub(super) fn align_local(
    lyrics: &mut SyncedLyrics,
    track: &DecodedTrack,
    frames: usize,
    cancel: &dyn Fn() -> bool,
) -> Result<bool, String> {
    let mut file = LocalWindows::new(track, frames)?;
    align_mono_16k_with_onnx(lyrics, Input::File(&mut file), None, cancel)
}

/// Align a previously recorded 16 kHz streaming track buffer (only lines fully covered in
/// `covered_secs`), returning `Ok(true)` if >= 50% of lines were aligned cleanly.
pub fn try_align_stream_16k_onnx(
    lyrics: &mut SyncedLyrics,
    mono_16k: &[f32],
    covered_secs: &[bool],
) -> Result<bool, String> {
    if lyrics.lines.is_empty() || mono_16k.len() < TARGET_SR * 10 {
        return Ok(false);
    }
    align_mono_16k_with_onnx(
        lyrics,
        Input::Recorded(mono_16k),
        Some(covered_secs),
        &|| false,
    )
}

fn align_mono_16k_with_onnx(
    lyrics: &mut SyncedLyrics,
    mut input: Input<'_>,
    covered_secs: Option<&[bool]>,
    cancel: &dyn Fn() -> bool,
) -> Result<bool, String> {
    let Some(lock) = load_model_once() else {
        return Ok(false);
    };

    // Detect dominant language for SenseVoice prompt ID:
    // 0 = auto, 3 = zh, 4 = en, 11 = ja, 12 = ko
    let lang_id = detect_lyric_language_id(lyrics);
    let mel_fb = build_mel_filterbank();

    let mut aligned_count = 0usize;
    let total_lines = lyrics.lines.len();
    let mono_len = match &input {
        Input::Recorded(pcm) => pcm.len(),
        Input::File(file) => file.mono_len,
    };

    // Align each LRC-only line inside its padded window `[start - 0.30s, end + 0.30s]`
    // so SenseVoice sees full acoustic context without ever exceeding 30s attention windows!
    for line in &mut lyrics.lines {
        if cancel() {
            return Ok(false);
        }
        if !line.words.is_empty() {
            continue;
        }
        let dur = line.end_sec - line.time_sec;
        if !(0.45..=26.0).contains(&dur) || line.text.trim().is_empty() {
            continue;
        }
        if let Some(cov) = covered_secs {
            let s_start = (line.time_sec.floor() as usize).min(cov.len().saturating_sub(1));
            let s_end = (line.end_sec.ceil() as usize).min(cov.len().saturating_sub(1));
            if s_end <= s_start || !cov[s_start..=s_end].iter().all(|&b| b) {
                continue;
            }
        }

        let win_start = (line.time_sec - 0.30).max(0.0);
        let win_end = (line.end_sec + 0.30).min(mono_len as f64 / TARGET_SR as f64);
        let s0 = (win_start * TARGET_SR as f64) as usize;
        let s1 = ((win_end * TARGET_SR as f64) as usize).min(mono_len);
        if s1 <= s0.saturating_add(WIN_LEN * 2) {
            continue;
        }
        let pcm = match &mut input {
            Input::Recorded(pcm) => &pcm[s0..s1],
            Input::File(file) => file.window(s0, s1, cancel)?,
        };

        // Share the session with streaming alignment one line at a time.
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let state = &mut *guard;
        if cancel() {
            return Ok(false);
        }
        let (lfr_data, t_lfr) = extract_lfr_fbank(pcm, &mel_fb, &state.neg_mean, &state.inv_stddev);
        if t_lfr < 3 {
            continue;
        }

        // Tokenize line text into display tokens + 1 or more SentencePiece/vocab IDs per word
        let pieces = tokenize_line_for_ctc(&line.text, &state.token_to_id);
        let mut target_ids: Vec<usize> = Vec::new();
        let mut piece_ranges: Vec<Option<(usize, usize)>> = Vec::with_capacity(pieces.len());
        for (_, ids) in &pieces {
            if ids.is_empty() {
                piece_ranges.push(None);
            } else {
                let start_i = target_ids.len();
                target_ids.extend_from_slice(ids);
                piece_ranges.push(Some((start_i, target_ids.len() - 1)));
            }
        }
        if target_ids.is_empty() || t_lfr < target_ids.len() {
            continue;
        }

        // Run ONNX inference: inputs (x, x_length, language, text_norm) -> logits [1, T+4, V]
        let x_tensor = Tensor::from_array(([1usize, t_lfr, LFR_DIM], lfr_data))
            .map_err(|e| format!("x tensor: {e}"))?;
        let len_tensor =
            Tensor::from_array(([1usize], vec![t_lfr as i32])).map_err(|e| format!("len: {e}"))?;
        let lang_tensor =
            Tensor::from_array(([1usize], vec![lang_id])).map_err(|e| format!("lang: {e}"))?;
        let norm_tensor = Tensor::from_array(([1usize], vec![15_i32])) // 15 = without ITN
            .map_err(|e| format!("norm: {e}"))?;

        let outputs = match state.session.run(ort::inputs![
            "x" => x_tensor,
            "x_length" => len_tensor,
            "language" => lang_tensor,
            "text_norm" => norm_tensor,
        ]) {
            Ok(o) => o,
            Err(e) => {
                log::warn!("ONNX inference error on line '{}': {e}", line.text);
                continue;
            }
        };

        if cancel() {
            return Ok(false);
        }
        let Ok((shape, logits)) = outputs[0].try_extract_tensor::<f32>() else {
            continue;
        };
        if shape.len() != 3 {
            continue;
        }
        let total_t = shape[1] as usize;
        let vocab = shape[2] as usize;
        if total_t <= state.prompt_frames || vocab < 10 {
            continue;
        }

        let audio_t = total_t - state.prompt_frames;
        let audio_logits = &logits[state.prompt_frames * vocab..total_t * vocab];

        // Exact CTC Viterbi Forced Alignment (blank_id = 0)
        if let Some(spans) = ctc_forced_align_viterbi(audio_logits, audio_t, vocab, &target_ids) {
            let frame_sec = (LFR_N * HOP_LEN) as f64 / TARGET_SR as f64; // 0.060 s

            // Step 1: Collect raw CTC onset/offset for every aligned token
            let mut raw_times: Vec<Option<(f64, f64)>> = Vec::with_capacity(pieces.len());
            for range_opt in &piece_ranges {
                if let Some((i0, i1)) = *range_opt {
                    let t0 = (win_start + spans[i0].0 as f64 * frame_sec).max(0.0);
                    let t1 = (win_start + (spans[i1].1 + 1) as f64 * frame_sec).max(t0 + 0.06);
                    raw_times.push(Some((t0, t1)));
                } else {
                    raw_times.push(None);
                }
            }

            // Step 2: CTC models emit peaky 1-frame (60 ms) spikes at word onsets!
            // Smoothly extend each word's end_sec toward the next aligned word's start_sec
            // (capped naturally by word length) so the luminous sweep glides across the full vowel!
            let line_end_cap = (line.end_sec + 0.25).min(win_end);
            let mut words = Vec::with_capacity(pieces.len());
            for (idx, (txt, _)) in pieces.into_iter().enumerate() {
                let next_onset = raw_times[idx + 1..]
                    .iter()
                    .find_map(|opt| opt.map(|(s, _)| s));

                if let Some((t0, raw_t1)) = raw_times[idx] {
                    let char_cnt = txt.chars().count().max(1) as f64;
                    let max_hold = (char_cnt * 0.28).clamp(0.45, 1.85);
                    let natural_end = match next_onset {
                        Some(ns) if ns > t0 + 0.06 => (ns - 0.025).min(t0 + max_hold),
                        _ => (t0 + max_hold.min(1.25)).min(line_end_cap),
                    };
                    let t1 = natural_end.max(raw_t1).max(t0 + 0.08);
                    words.push(LyricWord {
                        start_sec: t0,
                        end_sec: t1,
                        text: txt,
                    });
                } else {
                    // Spaces / punctuation / rare OOV: bridge smoothly between prev end and next onset
                    let prev_end = words
                        .last()
                        .map(|w: &LyricWord| w.end_sec)
                        .or(next_onset)
                        .unwrap_or(line.time_sec);
                    let is_ws_or_punct = txt
                        .chars()
                        .all(|c| c.is_whitespace() || c.is_ascii_punctuation());
                    let t1 = if is_ws_or_punct {
                        (prev_end + 0.015).min(next_onset.unwrap_or(prev_end + 0.015))
                    } else {
                        next_onset
                            .map(|ns| (ns - 0.02).max(prev_end + 0.08))
                            .unwrap_or(prev_end + 0.30)
                    };
                    words.push(LyricWord {
                        start_sec: prev_end,
                        end_sec: t1.max(prev_end + 0.015),
                        text: txt,
                    });
                }
            }

            if !words.is_empty() {
                line.words = words;
                aligned_count += 1;
            }
        }
    }

    if covered_secs.is_some() {
        Ok(aligned_count * 2 >= total_lines.max(1))
    } else {
        Ok(aligned_count > 0)
    }
}

/// Exact CTC Viterbi Forced Alignment over `(T × V)` logits (blank = 0).
/// Returns `(start_frame, end_frame)` inclusive for each target token ID.
fn ctc_forced_align_viterbi(
    logits: &[f32],
    t_len: usize,
    vocab: usize,
    targets: &[usize],
) -> Option<Vec<(usize, usize)>> {
    let m = targets.len();
    if m == 0 || t_len < m {
        return None;
    }

    // Build expanded CTC state sequence: [blank, tok_0, blank, tok_1, ..., blank] (length 2m + 1)
    let s_len = 2 * m + 1;
    let mut states = vec![0usize; s_len];
    for (i, &tok) in targets.iter().enumerate() {
        states[2 * i + 1] = tok.min(vocab - 1);
    }

    // Precompute log-softmax ONLY for the needed target tokens + blank at each frame
    let neg_inf = -1e30_f32;
    let mut dp = vec![vec![neg_inf; s_len]; t_len];
    let mut back = vec![vec![0usize; s_len]; t_len];

    let frame_log_prob = |t: usize, tok: usize| -> f32 {
        let row = &logits[t * vocab..(t + 1) * vocab];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0_f32;
        for &v in row {
            sum_exp += (v - max_v).exp();
        }
        let log_z = max_v + sum_exp.ln();
        row[tok] - log_z
    };

    dp[0][0] = frame_log_prob(0, states[0]);
    dp[0][1] = frame_log_prob(0, states[1]);

    for t in 1..t_len {
        // Compute log_z once per frame
        let row = &logits[t * vocab..(t + 1) * vocab];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0_f32;
        for &v in row {
            sum_exp += (v - max_v).exp();
        }
        let log_z = max_v + sum_exp.ln();

        for s in 0..s_len {
            let emit = row[states[s]] - log_z;
            let mut best_prev = s;
            let mut best_val = dp[t - 1][s];

            if s >= 1 && dp[t - 1][s - 1] > best_val {
                best_val = dp[t - 1][s - 1];
                best_prev = s - 1;
            }
            // CTC skip-blank transition: allowed when current state is non-blank and differs from s-2
            if s >= 2 && (s % 2 == 1) && states[s] != states[s - 2] && dp[t - 1][s - 2] > best_val {
                best_val = dp[t - 1][s - 2];
                best_prev = s - 2;
            }

            if best_val > neg_inf * 0.5 {
                dp[t][s] = best_val + emit;
                back[t][s] = best_prev;
            }
        }
    }

    let mut cur_s = if dp[t_len - 1][s_len - 1] >= dp[t_len - 1][s_len - 2] {
        s_len - 1
    } else {
        s_len - 2
    };
    if dp[t_len - 1][cur_s] <= neg_inf * 0.5 {
        return None;
    }

    let mut path = vec![0usize; t_len];
    for t in (0..t_len).rev() {
        path[t] = cur_s;
        cur_s = back[t][cur_s];
    }

    // Extract (first_frame, last_frame) for each non-blank token state `2*i + 1`
    let mut spans = vec![(0usize, 0usize); m];
    let mut seen = vec![false; m];
    for (t, &s) in path.iter().enumerate() {
        if s % 2 == 1 {
            let i = s / 2;
            if !seen[i] {
                spans[i] = (t, t);
                seen[i] = true;
            } else {
                spans[i].1 = t;
            }
        }
    }
    if seen.iter().all(|&ok| ok) {
        Some(spans)
    } else {
        None
    }
}

fn parse_tokens_txt(path: &Path) -> Option<HashMap<String, usize>> {
    let raw = std::fs::read_to_string(path).ok()?;
    let mut map = HashMap::new();
    for line in raw.lines() {
        let mut parts = line.split_whitespace();
        if let (Some(tok), Some(id_s)) = (parts.next(), parts.next()) {
            if let Ok(id) = id_s.parse::<usize>() {
                // SentencePiece uses `▁` (U+2581) as word-start prefix
                let clean = tok.trim_start_matches('\u{2581}').to_lowercase();
                if !clean.is_empty() {
                    map.entry(clean).or_insert(id);
                }
            }
        }
    }
    Some(map)
}

fn read_cmvn_from_metadata(sess: &Session) -> (Vec<f32>, Vec<f32>) {
    let Ok(meta) = sess.metadata() else {
        return (Vec::new(), Vec::new());
    };
    let parse_csv = |key: &str| -> Vec<f32> {
        meta.custom(key)
            .map(|s| {
                s.split(',')
                    .filter_map(|v| v.trim().parse::<f32>().ok())
                    .collect()
            })
            .unwrap_or_default()
    };
    (parse_csv("neg_mean"), parse_csv("inv_stddev"))
}

fn detect_lyric_language_id(lyrics: &SyncedLyrics) -> i32 {
    let mut has_kana = false;
    let mut has_hanzi = false;
    let mut has_hangul = false;
    for l in lyrics.lines.iter().take(12) {
        for c in l.text.chars() {
            if ('\u{3040}'..='\u{30FF}').contains(&c) {
                has_kana = true;
            } else if ('\u{4E00}'..='\u{9FFF}').contains(&c) {
                has_hanzi = true;
            } else if ('\u{AC00}'..='\u{D7AF}').contains(&c) {
                has_hangul = true;
            }
        }
    }
    if has_kana {
        11 // ja
    } else if has_hangul {
        12 // ko
    } else if has_hanzi {
        3 // zh
    } else {
        0 // auto / en
    }
}

/// Greedy longest-prefix SentencePiece subword lookup so unseen English words like `fetal`
/// split cleanly into vocab subwords (e.g. `fe` + `tal`) instead of dropping to OOV!
fn lookup_subword_ids(word: &str, vocab: &HashMap<String, usize>) -> Vec<usize> {
    let lower = word.to_lowercase();
    if let Some(&id) = vocab.get(&lower) {
        return vec![id];
    }
    let chars: Vec<char> = lower.chars().collect();
    let mut ids = Vec::new();
    let mut pos = 0usize;
    while pos < chars.len() {
        let mut matched = false;
        for end in (pos + 1..=chars.len()).rev() {
            let sub: String = chars[pos..end].iter().collect();
            if let Some(&id) = vocab.get(&sub) {
                ids.push(id);
                pos = end;
                matched = true;
                break;
            }
        }
        if !matched {
            pos += 1;
        }
    }
    ids
}

fn tokenize_line_for_ctc(text: &str, vocab: &HashMap<String, usize>) -> Vec<(String, Vec<usize>)> {
    let mut out = Vec::new();
    let mut latin = String::new();
    let flush_latin = |buf: &mut String, out: &mut Vec<(String, Vec<usize>)>| {
        if !buf.is_empty() {
            let word = std::mem::take(buf);
            let ids = lookup_subword_ids(&word, vocab);
            out.push((word, ids));
        }
    };
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '\'' {
            latin.push(ch);
        } else {
            flush_latin(&mut latin, &mut out);
            let s = ch.to_string();
            let ids = if ch.is_whitespace() || ch.is_ascii_punctuation() {
                Vec::new()
            } else {
                vocab.get(&s.to_lowercase()).copied().into_iter().collect()
            };
            out.push((s, ids));
        }
    }
    flush_latin(&mut latin, &mut out);
    out
}

/// One native-rate chunk and at most one padded lyric window (26.6 s).
/// Both cursors are absolute so rounding is identical to whole-file sampling.
struct LocalWindows {
    reader: PcmReader,
    chunk: Vec<[f32; 2]>,
    chunk_start: usize,
    filled: usize,
    ratio: f64,
    mono_len: usize,
    mono_start: usize,
    mono: Vec<f32>,
}

impl LocalWindows {
    fn new(track: &DecodedTrack, frames: usize) -> Result<Self, String> {
        let ratio = track.sample_rate as f64 / TARGET_SR as f64;
        Ok(Self {
            reader: PcmReader::reopen(track)?,
            chunk: vec![[0.; 2]; 8192],
            chunk_start: 0,
            filled: 0,
            ratio,
            mono_len: (frames as f64 / ratio) as usize,
            mono_start: 0,
            mono: Vec::new(),
        })
    }

    fn window(
        &mut self,
        start: usize,
        end: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<&[f32], String> {
        let cached_end = self.mono_start + self.mono.len();
        if start >= self.mono_start && end <= cached_end {
            return Ok(&self.mono[start - self.mono_start..end - self.mono_start]);
        }
        if (self.mono_start..cached_end).contains(&start) {
            self.mono.drain(..start - self.mono_start);
        } else {
            self.mono.clear();
        }
        self.mono_start = start;
        self.mono.reserve_exact(end - start - self.mono.len());
        for i in start + self.mono.len()..end {
            let pos = (i as f64 * self.ratio) as usize;
            // Only seek for out-of-order lyrics. Some AAC streams implement a
            // seek by reopening and decoding the entire prefix from frame zero.
            if pos < self.chunk_start {
                self.reader.seek(pos, cancel)?;
                self.chunk_start = pos;
                self.filled = 0;
            }
            while pos >= self.chunk_start + self.filled {
                self.chunk_start += self.filled;
                self.filled = self.reader.read(&mut self.chunk, cancel)?;
                if self.filled == 0 {
                    return Err("Unexpected EOF while reading lyric window".into());
                }
            }
            let [l, r] = self.chunk[pos - self.chunk_start];
            let m = 0.5 * (l + r);
            let s = 0.5 * (l - r);
            self.mono
                .push(m * (m.abs() / (m.abs() + 0.6 * s.abs() + 1e-5)));
        }
        Ok(&self.mono)
    }
}

fn build_mel_filterbank() -> Vec<Vec<(usize, f32)>> {
    let hz_to_mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |m: f32| 700.0 * (10.0_f32.powf(m / 2595.0) - 1.0);
    let m_lo = hz_to_mel(20.0);
    let m_hi = hz_to_mel(7600.0);
    let mut bin_pts = Vec::with_capacity(NUM_MELS + 2);
    for i in 0..(NUM_MELS + 2) {
        let m = m_lo + (m_hi - m_lo) * (i as f32 / (NUM_MELS + 1) as f32);
        let hz = mel_to_hz(m);
        bin_pts.push(((FFT_N as f32 + 1.0) * hz / TARGET_SR as f32).floor() as usize);
    }
    let mut fb = Vec::with_capacity(NUM_MELS);
    for m in 0..NUM_MELS {
        let left = bin_pts[m].min(FFT_N / 2);
        let center = bin_pts[m + 1].max(left + 1).min(FFT_N / 2);
        let right = bin_pts[m + 2].max(center + 1).min(FFT_N / 2);
        let mut weights = Vec::new();
        for k in left..center {
            weights.push((k, (k - left) as f32 / (center - left) as f32));
        }
        for k in center..right {
            weights.push((k, (right - k) as f32 / (right - center) as f32));
        }
        fb.push(weights);
    }
    fb
}

/// Extract 80-dim log Mel-Fbank + LFR(7, 6) stacked 560-dim features + optional CMVN.
fn extract_lfr_fbank(
    pcm: &[f32],
    mel_fb: &[Vec<(usize, f32)>],
    neg_mean: &[f32],
    inv_stddev: &[f32],
) -> (Vec<f32>, usize) {
    let num_frames = pcm.len().saturating_sub(WIN_LEN) / HOP_LEN + 1;
    let mut win = [0.0_f32; WIN_LEN];
    for (i, value) in win.iter_mut().enumerate() {
        *value = 0.54 - 0.46 * (2.0 * PI * i as f32 / (WIN_LEN - 1) as f32).cos();
    }

    let mut fbank = vec![0.0_f32; num_frames * NUM_MELS];
    let mut re = [0.0_f32; FFT_N];
    let mut im = [0.0_f32; FFT_N];

    for f in 0..num_frames {
        let base = f * HOP_LEN;
        re.fill(0.0);
        im.fill(0.0);
        // Kaldi / sherpa-onnx SenseVoice-Small (`normalize_samples = 0`, `neg_mean ≈ -12.5`):
        // expects int16-range PCM (`* 32768.0`) before pre-emphasis & FFT so `ln(mel_power)`
        // lands right on the model's trained CMVN distribution (`+8 .. +16`)!
        for j in 0..WIN_LEN {
            let s = pcm[base + j] * 32768.0;
            let prev = if j > 0 {
                pcm[base + j - 1] * 32768.0
            } else {
                s
            };
            // Pre-emphasis (0.97) matching Kaldi Fbank
            re[j] = (s - 0.97 * prev) * win[j];
        }
        fft_512(&mut re, &mut im);

        let mut pow = [0.0_f32; FFT_N / 2 + 1];
        for k in 0..=FFT_N / 2 {
            pow[k] = re[k] * re[k] + im[k] * im[k];
        }
        let row = &mut fbank[f * NUM_MELS..(f + 1) * NUM_MELS];
        for (m, weights) in mel_fb.iter().enumerate() {
            let mut sum = 0.0_f32;
            for &(k, w) in weights {
                sum += pow[k] * w;
            }
            row[m] = sum.max(1e-10).ln();
        }
    }

    // LFR stacking (m=7, n=6)
    let t_lfr = num_frames.div_ceil(LFR_N);
    let left_pad = (LFR_M - 1) / 2;
    let mut lfr = vec![0.0_f32; t_lfr * LFR_DIM];
    let apply_cmvn = neg_mean.len() == LFR_DIM && inv_stddev.len() == LFR_DIM;

    for i in 0..t_lfr {
        let dst = &mut lfr[i * LFR_DIM..(i + 1) * LFR_DIM];
        for k in 0..LFR_M {
            let src_f = (i * LFR_N + k).saturating_sub(left_pad).min(num_frames - 1);
            let src = &fbank[src_f * NUM_MELS..(src_f + 1) * NUM_MELS];
            dst[k * NUM_MELS..(k + 1) * NUM_MELS].copy_from_slice(src);
        }
        if apply_cmvn {
            for d in 0..LFR_DIM {
                dst[d] = (dst[d] + neg_mean[d]) * inv_stddev[d];
            }
        }
    }
    (lfr, t_lfr)
}

fn fft_512(re: &mut [f32; FFT_N], im: &mut [f32; FFT_N]) {
    let mut j = 0usize;
    for i in 1..FFT_N {
        let mut bit = FFT_N >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= FFT_N {
        let half = len >> 1;
        let ang = -2.0 * PI / (len as f32);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let mut start = 0;
        while start < FFT_N {
            let mut w_re = 1.0_f32;
            let mut w_im = 0.0_f32;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * w_re - im[start + k + half] * w_im;
                let v_im = re[start + k + half] * w_im + im[start + k + half] * w_re;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let nw_re = w_re * wlen_re - w_im * wlen_im;
                let nw_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re;
                w_im = nw_im;
            }
            start += len;
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ctc_forced_align_viterbi_exact_spans() {
        // 10 frames, vocab=5 (0=blank, 1='A', 2='B', 3='C')
        // Ground truth: A at frames 2..=3, B at frame 5, C at frames 7..=8
        let t_len = 10usize;
        let vocab = 5usize;
        let mut logits = vec![-6.0_f32; t_len * vocab];
        let set_peak = |buf: &mut [f32], t: usize, tok: usize| {
            buf[t * vocab + tok] = 5.0;
        };
        set_peak(&mut logits, 0, 0);
        set_peak(&mut logits, 1, 0);
        set_peak(&mut logits, 2, 1);
        set_peak(&mut logits, 3, 1);
        set_peak(&mut logits, 4, 0);
        set_peak(&mut logits, 5, 2);
        set_peak(&mut logits, 6, 0);
        set_peak(&mut logits, 7, 3);
        set_peak(&mut logits, 8, 3);
        set_peak(&mut logits, 9, 0);

        let spans = ctc_forced_align_viterbi(&logits, t_len, vocab, &[1, 2, 3]).unwrap();
        assert_eq!(spans, vec![(2, 3), (5, 5), (7, 8)]);
    }

    fn reference_mono(frames: usize, sr: u32) -> Vec<f32> {
        let ratio = sr as f64 / TARGET_SR as f64;
        (0..(frames as f64 / ratio) as usize)
            .map(|i| {
                let [l, r] = crate::audio::test_pcm::Wav::sample((i as f64 * ratio) as usize);
                let m = 0.5 * (l + r);
                let s = 0.5 * (l - r);
                m * (m.abs() / (m.abs() + 0.6 * s.abs() + 1e-5))
            })
            .collect()
    }

    #[test]
    fn file_windows_match_full_mono_for_overlaps_gaps_rewinds_and_eof() {
        for sr in [8_000, 44_100, 96_000] {
            let frames = sr * 9 + 317;
            let wav = crate::audio::test_pcm::Wav::new(sr, frames);
            let track = PcmReader::open(&wav.path).unwrap().track;
            let expected = reference_mono(frames as usize, sr);
            let mut file = LocalWindows::new(&track, frames as usize).unwrap();
            assert_eq!(file.mono_len, expected.len());
            for (start, end) in [
                (0, 23_017),
                (2_781, 20_019),
                (16_321, 30_317),
                (125_191, expected.len()),
                (317, 18_549),
                (18_549, 33_897),
            ] {
                assert_eq!(
                    file.window(start, end, &|| false).unwrap(),
                    &expected[start..end]
                );
                assert!(file.mono.len() <= 23_017);
            }
            assert!(file.window(126_000, 140_000, &|| true).is_err());
        }
    }

    #[test]
    fn test_real_sensevoice_model_end_to_end_if_installed() {
        let Some(dir) = default_model_dir() else {
            return;
        };
        if !dir.join("model.int8.onnx").is_file() {
            return;
        }
        let sr = 44_100;
        let wav = crate::audio::test_pcm::Wav::new(sr, sr * 3);
        let track = PcmReader::open(&wav.path).unwrap().track;
        let mut lrc = crate::streaming::lyrics::parse_lrc("[00:00.20]你好世界\n[00:02.50]\n");
        let t0 = std::time::Instant::now();
        let mut reference = lrc.clone();
        let ok = align_local(&mut lrc, &track, track.len(), &|| false)
            .expect("ONNX run should not error");
        let mono = reference_mono(track.len(), sr);
        assert!(
            align_mono_16k_with_onnx(&mut reference, Input::Recorded(&mono), None, &|| false)
                .unwrap()
        );
        assert_eq!(
            serde_json::to_string(&lrc).unwrap(),
            serde_json::to_string(&reference).unwrap()
        );
        let ms = t0.elapsed().as_millis();
        println!(
            "Real SenseVoice INT8 end-to-end: ok={ok}, elapsed={ms} ms, words={:?}",
            lrc.lines[0].words
        );
        assert!(
            ok,
            "Expected real SenseVoice model to align at least 1 line"
        );
        assert_eq!(lrc.lines[0].words.len(), 4);
    }
}
