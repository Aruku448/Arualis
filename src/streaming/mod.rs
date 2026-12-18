pub mod color_extract;
pub mod detective;
pub mod loopback;
pub mod lyrics;
pub mod mpris;
pub mod offline_align;
#[cfg(feature = "onnx-align")]
pub mod onnx_align;

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::audio::DecodedTrack;
use crate::dsp::{PrismatonConfig, SpectrumBridge};
pub use color_extract::CoverAtmosphere;
pub use loopback::SystemLoopbackCapture;
pub use lyrics::SyncedLyrics;
pub use mpris::{MprisCommand, MprisTrackInfo};

/// Only local tracks have a complete waveform. A missing lyric result alone
/// does not establish that a track is instrumental.
#[derive(Clone, Copy, Default)]
pub struct LocalCoverCues {
    pub quiet_window: Option<(f64, f64)>,
    pub fade_start: Option<f64>,
    pub instrumental: bool,
}

/// Metadata, album art and timed lyrics for the active source.
#[derive(Clone, Default)]
pub struct StreamingSnapshot {
    pub track: Option<MprisTrackInfo>,
    pub track_version: u64,
    pub track_seed: u64,
    pub atmosphere: CoverAtmosphere,
    pub atmosphere_version: u64,
    pub lyrics: Arc<SyncedLyrics>,
    pub local_cues: Option<LocalCoverCues>,
}

/// Manages background MPRIS2 polling, async cover-art color extraction, synced lyrics
/// resolution, and optional PipeWire/PulseAudio native-rate loopback audio capture.
pub struct StreamingHub {
    pub bridge: Arc<SpectrumBridge>,
    pub dsp_config: Arc<Mutex<PrismatonConfig>>,
    track_epoch: Arc<AtomicU64>,
    snapshot: Arc<Mutex<StreamingSnapshot>>,
    local_snapshot: Arc<Mutex<StreamingSnapshot>>,
    local_epoch: Arc<AtomicU64>,
    #[cfg(feature = "onnx-align")]
    stream_recorder: Arc<Mutex<onnx_align::StreamAudioRecorder>>,
    pending_cmd: Arc<Mutex<Option<MprisCommand>>>,
    loopback: Option<SystemLoopbackCapture>,
    pub loopback_active: bool,
    pub loopback_status: String,
}

impl StreamingHub {
    pub fn new(initial_dsp_config: PrismatonConfig) -> Self {
        let bridge = Arc::new(SpectrumBridge::new());
        let dsp_config = Arc::new(Mutex::new(initial_dsp_config));
        let track_epoch = Arc::new(AtomicU64::new(0));
        let snapshot = Arc::new(Mutex::new(StreamingSnapshot::default()));
        let local_snapshot = Arc::new(Mutex::new(StreamingSnapshot::default()));
        let local_epoch = Arc::new(AtomicU64::new(0));
        #[cfg(feature = "onnx-align")]
        let stream_recorder = Arc::new(Mutex::new(onnx_align::StreamAudioRecorder::default()));
        let pending_cmd = Arc::new(Mutex::new(None));

        // Spawn background MPRIS + Cover Color + Lyrics watcher thread
        let snap_bg = Arc::clone(&snapshot);
        let cmd_bg = Arc::clone(&pending_cmd);
        let bridge_bg = Arc::clone(&bridge);
        #[cfg(feature = "onnx-align")]
        let rec_bg = Arc::clone(&stream_recorder);
        let _ = thread::Builder::new()
            .name("mpris-metadata-watcher".to_string())
            .spawn(move || {
                mpris_watcher_loop(
                    snap_bg,
                    cmd_bg,
                    bridge_bg,
                    #[cfg(feature = "onnx-align")]
                    rec_bg,
                );
            });

        Self {
            bridge,
            dsp_config,
            track_epoch,
            snapshot,
            local_snapshot,
            local_epoch,
            #[cfg(feature = "onnx-align")]
            stream_recorder,
            pending_cmd,
            loopback: None,
            loopback_active: false,
            loopback_status: "未连接系统监听".to_string(),
        }
    }

    /// Signal the loopback DSP thread to immediately flush BPM & AGC history on track change.
    pub fn notify_track_changed(&self) {
        self.track_epoch.fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_dsp_config(&self, cfg: PrismatonConfig) {
        if let Ok(mut guard) = self.dsp_config.lock() {
            *guard = cfg;
        }
    }

    pub fn enable_loopback(&mut self) -> Result<String, String> {
        if self.loopback_active {
            return Ok(self.loopback_status.clone());
        }
        match SystemLoopbackCapture::start(
            Arc::clone(&self.bridge),
            Arc::clone(&self.dsp_config),
            Arc::clone(&self.track_epoch),
            #[cfg(feature = "onnx-align")]
            Arc::clone(&self.stream_recorder),
        ) {
            Ok(cap) => {
                let msg = format!(
                    "系统监听已开启 ({:.1} kHz)",
                    cap.capture_rate as f32 / 1000.0
                );
                self.loopback_status = msg.clone();
                self.loopback = Some(cap);
                self.loopback_active = true;
                Ok(msg)
            }
            Err(e) => {
                self.loopback_status = format!("监听失败: {e}");
                self.loopback_active = false;
                Err(e)
            }
        }
    }

    pub fn disable_loopback(&mut self) {
        if let Some(mut cap) = self.loopback.take() {
            cap.stop();
        }
        self.loopback_active = false;
        self.loopback_status = "本地文件模式".to_string();
    }

    pub fn send_command(&self, cmd: MprisCommand) {
        if let Ok(mut guard) = self.pending_cmd.lock() {
            *guard = Some(cmd);
        }
    }

    pub fn snapshot(&self) -> StreamingSnapshot {
        self.snapshot.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn local_snapshot(&self) -> StreamingSnapshot {
        self.local_snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Asynchronously resolve album cover atmosphere & synced lyrics for a local audio file:
    /// - Cover waterfall: embedded FLAC/MP3/M4A artwork -> sidecar folder image -> iTunes Search API
    /// - Lyrics waterfall: sidecar `.ttml`/`.yrc`/`.lrc` -> embedded lyrics tag -> LRCLIB online API
    pub fn resolve_local_track(&self, track: &Arc<DecodedTrack>) {
        let my_epoch = self.local_epoch.fetch_add(1, Ordering::Relaxed) + 1;
        let key = format!("local|{}|{}|{}", track.title, track.artist, track.album);
        let seed = fnv1a_hash(&key);

        let clues = detective::TrackClues::analyze(
            &track.title,
            &track.artist,
            &track.album,
            "",
            track.source_path.as_deref(),
        );
        let (quiet_window, fade_start) = track.thumbnail.cover_cues(track.duration_sec());
        {
            let mut snap = self.local_snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.local_cues = Some(LocalCoverCues {
                quiet_window,
                fade_start,
                instrumental: clues.is_instrumental,
            });
            snap.track_version = my_epoch;
            snap.track_seed = seed;
            snap.lyrics = Arc::new(SyncedLyrics::default());
            snap.atmosphere.thumb_rgba = None;
            snap.atmosphere_version += 1;
        }

        // 1. Background cover-art resolution (embedded -> sidecar -> Detective online + album LRU cache)
        let embedded_cover = track.embedded_cover.clone();
        let src_path = track.source_path.clone();
        let dur_c = track.duration_sec();
        let clues_c = clues.clone();
        let snap_c = Arc::clone(&self.local_snapshot);
        let epoch_c = Arc::clone(&self.local_epoch);
        thread::spawn(move || {
            let mut resolved = embedded_cover
                .as_deref()
                .and_then(|bytes| color_extract::extract_atmosphere_from_bytes(bytes).ok());

            if resolved.is_none() {
                if let Some(ref p) = src_path {
                    resolved = find_sidecar_cover(p)
                        .and_then(|cp| std::fs::read(cp).ok())
                        .and_then(|b| color_extract::extract_atmosphere_from_bytes(&b).ok());
                }
            }

            if let Some(ref atmo) = resolved {
                detective::store_cached_cover(&clues_c, atmo);
            } else {
                resolved = color_extract::fetch_online_cover_with_clues(&clues_c, dur_c).ok();
            }

            if let Some(atmo) = resolved {
                if epoch_c.load(Ordering::Relaxed) == my_epoch {
                    let mut snap = snap_c.lock().unwrap_or_else(|e| e.into_inner());
                    snap.atmosphere = atmo;
                    snap.atmosphere_version += 1;
                }
            }
        });

        // 2. Two-Stage Background Lyrics Pipeline (Play Immediately -> Seamless Acoustic Takeover!):
        //    Stage A: Resolve sidecar/embedded/online lyrics and publish IMMEDIATELY so lyrics scroll
        //             right away while the song plays (zero waiting!).
        //    Stage B: In parallel while playing, run 100 Hz (10 ms) Stereo M/S STFT + Viterbi DP
        //             offline alignment on the full PCM; once ready, atomically swap `snap.lyrics`
        //             WITHOUT bumping `track_version` so springs smoothly take over with zero jump!
        let track_l = Arc::clone(track);
        let clues_l = clues;
        let snap_l = Arc::clone(&self.local_snapshot);
        let epoch_l = Arc::clone(&self.local_epoch);
        thread::spawn(move || {
            let mut from_online = false;
            let mut lrc = track_l
                .source_path
                .as_deref()
                .and_then(load_sidecar_lyrics)
                .unwrap_or_default();

            if lrc.lines.is_empty() {
                if let Some(ref raw) = track_l.embedded_lyrics {
                    lrc = lyrics::parse_lrc(raw);
                }
            }

            if lrc.lines.is_empty() {
                lrc = lyrics::fetch_synced_lyrics_with_clues(
                    &clues_l,
                    track_l.duration_sec(),
                    "",
                );
                from_online = !lrc.lines.is_empty();
            }

            if lrc.lines.is_empty() || epoch_l.load(Ordering::Relaxed) != my_epoch {
                return;
            }

            // Stage A: Immediate publish so lyrics appear & scroll right away while playing!
            {
                let mut snap = snap_l.lock().unwrap_or_else(|e| e.into_inner());
                if epoch_l.load(Ordering::Relaxed) == my_epoch {
                    if let Some(cues) = &mut snap.local_cues {
                        cues.instrumental |= lrc.is_instrumental_notice();
                    }
                    snap.lyrics = Arc::new(lrc.clone());
                } else {
                    return;
                }
            }

            // Stage B: Deep offline acoustic alignment in background while playing:
            // - In Model edition (`--features onnx-align`): check disk cache -> run SenseVoice-Small
            //   ONNX CTC Forced Alignment (GPU ROCm/CUDA/DirectML -> automatic CPU fallback) -> cache!
            // - In Lite edition (or when ONNX model isn't installed yet): run pure-Rust 1024-pt M/S
            //   HPSS + 5-Harmonic HSS + Viterbi DP offline aligner!
            let needs_words = lrc.lines.iter().any(|l| l.words.is_empty());
            if from_online || needs_words {
                let t_start = std::time::Instant::now();
                #[allow(unused_mut)]
                let mut used_onnx = false;

                #[cfg(feature = "onnx-align")]
                let cache_key = format!(
                    "{:016x}_{}_v3",
                    fnv1a_hash(&format!(
                        "{}|{}|{}|{}",
                        track_l.title,
                        track_l.artist,
                        track_l.samples.len(),
                        lrc.lines.len()
                    )),
                    if from_online { "o" } else { "l" }
                );

                #[cfg(feature = "onnx-align")]
                if let Some(cached) = onnx_align::load_cached_alignment(&cache_key) {
                    lrc = cached;
                    used_onnx = true;
                    log::info!(
                        "Loaded cached ONNX CTC alignment for '{}' in {} ms",
                        track_l.title,
                        t_start.elapsed().as_millis()
                    );
                }

                if !used_onnx {
                    // If online lyrics need global offset calibration, run fast cross-correlation first
                    // (also gives Lite edition full 1024-pt HPSS+Viterbi alignment when ONNX isn't used!)
                    #[cfg(feature = "onnx-align")]
                    {
                        if from_online {
                            // Calibrate global master offset ONLY without chopping line `end_sec`
                            let _ = offline_align::calibrate_global_offset_only(
                                &mut lrc,
                                &track_l.samples,
                                track_l.sample_rate,
                            );
                        }
                        if matches!(
                            onnx_align::try_align_local_lyrics_onnx(
                                &mut lrc,
                                &track_l.samples,
                                track_l.sample_rate,
                            ),
                            Ok(true)
                        ) {
                            used_onnx = true;
                            onnx_align::save_cached_alignment(&cache_key, &lrc);
                        }
                    }

                    if !used_onnx {
                        let shift = offline_align::align_local_lyrics_offline(
                            &mut lrc,
                            &track_l.samples,
                            track_l.sample_rate,
                            from_online,
                        );
                        log::info!(
                            "Lite 1024-pt HPSS+Viterbi alignment for '{}' finished in {} ms (shift {:+.2}s)",
                            track_l.title,
                            t_start.elapsed().as_millis(),
                            shift
                        );
                    } else {
                        log::info!(
                            "ONNX SenseVoice CTC alignment for '{}' finished in {} ms",
                            track_l.title,
                            t_start.elapsed().as_millis()
                        );
                    }
                }

                // Seamless takeover: swap `snap.lyrics` in-place (preserving `track_version` & springs!)
                if epoch_l.load(Ordering::Relaxed) == my_epoch {
                    let mut snap = snap_l.lock().unwrap_or_else(|e| e.into_inner());
                    if epoch_l.load(Ordering::Relaxed) == my_epoch {
                        snap.lyrics = Arc::new(lrc);
                    }
                }
            }
        });
    }
}

fn find_sidecar_cover(audio_path: &std::path::Path) -> Option<PathBuf> {
    let dir = audio_path.parent()?;
    if let Some(stem) = audio_path.file_stem().and_then(|s| s.to_str()) {
        for ext in ["jpg", "jpeg", "png", "webp"] {
            let p = dir.join(format!("{stem}.{ext}"));
            if p.is_file() {
                return Some(p);
            }
        }
    }
    for name in [
        "cover.jpg",
        "cover.png",
        "folder.jpg",
        "folder.png",
        "front.jpg",
        "front.png",
        "Cover.jpg",
        "Cover.png",
    ] {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn load_sidecar_lyrics(audio_path: &std::path::Path) -> Option<SyncedLyrics> {
    let dir = audio_path.parent()?;
    let stem = audio_path.file_stem()?.to_str()?;
    for (ext, kind) in [("ttml", 0u8), ("yrc", 1), ("krc", 2), ("lrc", 3)] {
        let p = dir.join(format!("{stem}.{ext}"));
        if let Ok(bytes) = std::fs::read(&p) {
            let parsed = match kind {
                0 => String::from_utf8(bytes).ok().map(|s| lyrics::parse_ttml(&s)).unwrap_or_default(),
                1 => String::from_utf8(bytes).ok().map(|s| lyrics::parse_yrc(&s)).unwrap_or_default(),
                2 => lyrics::decode_and_parse_krc(&bytes).unwrap_or_default(),
                _ => String::from_utf8(bytes).ok().map(|s| lyrics::parse_lrc(&s)).unwrap_or_default(),
            };
            if !parsed.lines.is_empty() {
                return Some(parsed);
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TimelineMode {
    /// Upstream player reports real timeline ticks -> locked via monotonic PLL.
    Native,
    /// Upstream player omits/freezes `Position` (e.g. legacy Windows NetEase 2.x SMTC) ->
    /// anchored to real acoustic audio onset and advanced cleanly at 1.0x, auto-upgrading
    /// back to `Native` the instant real position ticks arrive.
    Estimated,
}

/// Monotonic Phase-Locked Loop (PLL) + Acoustic-Onset Fallback media clock.
struct MediaClockTracker {
    mode: TimelineMode,
    track_started_at: std::time::Instant,
    saw_silence_since_track: bool,
    first_audio_at: Option<std::time::Instant>,
    zero_pos_playing_sec: f64,
    zero_pos_audible_sec: f64,
    last_raw_pos_sec: f64,
    smooth_pos_sec: f64,
    smooth_rate: f64,
    smooth_captured_at: std::time::Instant,
}

impl MediaClockTracker {
    fn new(now: std::time::Instant) -> Self {
        Self {
            mode: TimelineMode::Native,
            track_started_at: now,
            saw_silence_since_track: false,
            first_audio_at: None,
            zero_pos_playing_sec: 0.0,
            zero_pos_audible_sec: 0.0,
            last_raw_pos_sec: -1.0,
            smooth_pos_sec: 0.0,
            smooth_rate: 1.0,
            smooth_captured_at: now,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        now: std::time::Instant,
        track_changed: bool,
        is_playing: bool,
        raw_pos: f64,
        length_sec: f64,
        audio_rms: f32,
        tick_compensation: f64,
    ) -> (f64, f64, std::time::Instant, TimelineMode) {
        if track_changed || self.last_raw_pos_sec < 0.0 {
            self.mode = TimelineMode::Native;
            self.track_started_at = now;
            self.saw_silence_since_track = audio_rms < 0.003;
            self.first_audio_at = if audio_rms > 0.0045 { Some(now) } else { None };
            self.zero_pos_playing_sec = 0.0;
            self.zero_pos_audible_sec = 0.0;
            self.smooth_pos_sec = raw_pos;
            self.smooth_rate = if raw_pos > 0.05 { 1.0 } else { 0.0 };
            self.smooth_captured_at = now;
            self.last_raw_pos_sec = raw_pos;
            return (
                self.smooth_pos_sec,
                self.smooth_rate,
                self.smooth_captured_at,
                self.mode,
            );
        }

        let elapsed = now
            .saturating_duration_since(self.smooth_captured_at)
            .as_secs_f64();
        let predicted = self.smooth_pos_sec + elapsed * self.smooth_rate;

        if is_playing {
            if audio_rms < 0.003 {
                self.saw_silence_since_track = true;
            } else if audio_rms > 0.0045 && self.first_audio_at.is_none() {
                self.first_audio_at = Some(now);
            }

            // Instant zero-trap recovery: if upstream suddenly provides real timeline ticks,
            // seamlessly upgrade back to Native PLL!
            if self.mode == TimelineMode::Estimated && raw_pos > 0.15 {
                self.mode = TimelineMode::Native;
                let err = (raw_pos + tick_compensation) - predicted;
                if err.abs() >= 1.50 {
                    self.smooth_pos_sec = raw_pos;
                    self.smooth_rate = 1.0;
                } else {
                    self.smooth_pos_sec = predicted.max(0.0);
                    self.smooth_rate = (1.0 + err * 0.45).clamp(0.76, 1.24);
                }
                self.smooth_captured_at = now;
                self.last_raw_pos_sec = raw_pos;
                return (
                    self.smooth_pos_sec,
                    self.smooth_rate,
                    self.smooth_captured_at,
                    self.mode,
                );
            }

            if self.mode == TimelineMode::Estimated {
                let mut next_pos = predicted.max(0.0);
                if length_sec > 0.05 {
                    next_pos = next_pos.min(length_sec);
                }
                self.smooth_pos_sec = next_pos;
                self.smooth_rate = 1.0;
                self.smooth_captured_at = now;
                self.last_raw_pos_sec = raw_pos;
                return (
                    self.smooth_pos_sec,
                    self.smooth_rate,
                    self.smooth_captured_at,
                    self.mode,
                );
            }

            let ticked = (raw_pos - self.last_raw_pos_sec).abs() > 0.005;
            if raw_pos <= 0.02 && self.last_raw_pos_sec <= 0.02 {
                self.zero_pos_playing_sec += elapsed;
                if audio_rms > 0.0045 {
                    self.zero_pos_audible_sec += elapsed;
                }

                // Distinguish real startup buffering (silent) from timeline-less players
                // (e.g. legacy Windows NetEase 2.x SMTC where EndTime=0 & Position=0):
                let missing_duration = length_sec <= 0.05;
                let should_fallback = if missing_duration {
                    self.zero_pos_audible_sec >= 0.35 || self.zero_pos_playing_sec >= 1.20
                } else {
                    self.zero_pos_audible_sec >= 1.35 || self.zero_pos_playing_sec >= 2.60
                };

                if should_fallback {
                    self.mode = TimelineMode::Estimated;
                    // Anchor to acoustic onset when silence->sound transition was observed
                    // so startup buffering delay is NOT falsely counted as elapsed song time!
                    let anchor = if self.saw_silence_since_track {
                        self.first_audio_at.unwrap_or(self.track_started_at)
                    } else {
                        self.track_started_at
                    };
                    let mut init_pos = now.saturating_duration_since(anchor).as_secs_f64();
                    if !self.saw_silence_since_track {
                        init_pos = init_pos.min(2.0);
                    }
                    self.smooth_pos_sec = init_pos.max(0.0);
                    self.smooth_rate = 1.0;
                    self.smooth_captured_at = now;
                    log::info!(
                        "MediaClockTracker: switched to Estimated timeline fallback (len={length_sec:.1}s, init_pos={init_pos:.2}s)"
                    );
                } else {
                    // Genuine buffering window: hold at 0.0s so lyrics never race ahead
                    self.smooth_pos_sec = 0.0;
                    self.smooth_rate = 0.0;
                    self.smooth_captured_at = now;
                }
            } else if ticked {
                let est_true = raw_pos + tick_compensation;
                let err = est_true - predicted;
                if err.abs() >= 1.50 {
                    self.smooth_pos_sec = raw_pos;
                    self.smooth_rate = 1.0;
                } else {
                    self.smooth_pos_sec = predicted.max(0.0);
                    self.smooth_rate = (1.0 + err * 0.45).clamp(0.76, 1.24);
                }
                self.smooth_captured_at = now;
            } else if predicted - raw_pos > 1.35 {
                self.smooth_pos_sec = predicted;
                self.smooth_rate = 0.50;
                self.smooth_captured_at = now;
            }
            self.last_raw_pos_sec = raw_pos;
        } else {
            // Paused: freeze cleanly without jumping backwards
            if self.mode == TimelineMode::Native && (raw_pos - predicted).abs() >= 1.2 {
                self.smooth_pos_sec = raw_pos;
            } else {
                self.smooth_pos_sec = predicted.max(0.0);
            }
            self.smooth_rate = 0.0;
            self.smooth_captured_at = now;
            self.last_raw_pos_sec = raw_pos;
        }

        (
            self.smooth_pos_sec,
            self.smooth_rate,
            self.smooth_captured_at,
            self.mode,
        )
    }
}

fn mpris_watcher_loop(
    snapshot: Arc<Mutex<StreamingSnapshot>>,
    pending_cmd: Arc<Mutex<Option<MprisCommand>>>,
    bridge: Arc<SpectrumBridge>,
    #[cfg(feature = "onnx-align")] stream_recorder: Arc<Mutex<onnx_align::StreamAudioRecorder>>,
) {
    let Some(mut backend) = mpris::MediaSessionBackend::connect() else {
        log::warn!("System media session unavailable; streaming metadata disabled.");
        return;
    };

    let mut last_track_key = String::new();
    let mut last_art_url = String::new();
    let art_epoch = Arc::new(AtomicU64::new(0));
    let mut clock = MediaClockTracker::new(std::time::Instant::now());

    loop {
        let mut info = backend.poll_active();

        // Execute any queued transport command (PlayPause / Next / Previous / SeekTo)
        if let Some(cmd) = pending_cmd.lock().unwrap_or_else(|e| e.into_inner()).take() {
            if let Some(ref tr) = info {
                backend.send_command(&tr.bus_name, cmd);
            }
        }

        if let Some(ref mut tr) = info {
            let track_key = tr.track_key();
            let art_changed = !tr.art_url.is_empty() && tr.art_url != last_art_url;
            let track_changed = !tr.title.is_empty() && track_key != last_track_key;

            let raw_pos = tr.position_sec;
            let now = std::time::Instant::now();
            let live_rms = bridge.read().rms;
            #[cfg(any(target_os = "windows", target_os = "android"))]
            let tick_compensation = 0.0_f64;
            #[cfg(not(any(target_os = "windows", target_os = "android")))]
            let tick_compensation = 0.075_f64;

            let (smooth_pos_sec, smooth_rate, smooth_captured_at, mode) = clock.update(
                now,
                track_changed,
                tr.is_playing,
                raw_pos,
                tr.length_sec,
                live_rms,
                tick_compensation,
            );
            tr.position_sec = smooth_pos_sec;
            tr.playback_rate = smooth_rate;
            tr.captured_at = smooth_captured_at;

            {
                let mut snap = snapshot.lock().unwrap_or_else(|e| e.into_inner());
                // When upstream omits track duration (EndTime=0), estimate a soft display
                // duration from the loaded lyrics tail so progress bars remain meaningful.
                if mode == TimelineMode::Estimated && tr.length_sec <= 0.05 {
                    if let Some(last_end) = snap.lyrics.lines.last().map(|l| l.end_sec) {
                        if last_end > 15.0 {
                            tr.length_sec = last_end + 5.0;
                        }
                    }
                }
                snap.track = Some(tr.clone());
            }

            #[cfg(feature = "onnx-align")]
            if !track_changed {
                if let Ok(mut rec) = stream_recorder.try_lock() {
                    rec.sync_clock(tr.interpolated_position(), tr.is_playing);
                }
            }

            if art_changed {
                last_art_url = tr.art_url.clone();
                let art_url = tr.art_url.clone();
                let art_bytes = tr.art_bytes.clone();
                let snap_c = Arc::clone(&snapshot);
                let epoch_c = Arc::clone(&art_epoch);
                let my_epoch = art_epoch.fetch_add(1, Ordering::Relaxed) + 1;
                thread::spawn(move || {
                    let extracted = if let Some(ref bytes) = art_bytes {
                        color_extract::extract_atmosphere_from_bytes(bytes)
                    } else {
                        color_extract::fetch_and_extract_cover(&art_url)
                    };
                    if let Ok(atmo) = extracted {
                        // Drop stale cover response if user already skipped to a newer album!
                        if epoch_c.load(Ordering::Relaxed) == my_epoch {
                            let mut snap = snap_c.lock().unwrap_or_else(|e| e.into_inner());
                            snap.atmosphere = atmo;
                            snap.atmosphere_version += 1;
                        }
                    }
                });
            }

            if track_changed {
                last_track_key = track_key.clone();
                let seed = fnv1a_hash(&track_key);
                #[cfg(feature = "onnx-align")]
                let stream_cache_key = format!(
                    "stream_{:016x}_v3",
                    fnv1a_hash(&format!("{}|{}|{}", tr.title, tr.artist, tr.album))
                );
                let (expected_ver, _prev_lyrics) = {
                    let mut snap = snapshot.lock().unwrap_or_else(|e| e.into_inner());
                    snap.track_version += 1;
                    snap.track_seed = seed;
                    let old_lrc = std::mem::take(&mut snap.lyrics);
                    (snap.track_version, old_lrc)
                };

                // Self-Learning Streaming Cache: if the PREVIOUS track had LRC-only lyrics and
                // we recorded its audio via PipeWire loopback, align it in the background with
                // SenseVoice-Small CTC and cache to disk so every future play is 0 ms verbatim!
                #[cfg(feature = "onnx-align")]
                {
                    let prev_audio = {
                        let mut rec = stream_recorder.lock().unwrap_or_else(|e| e.into_inner());
                        rec.swap_track(stream_cache_key.clone(), tr.title.clone(), tr.length_sec)
                    };
                    if let Some((prev_key, prev_title, prev_pcm, prev_cov)) = prev_audio {
                        let needs_learn = !_prev_lyrics.lines.is_empty()
                            && _prev_lyrics.lines.iter().all(|l| l.words.is_empty());
                        if needs_learn {
                            let mut prev_lrc = Arc::unwrap_or_clone(_prev_lyrics);
                            thread::spawn(move || {
                                let t0 = std::time::Instant::now();
                                if matches!(
                                    onnx_align::try_align_stream_16k_onnx(
                                        &mut prev_lrc,
                                        &prev_pcm,
                                        &prev_cov,
                                    ),
                                    Ok(true)
                                ) {
                                    onnx_align::save_cached_alignment(&prev_key, &prev_lrc);
                                    log::info!(
                                        "Self-learned streaming ONNX CTC cache for '{}' in {} ms",
                                        prev_title,
                                        t0.elapsed().as_millis()
                                    );
                                }
                            });
                        }
                    }
                }

                let title = tr.title.clone();
                let artist = tr.artist.clone();
                let album = tr.album.clone();
                let player_fingerprint = format!("{} {}", tr.player_name, tr.bus_name);
                let dur = tr.length_sec;
                let mpris_hint = if !tr.mpris_url.is_empty() {
                    tr.mpris_url.clone()
                } else {
                    tr.track_id.clone()
                };
                let clues = detective::TrackClues::analyze(
                    &title,
                    &artist,
                    &album,
                    &player_fingerprint,
                    None,
                );

                // If the media player (e.g. browser / lightweight player) provided no cover art,
                // fall back to Detective online cover lookup (NetEase + iTunes + Deezer + album cache)!
                if !art_changed && tr.art_url.is_empty() && tr.art_bytes.is_none() {
                    let clues_c = clues.clone();
                    let snap_c = Arc::clone(&snapshot);
                    let epoch_c = Arc::clone(&art_epoch);
                    let my_epoch = art_epoch.fetch_add(1, Ordering::Relaxed) + 1;
                    thread::spawn(move || {
                        if let Ok(atmo) = color_extract::fetch_online_cover_with_clues(&clues_c, dur) {
                            if epoch_c.load(Ordering::Relaxed) == my_epoch {
                                let mut snap = snap_c.lock().unwrap_or_else(|e| e.into_inner());
                                snap.atmosphere = atmo;
                                snap.atmosphere_version += 1;
                            }
                        }
                    });
                }

                let snap_l = Arc::clone(&snapshot);
                thread::spawn(move || {
                    // Check self-learned streaming ONNX cache first (0 ms instant verbatim!)
                    #[cfg(feature = "onnx-align")]
                    if let Some(cached) = onnx_align::load_cached_alignment(&stream_cache_key) {
                        let mut snap = snap_l.lock().unwrap_or_else(|e| e.into_inner());
                        if snap.track_version == expected_ver {
                            snap.lyrics = Arc::new(cached);
                            log::info!("Instant streaming ONNX cache hit for '{title}'");
                        }
                        return;
                    }

                    let lrc = lyrics::fetch_synced_lyrics_with_clues(&clues, dur, &mpris_hint);
                    let mut snap = snap_l.lock().unwrap_or_else(|e| e.into_inner());
                    // Guard against out-of-order HTTP responses after rapid track skipping!
                    if snap.track_version == expected_ver {
                        snap.lyrics = Arc::new(lrc);
                    }
                });
            }
        } else {
            let mut snap = snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.track = None;
        }

        thread::sleep(Duration::from_millis(150));
    }
}

/// Deterministic FNV-1a 64-bit hash so every track (even within the same album)
/// gets its own consistent subtle hue & rotational-chord variation.
fn fnv1a_hash(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clock_acoustic_onset_fallback_and_native_recovery() {
        let t0 = std::time::Instant::now();
        let mut clk = MediaClockTracker::new(t0);

        // Track starts buffering silently with no SMTC timeline (len=0, pos=0)
        let (pos, rate, _, mode) = clk.update(t0, true, true, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(mode, TimelineMode::Native);
        assert_eq!(pos, 0.0);
        assert_eq!(rate, 0.0);

        // Still silent at +0.6s -> stays locked at 0.0s (does NOT race ahead during buffering)
        let t1 = t0 + Duration::from_millis(600);
        let (pos, rate, _, mode) = clk.update(t1, false, true, 0.0, 0.0, 0.001, 0.0);
        assert_eq!(mode, TimelineMode::Native);
        assert_eq!(pos, 0.0);
        assert_eq!(rate, 0.0);

        // Audio onset at +0.8s, continues audible until +1.25s -> switches to Estimated anchored at onset!
        let t2 = t0 + Duration::from_millis(800);
        let _ = clk.update(t2, false, true, 0.0, 0.0, 0.08, 0.0);
        let t3 = t0 + Duration::from_millis(1250);
        let (pos, rate, _, mode) = clk.update(t3, false, true, 0.0, 0.0, 0.09, 0.0);
        assert_eq!(mode, TimelineMode::Estimated);
        assert!((rate - 1.0).abs() < 1e-6);
        // Must anchor to onset (~0.45s), NOT track_started_at (1.25s)!
        assert!(pos > 0.35 && pos < 0.60, "Expected ~0.45s from audio onset, got {pos}");

        // Pause freezes cleanly
        let t4 = t0 + Duration::from_millis(2250);
        let (pos_p, rate_p, _, mode_p) = clk.update(t4, false, false, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(mode_p, TimelineMode::Estimated);
        assert_eq!(rate_p, 0.0);
        assert!((pos_p - (pos + 1.0)).abs() < 0.05);

        // If upstream later reports real position ticks -> upgrades immediately back to Native!
        let t5 = t0 + Duration::from_millis(3000);
        let (pos_r, rate_r, _, mode_r) = clk.update(t5, false, true, 12.5, 210.0, 0.08, 0.0);
        assert_eq!(mode_r, TimelineMode::Native);
        assert!((pos_r - 12.5).abs() < 0.05);
        assert!((rate_r - 1.0).abs() < 1e-6);
    }
}
