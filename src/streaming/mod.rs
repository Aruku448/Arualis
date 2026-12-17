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

/// Snapshot of live streaming metadata, album-cover atmosphere, and synced lyrics.
#[derive(Clone, Default)]
pub struct StreamingSnapshot {
    pub track: Option<MprisTrackInfo>,
    pub track_version: u64,
    pub track_seed: u64,
    pub atmosphere: CoverAtmosphere,
    pub atmosphere_version: u64,
    pub lyrics: Arc<SyncedLyrics>,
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
        #[cfg(feature = "onnx-align")]
        let rec_bg = Arc::clone(&stream_recorder);
        let _ = thread::Builder::new()
            .name("mpris-metadata-watcher".to_string())
            .spawn(move || {
                mpris_watcher_loop(
                    snap_bg,
                    cmd_bg,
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

        {
            let mut snap = self.local_snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.track_version = my_epoch;
            snap.track_seed = seed;
            snap.lyrics = Arc::new(SyncedLyrics::default());
            snap.atmosphere.thumb_rgba = None;
            snap.atmosphere_version += 1;
        }

        // 1. Background cover-art resolution (embedded -> sidecar -> Detective online + album LRU cache)
        let clues = detective::TrackClues::analyze(
            &track.title,
            &track.artist,
            &track.album,
            "",
            track.source_path.as_deref(),
        );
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

fn mpris_watcher_loop(
    snapshot: Arc<Mutex<StreamingSnapshot>>,
    pending_cmd: Arc<Mutex<Option<MprisCommand>>>,
    #[cfg(feature = "onnx-align")] stream_recorder: Arc<Mutex<onnx_align::StreamAudioRecorder>>,
) {
    let Some(mut backend) = mpris::MediaSessionBackend::connect() else {
        log::warn!("System media session unavailable; streaming metadata disabled.");
        return;
    };

    let mut last_track_key = String::new();
    let mut last_art_url = String::new();
    let art_epoch = Arc::new(AtomicU64::new(0));
    // Monotonic Phase-Locked Loop (PLL) media clock:
    // - Polls every 150ms for low tick latency
    // - Never advances during 0.0s startup buffering
    // - Converges via playback_rate ∈ [0.78, 1.22] -> zero flashback AND zero permanent lead!
    let mut last_raw_pos_sec = -1.0_f64;
    let mut smooth_pos_sec = 0.0_f64;
    let mut smooth_rate = 1.0_f64;
    let mut smooth_captured_at = std::time::Instant::now();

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
            if track_changed || last_raw_pos_sec < 0.0 {
                smooth_pos_sec = raw_pos;
                smooth_rate = if raw_pos > 0.05 { 1.0 } else { 0.0 };
                smooth_captured_at = now;
                last_raw_pos_sec = raw_pos;
            } else if tr.is_playing {
                let elapsed = smooth_captured_at.elapsed().as_secs_f64();
                let predicted = smooth_pos_sec + elapsed * smooth_rate;
                let ticked = (raw_pos - last_raw_pos_sec).abs() > 0.005;

                if raw_pos <= 0.02 && last_raw_pos_sec <= 0.02 {
                    // Player is still buffering at 0.0s — hold clock at 0 so lyrics never race ahead!
                    smooth_pos_sec = 0.0;
                    smooth_rate = 0.0;
                    smooth_captured_at = now;
                } else if ticked {
                    // Fresh tick just arrived. Linux MPRIS Position may lag by roughly half
                    // a poll interval, hence the historical 75 ms compensation. Windows SMTC
                    // and Android MediaSession already extrapolate LastUpdatedTime to "now",
                    // so adding it again would make lyrics run ~75 ms early.
                    #[cfg(any(target_os = "windows", target_os = "android"))]
                    let tick_compensation = 0.0_f64;
                    #[cfg(not(any(target_os = "windows", target_os = "android")))]
                    let tick_compensation = 0.075_f64;
                    let est_true = raw_pos + tick_compensation;
                    let err = est_true - predicted;
                    if err.abs() >= 1.50 {
                        // Genuine user seek -> snap immediately
                        smooth_pos_sec = raw_pos;
                        smooth_rate = 1.0;
                    } else {
                        // Strictly monotonic PLL: commit current `predicted` and adjust rate to converge!
                        smooth_pos_sec = predicted.max(0.0);
                        smooth_rate = (1.0 + err * 0.45).clamp(0.76, 1.24);
                    }
                    smooth_captured_at = now;
                } else if predicted - raw_pos > 1.35 {
                    // Stalled/paused silently without status flip -> gently hold rate low
                    smooth_pos_sec = predicted;
                    smooth_rate = 0.50;
                    smooth_captured_at = now;
                }
                last_raw_pos_sec = raw_pos;
            } else {
                // Paused: freeze cleanly without jumping backwards
                let elapsed = smooth_captured_at.elapsed().as_secs_f64();
                let predicted = smooth_pos_sec + elapsed * smooth_rate;
                if (raw_pos - predicted).abs() >= 1.2 {
                    smooth_pos_sec = raw_pos;
                } else {
                    smooth_pos_sec = predicted;
                }
                smooth_rate = 0.0;
                smooth_captured_at = now;
                last_raw_pos_sec = raw_pos;
            }
            tr.position_sec = smooth_pos_sec;
            tr.playback_rate = smooth_rate;
            tr.captured_at = smooth_captured_at;

            {
                let mut snap = snapshot.lock().unwrap_or_else(|e| e.into_inner());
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
