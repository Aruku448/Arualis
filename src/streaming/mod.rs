pub mod color_extract;
pub mod loopback;
pub mod lyrics;
pub mod mpris;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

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
    pub lyrics: SyncedLyrics,
}

/// Manages background MPRIS2 polling, async cover-art color extraction, synced lyrics
/// resolution, and optional PipeWire/PulseAudio native-rate loopback audio capture.
pub struct StreamingHub {
    pub bridge: Arc<SpectrumBridge>,
    pub dsp_config: Arc<Mutex<PrismatonConfig>>,
    track_epoch: Arc<AtomicU64>,
    snapshot: Arc<Mutex<StreamingSnapshot>>,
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
        let pending_cmd = Arc::new(Mutex::new(None));

        // Spawn background MPRIS + Cover Color + Lyrics watcher thread
        let snap_bg = Arc::clone(&snapshot);
        let cmd_bg = Arc::clone(&pending_cmd);
        let _ = thread::Builder::new()
            .name("mpris-metadata-watcher".to_string())
            .spawn(move || {
                mpris_watcher_loop(snap_bg, cmd_bg);
            });

        Self {
            bridge,
            dsp_config,
            track_epoch,
            snapshot,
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
}

fn mpris_watcher_loop(
    snapshot: Arc<Mutex<StreamingSnapshot>>,
    pending_cmd: Arc<Mutex<Option<MprisCommand>>>,
) {
    let Ok(conn) = zbus::blocking::Connection::session() else {
        log::warn!("D-Bus session unavailable; MPRIS streaming metadata disabled.");
        return;
    };

    let mut last_track_key = String::new();
    let mut last_art_url = String::new();
    let art_epoch = Arc::new(AtomicU64::new(0));

    loop {
        let info = mpris::poll_active_mpris(&conn);

        // Execute any queued transport command (PlayPause / Next / Previous)
        if let Some(cmd) = pending_cmd.lock().unwrap_or_else(|e| e.into_inner()).take() {
            if let Some(ref tr) = info {
                mpris::send_mpris_command(&conn, &tr.bus_name, cmd);
            }
        }

        if let Some(ref tr) = info {
            let track_key = tr.track_key();
            let art_changed = !tr.art_url.is_empty() && tr.art_url != last_art_url;
            let track_changed = !tr.title.is_empty() && track_key != last_track_key;

            {
                let mut snap = snapshot.lock().unwrap_or_else(|e| e.into_inner());
                snap.track = Some(tr.clone());
            }

            if art_changed {
                last_art_url = tr.art_url.clone();
                let art_url = tr.art_url.clone();
                let snap_c = Arc::clone(&snapshot);
                let epoch_c = Arc::clone(&art_epoch);
                let my_epoch = art_epoch.fetch_add(1, Ordering::Relaxed) + 1;
                thread::spawn(move || {
                    if let Ok(atmo) = color_extract::fetch_and_extract_cover(&art_url) {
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
                let expected_ver = {
                    let mut snap = snapshot.lock().unwrap_or_else(|e| e.into_inner());
                    snap.track_version += 1;
                    snap.track_seed = seed;
                    // Clear previous track's lyrics immediately so old lines never linger!
                    snap.lyrics = SyncedLyrics::default();
                    snap.track_version
                };
                let title = tr.title.clone();
                let artist = tr.artist.clone();
                let album = tr.album.clone();
                let dur = tr.length_sec;
                let mpris_url = tr.mpris_url.clone();
                let snap_l = Arc::clone(&snapshot);
                thread::spawn(move || {
                    let lrc = lyrics::fetch_synced_lyrics(&title, &artist, &album, dur, &mpris_url);
                    let mut snap = snap_l.lock().unwrap_or_else(|e| e.into_inner());
                    // Guard against out-of-order HTTP responses after rapid track skipping!
                    if snap.track_version == expected_ver {
                        snap.lyrics = lrc;
                    }
                });
            }
        } else {
            let mut snap = snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.track = None;
        }

        thread::sleep(Duration::from_millis(350));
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
