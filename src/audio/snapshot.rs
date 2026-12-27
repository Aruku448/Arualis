use super::{AudioEngine, DecodedTrack, PrismatonConfig};
use std::sync::Arc;
use std::time::Instant;

/// One read per frame, shared by the scene, stage, progress rail and lyrics.
pub struct PlaybackSnapshot {
    pub playing: bool,
    /// A second transport click cancels a pending load or device recovery.
    pub play_requested: bool,
    pub volume: f32,
    pub current_track: usize,
    pub titles: Arc<Vec<String>>,
    pub track: Option<Arc<DecodedTrack>>,
    pub track_sr: u32,
    pub total_samples: usize,
    pub title: String,
    pub artist: String,
    pub dsp_config: PrismatonConfig,
    pub position: Option<f64>,
    /// Metronome enabled, total tick count, and beat within the current bar.
    pub calibration: (bool, u64, u8),
}

impl AudioEngine {
    pub fn snapshot(&self, now: Instant) -> PlaybackSnapshot {
        let ctrl = self.lock_control();
        let entry = ctrl.playlist.get(ctrl.current_track);
        let track = ctrl.track().cloned();
        let (title, artist, track_sr) = match (track.as_deref(), entry) {
            (Some(t), _) => (t.title.clone(), t.artist.clone(), t.sample_rate),
            (None, Some(t)) => (
                t.title.clone(),
                if ctrl.loading_track {
                    "正在解码…".into()
                } else {
                    t.artist.clone()
                },
                t.sample_rate,
            ),
            _ => (String::new(), String::new(), 48_000),
        };
        let total_samples = track.as_ref().map_or(0, |t| t.len());
        let position = ctrl.active_track.as_ref().map(|stream| {
            let elapsed = if ctrl.playing && !ctrl.buffering && !ctrl.calibration_active {
                now.saturating_duration_since(ctrl.playhead_updated_at)
                    .as_secs_f64()
                    .min(0.08)
            } else {
                0.0
            };
            let rate = f64::from(track_sr.max(1));
            let position = ctrl.playhead_sample as f64 / rate + elapsed;
            stream
                .end()
                .map_or(position, |end| position.min(end as f64 / rate))
        });
        PlaybackSnapshot {
            playing: ctrl.playing,
            play_requested: ctrl.play_requested(),
            volume: ctrl.volume,
            current_track: ctrl.current_track,
            titles: ctrl.titles.clone(),
            total_samples,
            track,
            track_sr,
            title,
            artist,
            dsp_config: ctrl.dsp_config,
            position,
            calibration: (
                ctrl.calibration_active,
                ctrl.calibration_tick_count,
                ctrl.calibration_beat_in_bar,
            ),
        }
    }
}
