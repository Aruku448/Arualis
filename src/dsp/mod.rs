pub mod resonator;
pub mod transfer;

use std::collections::VecDeque;
use std::time::{Duration, Instant};

pub use resonator::{
    PrismatonConfig, PrismatonDsp, CANONICAL_SAMPLE_RATE, MAX_BANDS, NUM_BANDS,
};
pub use transfer::{AudioFrameMetrics, BeatDetector, CenterVocalDetector, SpectrumBridge};

/// Ring-buffered visual delay line for `AudioFrameMetrics`.
/// Delays the 3D photon sea, beat pulses, and camera triggers by the measured audio output
/// latency (e.g., 180–280 ms for Bluetooth AAC/LDAC) so visuals land in exact sync with what
/// reaches the user's ears. Zero overhead pass-through when `delay_ms <= 0.5`.
pub struct MetricsDelayLine {
    history: VecDeque<(Instant, AudioFrameMetrics)>,
    max_window: Duration,
}

impl MetricsDelayLine {
    pub fn new(max_delay_ms: u64) -> Self {
        Self {
            history: VecDeque::with_capacity(128),
            max_window: Duration::from_millis(max_delay_ms.max(100) + 120),
        }
    }

    pub fn clear(&mut self) {
        self.history.clear();
    }

    /// Push the latest live metrics stamped at `now` and return the time-aligned metrics at
    /// `now - delay_ms` (with smooth linear interpolation between adjacent history snapshots).
    pub fn push_and_sample(
        &mut self,
        now: Instant,
        live: AudioFrameMetrics,
        delay_ms: f32,
    ) -> AudioFrameMetrics {
        let clamped_ms = delay_ms.clamp(0.0, 500.0);
        if clamped_ms <= 0.5 {
            if !self.history.is_empty() {
                self.history.clear();
            }
            return live;
        }

        self.history.push_back((now, live));
        while let Some(&(front_t, _)) = self.history.front() {
            if now.saturating_duration_since(front_t) > self.max_window && self.history.len() > 2 {
                self.history.pop_front();
            } else {
                break;
            }
        }

        let target = now
            .checked_sub(Duration::from_secs_f64(clamped_ms as f64 / 1000.0))
            .unwrap_or(now);

        if self.history.len() == 1 {
            return self.history[0].1;
        }
        if target <= self.history[0].0 {
            return self.history[0].1;
        }

        // Find bracketing pair (t0 <= target <= t1)
        for i in 1..self.history.len() {
            let (t1, ref m1) = self.history[i];
            if t1 >= target {
                let (t0, ref m0) = self.history[i - 1];
                let span = t1.saturating_duration_since(t0).as_secs_f32();
                if span <= 1e-5 {
                    return *m1;
                }
                let frac = (target.saturating_duration_since(t0).as_secs_f32() / span)
                    .clamp(0.0, 1.0);
                return lerp_metrics(m0, m1, frac);
            }
        }
        self.history.back().map(|(_, m)| *m).unwrap_or(live)
    }
}

fn lerp_metrics(a: &AudioFrameMetrics, b: &AudioFrameMetrics, t: f32) -> AudioFrameMetrics {
    let mut out = if t < 0.5 { *a } else { *b };
    let inv = 1.0 - t;
    for i in 0..MAX_BANDS {
        out.spectrum[i] = a.spectrum[i] * inv + b.spectrum[i] * t;
        out.spectrum_db[i] = a.spectrum_db[i] * inv + b.spectrum_db[i] * t;
    }
    out.rms = a.rms * inv + b.rms * t;
    out.peak = a.peak * inv + b.peak * t;
    out.bass_energy = a.bass_energy * inv + b.bass_energy * t;
    out.spectral_flux = a.spectral_flux * inv + b.spectral_flux * t;
    out.beat_strength = a.beat_strength * inv + b.beat_strength * t;
    out.estimated_bpm = a.estimated_bpm * inv + b.estimated_bpm * t;
    out.vocal_presence = a.vocal_presence * inv + b.vocal_presence * t;
    out.vocal_onset = a.vocal_onset * inv + b.vocal_onset * t;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_delay_line_interpolates_bluetooth_latency() {
        let mut line = MetricsDelayLine::new(500);
        let t0 = Instant::now();
        let mut m1 = AudioFrameMetrics::default();
        m1.rms = 1.0;

        // 0 ms pass-through
        let pass = line.push_and_sample(t0, m1, 0.0);
        assert!((pass.rms - 1.0).abs() < 1e-5);

        // Push 200 ms ramp: rms = t_ms / 200.0
        for step in 0..=20 {
            let t = t0 + Duration::from_millis(step * 10);
            let mut m = AudioFrameMetrics::default();
            m.rms = step as f32 / 20.0;
            let _ = line.push_and_sample(t, m, 100.0);
        }
        let sampled = line.push_and_sample(
            t0 + Duration::from_millis(200),
            {
                let mut m = AudioFrameMetrics::default();
                m.rms = 1.0;
                m
            },
            100.0,
        );
        // At t=200ms with 100ms delay, should read t=100ms -> rms ≈ 0.5
        assert!((sampled.rms - 0.5).abs() < 0.06, "got rms={}", sampled.rms);
    }
}
