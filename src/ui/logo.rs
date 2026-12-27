//! The drawer and its preview share the scene's latency-corrected DSP snapshot.
use crate::{dsp::AudioFrameMetrics, render::logo::LogoFrame};

#[derive(Default)]
pub(super) struct Logo {
    pub frame: LogoFrame,
    history: [f32; 32],
    cursor: usize,
    fraction: f32,
    delayed: f32,
}

impl Logo {
    pub fn update(
        &mut self,
        dt: f32,
        cover: Option<[[f32; 3]; 3]>,
        metrics: &AudioFrameMetrics,
        beat: f32,
        playing: bool,
    ) {
        let dt = dt.clamp(0.0, 0.1);
        let f = &mut self.frame;
        // Tracks may briefly have no artwork while metadata is loading.
        // Fade toward the original ink instead of flashing the default gold.
        let fade = 1.0 - (-dt * 4.8).exp();
        if let Some([shadow, primary, highlight]) = cover {
            let k = if f.tint == 0.0 { 1.0 } else { fade };
            for (color, target) in [
                (&mut f.shadow, shadow),
                (&mut f.primary, primary),
                (&mut f.highlight, highlight),
            ] {
                for (c, t) in color.iter_mut().zip(target) {
                    *c += (t - *c) * k;
                }
            }
            f.tint += (1.0 - f.tint) * fade;
        } else {
            f.tint *= 1.0 - fade;
            if f.tint < 0.001 {
                f.tint = 0.0;
            }
        }

        let audible = playing && (metrics.rms >= 0.008 || metrics.peak >= 0.025);
        let (strength, light) = if audible {
            let level = (metrics.rms * 3.6).min(1.0);
            f.phase = (f.phase + dt * metrics.estimated_bpm.clamp(72., 178.) / (60. * 8.)).fract();
            (
                (0.5 * level + 0.75 * metrics.bass_energy + beat).clamp(0., 1.),
                (level + beat + 0.075 * metrics.spectral_flux).clamp(0., 1.),
            )
        } else {
            (0., 0.)
        };
        f.crest = envelope(f.crest, strength, dt);
        f.glint = envelope(f.glint, light, dt);

        // Sample at 60 Hz, independently of the monitor. At 180 Hz three
        // frames share a history interval, at 30 Hz a frame spans two.
        self.fraction += dt * 60.0;
        while self.fraction >= 1.0 {
            self.delayed = self.history[self.cursor];
            self.history[self.cursor] = f.crest;
            self.cursor = (self.cursor + 1) % self.history.len();
            self.fraction -= 1.0;
        }
        f.wake = self.delayed + (self.history[self.cursor] - self.delayed) * self.fraction;
    }
}

fn envelope(current: f32, target: f32, dt: f32) -> f32 {
    let rate = if target > current { 28.0 } else { 6.0 };
    let value = current + (target - current) * (1.0 - (-dt * rate).exp());
    if value < 0.0001 {
        0.
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal() -> AudioFrameMetrics {
        AudioFrameMetrics {
            rms: 0.12,
            peak: 0.4,
            bass_energy: 0.3,
            spectral_flux: 0.5,
            estimated_bpm: 120.0,
            ..Default::default()
        }
    }

    #[test]
    fn wake_follows_audio_time_across_refresh_rates() {
        for hz in [30, 60, 144, 180, 280] {
            let mut logo = Logo::default();
            let dt = 1.0 / hz as f32;
            let m = signal();
            for _ in 0..hz / 2 {
                logo.update(dt, None, &m, 0.0, true);
            }
            assert!(logo.frame.crest > 0.4);
            assert_eq!(logo.frame.wake, 0.0);
            for _ in hz / 2..hz {
                logo.update(dt, None, &m, 0.0, true);
            }
            assert!((logo.frame.crest - logo.frame.wake).abs() < 0.001);
            assert!((logo.frame.phase - 0.25).abs() < 0.0001);
        }
    }

    #[test]
    fn beats_lift_the_wave_and_pause_drains_it_even_with_stale_metrics() {
        let mut logo = Logo::default();
        let m = signal();
        logo.update(0.05, None, &m, 0.0, true);
        let first = logo.frame;
        logo.update(0.05, None, &m, 0.8, true);
        assert!(logo.frame.crest > first.crest && logo.frame.glint > first.glint);
        let phase = logo.frame.phase;
        for _ in 0..180 {
            logo.update(1.0 / 60.0, None, &m, 0.8, false);
        }
        let f = logo.frame;
        assert_eq!([f.crest, f.wake, f.glint, f.tint], [0.0; 4]);
        assert_eq!(phase, f.phase);
        logo.update(0.05, None, &AudioFrameMetrics::default(), 0.8, true);
        assert_eq!(phase, logo.frame.phase);
    }

    #[test]
    fn cover_changes_blend_and_missing_art_restores_the_original_ink() {
        let mut logo = Logo::default();
        let silent = AudioFrameMetrics::default();
        let red = [[0.7, 0.1, 0.1], [1.0, 0.2, 0.2], [1.0, 0.9, 0.7]];
        for _ in 0..60 {
            logo.update(0.05, Some(red), &silent, 0.0, false);
        }
        assert_eq!(
            [logo.frame.shadow, logo.frame.primary, logo.frame.highlight],
            red
        );
        logo.update(0.01, None, &silent, 0.0, false);
        assert!(logo.frame.tint > 0.9);
        let blue = [[0.1, 0.2, 1.0]; 3];
        logo.update(0.05, Some(blue), &silent, 0.0, false);
        assert!((0.1..1.0).contains(&logo.frame.primary[0]));
        for _ in 0..60 {
            logo.update(0.05, None, &silent, 0.0, false);
        }
        assert_eq!(logo.frame.tint, 0.0);
    }
}
