//! Display only. Keep the two word anchors and never write back to lyrics.
#[derive(Default)]
pub(super) struct Sweep {
    last: Option<(f64, f64)>,
    baseline: f64,
    drive: f64,
    integral: f64,
    span: Option<(f64, f64)>,
    peak: f64,
}

impl Sweep {
    pub fn sample(&mut self, t: f64, motion: f64, voice: f32, onset: f32) {
        let Some((prev, m)) = self.last.replace((t, motion)) else {
            self.baseline = 1.;
            return;
        };
        let dt = t - prev;
        if dt == 0. {
            return;
        }
        let rate = (motion - m) / dt;
        if !(0.0..=0.2).contains(&dt) || !rate.is_finite() || rate < 0. {
            *self = Self {
                last: Some((t, motion)),
                baseline: 1.,
                ..Default::default()
            };
            return;
        }
        let rate = rate.min(10.);
        self.baseline += (rate - self.baseline) * (1. - (-dt / 1.5).exp());
        let onset = if onset.is_nan() {
            0.
        } else {
            onset.clamp(0., 1.)
        };
        let confidence = f64::from(voice.max(onset).clamp(0., 1.));
        let contrast = (rate - self.baseline) / (rate + self.baseline + 0.05);
        let target = (confidence * (2.4 * contrast + 0.5 * f64::from(onset))).clamp(-0.86, 0.86);
        self.drive += (target - self.drive) * (1. - (-dt / 0.045).exp());
        self.integral += self.drive * dt;
    }

    pub fn progress(&mut self, start: f64, end: f64, t: f64) -> f32 {
        let duration = end - start;
        if t < start {
            return 0.;
        }
        if t >= end {
            return 1.;
        }
        let u = (t - start) / duration;
        let previous = self.span;
        if previous.is_none_or(|(s, e)| s != start || e != end) {
            if let Some((s, e)) = previous {
                log::debug!(
                    "Word sweep {:.3}..{:.3} peak deviation {:.1}%",
                    s,
                    e,
                    self.peak * 100.
                );
            }
            self.span = Some((start, end));
            self.integral = 0.;
            self.peak = 0.;
        }
        // p = u + (1-u) integral_0^u drive(v) dv. |drive| <= .86 implies
        // dp/du >= .14 and |p-u| <= .86 u(1-u), even on a sudden reversal.
        let mix = ((duration - 0.10) / 0.24).clamp(0., 1.);
        let delta = mix * (1. - u) * self.integral / duration;
        self.peak = self.peak.max(delta.abs());
        (u + delta).clamp(0., 1.) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_and_reversals() {
        for fps in [30, 60, 144] {
            let mut s = Sweep::default();
            let (mut motion, mut last, mut peak) = (0., 0., 0f32);
            for i in 0..=fps {
                let t = i as f64 / fps as f64;
                motion += if t < 0.4 { 6. } else { 0.01 } / fps as f64;
                s.sample(t, motion, 1., 0.);
                let p = s.progress(0., 1., t);
                assert!(p >= last && p <= 1.);
                if i == 0 {
                    assert_eq!(p, 0.);
                }
                peak = peak.max(p - t as f32);
                last = p;
            }
            assert_eq!(last, 1.);
            assert!(peak > 0.1 && peak <= 0.216);
        }
    }

    #[test]
    fn pause_seek_and_missing_motion() {
        let mut s = Sweep::default();
        for i in 0..=8 {
            let t = i as f64 / 20.;
            s.sample(t, t * 5., 1., 1.);
            s.progress(0., 1., t);
        }
        let held = s.progress(0., 1., 0.4);
        assert!(held > 0.4);
        s.sample(0.4, 2., 1., 0.);
        assert_eq!(held, s.progress(0., 1., 0.4));
        s.sample(0.2, 1., 1., 0.);
        assert_eq!(s.progress(0., 1., 0.2), 0.2);
        s.sample(0.3, f64::NAN, 1., 0.);
        assert_eq!(s.progress(0., 1., 0.3), 0.3);
    }

    #[test]
    fn short_or_unvoiced_is_linear() {
        for (duration, voice) in [(0.08, 1.), (1., 0.)] {
            let mut s = Sweep::default();
            for i in 0..=20 {
                let u = i as f64 / 20.;
                let t = duration * u;
                s.sample(t, t * 6., voice, 0.);
                assert_eq!(s.progress(0., duration, t), u as f32);
            }
        }
    }
}
