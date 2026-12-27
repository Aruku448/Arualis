use std::f64::consts::PI;

type Frame = [f32; 2];

/// Causal stereo sample-rate conversion. Build on the control/decoder thread.
/// Only reset and next are intended for the output callback.
pub struct Resampler {
    step: u64,
    period: u64,
    phase: u64,
    phases: u64,
    taps: usize,
    kernel: Vec<f32>,
    history: Vec<Frame>,
    head: usize,
    pending: Option<Frame>,
}

impl Resampler {
    pub fn new(src_rate: u32, out_rate: u32) -> Self {
        let src = src_rate.max(1);
        let out = out_rate.max(1);
        let divisor = gcd(src, out);
        let period = u64::from(out / divisor);
        let mut resampler = Self {
            step: u64::from(src / divisor),
            period,
            phase: 0,
            phases: 0,
            taps: 0,
            kernel: Vec::new(),
            history: Vec::new(),
            head: 0,
            pending: None,
        };
        if src == out {
            return resampler;
        }

        // Keep the transition width proportional to the lower Nyquist limit.
        // The cap covers 768 kHz -> 8 kHz and bounds allocation for bad metadata.
        let scale = (src as f64 / out as f64).max(1.0);
        let taps = ((160.0 * scale).ceil() as usize)
            .clamp(160, 16_384)
            .next_multiple_of(4);

        // Common clock pairs have an exact row per phase. For nearly coprime
        // rates, interpolate adjacent rows to keep the table near 2 MiB or less.
        let phases = period.min((524_288 / taps) as u64);
        let rows = phases + u64::from(phases != period);
        let mut kernel = Vec::with_capacity(rows as usize * taps);
        for phase in 0..rows {
            append_kernel(
                &mut kernel,
                taps,
                0.95 / scale,
                phase as f64 / phases as f64,
            );
        }
        resampler.phases = phases;
        resampler.taps = taps;
        resampler.kernel = kernel;
        resampler.history = vec![[0.0; 2]; 2 * taps];
        resampler
    }

    /// Feed this many zero source frames after EOF to play the delayed samples.
    pub fn delay_input_frames(&self) -> usize {
        self.taps / 2
    }

    pub fn reset(&mut self) {
        self.phase = 0;
        self.head = 0;
        self.pending = None;
        self.history.fill([0.0; 2]);
    }

    #[cfg(test)]
    pub fn next(&mut self, mut input: impl FnMut() -> Frame) -> Frame {
        self.try_next(|| Some(input())).unwrap()
    }

    /// A stalled read can split a downsampling step. Hold its output and the
    /// remaining phase debt so retrying never injects zeros into FIR history.
    #[inline]
    pub fn try_next(&mut self, mut input: impl FnMut() -> Option<Frame>) -> Option<Frame> {
        if self.taps == 0 {
            return input();
        }
        let output = match self.pending.take() {
            Some(output) => output,
            None => {
                let output = self.filtered();
                self.phase += self.step;
                output
            }
        };
        while self.phase >= self.period {
            let Some(frame) = input() else {
                self.pending = Some(output);
                return None;
            };
            self.phase -= self.period;
            // Mirror each write so the next convolution sees a contiguous window.
            self.history[self.head] = frame;
            self.history[self.head + self.taps] = frame;
            self.head += 1;
            if self.head == self.taps {
                self.head = 0;
            }
        }
        Some(output)
    }

    #[inline]
    fn filtered(&self) -> Frame {
        let window = &self.history[self.head..self.head + self.taps];
        let filter = |row: u64| {
            let start = row as usize * self.taps;
            convolve(window, &self.kernel[start..start + self.taps])
        };
        if self.phases == self.period {
            filter(self.phase)
        } else {
            let scaled = self.phase * self.phases;
            let row = scaled / self.period;
            let fraction = (scaled % self.period) as f32 / self.period as f32;
            let a = filter(row);
            let b = filter(row + 1);
            [
                a[0] + (b[0] - a[0]) * fraction,
                a[1] + (b[1] - a[1]) * fraction,
            ]
        }
    }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Blackman-Harris windowed sinc, normalized per phase to preserve DC gain.
fn append_kernel(table: &mut Vec<f32>, taps: usize, cutoff: f64, phase: f64) {
    let start = table.len();
    let center = (taps / 2) as f64;
    let radius = center - 1.0;
    let mut sum = 0.0;
    for i in 0..taps {
        let t = i as f64 - center - phase;
        let weight = if t.abs() > radius {
            0.0
        } else {
            let w = PI * t / radius;
            let window =
                0.35875 + 0.48829 * w.cos() + 0.14128 * (2.0 * w).cos() + 0.01168 * (3.0 * w).cos();
            let sinc = if t == 0.0 {
                cutoff
            } else {
                (PI * t * cutoff).sin() / (PI * t)
            };
            sinc * window
        };
        sum += weight;
        table.push(weight as f32);
    }
    for value in &mut table[start..] {
        *value *= sum.recip() as f32;
    }
}

#[inline]
fn convolve(window: &[Frame], kernel: &[f32]) -> Frame {
    // Four independent sums let the optimizer vectorize across stereo frames.
    let mut sums = [[0.0; 2]; 4];
    for (frames, weights) in window
        .as_chunks::<4>()
        .0
        .iter()
        .zip(kernel.as_chunks::<4>().0)
    {
        for i in 0..4 {
            sums[i][0] += frames[i][0] * weights[i];
            sums[i][1] += frames[i][1] * weights[i];
        }
    }
    let [a, b, c, d] = sums;
    [(a[0] + b[0]) + (c[0] + d[0]), (a[1] + b[1]) + (c[1] + d[1])]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn partial_input_does_not_shift_the_fir_clock() {
        let mut uninterrupted = Resampler::new(192_000, 44_100);
        let mut stalled = Resampler::new(192_000, 44_100);
        let mut a = 0;
        let mut b = 0;
        let sample = |i: &mut u32| {
            *i += 1;
            [(*i as f32 * 0.01).sin(); 2]
        };
        for _ in 0..1024 {
            let expected = uninterrupted.next(|| sample(&mut a));
            // Stop in the middle of a multi-frame downsampling step.
            let mut left = 2;
            assert_eq!(
                stalled.try_next(|| {
                    if left == 0 {
                        return None;
                    }
                    left -= 1;
                    Some(sample(&mut b))
                }),
                None
            );
            assert_eq!(stalled.try_next(|| Some(sample(&mut b))), Some(expected));
            assert_eq!(a, b);
        }
        stalled.reset();
        assert_eq!(stalled.try_next(|| Some([0.; 2])), Some([0.; 2]));
    }

    #[test]
    fn matching_clock_passes_samples_through_without_delay_or_buffers() {
        let mut r = Resampler::new(192_000, 192_000);
        assert_eq!(r.delay_input_frames(), 0);
        assert!(r.kernel.is_empty() && r.history.is_empty());
        let mut calls = 0;
        let frame = r.next(|| {
            calls += 1;
            [0.5, -1.25]
        });
        assert_eq!(calls, 1);
        assert_eq!(frame, [0.5, -1.25]);
    }

    #[test]
    fn fractional_clocks_preserve_dc_and_reset_without_old_samples() {
        for (src, out) in [(44_100, 192_000), (192_000, 44_100), (44_099, 48_000)] {
            let mut r = Resampler::new(src, out);
            let mut consumed = 0;
            for n in 1..=2_003 {
                let [a, b] = r.next(|| {
                    consumed += 1;
                    [1.0, -0.25]
                });
                assert_eq!(consumed, n * src / out);
                if n > 1_000 {
                    assert!((a - 1.0).abs() < 2e-6 && (b + 0.25).abs() < 2e-6);
                }
            }
            r.reset();
            let mut calls = 0;
            for _ in 0..1_000 {
                assert_eq!(
                    r.next(|| {
                        calls += 1;
                        [0.0; 2]
                    }),
                    [0.0; 2]
                );
            }
            assert_eq!(calls, 1_000 * src / out);
        }
    }

    #[test]
    fn last_impulse_reaches_the_output_after_the_reported_delay() {
        let mut r = Resampler::new(48_000, 96_000);
        let delay = r.delay_input_frames();
        let mut called = false;
        let mut output = Vec::new();
        for _ in 0..2 * (1 + delay) {
            output.push(r.next(|| {
                if called {
                    [0.0; 2]
                } else {
                    called = true;
                    [1.0, 0.0]
                }
            }));
        }
        assert!(output.iter().all(|frame| frame[1] == 0.0));
        assert!(output[2 * delay][0] > 0.94);
    }

    #[test]
    fn passes_20khz_and_rejects_content_above_the_output_nyquist_limit() {
        for (src, out, stop_hz) in [(192_000, 48_000, 30_000.), (192_000, 44_100, 22_100.)] {
            let mut r = Resampler::new(src, out);
            let mut i = 0;
            let mut error = 0.0;
            let mut alias = 0.0;
            for k in 0..4_096 {
                let [a, b] = r.next(|| {
                    let t = TAU * i as f64 / src as f64;
                    i += 1;
                    [(20_000.0 * t).sin() as f32, (stop_hz * t).sin() as f32]
                });
                if k >= 256 {
                    let time = k as f64 / out as f64 - r.delay_input_frames() as f64 / src as f64;
                    error += (a as f64 - (TAU * 20_000.0 * time).sin()).powi(2);
                    alias += (b as f64).powi(2);
                }
            }
            assert!((error / 3_840.0).sqrt() < 0.001);
            assert!((alias / 3_840.0).sqrt() < 0.00001);
        }
    }

    #[test]
    fn upsampling_rejects_the_first_spectral_image() {
        let mut r = Resampler::new(44_100, 192_000);
        let mut i = 0;
        let mut image = [0.0; 2];
        let mut power = 0.0;
        // Measure an integral number of 20 kHz and 24.1 kHz periods after warm-up.
        for k in 0..3_840 {
            let [s, _] = r.next(|| {
                let tone = (TAU * i as f64 * 20_000.0 / 44_100.0).sin();
                i += 1;
                [tone as f32, 0.0]
            });
            if k >= 1_920 {
                let (sin, cos) = (TAU * k as f64 * 24_100.0 / 192_000.0).sin_cos();
                image[0] += s as f64 * sin;
                image[1] += s as f64 * cos;
                power += (s as f64).powi(2);
            }
        }
        assert!((power / 960.0 - 1.0).abs() < 0.001);
        assert!(image[0].hypot(image[1]) / 960.0 < 0.00001);
    }
}
