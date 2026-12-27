//! Source-rate PCM analysis for one video frame at a time.
use crate::dsp::{
    AudioFrameMetrics, BeatDetector, CenterVocalDetector, PrismatonConfig, PrismatonDsp,
};

/// Frame zero is the requested cut. Negative indices warm the DSP up to that cut.
#[derive(Clone, Copy)]
pub(super) struct FrameClock {
    rate: u32,
    fps: u32,
    origin: usize,
}

impl FrameClock {
    pub fn new(rate: u32, fps: u32, start_sec: f64) -> Self {
        Self {
            rate,
            fps,
            origin: (start_sec * f64::from(rate)).round() as usize,
        }
    }

    pub fn warmup_start(self) -> i64 {
        // At most 1.5 seconds of preroll, rounded up to a whole video frame.
        let available =
            (self.origin as u128 * u128::from(self.fps)).div_ceil(u128::from(self.rate));
        let limit = (u128::from(self.fps) * 3).div_ceil(2);
        -(available.min(limit) as i64)
    }

    // Adjacent frames share a boundary even when the sample rate is not divisible by fps.
    pub fn sample_at(self, frame: i64) -> usize {
        let offset = (i128::from(frame) * i128::from(self.rate)).div_euclid(i128::from(self.fps));
        (self.origin as i128 + offset).max(0) as usize
    }

    pub fn time_at(self, frame: i64) -> f64 {
        (self.origin as f64 / f64::from(self.rate) + frame as f64 / f64::from(self.fps)).max(0.)
    }
}

const BLOCK: usize = 2048;

pub(super) struct Analysis {
    rate: u32,
    dsp: PrismatonDsp,
    beat: BeatDetector,
    vocal: CenterVocalDetector,
    eof: bool,
    stereo: [[f32; 2]; BLOCK],
    mono: [f32; BLOCK],
}

impl Analysis {
    pub fn new(rate: u32, config: PrismatonConfig) -> Self {
        Self {
            rate,
            dsp: PrismatonDsp::new(rate as f32, config),
            beat: BeatDetector::new(),
            vocal: CenterVocalDetector::new(rate as f32),
            eof: false,
            stereo: [[0.; 2]; BLOCK],
            mono: [0.; BLOCK],
        }
    }

    pub fn step(
        &mut self,
        frames: usize,
        mut read: impl FnMut(&mut [[f32; 2]]) -> Result<usize, String>,
    ) -> Result<AudioFrameMetrics, String> {
        let mut remaining = frames;
        let mut sum_sq = 0.0;
        let mut peak = 0.0_f32;
        while remaining > 0 {
            let n = remaining.min(BLOCK);
            let stereo = &mut self.stereo[..n];
            let decoded = if self.eof { 0 } else { read(stereo)? };
            if decoded < n {
                // Match FFmpeg's apad and let the resonators decay through the silent tail.
                self.eof = true;
                stereo[decoded..].fill([0.; 2]);
            }
            let mono = &mut self.mono[..n];
            for (&[l, r], sample) in stereo.iter().zip(mono.iter_mut()) {
                self.vocal.feed_stereo(l, r);
                let mid = 0.5 * (l + r);
                *sample = mid;
                sum_sq += mid * mid;
                peak = peak.max(l.abs()).max(r.abs());
            }
            self.dsp.accumulate_mono(mono);
            remaining -= n;
        }
        // Chunk boundaries must not change spectral motion, BPM or vocal timing.
        self.dsp.finish_block(frames);
        let block_dt = frames as f64 / f64::from(self.rate);
        let spectrum = *self.dsp.spectrum();
        let (spectral_flux, bass_energy, beat_counter, beat_strength, estimated_bpm) =
            self.beat.update(&spectrum, block_dt);
        let (vocal_presence, vocal_onset) = self.vocal.finish_block(block_dt as f32);
        Ok(AudioFrameMetrics {
            spectrum,
            spectrum_db: *self.dsp.spectrum_db(),
            active_bands: self.dsp.active_bands(),
            rms: (sum_sq / frames.max(1) as f32).sqrt(),
            peak,
            bass_energy,
            spectral_flux,
            beat_counter,
            beat_strength,
            estimated_bpm,
            vocal_presence,
            vocal_onset,
            spectral_motion: Some(self.dsp.spectral_motion()),
            sample_rate: self.rate as f32,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preroll_and_non_divisible_frame_rates_preserve_source_samples() {
        for (rate, fps, start) in [(44_100, 59, 0.123_456), (192_000, 60, 20.25)] {
            let clock = FrameClock::new(rate, fps, start);
            let first = clock.warmup_start();
            let origin = (start * f64::from(rate)).round() as usize;
            assert_eq!(clock.sample_at(0), origin);
            assert_eq!(
                clock.sample_at(first),
                origin.saturating_sub(rate as usize * 3 / 2)
            );
            assert!((clock.time_at(0) - start).abs() <= 0.5 / f64::from(rate));
            let count = |i| clock.sample_at(i + 1) - clock.sample_at(i);
            let before: usize = (first..0).map(count).sum();
            assert_eq!(clock.sample_at(first) + before, origin);
            let second: usize = (0..i64::from(fps)).map(count).sum();
            assert_eq!(second, rate as usize);
            for i in 0..i64::from(fps) {
                assert!((rate / fps..=rate.div_ceil(fps)).contains(&(count(i) as u32)));
            }
            assert_eq!(
                clock.sample_at(i64::from(fps) * 3600),
                origin + 3600 * rate as usize
            );
        }
    }

    #[test]
    fn short_read_pads_silence_without_resetting_filter_state() {
        let rate = 192_000;
        let mut analysis = Analysis::new(rate, Default::default());
        let mut reference = PrismatonDsp::new(rate as f32, Default::default());
        let n = 2 * BLOCK + 37;
        let mut pcm = vec![0.; n];
        pcm[..BLOCK + 3].fill(0.25);
        let mut calls = 0;
        let metrics = analysis
            .step(n, |buf| {
                calls += 1;
                let count = if calls == 1 { BLOCK } else { 3 };
                buf[..count].fill([0.5, 0.]);
                Ok(count)
            })
            .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(&metrics.spectrum, reference.process_mono(&pcm));
        assert_eq!(metrics.peak, 0.5);
        assert_eq!(metrics.rms, (0.0625 * (BLOCK + 3) as f32 / n as f32).sqrt());

        pcm.fill(0.);
        let tail = analysis.step(n, |_| panic!("read after EOF")).unwrap();
        assert_eq!(&tail.spectrum, reference.process_mono(&pcm));
        assert_eq!(tail.rms, 0.);
        assert_eq!(tail.peak, 0.);
    }
}
