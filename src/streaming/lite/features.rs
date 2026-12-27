//! A causal front end. The renderer samples the existing, latency-compensated
//! Prismaton snapshot. Only the background file worker owns a second DSP.
use super::templates::{CLASSES, PHONE, ROLE};
use crate::dsp::{AudioFrameMetrics, CenterVocalDetector, PrismatonConfig, PrismatonDsp};
use std::collections::VecDeque;

#[derive(Clone, Copy, Default)]
pub(super) struct Frame {
    x: [f32; 16],
    pulse: [f32; 4],
    pub motion: f64,
    audible: bool,
}
type Bands = [f32; 16];
#[derive(Default)]
pub(super) struct Front {
    raw: VecDeque<Bands>,
    mean: Bands,
    recent: VecDeque<Bands>,
    prev: [[f32; 30]; 3],
    flux: VecDeque<f32>,
    period: usize,
    phase: usize,
    pulse: [f32; 4],
}

impl Front {
    pub fn push(&mut self, db: &[f32], presence: f32, onset: f32, motion: f64) -> Frame {
        let mut p = [0f32; 110];
        let mut flux = 0.;
        let mut peak = -120f32;
        for (i, &v) in db.iter().take(110).enumerate() {
            if !v.is_finite() {
                continue;
            }
            peak = peak.max(v);
            p[i] = 10f32.powf(v.clamp(-120., 30.) * 0.1);
            if (10..100).contains(&i) {
                let amp = (v + 65.).max(0.);
                flux += (amp - self.prev[(i - 10) / 30][(i - 10) % 30]).max(0.);
                self.prev[(i - 10) / 30][(i - 10) % 30] = amp;
            }
        }
        flux /= 90.;
        let band = |a: usize, b: usize| 10. * (p[a..b].iter().sum::<f32>() + 1e-10).log10();
        let voice = band(48, 93);
        let mut raw = [0.; 16];
        raw[..7].copy_from_slice(&[
            voice,
            band(96, 110) - voice,
            band(82, 96) - voice,
            band(27, 47),
            presence,
            onset,
            flux,
        ]);
        for i in 0..9 {
            raw[7 + i] = band(42 + i * 6, 48 + i * 6) - voice;
        }
        let old = if self.raw.len() == 102 {
            self.raw.pop_front().unwrap()
        } else {
            [0.; 16]
        };
        self.raw.push_back(raw);
        for k in 0..16 {
            self.mean[k] += raw[k] - old[k];
            raw[k] -= self.mean[k] / self.raw.len() as f32;
        }
        if self.recent.len() == 4 {
            self.recent.pop_front();
        }
        self.recent.push_back(raw);
        let mut x = [0.; 16];
        for r in &self.recent {
            for k in 0..16 {
                x[k] += r[k] / self.recent.len() as f32;
            }
        }
        if self.flux.len() == 720 {
            self.flux.pop_front();
        }
        self.flux.push_back(flux);
        if self.phase.is_multiple_of(60) && self.flux.len() >= 300 {
            let z = self.flux.make_contiguous();
            let avg = z.iter().sum::<f32>() / z.len() as f32;
            let mut best = 0.;
            self.period = 0;
            for lag in 18..=48 {
                let ac = z
                    .iter()
                    .zip(&z[lag..])
                    .map(|(a, b)| (a - avg) * (b - avg))
                    .sum::<f32>();
                if ac > best {
                    best = ac;
                    self.period = lag
                }
            }
            self.pulse = [0.; 4];
            if self.period > 0 {
                let norm = z.iter().map(|v| (v - avg).abs()).sum::<f32>() + 1e-6;
                for (i, v) in z.iter().rev().enumerate() {
                    let (s, c) = (std::f32::consts::TAU * i as f32 / self.period as f32).sin_cos();
                    for (a, b) in self.pulse.iter_mut().zip([c, s, c * c - s * s, 2. * c * s]) {
                        *a += b * (v - avg) / norm;
                    }
                }
            }
        }
        let mut pulse = self.pulse;
        if self.period > 0 {
            for h in 0..2 {
                let (s, c) = (std::f32::consts::TAU * (self.phase % 60 * (h + 1)) as f32
                    / self.period as f32)
                    .sin_cos();
                let i = h * 2;
                pulse[i] = c * self.pulse[i] - s * self.pulse[i + 1];
                pulse[i + 1] = s * self.pulse[i] + c * self.pulse[i + 1];
            }
        }
        self.phase += 1;
        Frame {
            x,
            pulse,
            motion,
            audible: peak > -85. && x.iter().all(|v| v.is_finite()),
        }
    }
    pub fn snapshot(&mut self, m: &AudioFrameMetrics) -> Frame {
        self.push(
            &m.spectrum_db[..m.active_bands.min(m.spectrum_db.len())],
            m.vocal_presence,
            m.vocal_onset,
            m.spectral_motion.unwrap_or(0.),
        )
    }
}

#[derive(Clone, Copy, Default)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(super) struct Scores {
    generic: f32,
    classes: [f32; 12],
    pub role: [f32; 3],
    beat: f32,
}
impl Scores {
    pub fn read(f: impl Fn(isize) -> Frame, artist: usize) -> Self {
        let now = f(0);
        if !now.audible {
            return Self::default();
        }
        let mut z = [0.; 84];
        for (k, h) in [-4, 0, 4, 9, 14].into_iter().enumerate() {
            z[16 * k..16 * k + 16].copy_from_slice(&f(h).x);
        }
        z[80..].copy_from_slice(&now.pulse);
        let dot = |w: &[f32]| {
            w[w.len() - 1]
                + w[..w.len() - 1]
                    .iter()
                    .zip(z.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
        };
        Self {
            generic: dot(&PHONE[0]),
            classes: std::array::from_fn(|i| dot(&PHONE[i + 1])),
            role: std::array::from_fn(|i| dot(&ROLE[artist * 3 + i]).clamp(-4., 4.)),
            beat: now.pulse[2],
        }
    }
    pub fn weight(&self, unit: &Unit) -> f64 {
        let phone = unit
            .classes
            .iter()
            .flatten()
            .map(|&k| self.classes[k])
            .sum::<f32>();
        let value = 0.5 * self.generic + 1.5 * phone + self.beat + 0.25 * self.role[unit.role];
        if value.is_finite() {
            0.2 + 0.8 * (value.clamp(-5., 5.) as f64).exp()
        } else {
            1.
        }
    }
}
pub(super) struct Unit {
    classes: [Option<usize>; 2],
    role: usize,
}
impl Unit {
    pub fn new(text: &str, role: usize) -> Self {
        let ch = text.trim().chars().next().unwrap_or(' ');
        let c = if ('ァ'..='ヶ').contains(&ch) {
            char::from_u32(ch as u32 - 96).unwrap_or(ch)
        } else {
            ch
        };
        Self {
            classes: [
                (0..7).find(|&i| CLASSES[i].contains(c)),
                (7..12).find(|&i| CLASSES[i].contains(c)),
            ],
            role,
        }
    }
}

/// File reads can end anywhere inside a DSP block. Carry pending mono samples
/// and the vocal detector across reads, and drop only the final incomplete block.
pub(crate) struct FileFeatures {
    sr: u32,
    dsp: PrismatonDsp,
    detector: CenterVocalDetector,
    front: Front,
    mono: Vec<f32>,
    filled: usize,
    blocks: u64,
    ticks: usize,
    frames: VecDeque<Frame>,
    scores: Vec<(Scores, f64)>,
    artist: usize,
}

impl FileFeatures {
    pub(crate) fn new(sr: u32, artist: usize) -> Self {
        Self {
            sr,
            dsp: PrismatonDsp::new(sr as f32, PrismatonConfig::default()),
            detector: CenterVocalDetector::new(sr as f32),
            front: Front::default(),
            mono: vec![0.; (sr as usize * 470 / 44100).max(1)],
            filled: 0,
            blocks: 0,
            ticks: 0,
            frames: VecDeque::with_capacity(super::LAG + 5),
            scores: Vec::new(),
            artist,
        }
    }

    pub(crate) fn push(&mut self, mut pcm: &[[f32; 2]]) {
        let block = self.mono.len();
        while !pcm.is_empty() {
            let n = pcm.len().min(block - self.filled);
            for (x, &[l, r]) in self.mono[self.filled..].iter_mut().zip(&pcm[..n]) {
                self.detector.feed_stereo(l, r);
                *x = (l + r) * 0.5;
            }
            pcm = &pcm[n..];
            self.filled += n;
            if self.filled < block {
                break;
            }
            self.filled = 0;
            self.blocks += 1;
            let (v, o) = self.detector.finish_block(block as f32 / self.sr as f32);
            self.dsp.process_mono(&self.mono);
            let tick = (self.blocks + 1) * block as u64 * 60;
            if tick > (self.ticks as u64 + 1) * self.sr as u64 {
                self.ticks += 1;
                self.frames.push_back(self.front.push(
                    self.dsp.spectrum_db(),
                    v,
                    o,
                    self.dsp.spectral_motion(),
                ));
                if self.ticks > super::LAG {
                    self.emit();
                }
            }
        }
    }

    // Scores::read uses up to four previous and fourteen future ticks.
    fn emit(&mut self) {
        let i = self.scores.len().min(4);
        let score = Scores::read(
            |d| self.frames[i.saturating_add_signed(d).min(self.frames.len() - 1)],
            self.artist,
        );
        self.scores.push((score, self.frames[i].motion));
        if i == 4 {
            self.frames.pop_front();
        }
    }

    pub(super) fn finish(mut self) -> Vec<(Scores, f64)> {
        while self.scores.len() < self.ticks {
            self.emit();
        }
        self.scores
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Whole-file reference: DSP only sees complete blocks, then Scores::read
    // indexes the entire timeline with clamping at either end.
    fn reference(samples: &[[f32; 2]], sr: u32, artist: usize) -> Vec<(Scores, f64)> {
        let mut dsp = PrismatonDsp::new(sr as f32, PrismatonConfig::default());
        let mut detector = CenterVocalDetector::new(sr as f32);
        let block = (sr as usize * 470 / 44100).max(1);
        let mut front = Front::default();
        let mut mono = vec![0.; block];
        let mut frames = Vec::new();
        let mut out = Vec::new();
        for (b, pcm) in samples.chunks_exact(block).enumerate() {
            for (x, &[l, r]) in mono.iter_mut().zip(pcm) {
                detector.feed_stereo(l, r);
                *x = (l + r) * 0.5;
            }
            let (v, o) = detector.finish_block(block as f32 / sr as f32);
            dsp.process_mono(&mono);
            if (b as u64 + 2) * block as u64 * 60 > (frames.len() as u64 + 1) * sr as u64 {
                frames.push(front.push(dsp.spectrum_db(), v, o, dsp.spectral_motion()));
            }
        }
        for (i, frame) in frames.iter().enumerate() {
            let score = Scores::read(
                |d| frames[i.saturating_add_signed(d).min(frames.len() - 1)],
                artist,
            );
            out.push((score, frame.motion));
        }
        out
    }

    #[test]
    fn chunked_file_preserves_native_rate_dsp_and_score_context() {
        for sr in [8_000, 44_100, 96_000] {
            let samples: Vec<_> = (0..sr / 2 + 187)
                .map(|i| [(i as f32 * 0.07).sin(), (i as f32 * 0.19).cos()])
                .collect();
            let expected = reference(&samples, sr, 0);
            assert!(expected.len() > super::super::LAG + 4);
            for size in [31, 8192] {
                let mut file = FileFeatures::new(sr, 0);
                for chunk in samples.chunks(size) {
                    file.push(chunk);
                    assert!(file.frames.len() <= super::super::LAG + 4);
                }
                assert_eq!(file.finish(), expected);
            }
        }
    }
}
