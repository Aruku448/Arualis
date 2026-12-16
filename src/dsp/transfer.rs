use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{CANONICAL_SAMPLE_RATE, MAX_BANDS, NUM_BANDS};

/// Snapshot passed from the real-time audio thread to the 3D render thread.
#[derive(Clone, Copy)]
pub struct AudioFrameMetrics {
    pub spectrum: [f32; MAX_BANDS],
    pub spectrum_db: [f32; MAX_BANDS],
    pub active_bands: usize,
    pub rms: f32,
    pub peak: f32,
    pub bass_energy: f32,
    pub spectral_flux: f32,
    /// Monotonically incremented whenever a beat / onset cue is detected
    /// (simulates `EAkCallbackType::MusicSyncBeat` / `MusicSyncUserCue`).
    pub beat_counter: u64,
    pub beat_strength: f32,
    /// Real-time estimated tempo in BPM (median-filtered inter-onset interval, folded to 70..175 BPM).
    pub estimated_bpm: f32,
    /// Stereo Mid/Side center-panned vocal presence (`0.0` = breath/instrumental, `1.0` = active lead vocal).
    pub vocal_presence: f32,
    /// Sharp positive center-vocal syllable attack transient (`0.0..1.0`).
    pub vocal_onset: f32,
    pub sample_rate: f32,
}

impl Default for AudioFrameMetrics {
    fn default() -> Self {
        Self {
            spectrum: [0.0; MAX_BANDS],
            spectrum_db: [-120.0; MAX_BANDS],
            active_bands: NUM_BANDS,
            rms: 0.0,
            peak: 0.0,
            bass_energy: 0.0,
            spectral_flux: 0.0,
            beat_counter: 0,
            beat_strength: 0.0,
            estimated_bpm: 120.0,
            vocal_presence: 0.0,
            vocal_onset: 0.0,
            sample_rate: CANONICAL_SAMPLE_RATE,
        }
    }
}

/// Lock-free single-writer, multi-reader **Seqlock** bridge between the audio thread
/// and the render/UI thread (matching §8's "双缓冲 / seqlock 防撕裂").
pub struct SpectrumBridge {
    seq: AtomicU64,
    data: UnsafeCell<AudioFrameMetrics>,
}

unsafe impl Sync for SpectrumBridge {}
unsafe impl Send for SpectrumBridge {}

impl SpectrumBridge {
    pub fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            data: UnsafeCell::new(AudioFrameMetrics::default()),
        }
    }

    #[inline]
    pub fn publish(&self, metrics: &AudioFrameMetrics) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Release);
        std::sync::atomic::fence(Ordering::Release);
        unsafe {
            *self.data.get() = *metrics;
        }
        std::sync::atomic::fence(Ordering::Release);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    #[inline]
    pub fn read(&self) -> AudioFrameMetrics {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let snapshot = unsafe { *self.data.get() };
            std::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                return snapshot;
            }
        }
    }
}

impl Default for SpectrumBridge {
    fn default() -> Self {
        Self::new()
    }
}

const ONSET_RING_LEN: usize = 512;
const BPM_MIN: usize = 72;
const BPM_MAX: usize = 178;
const BPM_BINS: usize = BPM_MAX - BPM_MIN + 1;

/// Multi-band adaptive spectral flux onset/beat detector + persistent Leaky-Integrated
/// Fractional-Lag Comb Tempogram BPM estimator (rock-steady lock with instant track-change reset).
pub struct BeatDetector {
    prev_spectrum: [f32; MAX_BANDS],
    flux_history: [f32; 43],
    hist_idx: usize,
    cooldown_frames: u32,
    beat_counter: u64,
    // Online Tempogram (5.5s sliding onset envelope + persistent tempo belief histogram)
    onset_ring: [f32; ONSET_RING_LEN],
    onset_head: usize,
    onset_filled: usize,
    tempo_belief: [f32; BPM_BINS],
    eval_count: u32,
    eval_countdown: u32,
    avg_dt: f32,
    silence_sec: f32,
    tempo_locked: bool,
    estimated_bpm: f32,
}

impl BeatDetector {
    pub fn new() -> Self {
        Self {
            prev_spectrum: [0.0; MAX_BANDS],
            flux_history: [0.0; 43],
            hist_idx: 0,
            cooldown_frames: 0,
            beat_counter: 0,
            onset_ring: [0.0; ONSET_RING_LEN],
            onset_head: 0,
            onset_filled: 0,
            tempo_belief: [0.0; BPM_BINS],
            eval_count: 0,
            eval_countdown: 24,
            avg_dt: 512.0 / 48_000.0,
            silence_sec: 0.0,
            tempo_locked: false,
            estimated_bpm: 120.0,
        }
    }

    pub fn reset(&mut self) {
        self.prev_spectrum = [0.0; MAX_BANDS];
        self.flux_history = [0.0; 43];
        self.hist_idx = 0;
        self.cooldown_frames = 0;
        self.onset_ring = [0.0; ONSET_RING_LEN];
        self.onset_head = 0;
        self.onset_filled = 0;
        self.tempo_belief = [0.0; BPM_BINS];
        self.eval_count = 0;
        self.eval_countdown = 24;
        self.silence_sec = 0.0;
        self.tempo_locked = false;
        self.estimated_bpm = 120.0;
    }

    /// Evaluate Fractional-Lag Comb-Filter Autocorrelation Tempogram across 72..=178 BPM
    /// and integrate it into the persistent `tempo_belief` histogram for rock-steady BPM tracking!
    fn update_tempogram_belief(&mut self) {
        let avail = self.onset_filled;
        if avail < 180 {
            return;
        }
        let dt = self.avg_dt.max(1e-4);
        let win = avail.min(480);

        // Linearly interpolated fractional-lag lookup into `onset_ring` (eliminates 3-4 BPM quantization!)
        let head = self.onset_head;
        let ring = &self.onset_ring;
        let sample_ago_f = |ago: f32| -> f32 {
            let a0 = ago.floor() as usize;
            let frac = ago - a0 as f32;
            let i0 = (head + ONSET_RING_LEN - 1 - a0) % ONSET_RING_LEN;
            let i1 = (head + ONSET_RING_LEN - 2 - a0) % ONSET_RING_LEN;
            ring[i0] + (ring[i1] - ring[i0]) * frac
        };

        let mut scores = [0.0_f32; BPM_BINS];
        let mut score_sum = 0.0_f32;
        let mut score_max = 0.0_f32;

        for (bin, slot) in scores.iter_mut().enumerate() {
            let bpm = (BPM_MIN + bin) as f32;
            let lag1 = 60.0 / (bpm * dt);
            if lag1 < 12.0 || (lag1 as usize) >= win / 2 {
                continue;
            }
            let lag2 = lag1 * 2.0;
            let lag3 = lag1 * 3.0;
            let has2 = (lag2 as usize) + 28 < avail;
            let has3 = (lag3 as usize) + 28 < avail;

            let max_lag = if has3 {
                lag3.ceil() as usize
            } else if has2 {
                lag2.ceil() as usize
            } else {
                lag1.ceil() as usize
            };
            let span = (win.saturating_sub(max_lag + 2)).clamp(32, 240);

            let mut acc = 0.0_f32;
            let w_norm = 0.55 + if has2 { 0.30 } else { 0.0 } + if has3 { 0.15 } else { 0.0 };
            for k in 0..span {
                let i0 = (head + ONSET_RING_LEN - 1 - k) % ONSET_RING_LEN;
                let x0 = ring[i0];
                if x0 <= 1e-4 {
                    continue;
                }
                let kf = k as f32;
                let mut comb = 0.55 * sample_ago_f(kf + lag1);
                if has2 {
                    comb += 0.30 * sample_ago_f(kf + lag2);
                }
                if has3 {
                    comb += 0.15 * sample_ago_f(kf + lag3);
                }
                acc += x0 * (comb / w_norm);
            }
            let raw_corr = acc / span as f32;

            // Log-normal musical tempo prior centered at 122 BPM resolves half/double octave ambiguity
            let log_ratio = (bpm / 122.0).ln() / 0.42;
            let prior = (-0.5 * log_ratio * log_ratio).exp();
            let s = raw_corr * (0.40 + 0.60 * prior);
            *slot = s;
            score_sum += s;
            if s > score_max {
                score_max = s;
            }
        }

        let mean_score = score_sum / BPM_BINS as f32;
        if score_max <= 1e-6 || (score_max / mean_score.max(1e-7)) < 1.38 {
            return;
        }

        // Accumulate normalized peak evidence into persistent belief histogram:
        // Fast acquisition in the first ~3s of a new track, then rock-steady 94% inertia!
        self.eval_count = self.eval_count.saturating_add(1);
        let decay = if self.eval_count <= 8 { 0.72 } else { 0.94 };
        let gain = 1.0 - decay;
        for bin in 0..BPM_BINS {
            let norm_s = (scores[bin] / score_max).powf(2.0);
            self.tempo_belief[bin] = self.tempo_belief[bin] * decay + norm_s * gain;
        }

        // Find dominant belief peak
        let mut best_bin = 48usize; // 120 BPM
        let mut best_val = 0.0_f32;
        for (bin, &val) in self.tempo_belief.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_bin = bin;
            }
        }
        if best_val <= 1e-4 {
            return;
        }

        // Parabolic sub-BPM interpolation around the winning peak
        let peak_bpm = if best_bin > 0 && best_bin + 1 < BPM_BINS {
            let y0 = self.tempo_belief[best_bin - 1];
            let y1 = self.tempo_belief[best_bin];
            let y2 = self.tempo_belief[best_bin + 1];
            let denom = (y0 - 2.0 * y1 + y2).abs();
            let offset = if denom > 1e-6 {
                (0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            (BPM_MIN + best_bin) as f32 + offset
        } else {
            (BPM_MIN + best_bin) as f32
        };

        if !self.tempo_locked {
            if self.eval_count >= 3 {
                self.estimated_bpm = peak_bpm;
                self.tempo_locked = true;
            }
        } else {
            // Lock-in hysteresis: ignore stray fills/syncopation unless new tempo decisively wins (>22%)
            let cur_bin = (self.estimated_bpm.round() as usize)
                .clamp(BPM_MIN, BPM_MAX)
                - BPM_MIN;
            let cur_val = self.tempo_belief[cur_bin];
            let diff = (peak_bpm - self.estimated_bpm).abs();
            if diff <= 3.0 {
                // Fine micro-tracking around locked tempo
                self.estimated_bpm += (peak_bpm - self.estimated_bpm) * 0.18;
            } else if best_val > cur_val * 1.22 {
                // Genuine tempo change (e.g. half-time/double-time shift or unnotified song switch)
                self.estimated_bpm += (peak_bpm - self.estimated_bpm) * 0.25;
            }
        }
    }

    /// Returns `(spectral_flux, bass_energy, beat_counter, beat_strength, estimated_bpm)`.
    pub fn update(&mut self, spectrum: &[f32; MAX_BANDS], block_dt_sec: f64) -> (f32, f32, u64, f32, f32) {
        let dt_f = (block_dt_sec as f32).clamp(0.002, 0.05);
        self.avg_dt += (dt_f - self.avg_dt) * 0.05;

        // Multi-band weighted half-wave spectral flux:
        // Detects beats across kick/bass (6..38), snare/piano/vocals (38..78), and crisp transients (78..108)
        // so acoustic, orchestral, and vocal-led streaming tracks lock tempo just as reliably as EDM!
        let mut bass_flux = 0.0_f32;
        let mut mid_flux = 0.0_f32;
        let mut high_flux = 0.0_f32;
        let mut bass = 0.0_f32;
        let mut total_energy = 0.0_f32;

        for i in 6..38 {
            let diff = (spectrum[i] - self.prev_spectrum[i]).max(0.0);
            bass_flux += diff;
            bass += spectrum[i];
            total_energy += spectrum[i];
        }
        for i in 38..78 {
            mid_flux += (spectrum[i] - self.prev_spectrum[i]).max(0.0);
            total_energy += spectrum[i];
        }
        for i in 78..108 {
            high_flux += (spectrum[i] - self.prev_spectrum[i]).max(0.0);
            total_energy += spectrum[i];
        }
        bass /= 32.0;
        total_energy /= 102.0;

        // Auto-wipe old song's tempogram after >1.35s of inter-track silence
        if total_energy < 0.012 {
            self.silence_sec += dt_f;
            if self.silence_sec > 1.35 && self.onset_filled > 32 {
                self.reset();
            }
        } else {
            self.silence_sec = 0.0;
        }

        let flux = bass_flux * 1.25 + mid_flux * 1.0 + high_flux * 0.45;
        self.prev_spectrum.copy_from_slice(spectrum);

        self.flux_history[self.hist_idx] = flux;
        self.hist_idx = (self.hist_idx + 1) % self.flux_history.len();

        let n = self.flux_history.len() as f32;
        let mean_flux: f32 = self.flux_history.iter().sum::<f32>() / n;
        let var_flux: f32 = self
            .flux_history
            .iter()
            .map(|&v| {
                let d = v - mean_flux;
                d * d
            })
            .sum::<f32>()
            / n;
        let std_flux = var_flux.sqrt();
        // Adaptive mean + 1.35σ threshold works cleanly across both quiet acoustic & loud mastered tracks
        let threshold = (mean_flux + 1.35 * std_flux).max(0.14);

        // Push rectified excess onset strength into the 5.5s sliding Tempogram ring
        let onset_env = (flux - mean_flux * 0.80).max(0.0);
        self.onset_ring[self.onset_head] = onset_env;
        self.onset_head = (self.onset_head + 1) % ONSET_RING_LEN;
        self.onset_filled = (self.onset_filled + 1).min(ONSET_RING_LEN);

        // Periodically evaluate Comb-Autocorrelation Tempogram (~4 Hz)
        if self.eval_countdown > 0 {
            self.eval_countdown -= 1;
        } else {
            self.eval_countdown = 24;
            self.update_tempogram_belief();
        }

        let mut beat_strength = 0.0;
        if self.cooldown_frames > 0 {
            self.cooldown_frames -= 1;
        } else if flux > threshold && total_energy > 0.045 {
            self.beat_counter += 1;
            beat_strength = ((flux - threshold) / threshold).clamp(0.2, 1.0);
            // Adapt refractory period lightly to current tempo (~52% of a beat period)
            let beat_frames = (60.0 / (self.estimated_bpm.clamp(72.0, 178.0) * self.avg_dt)) * 0.52;
            self.cooldown_frames = (beat_frames.round() as u32).clamp(16, 36);
        }

        (flux, bass, self.beat_counter, beat_strength, self.estimated_bpm)
    }
}

impl Default for BeatDetector {
    fn default() -> Self {
        Self::new()
    }
}

/// Real-time Stereo Mid/Side (M/S) Center-Channel Vocal Activity Detector (`O(1)` per sample).
///
/// Exploits the studio mixing invariant that lead vocals sit dead-center (`M = (L+R)/2`) in the
/// `300 Hz – 3200 Hz` formant band while guitars, keys, pads, and reverb spread across `S = (L-R)/2`.
/// Computes center-excess energy `max(0, |M_bp| - |S_bp|)` weighted by M/S prominence `M / (M + S)`,
/// cleanly separating mid-line breaths and instrumental tails from active singing at any sample rate!
pub struct CenterVocalDetector {
    hp_alpha: f32,
    lp_alpha: f32,
    hp_m: f32,
    prev_m: f32,
    lp_m: f32,
    hp_s: f32,
    prev_s: f32,
    lp_s: f32,
    sum_m2: f32,
    sum_s2: f32,
    sum_c2: f32,
    block_n: u32,
    env_fast: f32,
    prev_fast: f32,
    env_slow: f32,
}

impl CenterVocalDetector {
    pub fn new(sample_rate: f32) -> Self {
        let mut d = Self {
            hp_alpha: 0.9,
            lp_alpha: 0.3,
            hp_m: 0.0,
            prev_m: 0.0,
            lp_m: 0.0,
            hp_s: 0.0,
            prev_s: 0.0,
            lp_s: 0.0,
            sum_m2: 0.0,
            sum_s2: 0.0,
            sum_c2: 0.0,
            block_n: 0,
            env_fast: 0.0,
            prev_fast: 0.0,
            env_slow: 0.015,
        };
        d.set_sample_rate(sample_rate);
        d
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8_000.0);
        // Sample-rate-invariant 1-pole bandpass: 300 Hz high-pass -> 3200 Hz low-pass
        self.hp_alpha = (-2.0 * std::f32::consts::PI * 300.0 / sr).exp();
        self.lp_alpha = 1.0 - (-2.0 * std::f32::consts::PI * 3200.0 / sr).exp();
    }

    pub fn reset(&mut self) {
        self.hp_m = 0.0;
        self.prev_m = 0.0;
        self.lp_m = 0.0;
        self.hp_s = 0.0;
        self.prev_s = 0.0;
        self.lp_s = 0.0;
        self.sum_m2 = 0.0;
        self.sum_s2 = 0.0;
        self.sum_c2 = 0.0;
        self.block_n = 0;
        self.env_fast = 0.0;
        self.prev_fast = 0.0;
        self.env_slow = 0.015;
    }

    #[inline]
    pub fn feed_stereo(&mut self, l: f32, r: f32) {
        let sl = if l.is_finite() { l } else { 0.0 };
        let sr = if r.is_finite() { r } else { 0.0 };
        let m = 0.5 * (sl + sr);
        let s = 0.5 * (sl - sr);

        self.hp_m = self.hp_alpha * (self.hp_m + m - self.prev_m);
        self.prev_m = m;
        self.lp_m += self.lp_alpha * (self.hp_m - self.lp_m);

        self.hp_s = self.hp_alpha * (self.hp_s + s - self.prev_s);
        self.prev_s = s;
        self.lp_s += self.lp_alpha * (self.hp_s - self.lp_s);

        let am = self.lp_m.abs();
        let as_ = self.lp_s.abs();
        let c = (am - as_).max(0.0);

        self.sum_m2 += am * am;
        self.sum_s2 += as_ * as_;
        self.sum_c2 += c * c;
        self.block_n += 1;
    }

    /// Finish the current audio block (`dt_sec`) and return `(vocal_presence, vocal_onset)` in `0..1`.
    pub fn finish_block(&mut self, dt_sec: f32) -> (f32, f32) {
        let n = self.block_n.max(1) as f32;
        let m_rms = (self.sum_m2 / n).sqrt();
        let s_rms = (self.sum_s2 / n).sqrt();
        let c_rms = (self.sum_c2 / n).sqrt();
        self.sum_m2 = 0.0;
        self.sum_s2 = 0.0;
        self.sum_c2 = 0.0;
        self.block_n = 0;

        let prominence = m_rms / (m_rms + s_rms + 1e-6);
        let raw_vocal = c_rms * prominence * prominence;

        let dt = dt_sec.clamp(1e-4, 0.2);
        let a_fast = 1.0 - (-dt / 0.055).exp();
        self.prev_fast = self.env_fast;
        self.env_fast += (raw_vocal - self.env_fast) * a_fast;

        if raw_vocal > 1.5e-4 {
            let tau = if raw_vocal > self.env_slow { 1.8 } else { 4.8 };
            let a_slow = 1.0 - (-dt / tau).exp();
            self.env_slow += (raw_vocal - self.env_slow) * a_slow;
        }

        let ref_v = self.env_slow.max(4e-4);
        let ratio = self.env_fast / ref_v;
        // Map ratio [0.35 .. 1.20] -> vocal_presence [0.0 .. 1.0]
        let presence = ((ratio - 0.35) / 0.85).clamp(0.0, 1.0);
        let onset = (((self.env_fast - self.prev_fast) / ref_v) * 4.0).clamp(0.0, 1.0);
        (presence, onset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tempogram_locks_steady_128_bpm() {
        let mut bd = BeatDetector::new();
        let dt = 512.0 / 48_000.0; // ~10.67 ms
        let period_sec = 60.0 / 128.0;
        let mut t = 0.0_f64;
        let mut last_bpm = 120.0_f32;
        let mut min_after_lock = f32::MAX;
        let mut max_after_lock = f32::MIN;

        for step in 0..900 {
            let mut spec = [0.05_f32; MAX_BANDS];
            let phase = (t % period_sec) / period_sec;
            // Crisp drum kick pulse at start of every beat
            if phase < 0.08 {
                for s in &mut spec[8..36] {
                    *s = 0.90;
                }
            }
            let (_, _, _, _, bpm) = bd.update(&spec, dt);
            last_bpm = bpm;
            if step >= 500 {
                min_after_lock = min_after_lock.min(bpm);
                max_after_lock = max_after_lock.max(bpm);
            }
            t += dt;
        }

        assert!(
            (last_bpm - 128.0).abs() < 1.8,
            "Expected ~128 BPM, got {last_bpm}"
        );
        assert!(
            (max_after_lock - min_after_lock) < 1.2,
            "BPM fluctuated too much after lock: {min_after_lock}..{max_after_lock}"
        );
    }

    #[test]
    fn test_center_vocal_separates_voice_from_stereo_accompaniment() {
        let sr = 48_000.0_f32;
        let mut det = CenterVocalDetector::new(sr);
        let block = 512usize;
        let dt = block as f32 / sr;

        // 1. Active center vocal (1000 Hz dead-center) + wide stereo guitar (700 Hz anti-phase)
        let mut p_sing = 0.0_f32;
        for b in 0..80 {
            for i in 0..block {
                let t = (b * block + i) as f32 / sr;
                let voice = 0.35 * (2.0 * std::f32::consts::PI * 1000.0 * t).sin();
                let guitar = 0.25 * (2.0 * std::f32::consts::PI * 700.0 * t).sin();
                det.feed_stereo(voice + guitar, voice - guitar);
            }
            p_sing = det.finish_block(dt).0;
        }

        // 2. Singer pauses to breathe: wide stereo guitar keeps playing at full volume!
        let mut p_breath = 1.0_f32;
        for b in 80..120 {
            for i in 0..block {
                let t = (b * block + i) as f32 / sr;
                let guitar = 0.25 * (2.0 * std::f32::consts::PI * 700.0 * t).sin();
                det.feed_stereo(guitar, -guitar);
            }
            p_breath = det.finish_block(dt).0;
        }

        assert!(p_sing > 0.65, "Expected high vocal presence while singing, got {p_sing}");
        assert!(p_breath < 0.10, "Expected near-zero vocal presence during stereo breath, got {p_breath}");
    }
}
