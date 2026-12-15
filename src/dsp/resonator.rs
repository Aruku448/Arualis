use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

/// Canonical band count from ACE COMBAT 8 `PrismatonVisualizer` (0x7f = 127, C0..F#10).
pub const NUM_BANDS: usize = 127;

/// Maximum supported semitone bands (covers up to ~380 kHz Nyquist / 768 kHz+ sample rates!).
/// - 48 kHz  -> 127 bands (16.35 Hz .. 23.68 kHz)
/// - 96 kHz  -> 139 bands (16.35 Hz .. 47.36 kHz)
/// - 192 kHz -> 151 bands (16.35 Hz .. 94.72 kHz)
/// - 384 kHz -> 163 bands (16.35 Hz .. 189.44 kHz)
/// - 768 kHz -> 175 bands (16.35 Hz .. 378.87 kHz)
pub const MAX_BANDS: usize = 175;

/// Canonical reference sample rate of original AC8 plugin (48 kHz).
pub const CANONICAL_SAMPLE_RATE: f32 = 48_000.0;

/// Band index corresponding to A4 = 440 Hz (`T_57 = Fs / 440`).
pub const A4_BAND_INDEX: usize = 57;

/// 64-slot circular energy ring buffer size per band (`r12d = 0x40`).
const RING_SIZE: usize = 64;
const RING_MASK: usize = RING_SIZE - 1;

/// Band range mode for high-resolution audio sources (96 kHz, 192 kHz, 384 kHz, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BandRangeMode {
    /// Original AC8 127-band audible span (16.35 Hz .. 23.68 kHz),
    /// benefiting from zero bilinear/pole warping when running at 96/192/384 kHz.
    Canonical127,
    /// Dynamically extend semitone bands up to `0.495 * Fs` (reveals ultrasonic content
    /// up to 94.7 kHz @ 192 kHz, 189.4 kHz @ 384 kHz, etc.).
    FullNyquist,
}

impl BandRangeMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Canonical127 => "Canonical 127 Bands (≤24kHz)",
            Self::FullNyquist => "Full Nyquist (Ultrasonic)",
        }
    }
}

/// Selectable filter topologies for mathematical comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FilterTopology {
    /// Exact Bandai Namco `PrismatonVisualizer.dll` symplectic damped harmonic oscillator:
    /// `y = c2*x + c1*y; E += y*y; v = c1*v + c0*y; y += v`
    /// where `c0 = -4*sin²(ω/2)`, `c1 = r`, and `c2 = |D(e^{jω})| / |1 - c1*e^{-jω}|`.
    Ac8TwoPole,
    /// Constant-0dB-peak Biquad bandpass with zeros at DC and Nyquist:
    /// `y[n] = b0 * (x[n] - x[n-2]) + c0 * y[n-1] - c1 * y[n-2]`
    /// Eliminates DC/low-frequency bleed into high bands.
    BiquadConstantPeak,
    /// Complex analytic 1-pole resonator:
    /// `z[n] = (1 - r) * x[n] + r * e^{jω_i} * z[n-1]`
    /// Energy `2 * |z[n]|^2` is phase-invariant (zero 2f beating ripple).
    ComplexAnalytic,
}

impl FilterTopology {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ac8TwoPole => "AC8 2-Pole Resonator",
            Self::BiquadConstantPeak => "Biquad 0dB-Peak (Zero DC/Nyq)",
            Self::ComplexAnalytic => "Complex Analytic Phasor",
        }
    }
}

/// Nonlinear dB-to-height transfer curve mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CurveMode {
    /// Exact reverse-engineered piecewise curve from §4.5:
    /// `x >= 0.6 ? (2x - 1) : (4.286694 * x^7)`
    Ac8Exact,
    /// C1-continuous smooth power-linear splice at `x = 0.6` for mathematical comparison.
    SmoothC1,
}

impl CurveMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ac8Exact => "AC8 Exact (x^7 / 2x-1)",
            Self::SmoothC1 => "Smooth C1 Spline",
        }
    }
}

/// Runtime-tunable mathematical parameters for `PrismatonDsp`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PrismatonConfig {
    /// Single float parameter from `PrismatonVisualizerFXParams` (default: 12.0 dB).
    pub offset_db: f32,
    /// Constant-Q quality factor controlling resonator bandwidth (`BW_i = f_i / Q`).
    pub q_factor: f32,
    /// Resonator difference-equation topology.
    pub topology: FilterTopology,
    /// Nonlinear output transfer curve.
    pub curve_mode: CurveMode,
    /// Canonical 127-band audible range vs Full-Nyquist ultrasonic extension.
    pub range_mode: BandRangeMode,
}

impl Default for PrismatonConfig {
    fn default() -> Self {
        Self {
            offset_db: 11.0,
            q_factor: 20.0,
            topology: FilterTopology::BiquadConstantPeak,
            curve_mode: CurveMode::SmoothC1,
            range_mode: BandRangeMode::FullNyquist,
        }
    }
}

/// Precomputed mathematical metadata for a single semitone band.
#[derive(Debug, Clone, Copy)]
pub struct BandSpec {
    pub freq_hz: f32,
    pub period_samples: f32,
    /// `table1`: `2 * r * cos(ω)` (or biquad `-a1/a0`)
    pub c0: f64,
    /// `table2`: `r^2` (or biquad `a2/a0`)
    pub c1: f64,
    /// `table3`: input gain `c2` (or biquad `b0/a0`)
    pub c2: f64,
    /// Complex phasor coefficients for `ComplexAnalytic` mode.
    pub r_cos: f64,
    pub r_sin: f64,
    pub analytic_gain: f64,
    /// Total integration window in samples (`span`).
    pub span: usize,
    /// Number of 64-slot ring buffer entries averaged (`updates = clamp(span/slot_div, 1, 64)`).
    pub updates: usize,
    /// Sub-block samples per ring slot (`max(1, span / updates)`).
    pub slot_step: usize,
}

#[derive(Debug, Clone)]
struct BandState {
    spec: BandSpec,
    // Filter state in f64: essential for numerical stability at 192kHz/384kHz+
    // where 16.35 Hz has pole radius r ≈ 0.9999933!
    y1: f64,
    y2: f64,
    x1: f64,
    x2: f64,
    z_re: f64,
    z_im: f64,
    // Sliding 64-slot energy ring buffer
    ring: [f64; RING_SIZE],
    ring_idx: usize,
    ring_sum: f64,
    slot_accum: f64,
    slot_count: usize,
}

impl BandState {
    fn new(spec: BandSpec) -> Self {
        Self {
            spec,
            y1: 0.0,
            y2: 0.0,
            x1: 0.0,
            x2: 0.0,
            z_re: 0.0,
            z_im: 0.0,
            ring: [0.0; RING_SIZE],
            ring_idx: 0,
            ring_sum: 0.0,
            slot_accum: 0.0,
            slot_count: 0,
        }
    }

    fn reset_state(&mut self) {
        self.y1 = 0.0;
        self.y2 = 0.0;
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.z_re = 0.0;
        self.z_im = 0.0;
        self.ring = [0.0; RING_SIZE];
        self.ring_idx = 0;
        self.ring_sum = 0.0;
        self.slot_accum = 0.0;
        self.slot_count = 0;
    }

    #[inline(always)]
    fn push_energy(&mut self, inst_energy: f64) {
        self.slot_accum += inst_energy;
        self.slot_count += 1;
        if self.slot_count >= self.spec.slot_step {
            let slot_mean = self.slot_accum / self.slot_count as f64;
            self.slot_accum = 0.0;
            self.slot_count = 0;

            let oldest_idx = (self.ring_idx + RING_SIZE - self.spec.updates) & RING_MASK;
            self.ring_sum += slot_mean - self.ring[oldest_idx];
            if self.ring_sum < 0.0 {
                self.ring_sum = 0.0;
            }
            self.ring[self.ring_idx] = slot_mean;
            self.ring_idx = (self.ring_idx + 1) & RING_MASK;
        }
    }

    #[inline]
    fn mean_energy(&self) -> f64 {
        let updates = self.spec.updates as f64;
        if self.ring_sum > 0.0 {
            self.ring_sum / updates
        } else if self.slot_count > 0 {
            self.slot_accum / self.slot_count as f64
        } else {
            0.0
        }
    }
}

/// Compute how many semitone bands fit cleanly below Nyquist (`0.495 * Fs`)
/// for a given sample rate and `BandRangeMode`.
pub fn active_band_count(sample_rate: f32, range_mode: BandRangeMode) -> usize {
    let max_freq = (sample_rate as f64) * 0.495;
    let mut nyq_count = 0usize;
    for i in 0..MAX_BANDS {
        let f = 440.0 * 2.0_f64.powf((i as f64 - A4_BAND_INDEX as f64) / 12.0);
        if f <= max_freq {
            nyq_count = i + 1;
        } else {
            break;
        }
    }
    let nyq_count = nyq_count.clamp(12, MAX_BANDS);
    match range_mode {
        BandRangeMode::Canonical127 => nyq_count.min(NUM_BANDS),
        BandRangeMode::FullNyquist => nyq_count,
    }
}

/// Faithful, sample-rate-universal Rust implementation of `PrismatonVisualizer` DSP.
/// Supports arbitrary sample rates (44.1 kHz, 48 kHz, 96 kHz, 192 kHz, 384 kHz, 768 kHz+).
pub struct PrismatonDsp {
    sample_rate: f32,
    active_bands: usize,
    config: PrismatonConfig,
    bands: Vec<BandState>,
    output: [f32; MAX_BANDS],
    output_db: [f32; MAX_BANDS],
}

impl PrismatonDsp {
    pub fn new(sample_rate: f32, config: PrismatonConfig) -> Self {
        let active_bands = active_band_count(sample_rate, config.range_mode);
        let bands = (0..active_bands)
            .map(|i| {
                BandState::new(compute_band_spec(
                    i,
                    sample_rate,
                    config.q_factor,
                    config.topology,
                ))
            })
            .collect();
        Self {
            sample_rate,
            active_bands,
            config,
            bands,
            output: [0.0; MAX_BANDS],
            output_db: [-120.0; MAX_BANDS],
        }
    }

    pub fn active_bands(&self) -> usize {
        self.active_bands
    }

    /// Reconfigure sample rate (e.g., switching between 48 kHz, 96 kHz, 192 kHz, 384 kHz tracks).
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        if (self.sample_rate - sample_rate).abs() < 1.0 {
            return;
        }
        self.sample_rate = sample_rate.max(8_000.0);
        self.rebuild_bands();
    }

    /// Update configuration; recomputes filter coefficients only when Q, topology, or range changes.
    pub fn set_config(&mut self, new_cfg: PrismatonConfig) {
        let range_changed = self.config.range_mode != new_cfg.range_mode;
        let coeff_changed = (self.config.q_factor - new_cfg.q_factor).abs() > 1e-4
            || self.config.topology != new_cfg.topology;
        self.config = new_cfg;
        if range_changed {
            self.rebuild_bands();
        } else if coeff_changed {
            for (i, band) in self.bands.iter_mut().enumerate() {
                band.spec =
                    compute_band_spec(i, self.sample_rate, new_cfg.q_factor, new_cfg.topology);
                band.y1 = 0.0;
                band.y2 = 0.0;
                band.x1 = 0.0;
                band.x2 = 0.0;
                band.z_re = 0.0;
                band.z_im = 0.0;
            }
        }
    }

    fn rebuild_bands(&mut self) {
        self.active_bands = active_band_count(self.sample_rate, self.config.range_mode);
        self.bands = (0..self.active_bands)
            .map(|i| {
                BandState::new(compute_band_spec(
                    i,
                    self.sample_rate,
                    self.config.q_factor,
                    self.config.topology,
                ))
            })
            .collect();
        self.output = [0.0; MAX_BANDS];
        self.output_db = [-120.0; MAX_BANDS];
    }

    pub fn reset(&mut self) {
        for band in &mut self.bands {
            band.reset_state();
        }
        self.output = [0.0; MAX_BANDS];
        self.output_db = [-120.0; MAX_BANDS];
    }

    /// Process a mono buffer at `self.sample_rate` (48 / 96 / 192 / 384 kHz+).
    pub fn process_mono(&mut self, mono: &[f32]) -> &[f32; MAX_BANDS] {
        let topology = self.config.topology;
        let offset_db = self.config.offset_db;
        let curve_mode = self.config.curve_mode;

        for (idx, band) in self.bands.iter_mut().enumerate() {
            let c0 = band.spec.c0;
            let c1 = band.spec.c1;
            let c2 = band.spec.c2;

            match topology {
                FilterTopology::Ac8TwoPole => {
                    // Exact `PrismatonVisualizer.dll` symplectic damped harmonic oscillator
                    // (y1 = displacement y, y2 = velocity v)
                    for &s in mono {
                        let x = if s.is_finite() { s as f64 } else { 0.0 };
                        let y_cur = c2 * x + c1 * band.y1;
                        band.push_energy(y_cur * y_cur);
                        let v_next = c1 * band.y2 + c0 * y_cur;
                        band.y2 = v_next;
                        band.y1 = y_cur + v_next;
                    }
                }
                FilterTopology::BiquadConstantPeak => {
                    for &s in mono {
                        let x = if s.is_finite() { s as f64 } else { 0.0 };
                        let y = c2 * (x - band.x2) + c0 * band.y1 - c1 * band.y2;
                        band.x2 = band.x1;
                        band.x1 = x;
                        band.y2 = band.y1;
                        band.y1 = y;
                        band.push_energy(y * y);
                    }
                }
                FilterTopology::ComplexAnalytic => {
                    let r_cos = band.spec.r_cos;
                    let r_sin = band.spec.r_sin;
                    let g = band.spec.analytic_gain;
                    for &s in mono {
                        let x = s as f64;
                        let next_re = g * x + r_cos * band.z_re - r_sin * band.z_im;
                        let next_im = r_sin * band.z_re + r_cos * band.z_im;
                        band.z_re = next_re;
                        band.z_im = next_im;
                        band.push_energy(2.0 * (next_re * next_re + next_im * next_im));
                    }
                }
            }

            let mean_e = band.mean_energy();
            let db = if mean_e > 1e-12 {
                10.0 * (mean_e as f32).log10()
            } else {
                -120.0
            };
            self.output_db[idx] = db;
            self.output[idx] = map_db_to_spectrum(db, offset_db, curve_mode);
        }

        // Zero unused tail bands beyond active_bands
        for idx in self.active_bands..MAX_BANDS {
            self.output[idx] = 0.0;
            self.output_db[idx] = -120.0;
        }

        &self.output
    }

    pub fn spectrum(&self) -> &[f32; MAX_BANDS] {
        &self.output
    }

    pub fn spectrum_db(&self) -> &[f32; MAX_BANDS] {
        &self.output_db
    }
}

/// Exact mathematical mapping from mean-energy dB to `[0, 1]` spectrum value (§4.5).
#[inline]
pub fn map_db_to_spectrum(db: f32, offset_db: f32, mode: CurveMode) -> f32 {
    let x = ((db + offset_db - 6.0) * 0.01 + 1.0).clamp(0.0, 1.0);
    map_normalized_x(x, mode)
}

/// Evaluate the piecewise transfer curve `f(x)` for `x ∈ [0, 1]`.
#[inline]
pub fn map_normalized_x(x: f32, mode: CurveMode) -> f32 {
    let x = x.clamp(0.0, 1.0);
    let out = match mode {
        CurveMode::Ac8Exact => {
            if x >= 0.6 {
                2.0 * x - 1.0
            } else {
                let x2 = x * x;
                let x4 = x2 * x2;
                let x7 = x4 * x2 * x;
                4.286694 * x7
            }
        }
        CurveMode::SmoothC1 => {
            if x >= 0.6 {
                2.0 * x - 1.0
            } else {
                let t = x / 0.6;
                let t2 = t * t;
                0.2 * t2 * t2 * t2
            }
        }
    };
    out.clamp(0.0, 1.0)
}

/// Compute exact frequency, period, resonator coefficients, and **time-invariant**
/// adaptive ring-buffer span for band `i` at any sample rate `Fs` (44.1 / 48 / 96 / 192 / 384 kHz+).
pub fn compute_band_spec(
    index: usize,
    sample_rate: f32,
    q_factor: f32,
    topology: FilterTopology,
) -> BandSpec {
    let fs = (sample_rate as f64).max(8_000.0);
    let q = (q_factor as f64).clamp(2.0, 100.0);

    // Sample-rate-invariant semitone frequency grid:
    // period = (Fs / 440) * 2^(-(i - 57) / 12)
    let period = (fs / 440.0) * 2.0_f64.powf(-((index as f64 - A4_BAND_INDEX as f64) / 12.0));
    let freq_hz = (fs / period).min(fs * 0.495);
    let omega = 2.0 * PI * freq_hz / fs;

    // Pole radius: r = exp(-pi * f / (Q * Fs))
    let r = (-PI * freq_hz / (q * fs)).exp();

    let (c0, c1, c2) = match topology {
        FilterTopology::Ac8TwoPole => {
            // Exact `PrismatonVisualizer.dll` symplectic damped oscillator coefficients:
            //   H(z) = c2 * (1 - c1 z^-1) / (1 - c1*(2 + c0) z^-1 + c1^2 z^-2)
            // with c0 = 2*cos(ω) - 2 = -4*sin²(ω/2) and c1 = r = exp(-π f / (Q Fs)).
            let c0 = 2.0 * omega.cos() - 2.0;
            let c1 = r;
            // Exact analytical unity peak gain |H(e^{jω})| = 1:
            let a1 = -c1 * (2.0 + c0);
            let a2 = c1 * c1;
            let cos_w = omega.cos();
            let sin_w = omega.sin();
            let cos_2w = (2.0 * omega).cos();
            let sin_2w = (2.0 * omega).sin();
            let den_re = 1.0 + a1 * cos_w + a2 * cos_2w;
            let den_im = -a1 * sin_w - a2 * sin_2w;
            let num_re = 1.0 - c1 * cos_w;
            let num_im = c1 * sin_w;
            let den_mag = (den_re * den_re + den_im * den_im).sqrt();
            let num_mag = (num_re * num_re + num_im * num_im).sqrt().max(1e-12);
            let c2 = den_mag / num_mag;
            (c0, c1, c2)
        }
        FilterTopology::BiquadConstantPeak => {
            let alpha = omega.sin() / (2.0 * q);
            let a0 = 1.0 + alpha;
            let b0 = alpha / a0;
            let c0 = (2.0 * omega.cos()) / a0;
            let c1 = (1.0 - alpha) / a0;
            (c0, c1, b0)
        }
        FilterTopology::ComplexAnalytic => {
            let c0 = 2.0 * r * omega.cos();
            let c1 = r * r;
            let c2 = 1.0 - r;
            (c0, c1, c2)
        }
    };

    // Time-invariant generalization of §4.4:
    // At 48 kHz: min_window = 1600 samples = 33.33 ms (= Fs / 30), slot_div = 60 samples = 1.25 ms (= Fs / 800).
    // Scaling by Fs keeps identical physical integration time at 96 kHz, 192 kHz, 384 kHz, etc.!
    let min_window_samples = fs / 30.0;
    let slot_divisor = (fs / 800.0).max(1.0);

    let mut n = (min_window_samples / period + 1.0) as usize;
    if n < 2 {
        n = 2;
    }
    let span = ((n as f64 * period + 0.5) as usize).max(2);
    let updates = ((span as f64 / slot_divisor) as usize).clamp(1, RING_SIZE);
    let slot_step = (span / updates).max(1);

    BandSpec {
        freq_hz: freq_hz as f32,
        period_samples: period as f32,
        c0,
        c1,
        c2,
        r_cos: r * omega.cos(),
        r_sin: r * omega.sin(),
        analytic_gain: 1.0 - r,
        span,
        updates,
        slot_step,
    }
}

/// Human-readable musical note name for band index `0..MAX_BANDS` (band 0 = C0, band 57 = A4).
pub fn band_note_name(index: usize) -> String {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    let note = NAMES[index % 12];
    let octave = index / 12;
    format!("{note}{octave}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_ac8_period_and_frequency_grid() {
        let a4 = compute_band_spec(57, 48_000.0, 20.0, FilterTopology::Ac8TwoPole);
        assert!((a4.period_samples - 109.09091).abs() < 1e-3);
        assert!((a4.freq_hz - 440.0).abs() < 1e-3);

        let c0 = compute_band_spec(0, 48_000.0, 19.2, FilterTopology::Ac8TwoPole);
        assert!((c0.period_samples - 2935.5).abs() < 1.0);
        assert!((c0.freq_hz - 16.3516).abs() < 0.01);
        // Verify exact `PrismatonVisualizer.dll` table2 (c1 = r ≈ 0.99989) & table3 (2*c2 ≈ 0.000228; DLL embeds +6dB)
        assert!((c0.c1 - 0.99989).abs() < 0.00015, "c0.c1 = {}", c0.c1);
        assert!((2.0 * c0.c2 - 0.000228).abs() < 0.00002, "2*c0.c2 = {}", 2.0 * c0.c2);

        let a4_exact = compute_band_spec(57, 48_000.0, 17.3, FilterTopology::Ac8TwoPole);
        assert!((a4_exact.c0 - (-0.003316)).abs() < 0.0001, "a4.c0 = {}", a4_exact.c0);
        assert!((2.0 * a4_exact.c2 - 0.00664).abs() < 0.001, "2*a4.c2 = {}", 2.0 * a4_exact.c2);

        let top = compute_band_spec(126, 48_000.0, 20.0, FilterTopology::Ac8TwoPole);
        assert!((top.period_samples - 2.027).abs() < 0.01);
        assert!((top.freq_hz - 23679.6).abs() < 5.0);
        assert!(top.c1 > 0.85 && top.c1 < 0.96, "top.c1 = {}", top.c1);
    }

    #[test]
    fn test_high_res_192khz_and_384khz_ultrasonic_resonators() {
        // 192 kHz -> 151 bands (up to 94.7 kHz); test ultrasonic band 141 (~56.32 kHz)
        assert_eq!(active_band_count(192_000.0, BandRangeMode::FullNyquist), 151);
        // 384 kHz -> 163 bands (up to 189.4 kHz); test ultrasonic band 153 (~112.64 kHz)
        assert_eq!(active_band_count(384_000.0, BandRangeMode::FullNyquist), 163);

        for (fs, target_band) in [(192_000.0_f32, 141usize), (384_000.0_f32, 153usize)] {
            let spec = compute_band_spec(target_band, fs, 20.0, FilterTopology::BiquadConstantPeak);
            let freq = spec.freq_hz;
            let n_samples = (fs * 0.12) as usize;
            let signal: Vec<f32> = (0..n_samples)
                .map(|n| (2.0 * std::f32::consts::PI * freq * n as f32 / fs).sin())
                .collect();

            let mut dsp = PrismatonDsp::new(
                fs,
                PrismatonConfig {
                    offset_db: 12.0,
                    q_factor: 20.0,
                    topology: FilterTopology::BiquadConstantPeak,
                    curve_mode: CurveMode::Ac8Exact,
                    range_mode: BandRangeMode::FullNyquist,
                },
            );

            let block = (512.0 * fs / 48_000.0) as usize;
            for chunk in signal.chunks(block) {
                dsp.process_mono(chunk);
            }

            let db = &dsp.spectrum_db()[..dsp.active_bands()];
            let (peak_idx, &peak_db) = db
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap();

            assert_eq!(
                peak_idx, target_band,
                "At Fs={fs}, expected peak at band {target_band} ({freq:.1} Hz), got {peak_idx}"
            );
            assert!(
                (peak_db - (-3.01)).abs() < 0.5,
                "At Fs={fs}, peak dB={peak_db} (expected ~-3.01 dB)"
            );
        }
    }

    #[test]
    fn test_pure_sine_resonator_selectivity_all_topologies() {
        let target_band = 57; // A4 = 440 Hz
        let fs = 48_000.0_f32;
        let freq = 440.0_f32;
        let n_samples = (fs * 0.35) as usize;
        let signal: Vec<f32> = (0..n_samples)
            .map(|n| (2.0 * std::f32::consts::PI * freq * n as f32 / fs).sin())
            .collect();

        for topology in [
            FilterTopology::Ac8TwoPole,
            FilterTopology::BiquadConstantPeak,
            FilterTopology::ComplexAnalytic,
        ] {
            let mut dsp = PrismatonDsp::new(
                fs,
                PrismatonConfig {
                    offset_db: 12.0,
                    q_factor: 20.0,
                    topology,
                    curve_mode: CurveMode::Ac8Exact,
                    range_mode: BandRangeMode::Canonical127,
                },
            );

            for chunk in signal.chunks(512) {
                dsp.process_mono(chunk);
            }

            let db = &dsp.spectrum_db()[..dsp.active_bands()];
            let (peak_idx, &peak_db) = db
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap();

            assert_eq!(peak_idx, target_band);
            assert!((peak_db - (-3.01)).abs() < 0.6);
            assert!(peak_db - db[45] > 18.0 && peak_db - db[69] > 18.0);
        }
    }

    #[test]
    fn test_db_curve_and_c1_continuity() {
        assert!((map_normalized_x(1.0, CurveMode::Ac8Exact) - 1.0).abs() < 1e-6);
        assert!((map_normalized_x(0.0, CurveMode::Ac8Exact) - 0.0).abs() < 1e-6);
        assert!((map_normalized_x(0.6, CurveMode::Ac8Exact) - 0.2).abs() < 1e-6);

        let eps = 1e-4;
        let y_l = map_normalized_x(0.6 - eps, CurveMode::SmoothC1);
        let y_r = map_normalized_x(0.6 + eps, CurveMode::SmoothC1);
        assert!((y_r - y_l).abs() < 5e-4);
        let slope_l = (map_normalized_x(0.6, CurveMode::SmoothC1) - y_l) / eps;
        let slope_r = (y_r - map_normalized_x(0.6, CurveMode::SmoothC1)) / eps;
        assert!((slope_l - slope_r).abs() < 0.05);
    }
}
