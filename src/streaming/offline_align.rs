use std::{collections::VecDeque, f32::consts::PI};

use super::{lite, local_analysis, lyrics::SyncedLyrics};
use crate::audio::decoder::{DecodedTrack, WaveThumbnail};

const HOP_HZ: f64 = 100.0; // 10 ms time resolution
const FFT_N: usize = 1024; // 15.625 Hz/bin at 16 kHz
const VOCAL_BINS: usize = 224; // 0 .. ~3500 Hz

#[derive(Default)]
pub(crate) struct Alignment {
    pub shift: f64,
    pub used_onnx: bool,
}

#[cfg(all(
    feature = "kairo",
    not(any(target_os = "windows", target_os = "android"))
))]
pub(crate) fn align_track(
    lyrics: &mut SyncedLyrics,
    track: &DecodedTrack,
    allow_global_shift: bool,
    cancel: &dyn Fn() -> bool,
) -> Result<Alignment, String> {
    analyze_track(lyrics, track, allow_global_shift, cancel, None)
}

/// Waveform, global calibration and Lite share the native-rate scan. Once
/// line times are known, CTC reads only bounded context windows into memory.
pub(super) fn analyze_track(
    lyrics: &mut SyncedLyrics,
    track: &DecodedTrack,
    allow_global_shift: bool,
    cancel: &dyn Fn() -> bool,
    waveform: Option<&dyn Fn(WaveThumbnail)>,
) -> Result<Alignment, String> {
    if cancel() {
        return Err("Local analysis cancelled".into());
    }
    let sr = track.sample_rate;
    let supported = (8_000..=768_000).contains(&sr);
    let words = supported && lyrics.lines.iter().any(|l| l.words.is_empty());
    let mut energy =
        (supported && allow_global_shift && lyrics.lines.len() >= 4).then(|| VocalEnergy::new(sr));
    #[cfg(feature = "onnx-align")]
    let try_model = words && super::onnx_align::local_model_available();
    #[cfg(not(feature = "onnx-align"))]
    let try_model = false;
    let mut features = (supported && !try_model && (words || !lyrics.lite.shifts.is_empty()))
        .then(|| lite::FileFeatures::new(sr, lyrics.lite.artist));

    if waveform.is_none() && !try_model && features.is_none() && energy.is_none() {
        return Ok(Alignment::default());
    }
    let total = local_analysis::scan(track, cancel, waveform, |_, chunk| {
        if let Some(energy) = &mut energy {
            energy.push(chunk);
        }
        if let Some(features) = &mut features {
            features.push(chunk);
        }
    })?;

    let mut result = Alignment::default();
    if total >= 8192 {
        if let Some(energy) = energy {
            result.shift = calibrate_global_offset(lyrics, &energy.finish(), cancel);
        }
    }
    if cancel() {
        return Err("Local analysis cancelled".into());
    }

    #[cfg(feature = "onnx-align")]
    if try_model && total >= 4096 {
        let attempt = super::onnx_align::align_local(lyrics, track, total, cancel);
        if cancel() {
            return Err("Local analysis cancelled".into());
        }
        match attempt {
            Ok(true) => {
                result.used_onnx = true;
                return Ok(result);
            }
            Err(err) => log::warn!("ONNX alignment failed: {err}. Using Lite."),
            Ok(false) => {}
        }
        // Decode Lite features only if CTC could not provide any timings.
        if total >= 8192 {
            let mut fallback = lite::FileFeatures::new(sr, lyrics.lite.artist);
            local_analysis::scan(track, cancel, None, |_, chunk| fallback.push(chunk))?;
            features = Some(fallback);
        }
    }
    if let Some(features) = features.filter(|_| total >= 8192) {
        lite::align(lyrics, features, cancel);
        if cancel() {
            return Err("Local analysis cancelled".into());
        }
    }
    Ok(result)
}

/// Correlate line activity with the 100 Hz vocal energy envelope. Apply one
/// offset to line and word boundaries before Lite or ONNX infers missing timings.
fn calibrate_global_offset(
    lyrics: &mut SyncedLyrics,
    energy: &[f32],
    cancel: &dyn Fn() -> bool,
) -> f64 {
    let n = energy.len();
    if n < 100 {
        return 0.0;
    }

    let mut applied_shift = 0.0_f64;

    let mut mask = vec![0.0_f32; n];
    let mut mask_sum = 0.0_f32;
    for line in &lyrics.lines {
        let k0 = ((line.time_sec * HOP_HZ).round() as isize).clamp(0, n as isize - 1) as usize;
        let k1 =
            ((line.end_sec * HOP_HZ).round() as isize).clamp(k0 as isize + 1, n as isize) as usize;
        for m in &mut mask[k0..k1] {
            if *m == 0.0 {
                *m = 1.0;
                mask_sum += 1.0;
            }
        }
    }

    if mask_sum >= 100.0 {
        let eval_lag = |lag: isize| -> f32 {
            let mut dot = 0.0_f32;
            let mut overlap = 0.0_f32;
            let mut k = 0;
            while k < n {
                if mask[k] > 0.0 {
                    let ek = k as isize + lag;
                    if ek >= 0 && (ek as usize) < n {
                        dot += energy[ek as usize];
                        overlap += 1.0;
                    }
                }
                k += 2;
            }
            if overlap < mask_sum * 0.30 {
                return 0.0;
            }
            let mean_in = dot / overlap;
            let lag_sec = (lag.abs() as f32) / (HOP_HZ as f32);
            mean_in / (1.0 + 0.015 * lag_sec)
        };

        let zero_score = eval_lag(0);
        let mut best_coarse = 0isize;
        let mut best_score = zero_score;
        let mut lag = -400isize;
        while lag <= 400 {
            if cancel() {
                return 0.;
            }
            let sc = eval_lag(lag);
            if sc > best_score {
                best_score = sc;
                best_coarse = lag;
            }
            lag += 5;
        }
        let mut best_lag = best_coarse;
        for fine in (best_coarse - 6).max(-400)..=(best_coarse + 6).min(400) {
            let sc = eval_lag(fine);
            if sc > best_score {
                best_score = sc;
                best_lag = fine;
            }
        }

        let shift_sec = best_lag as f64 / HOP_HZ;
        if best_lag.abs() >= 20 && zero_score > 1e-4 && best_score > zero_score * 1.10 {
            applied_shift = shift_sec;
            for line in &mut lyrics.lines {
                line.time_sec = (line.time_sec + shift_sec).max(0.0);
                line.end_sec = (line.end_sec + shift_sec).max(line.time_sec + 0.4);
                for w in &mut line.words {
                    w.start_sec = (w.start_sec + shift_sec).max(0.0);
                    w.end_sec = (w.end_sec + shift_sec).max(w.start_sec + 0.04);
                }
            }
        }
    }

    applied_shift
}

fn frame_center(frame: usize, sample_rate: u32) -> usize {
    ((frame as u64 * sample_rate as u64 + 50) / 100) as usize
}

/// A source-rate window for the M/S STFT, then a 13-row ring for the
/// centered HPSS median. Only the two scalar observations per 10 ms survive.
struct VocalEnergy {
    sr: u32,
    stride: usize,
    window: [f32; FFT_N],
    vocal: std::ops::Range<usize>,
    pitch: std::ops::Range<usize>,
    pcm: VecDeque<[f32; 2]>,
    offset: usize,
    frame: usize,
    rows: VecDeque<[f32; VOCAL_BINS]>,
    raw_energy: Vec<f32>,
    raw_pitch: Vec<f32>,
}

impl VocalEnergy {
    fn new(sample_rate: u32) -> Self {
        let stride = (sample_rate / 16_000).max(1) as usize;
        let eff_sr = sample_rate as f32 / stride as f32;
        let bin_hz = eff_sr / FFT_N as f32;

        let b_lo = ((250.0 / bin_hz).floor() as usize).clamp(4, VOCAL_BINS - 8);
        let b_hi = ((3400.0 / bin_hz).ceil() as usize).clamp(b_lo + 8, VOCAL_BINS);
        let f0_lo = ((110.0 / bin_hz).floor() as usize).clamp(4, 30);
        let f0_hi = ((875.0 / bin_hz).ceil() as usize).clamp(f0_lo + 8, VOCAL_BINS / 3);

        // Precompute Hann window
        let mut win = [0.0_f32; FFT_N];
        for (i, value) in win.iter_mut().enumerate() {
            *value = 0.5 * (1.0 - (2.0 * PI * i as f32 / (FFT_N - 1) as f32).cos());
        }

        Self {
            sr: sample_rate,
            stride,
            window: win,
            vocal: b_lo..b_hi,
            pitch: f0_lo..f0_hi,
            pcm: VecDeque::with_capacity(FFT_N * stride + 8192),
            offset: 0,
            frame: 0,
            rows: VecDeque::with_capacity(13),
            raw_energy: Vec::new(),
            raw_pitch: Vec::new(),
        }
    }

    fn push(&mut self, samples: &[[f32; 2]]) {
        self.pcm.extend(samples);
        self.advance(false);
    }

    fn advance(&mut self, eof: bool) {
        let total = self.offset + self.pcm.len();
        let limit = (total as u64 * 100).div_ceil(self.sr as u64) as usize;
        let half = FFT_N / 2 * self.stride;
        while self.frame < limit {
            // Anchor each window to the source clock. At 44.1 kHz a rounded
            // 220.5-sample decimated hop drifts by 680 ms in five minutes.
            let center = frame_center(self.frame, self.sr);
            if !eof && center + half - self.stride >= total {
                break;
            }
            let row = self.spectrum(center);
            self.push_row(row);
            self.frame += 1;
        }
        let keep = frame_center(self.frame, self.sr)
            .saturating_sub(half)
            .min(total);
        self.pcm.drain(..keep - self.offset);
        self.offset = keep;
    }

    fn spectrum(&self, center: usize) -> [f32; VOCAL_BINS] {
        let mut re = [0.0; FFT_N];
        let mut im = [0.0; FFT_N];
        for j in 0..FFT_N {
            let idx =
                (center + j * self.stride).wrapping_sub(FFT_N / 2 * self.stride + self.offset);
            let [l, r] = self.pcm.get(idx).copied().unwrap_or_default();
            let w = self.window[j];
            // Pack mid and side into one complex FFT.
            re[j] = 0.5 * (l + r) * w;
            im[j] = 0.5 * (l - r) * w;
        }
        fft_1024(&mut re, &mut im);
        let mut row = [0.; VOCAL_BINS];
        for k in 1..VOCAL_BINS {
            let rk = re[k];
            let ik = im[k];
            let rn = re[FFT_N - k];
            let in_ = im[FFT_N - k];
            let m_re = 0.5 * (rk + rn);
            let m_im = 0.5 * (ik - in_);
            let s_re = 0.5 * (ik + in_);
            let s_im = 0.5 * (rn - rk);
            let m2 = m_re * m_re + m_im * m_im;
            let s2 = s_re * s_re + s_im * s_im;
            // Smooth Center-Panning Wiener Soft Mask (preserves stereo vocal reverb while rejecting panned instruments)
            let center_mask = m2 / (m2 + 1.35 * s2 + 1e-10);
            row[k] = m2.sqrt() * center_mask;
        }

        row
    }

    fn push_row(&mut self, row: [f32; VOCAL_BINS]) {
        // Clamp the six missing rows at either end to the nearest real row.
        if self.rows.is_empty() {
            self.rows.resize(6, row);
        }
        self.rows.push_back(row);
        if self.rows.len() < 13 {
            return;
        }
        let row_t = &self.rows[6];
        let mut v_cur = [0.0_f32; VOCAL_BINS];
        let (b_lo, b_hi) = (self.vocal.start, self.vocal.end);
        let (f0_lo, f0_hi) = (self.pitch.start, self.pitch.end);
        for k in 4..VOCAL_BINS {
            // 7-tap horizontal (time) median spanning 120 ms -> harmonic ridge `h`
            let h = median7([
                self.rows[0][k],
                self.rows[2][k],
                self.rows[4][k],
                row_t[k],
                self.rows[8][k],
                self.rows[10][k],
                self.rows[12][k],
            ]);
            // 7-tap vertical (frequency) median spanning ~190 Hz -> percussive broadband `p`
            let p = median7([
                row_t[k.saturating_sub(6)],
                row_t[k.saturating_sub(4)],
                row_t[k.saturating_sub(2)],
                row_t[k],
                row_t[(k + 2).min(VOCAL_BINS - 1)],
                row_t[(k + 4).min(VOCAL_BINS - 1)],
                row_t[(k + 6).min(VOCAL_BINS - 1)],
            ]);
            let h2 = h * h;
            let p2 = p * p;
            let h_mask = h2 / (h2 + p2 + 1e-10);
            v_cur[k] = row_t[k] * h_mask;
        }

        let band_e = v_cur[b_lo..b_hi].iter().sum::<f32>() / (b_hi - b_lo) as f32;

        // Harmonic Sum Spectrum (HSS) singing pitch salience across 110..875 Hz (5 harmonics!)
        let mut best_hss = 0.0_f32;
        for b in f0_lo..f0_hi {
            let mut s = v_cur[b];
            let b2 = b * 2;
            if b2 < VOCAL_BINS {
                s += 0.90 * v_cur[b2];
            }
            let b3 = b * 3;
            if b3 < VOCAL_BINS {
                s += 0.75 * v_cur[b3];
            }
            let b4 = b * 4;
            if b4 < VOCAL_BINS {
                s += 0.55 * v_cur[b4];
            }
            let b5 = b * 5;
            if b5 < VOCAL_BINS {
                s += 0.35 * v_cur[b5];
            }
            if s > best_hss {
                best_hss = s;
            }
        }

        self.raw_energy.push(band_e);
        self.raw_pitch.push(best_hss);
        self.rows.pop_front();
    }

    fn finish(mut self) -> Vec<f32> {
        self.advance(true);
        if let Some(&last) = self.rows.back() {
            for _ in 0..6 {
                self.push_row(last);
            }
        }
        let (mut raw_energy, mut raw_pitch) = (self.raw_energy, self.raw_pitch);
        let num_frames = raw_energy.len();
        normalize_percentile(&mut raw_energy, 92);
        normalize_percentile(&mut raw_pitch, 92);

        // Reuse the two scalar arrays as input and output of the 5-tap median.
        for (energy, pitch) in raw_energy.iter_mut().zip(&raw_pitch) {
            *energy = (0.52 * *energy + 0.48 * pitch).clamp(0.0, 1.0);
        }
        if num_frames < 5 {
            return raw_energy;
        }
        raw_pitch.copy_from_slice(&raw_energy);
        for (out, taps) in raw_pitch[2..].iter_mut().zip(raw_energy.windows(5)) {
            let mut taps: [f32; 5] = taps.try_into().unwrap();
            taps.sort_unstable_by(f32::total_cmp);
            *out = taps[2];
        }
        raw_pitch
    }
}

#[inline]
fn median7(mut v: [f32; 7]) -> f32 {
    // Median selection network. Only slot 3 needs to be ordered.
    for (i, j) in [
        (0, 5),
        (0, 3),
        (1, 6),
        (2, 4),
        (0, 1),
        (3, 5),
        (2, 6),
        (2, 3),
        (3, 6),
        (4, 5),
        (1, 4),
        (1, 3),
        (3, 4),
    ] {
        let (a, b) = (v[i], v[j]);
        v[i] = if a < b { a } else { b };
        v[j] = if a < b { b } else { a };
    }
    v[3]
}

fn normalize_percentile(vals: &mut [f32], pct: usize) {
    if vals.is_empty() {
        return;
    }
    let mut sorted = vals.to_vec();
    let idx = (sorted.len() * pct / 100).min(sorted.len() - 1);
    let scale = sorted
        .select_nth_unstable_by(idx, f32::total_cmp)
        .1
        .max(1e-5);
    for v in vals.iter_mut() {
        *v = (*v / scale).clamp(0.0, 1.0);
    }
}

/// Fast in-place iterative Cooley-Tukey radix-2 FFT (`N = 1024`, zero heap allocations).
fn fft_1024(re: &mut [f32; FFT_N], im: &mut [f32; FFT_N]) {
    let mut j = 0usize;
    for i in 1..FFT_N {
        let mut bit = FFT_N >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= FFT_N {
        let half = len >> 1;
        let ang = -2.0 * PI / (len as f32);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let mut start = 0;
        while start < FFT_N {
            let mut w_re = 1.0_f32;
            let mut w_im = 0.0_f32;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * w_re - im[start + k + half] * w_im;
                let v_im = re[start + k + half] * w_im + im[start + k + half] * w_re;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let nw_re = w_re * wlen_re - w_im * wlen_im;
                let nw_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re;
                w_im = nw_im;
            }
            start += len;
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming::lyrics::parse_lrc;

    fn align_local_lyrics_offline(
        lyrics: &mut SyncedLyrics,
        samples: &[[f32; 2]],
        sr: u32,
        allow_global_shift: bool,
    ) -> f64 {
        let mut energy = allow_global_shift.then(|| VocalEnergy::new(sr));
        let mut features = lite::FileFeatures::new(sr, lyrics.lite.artist);
        for chunk in samples.chunks(8192) {
            if let Some(energy) = &mut energy {
                energy.push(chunk);
            }
            features.push(chunk);
        }
        let shift = energy.map_or(0., |e| {
            calibrate_global_offset(lyrics, &e.finish(), &|| false)
        });
        lite::align(lyrics, features, &|| false);
        shift
    }

    #[test]
    fn centered_fft_and_hpss_match_the_full_spectrogram_at_both_edges() {
        let pcm: Vec<_> = (0..38_717)
            .map(|i| {
                let voice = (i % 127) as f32 * ((i / 713) % 7) as f32 / 1000.;
                let side = (i % 31) as f32 / 101.;
                [voice + side, voice - side]
            })
            .collect();
        let mut energy = VocalEnergy::new(44_100);
        for chunk in pcm.chunks(317) {
            energy.push(chunk);
            assert!(energy.pcm.len() <= FFT_N * energy.stride);
            assert!(energy.rows.len() < 13);
        }
        let got = energy.finish();
        assert_eq!(got.len(), 88);
        // Values from the previous full-track 44.1 kHz spectrogram.
        for (frame, expected) in [
            (0, 0.000341743),
            (1, 0.052783534),
            (2, 0.16050676),
            (42, 0.8653461),
            (45, 0.7611631),
            (85, 0.63249445),
            (86, 0.7540124),
            (87, 0.7644996),
        ] {
            assert!((got[frame] - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn median_network_selects_middle() {
        for mask in 0..128 {
            let values = std::array::from_fn(|i| ((mask >> i) & 1) as f32);
            let mut sorted = values;
            sorted.sort_by(f32::total_cmp);
            assert_eq!(median7(values), sorted[3]);
        }
    }

    #[test]
    fn exact_frame_clock() {
        for sr in [16000, 44100, 48000, 88200, 96000, 192000] {
            assert_eq!(frame_center(30000, sr), sr as usize * 300);
        }
    }

    #[test]
    fn late_and_dense_lines_do_not_panic() {
        let mut lrc = parse_lrc(&format!(
            "[00:00.00]{}\n[00:00.60]abc\n[00:05.00]late",
            "あ".repeat(100)
        ));
        let pcm = (0..32000)
            .map(|i| [(i as f32 * 0.15).sin(); 2])
            .collect::<Vec<_>>();
        align_local_lyrics_offline(&mut lrc, &pcm, 16000, false);
        assert!(lrc.lines[0].words.is_empty());
        assert!(lrc.lines.last().unwrap().words.is_empty());
    }

    #[test]
    fn global_calibration_precedes_lite_word_timing() {
        let sr = 16_000u32;
        let total = (20 * sr) as usize;
        let mut pcm = vec![[0.0_f32; 2]; total];
        for (i, frame) in pcm.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            let bg = 0.10 * (2.0 * PI * 480.0 * t).sin() + 0.06 * (2.0 * PI * 1400.0 * t).sin();
            let in_vocal = (4.0..6.0).contains(&t)
                || (8.0..10.0).contains(&t)
                || (12.0..14.0).contains(&t)
                || (16.0..18.0).contains(&t);
            let v = if in_vocal {
                // Harmonic singing vowel with pitch steps every 0.4s (legato melody!)
                let note_idx = ((t * 2.5) as usize) % 4;
                let f0 = [330.0_f32, 392.0, 440.0, 523.25][note_idx];
                0.30 * (2.0 * PI * f0 * t).sin()
                    + 0.24 * (2.0 * PI * 2.0 * f0 * t).sin()
                    + 0.18 * (2.0 * PI * 3.0 * f0 * t).sin()
                    + 0.10 * (2.0 * PI * 4.0 * f0 * t).sin()
            } else {
                0.0
            };
            *frame = [v + bg, v - bg];
        }

        let mut lrc = parse_lrc(
            "[00:02.50]第一句歌词\n[00:04.50]\n[00:06.50]第二句歌词\n[00:08.50]\n[00:10.50]第三句歌词\n[00:12.50]\n[00:14.50]第四句歌词\n[00:16.50]\n",
        );
        let shift = align_local_lyrics_offline(&mut lrc, &pcm, sr, true);
        assert!(
            (shift - 1.5).abs() <= 0.15,
            "Expected ~+1.50s 1024-pt HPSS+HSS auto-alignment shift, got {shift:+.2}s"
        );
        assert_eq!(lrc.lines[0].words.len(), 5);
        assert!(
            (lrc.lines[0].words[0].start_sec - 4.0).abs() <= 0.20,
            "Expected word 0 near 4.0s, got {:.2}s",
            lrc.lines[0].words[0].start_sec
        );
    }
}
