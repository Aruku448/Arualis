use std::f32::consts::PI;

use super::lyrics::{LyricWord, SyncedLyrics};

const HOP_HZ: f64 = 100.0; // 10 ms time resolution
const FFT_N: usize = 1024; // 15.625 Hz/bin @ 16 kHz -> resolves singing harmonics cleanly!
const VOCAL_BINS: usize = 224; // 0 .. ~3500 Hz

struct MirVocalFeatures {
    /// Combined HPSS center-vocal energy + Harmonic-Sum Pitch Salience (`0.0..1.0` @ 100 Hz).
    energy: Vec<f32>,
    /// Triple-cue syllable boundary detector (`0.0..1.0` @ 100 Hz):
    /// consonant spectral flux + legato vowel-formant cosine shift + singing F0 pitch transitions!
    onset: Vec<f32>,
}

/// Research-grade offline non-causal acoustic lyric aligner for local stereo audio files.
///
/// Designed for a 250–600 ms background compute budget while playback is already running
/// (Stage A scrolls immediately; Stage B seamlessly takes over when finished):
/// 1. **1024-pt Complex-Packed Stereo M/S STFT @ 100 Hz (10 ms hop, 15.6 Hz/bin)**:
///    Packs Mid `(L+R)/2` into `re` and Side `(L-R)/2` into `im` to compute both spectra in ONE FFT.
/// 2. **Center-Panning Wiener Mask + 2D Median-Filter HPSS (Fitzgerald 2010)**:
///    Separates sustained harmonic vocal ridges from broadband drums/snare/guitar transients.
/// 3. **Harmonic Sum Spectrum (HSS) Singing Pitch Salience (`110–875 Hz`) + Cosine Formant Flux**:
///    Detects BOTH crisp consonant attacks AND smooth legato vowel/pitch transitions!
/// 4. **Coarse-to-Fine Global Offset Calibration + Per-Line Viterbi DP Syllable-to-Onset Alignment**.
pub fn align_local_lyrics_offline(
    lyrics: &mut SyncedLyrics,
    samples: &[[f32; 2]],
    sample_rate: u32,
    allow_global_shift: bool,
) -> f64 {
    align_local_lyrics_offline_inner(lyrics, samples, sample_rate, allow_global_shift, true)
}

/// Run ONLY Pass 1 (global cross-correlation offset calibration) without modifying per-line
/// `end_sec` or synthesizing words — used before ONNX CTC so ONNX sees the full intact line!
#[cfg(feature = "onnx-align")]
pub fn calibrate_global_offset_only(
    lyrics: &mut SyncedLyrics,
    samples: &[[f32; 2]],
    sample_rate: u32,
) -> f64 {
    align_local_lyrics_offline_inner(lyrics, samples, sample_rate, true, false)
}

fn align_local_lyrics_offline_inner(
    lyrics: &mut SyncedLyrics,
    samples: &[[f32; 2]],
    sample_rate: u32,
    allow_global_shift: bool,
    synthesize_words: bool,
) -> f64 {
    if lyrics.lines.is_empty() || samples.len() < 8192 || sample_rate < 8_000 {
        return 0.0;
    }

    let feats = extract_mir_vocal_features_100hz(samples, sample_rate);
    let n = feats.energy.len();
    if n < 100 {
        return 0.0;
    }

    let mut applied_shift = 0.0_f64;

    // ==================== PASS 1: Coarse-to-Fine Global Offset Calibration ====================
    if allow_global_shift && lyrics.lines.len() >= 4 {
        let mut mask = vec![0.0_f32; n];
        let mut mask_sum = 0.0_f32;
        for line in &lyrics.lines {
            let k0 = ((line.time_sec * HOP_HZ).round() as isize).clamp(0, n as isize - 1) as usize;
            let k1 = ((line.end_sec * HOP_HZ).round() as isize)
                .clamp(k0 as isize + 1, n as isize) as usize;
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
                            dot += feats.energy[ek as usize];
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
    }

    if !synthesize_words {
        return applied_shift;
    }

    // ==================== PASS 2: Per-Line Active-Span + Viterbi DP Alignment ====================
    let line_count = lyrics.lines.len();
    for line_idx in 0..line_count {
        if !lyrics.lines[line_idx].words.is_empty() {
            continue;
        }
        let line_start = lyrics.lines[line_idx].time_sec;
        let line_end = lyrics.lines[line_idx].end_sec;
        let dur = line_end - line_start;
        if dur < 0.55 || lyrics.lines[line_idx].text.trim().is_empty() {
            continue;
        }

        // Allow up to 220 ms backward look-around if the LRC author tapped slightly late,
        // without ever intruding into the previous line!
        let prev_end = if line_idx > 0 {
            lyrics.lines[line_idx - 1].end_sec
        } else {
            0.0
        };
        let search_start = (line_start - 0.22).max(prev_end).min(line_start);

        let k0 = ((search_start * HOP_HZ).floor() as usize).min(n.saturating_sub(1));
        let k1 = ((line_end * HOP_HZ).ceil() as usize).clamp(k0 + 6, n);
        let seg_e = &feats.energy[k0..k1];
        let seg_o = &feats.onset[k0..k1];
        if seg_e.len() < 6 {
            continue;
        }

        let v_peak = seg_e.iter().copied().fold(0.0_f32, f32::max);
        if v_peak < 0.04 {
            continue;
        }

        // Trim leading pickup silence & trailing instrumental tail using HPSS+HSS vocal energy
        let start_th = v_peak * 0.22;
        let end_th = v_peak * 0.19;
        let nominal_off = ((line_start - search_start) * HOP_HZ).round() as usize;
        let max_head = (nominal_off + (seg_e.len() * 35) / 100).min(seg_e.len() - 1);
        let a = seg_e
            .iter()
            .position(|&v| v >= start_th)
            .unwrap_or(nominal_off)
            .min(max_head);
        let b_raw = seg_e
            .iter()
            .rposition(|&v| v >= end_th)
            .unwrap_or(seg_e.len() - 1);
        let min_span = ((seg_e.len() * 32) / 100).max(20).min(seg_e.len() - 1);
        let b = b_raw.max((a + min_span).min(seg_e.len() - 1));

        let act_e = &seg_e[a..=b];
        let act_o = &seg_o[a..=b];
        let span_frames = act_e.len();
        if span_frames < 5 {
            continue;
        }

        let t_active_start = (k0 + a) as f64 / HOP_HZ;
        let t_active_end = (k0 + b + 1) as f64 / HOP_HZ;

        let tokens = tokenize_for_viterbi(&lyrics.lines[line_idx].text);
        let timed_indices: Vec<usize> = tokens
            .iter()
            .enumerate()
            .filter(|(_, (_, w, _))| *w > 1e-4)
            .map(|(i, _)| i)
            .collect();
        let m = timed_indices.len();
        if m == 0 {
            continue;
        }

        // Sharp vocal-energy CDF prior for initial boundary centers
        let floor = (v_peak as f64) * 0.03;
        let mut cdf = Vec::with_capacity(span_frames + 1);
        cdf.push(0.0_f64);
        let mut acc = 0.0_f64;
        for &v in act_e {
            acc += (v.max(0.0) as f64).powf(1.35) + floor;
            cdf.push(acc);
        }
        for c in &mut cdf {
            *c /= acc.max(1e-6);
        }

        let total_w: f64 = timed_indices
            .iter()
            .map(|&i| tokens[i].1 as f64)
            .sum::<f64>()
            .max(1.0);
        let mut prior_f = vec![0usize; m + 1];
        let mut w_acc = 0.0_f64;
        for (j, &ti) in timed_indices.iter().enumerate() {
            let u = (w_acc / total_w).clamp(0.0, 1.0);
            prior_f[j] = cdf
                .partition_point(|&v| v < u)
                .min(span_frames.saturating_sub(1));
            w_acc += tokens[ti].1 as f64;
        }
        prior_f[0] = 0;
        prior_f[m] = span_frames;

        let mut pref_e = vec![0.0_f32; span_frames + 1];
        for i in 0..span_frames {
            pref_e[i + 1] = pref_e[i] + act_e[i];
        }

        // Viterbi DP with wider ±400 ms search corridor to snap syllables to real
        // consonant + legato vowel-formant + F0 pitch-transition peaks!
        let search_rad: usize = 40; // ±400 ms
        let min_step: usize = 2;    // >= 20 ms
        let neg_inf = -1e18_f32;

        let mut lo = vec![0usize; m + 1];
        let mut hi = vec![0usize; m + 1];
        lo[0] = 0;
        hi[0] = 0;
        lo[m] = span_frames;
        hi[m] = span_frames;
        for j in 1..m {
            let min_allowed = j * min_step;
            let max_allowed = span_frames.saturating_sub((m - j) * min_step);
            let p = prior_f[j].clamp(min_allowed, max_allowed);
            lo[j] = p.saturating_sub(search_rad).max(min_allowed);
            hi[j] = (p + search_rad).min(max_allowed);
            if lo[j] > hi[j] {
                lo[j] = p;
                hi[j] = p;
            }
        }

        let mut dp: Vec<Vec<f32>> = (0..=m)
            .map(|j| vec![neg_inf; hi[j] - lo[j] + 1])
            .collect();
        let mut back: Vec<Vec<usize>> = (0..=m)
            .map(|j| vec![0usize; hi[j] - lo[j] + 1])
            .collect();
        dp[0][0] = 0.0;

        for j in 0..m {
            let (_, tok_w, is_space) = tokens[timed_indices[j]];
            let exp_dur = ((prior_f[j + 1] as f32 - prior_f[j] as f32).max(4.0))
                .max((tok_w as f32 / total_w as f32) * (span_frames as f32) * 0.55);

            for cur_idx in 0..dp[j + 1].len() {
                let f_end = lo[j + 1] + cur_idx;
                let mut best_val = neg_inf;
                let mut best_prev = 0usize;

                for prev_idx in 0..dp[j].len() {
                    let prev_score = dp[j][prev_idx];
                    if prev_score <= neg_inf * 0.5 {
                        continue;
                    }
                    let f_start = lo[j] + prev_idx;
                    if f_end < f_start + min_step {
                        continue;
                    }
                    let seg_len = (f_end - f_start) as f32;
                    let mean_e = (pref_e[f_end] - pref_e[f_start]) / seg_len;
                    let onset_at_start = act_o[f_start.min(span_frames - 1)];

                    let ratio = seg_len / exp_dur;
                    let dur_pen = -1.05 * (ratio - 1.0) * (ratio - 1.0);

                    let ac_reward = if is_space {
                        1.65 * (1.0 - mean_e)
                    } else {
                        1.15 * onset_at_start + 0.65 * mean_e
                    };

                    let cand = prev_score + dur_pen + ac_reward;
                    if cand > best_val {
                        best_val = cand;
                        best_prev = prev_idx;
                    }
                }
                dp[j + 1][cur_idx] = best_val;
                back[j + 1][cur_idx] = best_prev;
            }
        }

        let mut bounds = vec![0usize; m + 1];
        if dp[m][0] > neg_inf * 0.5 {
            let mut cur = 0usize;
            for j in (1..=m).rev() {
                bounds[j] = lo[j] + cur;
                cur = back[j][cur];
            }
            bounds[0] = 0;
        } else {
            bounds = prior_f;
        }

        let mut words = Vec::with_capacity(tokens.len());
        let mut timed_pos = 0usize;
        for (txt, w, _) in tokens {
            if w > 1e-4 {
                let f0 = bounds[timed_pos];
                let f1 = bounds[timed_pos + 1].max(f0 + 2);
                timed_pos += 1;
                let t0 = (k0 + a + f0) as f64 / HOP_HZ;
                let t1 = ((k0 + a + f1) as f64 / HOP_HZ).max(t0 + 0.04);
                words.push(LyricWord {
                    start_sec: t0,
                    end_sec: t1,
                    text: txt,
                });
            } else {
                let anchor_t = if timed_pos == 0 {
                    t_active_start
                } else {
                    (k0 + a + bounds[timed_pos]) as f64 / HOP_HZ
                };
                words.push(LyricWord {
                    start_sec: anchor_t,
                    end_sec: (anchor_t + 0.01).min(t_active_end),
                    text: txt,
                });
            }
        }

        if !words.is_empty() {
            let line = &mut lyrics.lines[line_idx];
            line.words = words;
            if t_active_start < line.time_sec {
                line.time_sec = t_active_start;
            }
            if t_active_end + 0.9 < line.end_sec {
                line.end_sec = (t_active_end + 0.35).min(line.end_sec);
            }
        }
    }

    applied_shift
}

/// Extract 100 Hz (10 ms) MIR vocal features using:
/// - 1024-pt complex-packed Stereo M/S STFT (`15.625 Hz/bin`)
/// - Center-Panning Wiener Soft Mask + 2D Median-Filter HPSS (Fitzgerald 2010)
/// - Harmonic Sum Spectrum (HSS) Singing Pitch Salience (`110–875 Hz`)
/// - Triple-Cue Syllable Onset (consonant spectral flux + legato cosine formant shift + F0 step)
fn extract_mir_vocal_features_100hz(samples: &[[f32; 2]], sample_rate: u32) -> MirVocalFeatures {
    let stride = (sample_rate / 16_000).max(1) as usize;
    let eff_sr = sample_rate as f32 / stride as f32;
    let hop = ((eff_sr / HOP_HZ as f32).round() as usize).max(64);
    let bin_hz = eff_sr / FFT_N as f32;

    let b_lo = ((250.0 / bin_hz).floor() as usize).clamp(4, VOCAL_BINS - 8);
    let b_hi = ((3400.0 / bin_hz).ceil() as usize).clamp(b_lo + 8, VOCAL_BINS);
    let f0_lo = ((110.0 / bin_hz).floor() as usize).clamp(4, 30);
    let f0_hi = ((875.0 / bin_hz).ceil() as usize).clamp(f0_lo + 8, VOCAL_BINS / 3);

    // Precompute Hann window
    let mut win = [0.0_f32; FFT_N];
    for i in 0..FFT_N {
        win[i] = 0.5 * (1.0 - (2.0 * PI * i as f32 / (FFT_N - 1) as f32).cos());
    }

    let dec_len = samples.len() / stride;
    let num_frames = dec_len.saturating_sub(FFT_N) / hop + 1;
    // Flat `[frame * VOCAL_BINS + bin]` center-weighted magnitude spectrogram
    let mut spec = vec![0.0_f32; num_frames * VOCAL_BINS];

    let mut re = [0.0_f32; FFT_N];
    let mut im = [0.0_f32; FFT_N];

    for frame_i in 0..num_frames {
        let base = frame_i * hop * stride;
        for j in 0..FFT_N {
            let [l, r] = samples[base + j * stride];
            let w = win[j];
            // Complex-pack M into real and S into imag -> compute BOTH FFTs in ONE pass!
            re[j] = 0.5 * (l + r) * w;
            im[j] = 0.5 * (l - r) * w;
        }
        fft_1024(&mut re, &mut im);

        let row = &mut spec[frame_i * VOCAL_BINS..(frame_i + 1) * VOCAL_BINS];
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
    }

    // 2D Median-Filter HPSS (Fitzgerald 2010) + HSS Pitch Salience + Triple-Cue Onset
    let mut raw_energy = Vec::with_capacity(num_frames);
    let mut raw_pitch = Vec::with_capacity(num_frames);
    let mut raw_flux = Vec::with_capacity(num_frames);
    let mut raw_formant = Vec::with_capacity(num_frames);
    let mut f0_track = vec![0usize; num_frames];

    // Ring buffer of last 5 HPSS vocal frames for legato cosine formant shift (40 ms delta)
    let mut ring_v = vec![vec![0.0_f32; VOCAL_BINS]; 5];
    let mut prev_log_v = [0.0_f32; VOCAL_BINS];

    for t in 0..num_frames {
        let cur_slot = t % 5;
        let prev_slot = (t + 5 - 4) % 5; // 40 ms earlier for legato vowel transition

        let row_t = &spec[t * VOCAL_BINS..(t + 1) * VOCAL_BINS];
        let v_cur = &mut ring_v[cur_slot];

        // Compute HPSS harmonic-masked vocal spectrum `v_cur[k]` for bins `4..VOCAL_BINS`
        let t_m6 = t.saturating_sub(6);
        let t_m4 = t.saturating_sub(4);
        let t_m2 = t.saturating_sub(2);
        let t_p2 = (t + 2).min(num_frames - 1);
        let t_p4 = (t + 4).min(num_frames - 1);
        let t_p6 = (t + 6).min(num_frames - 1);

        for k in 4..VOCAL_BINS {
            // 7-tap horizontal (time) median spanning 120 ms -> harmonic ridge `h`
            let h = median7([
                spec[t_m6 * VOCAL_BINS + k],
                spec[t_m4 * VOCAL_BINS + k],
                spec[t_m2 * VOCAL_BINS + k],
                row_t[k],
                spec[t_p2 * VOCAL_BINS + k],
                spec[t_p4 * VOCAL_BINS + k],
                spec[t_p6 * VOCAL_BINS + k],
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

        // 1. Vocal formant band energy + positive log-spectral flux (consonants & entries)
        let mut e_sum = 0.0_f32;
        let mut flux = 0.0_f32;
        for k in b_lo..b_hi {
            let v = v_cur[k];
            e_sum += v;
            let lv = (1.0 + 18.0 * v).ln();
            let d = lv - prev_log_v[k];
            if d > 0.0 {
                flux += d;
            }
            prev_log_v[k] = lv;
        }
        let band_e = e_sum / (b_hi - b_lo).max(1) as f32;

        // 2. Harmonic Sum Spectrum (HSS) singing pitch salience across 110..875 Hz (5 harmonics!)
        let mut best_hss = 0.0_f32;
        let mut best_f0 = f0_lo;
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
                best_f0 = b;
            }
        }
        f0_track[t] = best_f0;

        // 3. Legato vowel-formant cosine spectral shift (between t and t-40ms)
        let formant_shift = if t >= 4 {
            let mut dot = 0.0_f32;
            let mut n1 = 0.0_f32;
            let mut n2 = 0.0_f32;
            for k in b_lo..b_hi {
                let a = ring_v[cur_slot][k];
                let b = ring_v[prev_slot][k];
                dot += a * b;
                n1 += a * a;
                n2 += b * b;
            }
            let denom = (n1 * n2).sqrt();
            if denom > 1e-6 {
                (1.0 - (dot / denom).clamp(0.0, 1.0)) * band_e
            } else {
                0.0
            }
        } else {
            0.0
        };

        raw_energy.push(band_e);
        raw_pitch.push(best_hss);
        raw_flux.push(flux);
        raw_formant.push(formant_shift);
    }

    normalize_percentile(&mut raw_energy, 92);
    normalize_percentile(&mut raw_pitch, 92);
    normalize_percentile(&mut raw_flux, 95);
    normalize_percentile(&mut raw_formant, 95);

    // Combine normalized vocal band energy + HSS pitch salience, then 5-tap median smooth
    let mut energy = vec![0.0_f32; num_frames];
    for t in 0..num_frames {
        energy[t] = (0.52 * raw_energy[t] + 0.48 * raw_pitch[t]).clamp(0.0, 1.0);
    }
    if num_frames >= 5 {
        let copy = energy.clone();
        for t in 2..num_frames - 2 {
            let mut w5 = [copy[t - 2], copy[t - 1], copy[t], copy[t + 1], copy[t + 2]];
            w5.sort_by(|a, b| a.total_cmp(b));
            energy[t] = w5[2];
        }
    }

    // Triple-cue syllable boundary curve: consonant flux + legato formant shift + singing F0 step
    let mut onset = vec![0.0_f32; num_frames];
    for t in 0..num_frames {
        let pitch_step = if t >= 3
            && energy[t] > 0.22
            && (f0_track[t] as isize - f0_track[t - 3] as isize).abs() >= 2
        {
            1.0_f32
        } else {
            0.0_f32
        };
        onset[t] = (0.48 * raw_flux[t] + 0.36 * raw_formant[t] + 0.16 * pitch_step).clamp(0.0, 1.0);
    }

    MirVocalFeatures { energy, onset }
}

#[inline]
fn median7(mut v: [f32; 7]) -> f32 {
    // Fast partial insertion sort for 7 floats (zero branches/allocs)
    for i in 1..7 {
        let x = v[i];
        let mut j = i;
        while j > 0 && v[j - 1] > x {
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = x;
    }
    v[3]
}

fn normalize_percentile(vals: &mut [f32], pct: usize) {
    if vals.is_empty() {
        return;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = (sorted.len() * pct / 100).min(sorted.len() - 1);
    let scale = sorted[idx].max(1e-5);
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

/// Tokenize a line for Viterbi DP alignment: returns `(text, linguistic_weight, is_space)`.
/// Unifies Kanji + `(kana)` furigana ruby pairs and assigns `0.0` weight to all punctuation!
fn tokenize_for_viterbi(text: &str) -> Vec<(String, f32, bool)> {
    let chars: Vec<char> = text.chars().collect();
    let has_kana = chars.iter().any(|&c| ('\u{3040}'..='\u{30FF}').contains(&c));
    let is_cjk = |c: char| -> bool {
        ('\u{3040}'..='\u{30FF}').contains(&c)
            || ('\u{4E00}'..='\u{9FFF}').contains(&c)
            || ('\u{AC00}'..='\u{D7AF}').contains(&c)
    };
    let is_kanji = |c: char| -> bool { ('\u{4E00}'..='\u{9FFF}').contains(&c) || c == '々' };
    let is_kana = |c: char| -> bool { ('\u{3040}'..='\u{30FF}').contains(&c) || c == 'ー' };
    let is_small = |c: char| -> bool {
        matches!(
            c,
            'ゃ' | 'ゅ' | 'ょ' | 'っ' | 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ'
                | 'ャ' | 'ュ' | 'ョ' | 'ッ' | 'ァ' | 'ィ' | 'ゥ' | 'ェ' | 'ォ'
        )
    };
    let is_punct = |c: char| -> bool {
        c.is_ascii_punctuation()
            || matches!(
                c,
                '，' | '。' | '、' | '！' | '？' | '；' | '：' | '…' | '—' | '·' | '～' | '・'
                    | '（' | '）' | '【' | '】' | '「' | '」' | '『' | '』' | '《' | '》'
                    | '“' | '”' | '‘' | '’' | '〈' | '〉' | '〔' | '〕'
            )
    };

    let mut raw: Vec<(String, f32, bool)> = Vec::new();
    let mut latin = String::new();
    let flush_latin = |buf: &mut String, out: &mut Vec<(String, f32, bool)>| {
        if !buf.is_empty() {
            let w = (buf.chars().count() as f32 * 0.42).clamp(0.75, 2.2);
            out.push((std::mem::take(buf), w, false));
        }
    };

    let mut idx = 0;
    while idx < chars.len() {
        let ch = chars[idx];
        let in_word = (ch == '\'' || ch == '-')
            && !latin.is_empty()
            && idx + 1 < chars.len()
            && chars[idx + 1].is_ascii_alphanumeric();
        if ch.is_ascii_alphanumeric() || in_word {
            latin.push(ch);
            idx += 1;
            continue;
        }
        flush_latin(&mut latin, &mut raw);

        if is_kanji(ch) {
            let mut k_end = idx + 1;
            while k_end < chars.len() && is_kanji(chars[k_end]) {
                k_end += 1;
            }
            if k_end < chars.len() && matches!(chars[k_end], '(' | '（') {
                let close = if chars[k_end] == '(' { ')' } else { '）' };
                if let Some(rel) = chars[k_end + 1..].iter().position(|&c| c == close) {
                    let ruby = &chars[k_end + 1..k_end + 1 + rel];
                    if !ruby.is_empty() && ruby.iter().all(|&c| is_kana(c)) {
                        let s: String = chars[idx..=k_end + 1 + rel].iter().collect();
                        let rw: f32 = ruby
                            .iter()
                            .map(|&c| if is_small(c) { 0.35 } else { 0.85 })
                            .sum::<f32>()
                            .max(0.85);
                        raw.push((s, rw, false));
                        idx = k_end + 2 + rel;
                        continue;
                    }
                }
            }
        }

        if ch.is_whitespace() {
            let prev_cjk = idx > 0 && is_cjk(chars[idx - 1]);
            let next_cjk = idx + 1 < chars.len() && is_cjk(chars[idx + 1]);
            let w = if ch == '\u{3000}' || prev_cjk || next_cjk {
                2.0
            } else {
                0.32
            };
            raw.push((ch.to_string(), w, true));
        } else if is_punct(ch) {
            raw.push((ch.to_string(), 0.0, false));
        } else {
            let w = if is_small(ch) {
                0.35
            } else if matches!(ch, 'の' | 'を' | 'に' | 'は' | 'が' | 'で' | 'と' | '的' | '了' | '着') {
                0.75
            } else if has_kana && is_kanji(ch) {
                1.60
            } else if is_kana(ch) {
                0.85
            } else {
                1.0
            };
            raw.push((ch.to_string(), w, false));
        }
        idx += 1;
    }
    flush_latin(&mut latin, &mut raw);
    raw
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming::lyrics::parse_lrc;

    #[test]
    fn test_hpss_hss_viterbi_offline_align_offset_and_syllable_onsets() {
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
