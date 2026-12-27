//! Ordered-event bridge. At frame t, j of K events have occurred. Under the
//! uniform prior on subsets of K slots, the next frame advances with probability
//! (K-j)/(N-t). Motion and acoustic evidence reweight an advance, never a stay.
//! Normalize globally after every frame, not separately at each source state.
use std::collections::VecDeque;
fn normalize(row: &mut [f64]) {
    let sum: f64 = row.iter().sum();
    assert!(sum.is_finite() && sum > 0.);
    for p in row {
        *p /= sum;
    }
}

fn hazard(left: usize, remaining: usize) -> f64 {
    left.min(remaining) as f64 / remaining as f64
}

fn advance(row: &mut [f64], remaining: usize, rate: f64, evidence: Option<&[f64]>) {
    let k = row.len() - 1;
    let mut arrival = 0.;
    for (j, p) in row.iter_mut().enumerate() {
        let h = hazard(k - j, remaining);
        let stay = *p * (1. - h);
        let next = *p * h * rate;
        *p = stay + arrival * evidence.map_or(1., |e| e[j]);
        arrival = next;
    }
    normalize(row);
}

// Adjoint of advance, using exactly the same potential for entering j+1.
fn backward(row: &mut [f64], remaining: usize, rate: f64, e: &[f64]) {
    let k = row.len() - 1;
    for j in 0..k {
        let h = hazard(k - j, remaining);
        row[j] = if k - j > remaining {
            0.
        } else {
            (1. - h) * row[j] + h * rate * e[j + 1] * row[j + 1]
        };
    }
    normalize(row);
}

/// Live mode stores only two distributions and a short queue of movement rates.
/// Delayed evidence belongs to frame t-lag and arrives *now*. The recent frames
/// are replayed with neutral phonetic evidence, never with a predicted recording.
pub(super) struct Filter {
    total_frames: usize,
    remaining: usize,
    lag: usize,
    rates: VecDeque<f64>,
    confirmed: Vec<f64>,
    now: Vec<f64>,
}

fn initial(k: usize) -> Vec<f64> {
    let mut row = vec![0.; k + 1];
    row[0] = 1.;
    row
}

impl Filter {
    pub(super) fn new(n: usize, k: usize, lag: usize) -> Self {
        assert!(n >= k);
        Self {
            total_frames: n,
            remaining: n,
            lag,
            rates: VecDeque::with_capacity(lag + 1),
            confirmed: initial(k),
            now: initial(k),
        }
    }
    // After a seek the missed audio is unknown. Seed a neutral prefix in
    // O(K), keeping the last lag frames available for delayed observations.
    pub(super) fn seek(&mut self, t: usize) {
        // A seek is absolute within the phrase, even after earlier observations.
        let n = self.total_frames;
        let t = t.min(n);
        let done = t.saturating_sub(self.lag);
        self.rates.clear();
        self.rates.resize(t - done, 1.);
        self.confirmed.fill(0.);
        let k = self.confirmed.len() - 1;
        let mode = ((done + 1) * (k + 1) / (n + 2)).min(done).min(k);
        self.confirmed[mode] = 1.;
        // Hypergeometric probabilities relative to the mode.
        for j in (k.saturating_sub(n - done) + 1..=mode).rev() {
            self.confirmed[j - 1] = self.confirmed[j] * (j * (n + j - k - done)) as f64
                / ((k + 1 - j) * (done + 1 - j)) as f64;
        }
        for j in mode..k.min(done) {
            self.confirmed[j + 1] = self.confirmed[j] * ((k - j) * (done - j)) as f64
                / ((j + 1) * (n + j + 1 - k - done)) as f64;
        }
        normalize(&mut self.confirmed);
        self.remaining = n - done;
    }
    pub(super) fn observe(&mut self, rate: f64, delayed: Option<&[f64]>) -> &[f64] {
        assert!(self.remaining > self.rates.len());
        self.rates.push_back(rate);
        if self.rates.len() > self.lag {
            let old = self.rates.pop_front().unwrap();
            advance(&mut self.confirmed, self.remaining, old, delayed);
            self.remaining -= 1;
        }
        self.now.copy_from_slice(&self.confirmed);
        for (i, &r) in self.rates.iter().enumerate() {
            advance(&mut self.now, self.remaining - i, r, None);
        }
        &self.now
    }
}

// Offline mode can wait for all observations, including the last consonant.
pub(super) fn smoothed(k: usize, rates: &[f64], evidence: &[f64]) -> Vec<f64> {
    let n = rates.len();
    let width = k + 1;
    let mut hist = Vec::with_capacity((n + 1) * width);
    let mut alpha = initial(k);
    hist.extend_from_slice(&alpha);
    for (t, e) in evidence.chunks_exact(width).enumerate() {
        advance(&mut alpha, n - t, rates[t], Some(e));
        hist.extend_from_slice(&alpha);
    }
    let mut beta = vec![0.; width];
    beta[k] = 1.;
    for (t, row) in hist.chunks_exact_mut(width).enumerate().rev() {
        for (p, v) in row.iter_mut().zip(&beta) {
            *p *= v;
        }
        normalize(row);
        if t > 0 {
            backward(
                &mut beta,
                n - t + 1,
                rates[t - 1],
                &evidence[(t - 1) * width..t * width],
            );
        }
    }
    hist
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent enumeration on all ten possible paths for two events in five slots.
    fn enumerate(rates: &[f64], e: &[f64], observed: usize, known: usize, time: usize) -> Vec<f64> {
        let mut p = vec![0.; 3];
        for i in 0..rates.len() {
            for j in i + 1..rates.len() {
                let mut w = 1.;
                for (frame, event) in [(i, 1), (j, 2)] {
                    if frame < observed {
                        w *= rates[frame];
                    }
                    if frame < known {
                        w *= e[frame * 3 + event];
                    }
                }
                p[(i < time) as usize + (j < time) as usize] += w;
            }
        }
        normalize(&mut p);
        p
    }

    fn check(a: &[f64], b: &[f64]) {
        assert!(
            a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12),
            "{a:?} vs {b:?}"
        );
    }

    #[test]
    fn smoothing_matches_all_paths() {
        let rates = [1., 0.2, 2., 0.9, 0.4];
        let e: Vec<_> = (1..16).map(|k| k as f64 / 5.).collect();
        for (t, row) in smoothed(2, &rates, &e)
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
        {
            check(row, &enumerate(&rates, &e, 5, 5, t));
        }
    }

    #[test]
    fn live_matches_available_evidence_only() {
        let rates = [1., 0.2, 2., 0.9, 0.4];
        let e: Vec<_> = (1..16).map(|k| k as f64 / 5.).collect();
        for lag in [0, 1, 2, 5, 7] {
            let mut f = Filter::new(5, 2, lag);
            for (i, &x) in rates.iter().enumerate() {
                let old = i.checked_sub(lag).map(|j| &e[j * 3..j * 3 + 3]);
                check(
                    f.observe(x, old),
                    &enumerate(&rates, &e, i + 1, (i + 1).saturating_sub(lag), i + 1),
                );
            }
        }
    }

    #[test]
    fn single_path_ends_and_missing_observations() {
        for (k, n) in [(0, 5), (1, 1), (5, 5)] {
            let mut f = Filter::new(n, k, 2);
            for _ in 0..n {
                f.observe(1., None);
            }
            assert_eq!(f.now[k], 1.);
        }
    }

    #[test]
    fn repeated_seeks_match_neutral_prefix() {
        for n in 2..22 {
            for k in 1..=n {
                let mut direct = Filter::new(n, k, 3);
                for t in (0..n).chain((0..n).rev()) {
                    direct.seek(t);
                    let mut replay = Filter::new(n, k, 3);
                    for _ in 0..t {
                        replay.observe(1., None);
                    }
                    check(direct.observe(1., None), replay.observe(1., None));
                }
            }
        }
    }
}
