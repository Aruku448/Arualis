//! External word clocks. Only paired LRC/YRC sources can propose corrections.
//! Manual TTML and unpaired external timestamps never enter this path.
use super::{role, Scores, SyncedLyrics, FPS, LAG};
#[derive(Clone, Debug, Default)]
pub(crate) struct Plan {
    pub artist: usize,
    pub synthesized: Vec<bool>,
    pub shifts: Vec<f64>,
}
fn median(x: &[f64]) -> f64 {
    let mut a = x.to_vec();
    a.sort_by(f64::total_cmp);
    (a[a.len() / 2] + a[(a.len() - 1) / 2]) * 0.5
}

// Exact integral of velocity decaying with a 60 s time constant. Compare
// constant and moving clocks while performing change point inference.
fn trajectory(times: &[f64], residual: &[Option<f64>]) -> Vec<f64> {
    let n = times.len();
    let mut best = vec![0.; n + 1];
    let mut back = vec![(0, 0., 0., 0.); n];
    let var = 0.26f64.powi(2);
    for end in 0..n {
        best[end + 1] = best[end]
            + residual[end].map_or(0., |v| -((-0.5 * v * v / var).exp() + (-4.5f64).exp()).ln());
        back[end].0 = end;
        let (mut a, mut b, mut aa, mut ab, mut bb) = (0., 0., 0., 0., 0.);
        // Use an end-relative basis. Bound work on untrusted lyric payloads.
        for start in (end.saturating_sub(63)..=end).rev() {
            let Some(y) = residual[start] else { break };
            let dt = times[end] - times[start];
            if !(0.0..=240.).contains(&dt) {
                break;
            }
            let x = 60. * (1. - (dt / 60.).exp());
            a += x;
            b += y;
            aa += x * x;
            ab += x * y;
            bb += y * y;
            let h = (end - start + 1) as f64;
            let scale = (-dt / 60.).exp();
            let xx = (aa - a * a / h).max(0.) * scale * scale;
            let xy = (ab - a * b / h) * scale;
            let precision = xx + var / 0.065f64.powi(2);
            let gain =
                0.5 * (xy * xy / precision / var - (precision * 0.065f64.powi(2) / var).ln()) - 1.3;
            let mean = b / h;
            let cost = best[start]
                + 8.
                + 4. * (-0.5 * (mean / 0.4).powi(2)).exp()
                + 0.5 * h.ln()
                + 0.5 * (bb - b * b / h).max(0.) / var
                - gain.max(0.);
            if cost < best[end + 1] {
                best[end + 1] = cost;
                back[end] = (
                    start,
                    mean,
                    if gain > 0. {
                        xy / precision * scale
                    } else {
                        0.
                    },
                    a / h,
                );
            }
        }
    }
    let mut result = vec![0.; n];
    let mut end = n;
    while end > 0 {
        let (start, mean, v, center) = back[end - 1];
        for j in start..end {
            let x = 60. * (1. - ((times[end - 1] - times[j]) / 60.).exp());
            result[j] = (mean + v * (x - center)) / 2.6;
        }
        end = start;
    }
    result
}
pub(crate) fn pair(yrc: &mut SyncedLyrics, lrc: &SyncedLyrics) {
    let norm = |s: &str| {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    let keys: Vec<_> = lrc.lines.iter().map(|l| norm(&l.text)).collect();
    let mut next = 0;
    let mut observed = vec![None; yrc.lines.len()];
    let mut times = Vec::new();
    for (i, line) in yrc.lines.iter_mut().enumerate() {
        times.push(line.time_sec);
        let key = norm(&line.text);
        if key.is_empty() {
            continue;
        }
        let Some(j) = (next..keys.len().min(next + 8))
            .filter(|&j| keys[j] == key)
            .min_by(|&a, &b| {
                (lrc.lines[a].time_sec - line.time_sec)
                    .abs()
                    .total_cmp(&(lrc.lines[b].time_sec - line.time_sec).abs())
            })
        else {
            continue;
        };
        next = j + 1;
        let anchor = &lrc.lines[j];
        let (a, b) = (anchor.time_sec, anchor.end_sec);
        if b <= a || line.words.len() < 3 {
            continue;
        }
        let delta = a - line.words[0].start_sec;
        let last = line.words.last().unwrap().start_sec;
        let uniform = line
            .words
            .windows(3)
            .all(|w| (w[2].start_sec - 2. * w[1].start_sec + w[0].start_sec).abs() < 0.003);
        let misplaced = delta.abs() > 3. || last > b + 3.;
        let intact = !uniform
            && last + delta <= b + 0.5
            && line
                .words
                .windows(2)
                .all(|w| (0.0..4.0).contains(&(w[1].start_sec - w[0].start_sec)));
        if misplaced && intact {
            // Large clock jump with a credible internal rhythm. Move the row
            // before display so the active-line selector sees the new origin.
            for word in &mut line.words {
                word.start_sec += delta;
                word.end_sec = (word.end_sec + delta).min(b).max(word.start_sec + 0.04);
            }
            line.time_sec = a;
            line.end_sec = b.max(last + delta + 0.04);
        } else if misplaced || (uniform && delta.abs() > 2.) {
            // No recoverable internal clock in a collapsed/stretched line.
            // Preserve text and translation; run the normal bridge instead.
            line.time_sec = a;
            line.end_sec = b;
            line.words.clear();
        } else {
            observed[i] = Some(delta);
        }
        times[i] = a;
    }
    let offsets: Vec<_> = observed.iter().flatten().copied().collect();
    if offsets.len() >= 3 {
        let center = median(&offsets);
        for v in observed.iter_mut().flatten() {
            *v = (*v - center) * 2.6;
        }
        let shifts = trajectory(&times, &observed);
        if shifts.iter().any(|v| *v != 0.) {
            yrc.lite.shifts = shifts;
        }
    }
    if yrc.lines.windows(2).any(|w| w[0].time_sec > w[1].time_sec) {
        yrc.lines.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
        yrc.lite.shifts.clear();
    }
}

const WIDTH: usize = 37;
impl Default for Votes {
    fn default() -> Self {
        Self {
            base: 0.,
            weights: [0.; WIDTH],
        }
    }
}
struct Votes {
    base: f64,
    weights: [f64; WIDTH],
}
fn offset(i: usize) -> f64 {
    (i as f64 - 18.) / FPS
}
impl Votes {
    fn add(&mut self, role: usize, t: f64, shift: f64, at: impl Fn(f64) -> Scores) {
        self.base += at(t).role[role] as f64;
        for (i, w) in self.weights.iter_mut().enumerate() {
            *w += at(t + shift + offset(i)).role[role] as f64;
        }
    }
    fn decide(&self, threshold: f64) -> Option<f64> {
        let (mut total, mut norm, mut moment) = (0., 0., 0.);
        for (i, &w) in self.weights.iter().enumerate() {
            let x = offset(i);
            let prior = (-0.5 * (x / 0.14).powi(2)).exp();
            let post = prior * (0.65 * (w - self.base)).clamp(-80., 80.).exp();
            total += post;
            norm += prior;
            moment += post * x;
        }
        (total > norm * threshold.exp()).then_some(moment / total)
    }
}
pub(super) fn offline(lyrics: &mut SyncedLyrics, data: &[(Scores, f64)]) {
    let d = std::mem::take(&mut lyrics.lite.shifts);
    let mut i = 0;
    while i < d.len() {
        if d[i] == 0. {
            i += 1;
            continue;
        }
        let start = i;
        let mut votes = Votes::default();
        while i < d.len() && d[i] * d[start] > 0. {
            let words = &lyrics.lines[i].words;
            for (j, w) in words.iter().enumerate() {
                votes.add(role(j, words.len()), w.start_sec, d[i], |t| {
                    data.get(super::tick(t).saturating_sub(1))
                        .map(|p| p.0)
                        .unwrap_or_default()
                });
            }
            i += 1;
        }
        if let Some(extra) = votes.decide(1.) {
            let mut prev = if start == 0 {
                0.
            } else {
                lyrics.lines[start - 1].time_sec
            };
            let next = lyrics.lines.get(i).map_or(f64::INFINITY, |l| l.time_sec);
            for (line, &offset) in lyrics.lines[start..i].iter_mut().zip(&d[start..i]) {
                let shift = (offset + extra).clamp(prev - line.time_sec, next - line.time_sec);
                line.time_sec += shift;
                line.end_sec += shift;
                prev = line.time_sec;
                for w in &mut line.words {
                    w.start_sec += shift;
                    w.end_sec += shift;
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct LiveVotes {
    history: std::collections::VecDeque<(f64, Scores)>,
    line: Option<usize>,
    word: usize,
    votes: Votes,
    locked: Option<f64>,
    last: f64,
}
impl LiveVotes {
    pub fn update(
        &mut self,
        lyrics: &SyncedLyrics,
        idx: Option<usize>,
        now: f64,
        score: Scores,
    ) -> f64 {
        let shifts = &lyrics.lite.shifts;
        if shifts.is_empty() {
            return now;
        }
        let t = now - LAG as f64 / FPS;
        if self.history.back().is_none_or(|v| v.0 < t) {
            if self.history.len() == 360 {
                self.history.pop_front();
            }
            self.history.push_back((t, score));
        }
        let Some(i) = idx else { return now };
        let d = shifts[i];
        if self.line != idx {
            if !self.line.is_some_and(|p| p + 1 == i && shifts[p] * d > 0.) {
                self.votes = Votes::default();
                self.locked = None;
            }
            self.line = idx;
            self.word = 0;
            self.last = 0.;
        }
        if d == 0. {
            return now;
        }
        let words = &lyrics.lines[i].words;
        while let Some(w) = words.get(self.word) {
            let a = w.start_sec;
            if a + (d + 0.3).max(0.) > t {
                break;
            }
            if self
                .history
                .front()
                .is_some_and(|v| v.0 <= a + (d - 0.3).min(0.))
            {
                self.votes.add(role(self.word, words.len()), a, d, |s| {
                    let k = self.history.partition_point(|v| v.0 <= s);
                    self.history[k.saturating_sub(1)].1
                });
                if self.locked.is_none() {
                    self.locked = self.votes.decide(3.);
                }
            }
            self.word += 1;
        }
        self.last = self.last.max(now - self.locked.map_or(0., |v| v + d));
        self.last
    }
}

#[test]
fn clock_excursion_and_neutral_confidence() {
    let t = [1., 4., 8., 12., 16., 20., 24.];
    let s = trajectory(
        &t,
        &[
            Some(0.),
            Some(0.),
            Some(1.3),
            Some(1.3),
            Some(1.3),
            Some(0.),
            Some(0.),
        ],
    );
    for (v, target) in s.iter().zip([0., 0., 0.5, 0.5, 0.5, 0., 0.]) {
        assert!((v - target).abs() < 1e-6);
    }
    assert!(Votes::default().decide(1.).is_none());
}
