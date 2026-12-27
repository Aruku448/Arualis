//! The live and offline lyric clocks share a 60 Hz grid of ordered events.
//! The audio callback publishes metrics only. The renderer processes delayed
//! evidence live, while the file worker uses forward-backward smoothing.
mod bridge;
mod features;
#[allow(
    clippy::excessive_precision,
    reason = "Keep generated f32 coefficients identical to the model export"
)]
mod templates;
mod timing;
use super::{
    lyric_timing::phrase_spans,
    lyrics::{LyricWord, SyncedLyrics},
};
use crate::dsp::AudioFrameMetrics;
pub(super) use features::FileFeatures;
use features::{Frame, Front, Scores, Unit};
use std::collections::VecDeque;
pub(crate) use timing::{pair, Plan};

pub(crate) type Span = (String, f32, f32);
pub(crate) fn artist(name: &str) -> usize {
    templates::ARTISTS
        .iter()
        .position(|a| a.eq_ignore_ascii_case(name.trim()))
        .unwrap_or(0)
}
const FPS: f64 = 60.;
// Scores::read uses features up to 14 ticks after each event.
const LAG: usize = 14;
fn tick(t: f64) -> usize {
    (t * FPS).round() as usize
}

struct Grid {
    n: usize,
    k: usize,
    edges: Vec<usize>,
    units: Vec<(usize, Unit)>,
}
impl Grid {
    fn new(spans: &[Span], duration: f64) -> Option<Self> {
        let n = tick(duration);
        if spans.is_empty() || n <= spans.len() || n > 3600 || spans.len() > 256 {
            return None;
        }
        let k = spans.len().max((duration * 6.).round() as usize).min(n - 1);
        let mut edges = Vec::with_capacity(spans.len() + 1);
        let mut units = Vec::new();
        let mut min = 0;
        let mut left = spans.iter().filter(|s| s.2 > s.1).count();
        let sung = spans
            .iter()
            .filter(|s| s.2 > s.1 && !s.0.trim().is_empty())
            .count();
        let mut index = 0;
        for (text, start, end) in spans {
            let j = ((start * (k + 1) as f32).round() as usize).clamp(min, k - left);
            edges.push(j);
            min = j;
            if end > start {
                min += 1;
                left -= 1;
                if !text.trim().is_empty() {
                    if j > 0 {
                        units.push((j, Unit::new(text, role(index, sung))))
                    }
                    index += 1;
                }
            }
        }
        edges.push(k);
        Some(Self { n, k, edges, units })
    }
    fn fill(&self, row: &mut [f64], score: Scores) {
        for (i, u) in &self.units {
            row[*i] = score.weight(u);
        }
    }
}
fn role(i: usize, n: usize) -> usize {
    if i == 0 {
        0
    } else if i + 1 == n {
        2
    } else {
        1
    }
}
#[derive(Default)]
struct Rate {
    sum: f64,
    last: Option<f64>,
}
impl Rate {
    fn step(&mut self, i: usize, m: f64) -> f64 {
        let r = self
            .last
            .replace(m)
            .map(|p| (m - p) * FPS)
            .filter(|v| v.is_finite() && *v >= 0.)
            .unwrap_or(1.)
            .min(15.);
        self.sum += r;
        (1. + 2. * r * (120. + i as f64) / (120. + self.sum)) / 3.
    }
}
fn words(
    spans: Vec<Span>,
    start: f64,
    end: f64,
    frames: &[(Scores, f64)],
) -> Option<Vec<LyricWord>> {
    let grid = Grid::new(&spans, end - start)?;
    let (n, k) = (grid.n, grid.k);
    let samples = frames.get(tick(start)..tick(start).checked_add(n)?)?;
    let mut rate = Rate::default();
    let mut matrix = vec![1.; n * (k + 1)];
    let mut rates = Vec::with_capacity(n);
    for (i, (&(score, m), row)) in samples
        .iter()
        .zip(matrix.chunks_exact_mut(k + 1))
        .enumerate()
    {
        rates.push(rate.step(i + 1, m));
        grid.fill(row, score);
    }
    let prob = bridge::smoothed(k, &rates, &matrix);
    // First crossing of each posterior median. Reserve at least one tick
    // per step so a rapid attack never gives two sung tokens zero duration.
    let mut times = vec![start; k + 1];
    let mut j = 1;
    let mut prev = 0;
    for (t, row) in prob.chunks_exact(k + 1).enumerate() {
        let mut p = 0.;
        for (idx, v) in row.iter().enumerate() {
            p += v;
            if p >= 0.5 {
                while j <= idx {
                    prev = t.clamp(prev + 1, n - k + j);
                    times[j] = start + (end - start) * prev as f64 / n as f64;
                    j += 1;
                }
                break;
            }
        }
    }
    if j != k + 1 {
        return None;
    }
    times[k] = end;
    Some(
        spans
            .into_iter()
            .enumerate()
            .map(|(i, (text, _, _))| LyricWord {
                text,
                start_sec: times[grid.edges[i]],
                end_sec: times[grid.edges[i + 1]],
            })
            .collect(),
    )
}

pub(super) fn align(lyrics: &mut SyncedLyrics, features: FileFeatures, cancel: &dyn Fn() -> bool) {
    let data = features.finish();
    if cancel() {
        return;
    }
    timing::offline(lyrics, &data);
    lyrics.lite.synthesized = vec![false; lyrics.lines.len()];
    for (index, line) in lyrics.lines.iter_mut().enumerate() {
        if cancel() {
            return;
        }
        if !line.words.is_empty() {
            continue;
        }
        let (a, b) = (line.time_sec, line.end_sec.min(data.len() as f64 / FPS));
        if a < 0. || b - a < 0.55 || !b.is_finite() {
            continue;
        }
        if let Some(w) = words(phrase_spans(&line.text, b - a), a, b, &data) {
            line.words = w;
            lyrics.lite.synthesized[index] = true;
        }
    }
}

struct Clock {
    grid: Grid,
    filter: bridge::Filter,
    rate: Rate,
    step: usize,
    row: Vec<f64>,
    phase: f32,
}
impl Clock {
    fn new(spans: &[Span], duration: f64) -> Option<Self> {
        let grid = Grid::new(spans, duration)?;
        Some(Self {
            filter: bridge::Filter::new(grid.n, grid.k, LAG),
            row: vec![1.; grid.k + 1],
            grid,
            rate: Rate::default(),
            step: 0,
            phase: 0.,
        })
    }
    fn update(&mut self, elapsed: f64, motion: f64, score: Scores) {
        let target = tick(elapsed).min(self.grid.n);
        if target <= self.step {
            return;
        }
        // Seek into a phrase: seed the state with the neutral bridge prefix.
        if target - self.step > 15 {
            self.filter.seek(target);
            self.rate = Rate {
                last: Some(motion),
                sum: target as f64,
            };
            self.phase = target as f32 / self.grid.n as f32;
            self.step = target;
            return;
        }
        let first = self.step;
        let initial = self.rate.last.unwrap_or(motion);
        for t in first + 1..=target {
            self.step = t;
            let rate = self.rate.step(
                t,
                initial + (motion - initial) * (t - first) as f64 / (target - first) as f64,
            );
            self.grid.fill(&mut self.row, score);
            let p = self.filter.observe(rate, Some(&self.row));
            let mut mass = 0.;
            for (j, v) in p.iter().enumerate() {
                mass += v;
                if mass >= 0.5 {
                    let x = (j as f64 + 0.5 - (mass - 0.5) / v.max(1e-15))
                        .clamp(0., self.grid.k as f64);
                    self.phase = self.phase.max((x / self.grid.k as f64) as f32);
                    break;
                }
            }
        }
        if target == self.grid.n {
            self.phase = 1.;
        }
    }
}

#[derive(Default)]
pub(crate) struct Live {
    front: Front,
    history: VecDeque<Frame>,
    last: Option<usize>,
    clock: Option<Clock>,
    external: timing::LiveVotes,
}
impl Live {
    pub fn begin(&mut self, spans: &[Span], duration: f64) {
        self.clock = Clock::new(spans, duration);
    }
    pub fn position(&self) -> Option<f32> {
        self.clock.as_ref().map(|c| c.phase)
    }
    pub fn update(
        &mut self,
        lyrics: &SyncedLyrics,
        idx: Option<usize>,
        time: f64,
        m: &AudioFrameMetrics,
        spans: &[Span],
    ) -> f64 {
        let now = tick(time);
        let last = self.last.replace(now);
        if last.is_some_and(|t| now < t || now - t > 15) {
            self.history.clear();
            self.front = Front::default();
            self.external = Default::default();
            if let Some(i) = idx {
                let l = &lyrics.lines[i];
                self.begin(spans, l.end_sec - l.time_sec);
            }
        }
        let delta = last.map_or(1, |old| {
            if old > now || now - old > 15 {
                1
            } else {
                now - old
            }
        });
        for _ in 0..delta {
            if self.history.len() == 20 {
                self.history.pop_front();
            }
            self.history.push_back(self.front.snapshot(m));
        }
        let score = if self.history.len() == 20 {
            Scores::read(|h| self.history[(5 + h) as usize], lyrics.lite.artist)
        } else {
            Scores::default()
        };
        if let Some(i) = idx {
            let l = &lyrics.lines[i];
            if l.words.is_empty() || lyrics.lite.synthesized.get(i) == Some(&true) {
                if let Some(c) = &mut self.clock {
                    c.update(time - l.time_sec, m.spectral_motion.unwrap_or(time), score);
                }
            }
        }
        self.external.update(lyrics, idx, time, score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming::lyrics::{parse_lrc, parse_ttml, parse_yrc};

    #[test]
    fn row_translation_and_manual_word_priority() {
        let mut l = parse_ttml(
            r#"<p begin="0s" end="1s"><span>あお</span><span ttm:role="x-translation">青</span></p><p begin="1s" end="2s"><span begin="1.3s" end="1.7s">青</span></p>"#,
        );
        assert_eq!(l.lines.len(), 2);
        assert_eq!(l.lines[0].translation.as_deref(), Some("青"));
        assert!(l.lines[0].words.is_empty());
        let mut features = FileFeatures::new(16_000, 0);
        features.push(&vec![[0.; 2]; 32_000]);
        align(&mut l, features, &|| false);
        assert_eq!(l.lite.synthesized, [true, false]);
        assert_eq!(l.lines[0].words.len(), 2);
        assert_eq!(l.lines[1].words[0].start_sec, 1.3);
    }

    #[test]
    fn live_clock_handles_seek_pause_and_track_end() {
        let l = parse_lrc("[00:00.00]もう何も壊さずに 済むかもしれない\n[00:08.00]");
        let spans = phrase_spans(&l.lines[0].text, 8.);
        let mut clock = Live::default();
        clock.begin(&spans, 8.);
        let mut old = 0.;
        for t in 0..=480 {
            clock.update(&l, Some(0), t as f64 / 60., &Default::default(), &spans);
            let v = clock.position().unwrap();
            assert!(old <= v && v <= 1.);
            old = v;
        }
        assert_eq!(old, 1.);
        for t in [4., 4., 4.] {
            clock.update(&l, Some(0), t, &Default::default(), &spans);
            assert_eq!(clock.position(), Some(0.5));
        }
    }

    #[test]
    fn yrc_preserves_rhythm_and_rebuilds_broken_grid() {
        let mut y=parse_yrc("[1000,1400](1000,300,0)あ(1300,450,0)お(1750,650,0)い\n[7000,6000](7000,2000,0)わ(9000,2000,0)た(11000,2000,0)し");
        pair(
            &mut y,
            &parse_lrc("[00:05.50]あおい\n[00:07.00]\n[00:15.00]わたし\n[00:17.00]"),
        );
        assert_eq!(y.lines[0].words[2].start_sec, 6.25);
        assert!(y.lines[1].words.is_empty());
        assert_eq!(y.lines[1].time_sec, 15.);
    }

    #[test]
    fn profiles_and_cancel() {
        assert_eq!(artist("unknown"), 0);
        assert_ne!(artist("Vivienne"), artist("Stack"));
        let mut l = parse_lrc("[00:00.00]text");
        align(&mut l, FileFeatures::new(44_100, 0), &|| true);
        assert!(l.lines[0].words.is_empty());
    }

    #[test]
    fn repeated_seek_across_rounding_boundary() {
        let lyrics = parse_lrc("[00:00.005]测试文本\n[00:04.005]");
        let spans = phrase_spans(&lyrics.lines[0].text, 4.0);
        let mut live = Live::default();
        live.begin(&spans, 4.0);
        // The two absolute ticks differ by 15, the two phrase-relative ticks by 16.
        for t in [3.1783, 3.4317, 3.45] {
            live.update(&lyrics, Some(0), t, &AudioFrameMetrics::default(), &spans);
            assert!(live.position().is_some_and(|p| (0.0..=1.0).contains(&p)));
        }
    }
}
