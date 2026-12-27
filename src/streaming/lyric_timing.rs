/// A line of sung units, each with a start and end in normalized phrase time.
/// The last voiced unit absorbs the release. Assume one extra unit of release
/// per four seconds; a dense line therefore gives up less time than a sparse one.
pub(crate) fn phrase_spans(text: &str, duration: f64) -> Vec<(String, f32, f32)> {
    let mut units = tokenize(text);
    let Some((_, tail)) = units.iter_mut().rfind(|(_, weight)| *weight > 0.0) else {
        return Vec::new();
    };
    *tail += duration.max(0.0) as f32 / 4.0;
    let total: f32 = units.iter().map(|(_, w)| w).sum();
    let mut acc = 0.0;
    units
        .into_iter()
        .map(|(text, weight)| {
            let begin = acc / total;
            acc += weight;
            (text, begin, acc / total)
        })
        .collect()
}

/// Keep ruby readings with their base text. Punctuation has no sung duration.
fn tokenize(text: &str) -> Vec<(String, f32)> {
    let chars: Vec<char> = text.chars().collect();
    let has_kana = chars
        .iter()
        .any(|&c| ('\u{3040}'..='\u{30FF}').contains(&c));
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
            'ゃ' | 'ゅ'
                | 'ょ'
                | 'っ'
                | 'ぁ'
                | 'ぃ'
                | 'ぅ'
                | 'ぇ'
                | 'ぉ'
                | 'ャ'
                | 'ュ'
                | 'ョ'
                | 'ッ'
                | 'ァ'
                | 'ィ'
                | 'ゥ'
                | 'ェ'
                | 'ォ'
        )
    };
    let is_punct = |c: char| -> bool {
        c.is_ascii_punctuation()
            || matches!(
                c,
                '，' | '。'
                    | '、'
                    | '！'
                    | '？'
                    | '；'
                    | '：'
                    | '…'
                    | '—'
                    | '·'
                    | '～'
                    | '・'
                    | '（'
                    | '）'
                    | '【'
                    | '】'
                    | '「'
                    | '」'
                    | '『'
                    | '』'
                    | '《'
                    | '》'
                    | '“'
                    | '”'
                    | '‘'
                    | '’'
                    | '〈'
                    | '〉'
                    | '〔'
                    | '〕'
            )
    };

    let mut raw: Vec<(String, f32)> = Vec::new();
    let mut latin = String::new();
    let flush_latin = |buf: &mut String, out: &mut Vec<(String, f32)>| {
        if !buf.is_empty() {
            let w = (buf.chars().count() as f32 * 0.42).clamp(0.75, 2.2);
            out.push((std::mem::take(buf), w));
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
                        raw.push((s, rw));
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
            raw.push((ch.to_string(), w));
        } else if is_punct(ch) {
            raw.push((ch.to_string(), 0.0));
        } else {
            let w = if is_small(ch) {
                0.35
            } else if matches!(
                ch,
                'の' | 'を' | 'に' | 'は' | 'が' | 'で' | 'と' | '的' | '了' | '着'
            ) {
                0.75
            } else if has_kana && is_kanji(ch) {
                1.60
            } else if is_kana(ch) {
                0.85
            } else {
                1.0
            };
            raw.push((ch.to_string(), w));
        }
        idx += 1;
    }
    flush_latin(&mut latin, &mut raw);
    raw
}

/// Causal progress for an untimed line. Past motion is observed, remaining
/// motion is forecast from the prefix plus two seconds of neutral evidence.
#[derive(Default)]
pub(crate) struct LineCursor {
    last: Option<(f64, Option<f64>)>,
    motion: f64,
    phase: f32,
}

impl LineCursor {
    pub(crate) fn position(&self) -> f32 {
        self.phase
    }

    pub(crate) fn update(&mut self, elapsed: f64, duration: f64, clock: Option<f64>) {
        let duration = duration.max(0.05);
        let t = elapsed.clamp(0.0, duration);
        let prev = self.last.replace((t, clock));
        match prev {
            Some((time, _)) if t == time => return,
            Some((time, old)) if t > time && t - time <= 0.25 => {
                let observed = old.zip(clock).map(|(a, b)| b - a);
                self.motion += observed
                    .filter(|d| *d >= 0.0 && d.is_finite())
                    .unwrap_or(t - time);
            }
            // A seek or a new line has no known prefix. Use neutral motion.
            _ => self.motion = t,
        }
        // One part media-clock progress to two parts normalized spectral motion.
        // Both contributions are monotone. The remaining term vanishes at the end.
        let past = (t + 2.0 * self.motion) / 3.0;
        let rate = (past + 2.0) / (t + 2.0);
        self.phase = (past / (past + rate * (duration - t))) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_follows_pause_seek_and_rate() {
        let mut c = LineCursor::default();
        for i in 0..=200 {
            let t = i as f64 / 50.0;
            c.update(t, 8.0, Some(t));
        }
        assert_eq!(c.position(), 0.5);
        for i in 0..200 {
            c.update(4.0, 8.0, Some(4.0 + i as f64));
        }
        assert_eq!(c.position(), 0.5);
        c.update(4.02, 8.0, Some(203.02));
        assert!((c.position() - 0.5025).abs() < 1e-5);
        c.update(1.0, 8.0, Some(205.0));
        assert_eq!(c.position(), 0.125);
        c.update(6.0, 8.0, Some(208.0));
        assert_eq!(c.position(), 0.75);
        for i in 1..=100 {
            let prev = c.position();
            c.update(6.0 + i as f64 / 50.0, 8.0, Some((i / 7) as f64));
            assert!(c.position() >= prev);
        }
        assert_eq!(c.position(), 1.0);
    }

    #[test]
    fn neutral_missing_or_constant_motion_and_variable_frame_rates() {
        for fps in [24, 30, 60, 90, 144] {
            for speed in [0.0, 1.0, 2.0] {
                let mut c = LineCursor::default();
                for i in 0..=fps * 4 {
                    let t = i as f64 / fps as f64;
                    let prev = c.position();
                    c.update(t, 4.0, Some(t * speed));
                    assert!(c.position() >= prev);
                    if i == fps * 2 {
                        let past = (2.0 + 4.0 * speed) / 3.0;
                        let expected = past / (past + (past + 2.0) / 2.0);
                        assert!((c.position() - expected as f32).abs() < 1e-6);
                    }
                }
                assert_eq!(c.position(), 1.0);
            }
        }
        let mut c = LineCursor::default();
        for i in 0..=10 {
            c.update(i as f64 / 10.0, 1.0, None);
            assert!((c.position() - i as f32 / 10.0).abs() < 1e-6);
        }
    }

    #[test]
    fn spans_cover_the_phrase_and_preserve_text() {
        for text in ["「空」", "A slow song!", "待って　待って", "何処（どこ）へ"]
        {
            let spans = phrase_spans(text, 4.0);
            assert_eq!(spans.iter().map(|s| s.0.as_str()).collect::<String>(), text);
            assert_eq!(spans.first().unwrap().1, 0.0);
            assert!(spans.windows(2).all(|w| w[0].2 == w[1].1));
            assert_eq!(spans.last().unwrap().2, 1.0);
        }
    }
}
