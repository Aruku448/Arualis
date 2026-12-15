use std::time::Duration;

use serde::Deserialize;

/// A single time-stamped lyric line.
#[derive(Debug, Clone)]
pub struct LyricLine {
    pub time_sec: f64,
    pub text: String,
}

#[derive(Debug, Clone, Default)]
pub struct SyncedLyrics {
    pub lines: Vec<LyricLine>,
}

impl SyncedLyrics {
    /// Return `(current_line, next_line)` at playback timestamp `pos_sec`.
    pub fn active_at(&self, pos_sec: f64) -> (Option<&str>, Option<&str>) {
        if self.lines.is_empty() {
            return (None, None);
        }
        let idx = self.lines.partition_point(|l| l.time_sec <= pos_sec + 0.15);
        if idx == 0 {
            (None, self.lines.first().map(|l| l.text.as_str()))
        } else {
            let cur = self.lines.get(idx - 1).map(|l| l.text.as_str());
            let next = self.lines.get(idx).map(|l| l.text.as_str());
            (cur, next)
        }
    }

    /// Return `(active_line_index, gap_since_prev_line_sec)` for lyric-phrase camera choreography.
    pub fn active_phrase_at(&self, pos_sec: f64) -> Option<(usize, f32)> {
        if self.lines.is_empty() {
            return None;
        }
        let idx = self.lines.partition_point(|l| l.time_sec <= pos_sec + 0.15);
        if idx == 0 {
            return None;
        }
        let cur_i = idx - 1;
        let gap = if cur_i > 0 {
            (self.lines[cur_i].time_sec - self.lines[cur_i - 1].time_sec).max(0.0) as f32
        } else {
            4.5
        };
        Some((cur_i, gap))
    }
}

#[derive(Deserialize)]
struct LrcLibResponse {
    #[serde(rename = "syncedLyrics")]
    synced_lyrics: Option<String>,
    duration: Option<f64>,
}

#[derive(Deserialize)]
struct YpmLyricResp {
    lrc: Option<YpmLrcInner>,
}

#[derive(Deserialize)]
struct YpmLrcInner {
    lyric: Option<String>,
}

/// Fetch synchronized LRC lyrics asynchronously (called on background thread):
/// 1. Local YesPlayMusic API (`http://127.0.0.1:27232/api/lyric?id=<id>`) for exact NetEase ID match
/// 2. Public LRCLIB `/api/get` exact match
/// 3. Public LRCLIB `/api/search` fuzzy fallback (matching closest track duration!)
pub fn fetch_synced_lyrics(
    title: &str,
    artist: &str,
    album: &str,
    duration_sec: f64,
    mpris_url: &str,
) -> SyncedLyrics {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(5)))
        .build()
        .new_agent();

    // 1. Local YesPlayMusic fast-path (zero latency, exact NetEase track ID match!)
    if let Some(id) = mpris_url
        .rsplit("/trackid/")
        .next()
        .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))
    {
        let local_url = format!("http://127.0.0.1:27232/api/lyric?id={id}");
        if let Ok(mut resp) = agent.get(&local_url).call() {
            if let Ok(body) = resp.body_mut().read_to_string() {
                if let Ok(parsed) = serde_json::from_str::<YpmLyricResp>(&body) {
                    if let Some(raw) = parsed.lrc.and_then(|l| l.lyric) {
                        let lrc = parse_lrc(&raw);
                        if !lrc.lines.is_empty() {
                            return lrc;
                        }
                    }
                }
            }
        }
    }

    let clean_title = title.trim();
    let clean_artist = artist.trim();
    if clean_title.is_empty() {
        return SyncedLyrics::default();
    }

    // 2. Public LRCLIB `/api/get` exact match
    let mut req = agent
        .get("https://lrclib.net/api/get")
        .header("User-Agent", "PrismatonVisualizer/0.1")
        .query("track_name", clean_title);
    if !clean_artist.is_empty() {
        req = req.query("artist_name", clean_artist);
    }
    if !album.trim().is_empty() {
        req = req.query("album_name", album.trim());
    }
    if duration_sec > 1.0 {
        let dur_str = format!("{}", duration_sec.round() as u64);
        req = req.query("duration", &dur_str);
    }

    if let Ok(mut resp) = req.call() {
        if let Ok(body) = resp.body_mut().read_to_string() {
            if let Ok(parsed) = serde_json::from_str::<LrcLibResponse>(&body) {
                if let Some(raw) = parsed.synced_lyrics {
                    let lrc = parse_lrc(&raw);
                    if !lrc.lines.is_empty() {
                        return lrc;
                    }
                }
            }
        }
    }

    // 3. Public LRCLIB `/api/search` fuzzy fallback (handles album mismatches / feat. suffixes!)
    let search_q = if clean_artist.is_empty() {
        clean_title.to_string()
    } else {
        format!("{clean_title} {clean_artist}")
    };
    if let Ok(mut resp) = agent
        .get("https://lrclib.net/api/search")
        .header("User-Agent", "PrismatonVisualizer/0.1")
        .query("q", &search_q)
        .call()
    {
        if let Ok(body) = resp.body_mut().read_to_string() {
            if let Ok(results) = serde_json::from_str::<Vec<LrcLibResponse>>(&body) {
                let mut best: Option<(f64, SyncedLyrics)> = None;
                for item in results {
                    if let Some(raw) = item.synced_lyrics {
                        let lrc = parse_lrc(&raw);
                        if lrc.lines.is_empty() {
                            continue;
                        }
                        let dur_diff = match item.duration {
                            Some(d) if duration_sec > 1.0 => (d - duration_sec).abs(),
                            _ => 5.0,
                        };
                        if dur_diff <= 15.0 {
                            let replace = match &best {
                                None => true,
                                Some((best_diff, _)) => dur_diff < *best_diff,
                            };
                            if replace {
                                best = Some((dur_diff, lrc));
                            }
                        }
                    }
                }
                if let Some((_, lrc)) = best {
                    return lrc;
                }
            }
        }
    }

    SyncedLyrics::default()
}

/// Robust LRC parser supporting:
/// - `[mm:ss.xx]`, `[mm:ss.xxx]`, NetEase `[mm:ss:xx]`, and `[hh:mm:ss.xx]` timestamps
/// - Multiple timestamps per line (`[00:12.00][01:24.00]Chorus`)
/// - `[offset:±ms]` global timing shift
/// - Enhanced-LRC inline `<mm:ss.xx>` stripping & NetEase JSON credit filtering
/// - Deduplicating identical-timestamp lines so UI & camera phrasing stay rock-solid
pub fn parse_lrc(raw: &str) -> SyncedLyrics {
    let mut raw_lines: Vec<LyricLine> = Vec::new();
    let mut offset_sec = 0.0_f64;

    for line in raw.lines() {
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if trimmed.is_empty() || trimmed.starts_with('{') {
            // Skip blank lines and NetEase inline JSON credit rows `{"t":0,"c":[...]}`
            continue;
        }

        let mut rest = trimmed;
        let mut timestamps = Vec::new();
        while rest.starts_with('[') {
            if let Some(end) = rest.find(']') {
                let tag = rest[1..end].trim();
                if let Some(off_str) = tag
                    .strip_prefix("offset:")
                    .or_else(|| tag.strip_prefix("OFFSET:"))
                {
                    if let Ok(ms) = off_str.trim().parse::<f64>() {
                        offset_sec = ms / 1000.0;
                    }
                } else if let Some(t) = parse_lrc_timestamp(tag) {
                    timestamps.push(t);
                }
                rest = rest[end + 1..].trim_start();
            } else {
                break;
            }
        }

        if timestamps.is_empty() {
            continue;
        }

        let cleaned = strip_inline_lrc_tags(rest);
        let text = cleaned.trim();
        if text.is_empty() || is_credit_metadata_line(text) {
            continue;
        }

        for t in timestamps {
            raw_lines.push(LyricLine {
                time_sec: (t + offset_sec).max(0.0),
                text: text.to_string(),
            });
        }
    }

    raw_lines.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));

    // Deduplicate identical-timestamp entries (e.g. duplicate lines or stacked translations)
    let mut lines: Vec<LyricLine> = Vec::with_capacity(raw_lines.len());
    for item in raw_lines {
        if let Some(prev) = lines.last_mut() {
            if (item.time_sec - prev.time_sec).abs() < 0.05 {
                if prev.text != item.text && !prev.text.contains(&item.text) {
                    // Keep the primary line clean (don't duplicate identical text)
                    if prev.text.len() < 4 && item.text.len() >= 4 {
                        prev.text = item.text;
                    }
                }
                continue;
            }
        }
        lines.push(item);
    }

    SyncedLyrics { lines }
}

/// Parse `[mm:ss.xx]`, `[mm:ss.xxx]`, NetEase `[mm:ss:xx]`, or `[hh:mm:ss.xx]`.
fn parse_lrc_timestamp(tag: &str) -> Option<f64> {
    let parts: Vec<&str> = tag.split(':').collect();
    match parts.as_slice() {
        [m_s, s_s] => {
            let mins: f64 = m_s.trim().parse().ok()?;
            let secs: f64 = s_s.trim().parse().ok()?;
            if mins < 0.0 || secs < 0.0 || secs >= 60.5 {
                return None;
            }
            Some(mins * 60.0 + secs)
        }
        [a_s, b_s, c_s] => {
            // Distinguish `[mm:ss:xx]` (NetEase centiseconds/milliseconds) vs `[hh:mm:ss.xx]`
            let a: f64 = a_s.trim().parse().ok()?;
            let b: f64 = b_s.trim().parse().ok()?;
            if c_s.contains('.') {
                let secs: f64 = c_s.trim().parse().ok()?;
                Some(a * 3600.0 + b * 60.0 + secs)
            } else {
                let frac_str = c_s.trim();
                let frac_val: f64 = frac_str.parse().ok()?;
                let denom = 10_f64.powi(frac_str.len().clamp(1, 3) as i32);
                Some(a * 60.0 + b + frac_val / denom)
            }
        }
        _ => None,
    }
}

/// Strip inline Enhanced-LRC word tags like `<00:12.34>` or stray mid-line `[00:12.34]`.
fn strip_inline_lrc_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_angle = false;
    let mut in_bracket = false;
    for ch in s.chars() {
        match ch {
            '<' => in_angle = true,
            '>' if in_angle => in_angle = false,
            '[' => in_bracket = true,
            ']' if in_bracket => in_bracket = false,
            _ if !in_angle && !in_bracket => out.push(ch),
            _ => {}
        }
    }
    out
}

/// Filter out non-singing header credit lines at t ≈ 0 so they don't trigger fake vocal cues.
fn is_credit_metadata_line(text: &str) -> bool {
    let prefixes = [
        "作词 :", "作词:", "作词：", "作曲 :", "作曲:", "作曲：", "编曲 :", "编曲:", "编曲：",
        "制作人 :", "制作人:", "混音 :", "混音:", "母带 :", "母带:", "词：", "曲：",
    ];
    prefixes.iter().any(|p| text.starts_with(p))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_netease_and_enhanced_lrc() {
        let raw = r#"
[offset:+200]
{"t":0,"c":[{"tx":"作词: Test"}]}
[00:00.000] 作词 : Somebody
[00:10:50]First line <00:10.80>with inline tag
[00:15.25][01:02.10]Chorus line
[00:15.25]Chorus line
"#;
        let lrc = parse_lrc(raw);
        assert_eq!(lrc.lines.len(), 3);
        assert!((lrc.lines[0].time_sec - 10.70).abs() < 1e-3);
        assert_eq!(lrc.lines[0].text, "First line with inline tag");
        assert!((lrc.lines[1].time_sec - 15.45).abs() < 1e-3);
        assert_eq!(lrc.lines[1].text, "Chorus line");
        assert!((lrc.lines[2].time_sec - 62.30).abs() < 1e-3);
    }
}
