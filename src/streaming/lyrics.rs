use std::io::Read;
use std::time::{Duration, Instant};

use flate2::read::ZlibDecoder;
use serde::{Deserialize, Serialize};

use super::detective::{self, CandidateMeta, PlayerEcosystem, SourceId, TrackClues};

/// A single timed word/syllable inside a lyric line (for YRC / TTML / Enhanced LRC).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LyricWord {
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
}

/// A single time-stamped lyric line with optional syllable-level timing & bilingual translation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LyricLine {
    pub time_sec: f64,
    pub end_sec: f64,
    pub text: String,
    pub words: Vec<LyricWord>,
    pub translation: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SyncedLyrics {
    pub lines: Vec<LyricLine>,
    #[serde(skip)]
    pub(crate) lite: super::lite::Plan,
}

impl SyncedLyrics {
    /// Return the original timed lines used to determine the stage display.
    pub fn stage_lines(&self) -> &[LyricLine] {
        self.stage_slice().1
    }

    fn stage_slice(&self) -> (usize, &[LyricLine]) {
        let (start, lines) = self.without_edge_credits();
        if is_only_instrumental_notice(lines) {
            (start, &[])
        } else {
            (start, lines)
        }
    }

    /// Check if the lyric data explicitly labels the track as instrumental.
    pub fn is_instrumental_notice(&self) -> bool {
        is_only_instrumental_notice(self.without_edge_credits().1)
    }

    fn without_edge_credits(&self) -> (usize, &[LyricLine]) {
        let mut lines = self.lines.as_slice();
        while let Some((first, rest)) = lines.split_first() {
            if !is_stage_credit(&first.text) {
                break;
            }
            lines = rest;
        }
        let start = self.lines.len() - lines.len();
        while let Some((last, rest)) = lines.split_last() {
            if !is_stage_credit(&last.text) {
                break;
            }
            lines = rest;
        }
        (start, lines)
    }

    /// Return the active line index at playback timestamp `pos_sec`, if playback has reached line 0.
    pub fn active_index_at(&self, pos_sec: f64) -> Option<usize> {
        if self.lines.is_empty() {
            return None;
        }
        let idx = self.lines.partition_point(|l| l.time_sec <= pos_sec + 0.03);
        if idx == 0 {
            None
        } else {
            Some(idx - 1)
        }
    }

    /// Return the original line index and the preceding silence in seconds for camera choreography.
    pub fn active_phrase_at(&self, pos_sec: f64) -> Option<(usize, f32)> {
        if !pos_sec.is_finite() {
            return None;
        }
        let (first_i, lines) = self.stage_slice();
        let cur_i = lines
            .partition_point(|line| line.time_sec <= pos_sec + 0.03)
            .checked_sub(1)?;
        let cur = &lines[cur_i];
        let timed_end = |line: &LyricLine| {
            (line.time_sec.is_finite() && line.end_sec.is_finite() && line.end_sec > line.time_sec)
                .then_some(line.end_sec)
        };
        let end_sec = timed_end(cur).unwrap_or(cur.time_sec + 6.5);
        if !cur.time_sec.is_finite() || pos_sec > end_sec {
            return None;
        }

        let gap = lines[..cur_i]
            .last()
            .and_then(timed_end)
            .map(|prev_end| (cur.time_sec - prev_end).max(0.0) as f32)
            .filter(|gap| gap.is_finite())
            .unwrap_or(0.0);
        Some((first_i + cur_i, gap))
    }

    /// Check if playback is currently inside an instrumental intro/interlude gap (`>= 4.5s`)
    /// before the next lyric line. Returns `Some(progress_0_to_1)` for Apple Music 3-dot breathing!
    pub fn interlude_progress_at(&self, pos_sec: f64) -> Option<f32> {
        if self.lines.is_empty() {
            return None;
        }
        match self.active_index_at(pos_sec) {
            None => {
                // Intro gap before first lyric line
                let first_t = self.lines[0].time_sec;
                if first_t >= 4.5 && pos_sec >= 0.3 && pos_sec < first_t - 0.25 {
                    Some((pos_sec / first_t).clamp(0.0, 1.0) as f32)
                } else {
                    None
                }
            }
            Some(cur_i) => {
                let cur = &self.lines[cur_i];
                let next = self.lines.get(cur_i + 1)?;
                let gap_start = cur.end_sec.min(next.time_sec);
                let gap_dur = next.time_sec - gap_start;
                if gap_dur >= 4.5 && pos_sec > gap_start + 0.35 && pos_sec < next.time_sec - 0.25 {
                    Some(((pos_sec - gap_start) / gap_dur).clamp(0.0, 1.0) as f32)
                } else {
                    None
                }
            }
        }
    }
}

#[derive(Deserialize)]
struct LrcLibResponse {
    #[serde(rename = "trackName", default)]
    track_name: String,
    #[serde(rename = "artistName", default)]
    artist_name: String,
    #[serde(rename = "albumName", default)]
    album_name: String,
    #[serde(rename = "syncedLyrics")]
    synced_lyrics: Option<String>,
    duration: Option<f64>,
}

#[derive(Deserialize)]
struct YpmLyricResp {
    lrc: Option<YpmLrcInner>,
    tlyric: Option<YpmLrcInner>,
    yrc: Option<YpmLrcInner>,
}

#[derive(Deserialize)]
struct YpmLrcInner {
    lyric: Option<String>,
}

#[derive(Deserialize)]
struct NcmSearchResp {
    result: Option<NcmSearchResult>,
}

#[derive(Deserialize)]
struct NcmSearchResult {
    songs: Option<Vec<NcmSearchSong>>,
}

#[derive(Deserialize)]
struct NcmSearchSong {
    id: u64,
    #[serde(default)]
    name: String,
    #[serde(default)]
    duration: u64,
    #[serde(default)]
    artists: Vec<NcmSearchArtist>,
    album: Option<NcmSearchAlbum>,
}

#[derive(Deserialize)]
struct NcmSearchArtist {
    #[serde(default)]
    name: String,
}

#[derive(Deserialize)]
struct NcmSearchAlbum {
    #[serde(default)]
    name: String,
}

#[derive(Deserialize)]
struct KugouSearchResp {
    #[serde(default)]
    candidates: Vec<KugouCandidate>,
}

#[derive(Deserialize)]
struct KugouCandidate {
    id: String,
    accesskey: String,
    #[serde(default)]
    song: String,
    #[serde(default)]
    singer: String,
    #[serde(default)]
    duration: u64,
    #[serde(default)]
    score: i32,
}

#[derive(Deserialize)]
struct KugouDownloadResp {
    content: Option<String>,
}

#[derive(Deserialize)]
struct KrcLanguageJson {
    #[serde(default)]
    content: Vec<KrcLanguageEntry>,
}

#[derive(Deserialize)]
struct KrcLanguageEntry {
    #[serde(rename = "type", default)]
    kind: i32,
    #[serde(rename = "lyricContent", default)]
    lyric_content: Vec<Vec<String>>,
}

/// Resolve lyrics without a file path or a known player ecosystem.
#[allow(dead_code)]
pub fn fetch_synced_lyrics(
    title: &str,
    artist: &str,
    album: &str,
    duration_sec: f64,
    mpris_url: &str,
) -> SyncedLyrics {
    let clues = TrackClues::analyze(title, artist, album, "", None);
    fetch_synced_lyrics_with_clues(&clues, duration_sec, mpris_url)
}

pub(super) type ProviderTask = Box<dyn FnOnce() + Send>;

/// Race LRCLIB against the TTML, YRC, KRC and translated LRC providers.
/// A successful LRCLIB result gives the second worker a short grace period
/// to return word timings or translations. Prefer the player's own timeline.
pub fn fetch_synced_lyrics_with_clues(
    clues: &TrackClues,
    duration_sec: f64,
    mpris_url: &str,
) -> SyncedLyrics {
    let spawn = |task: ProviderTask| {
        std::thread::spawn(task);
    };
    fetch_with_providers(clues, duration_sec, mpris_url, spawn, spawn)
}

/// Local tracks use persistent provider workers. A grace timeout may leave
/// one provider running after the other has already supplied the lyrics.
pub(super) fn fetch_with_providers(
    clues: &TrackClues,
    duration_sec: f64,
    mpris_url: &str,
    global: impl FnOnce(ProviderTask),
    verbatim: impl FnOnce(ProviderTask),
) -> SyncedLyrics {
    if clues.clean_title.is_empty() || clues.is_instrumental {
        return SyncedLyrics::default();
    }

    let direct_ncm_id: Option<String> = mpris_url
        .rsplit("/trackid/")
        .next()
        .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))
        .map(|s| s.to_string())
        .or_else(|| {
            if clues.ecosystem == PlayerEcosystem::NetEase
                && !mpris_url.is_empty()
                && mpris_url.chars().all(|c| c.is_ascii_digit())
            {
                Some(mpris_url.to_string())
            } else {
                None
            }
        });

    let same_origin_ea = matches!(
        clues.ecosystem,
        PlayerEcosystem::NetEase | PlayerEcosystem::Tencent
    );
    let has_east_asian = clues.has_east_asian();
    let wait_for_verbatim = if direct_ncm_id.is_some() || same_origin_ea {
        Duration::from_millis(2800)
    } else {
        clues.lyric_grace_window()
    };

    enum FetchResult {
        Global(Option<SyncedLyrics>),
        Verbatim(Option<SyncedLyrics>),
    }

    let (tx, rx) = std::sync::mpsc::channel::<FetchResult>();

    // Track A: Global LRCLIB
    {
        let tx_g = tx.clone();
        let c = clues.clone();
        global(Box::new(move || {
            let res = if detective::source_is_available(SourceId::Lrclib) {
                fetch_lrclib_lyrics(&c, duration_sec)
            } else {
                None
            };
            let _ = tx_g.send(FetchResult::Global(res));
        }));
    }

    // Track B: East Asian Verbatim (AMLL TTML / NetEase YRC / Kugou KRC / NetEase LRC+tlyric)
    {
        let tx_v = tx;
        let c = clues.clone();
        verbatim(Box::new(move || {
            let res = fetch_east_asian_lyrics(&c, duration_sec, direct_ncm_id);
            let _ = tx_v.send(FetchResult::Verbatim(res));
        }));
    }

    let mut global_res: Option<Option<SyncedLyrics>> = None;
    let mut verbatim_res: Option<Option<SyncedLyrics>> = None;

    // Wait for the first track to finish (hard cap 5s)
    match rx.recv_timeout(Duration::from_secs(5)) {
        Ok(FetchResult::Verbatim(v)) => {
            if let Some(ref lrc) = v {
                if lrc.lines.iter().any(|l| !l.words.is_empty()) {
                    return v.unwrap();
                }
            }
            verbatim_res = Some(v);
        }
        Ok(FetchResult::Global(g)) => {
            global_res = Some(g);
        }
        Err(_) => return SyncedLyrics::default(),
    }

    // Wait for the second track with an appropriate grace window
    let second_timeout = if global_res.as_ref().is_some_and(|g| g.is_some()) {
        wait_for_verbatim
    } else {
        Duration::from_secs(4)
    };
    if let Ok(second) = rx.recv_timeout(second_timeout) {
        match second {
            FetchResult::Global(g) => global_res = Some(g),
            FetchResult::Verbatim(v) => verbatim_res = Some(v),
        }
    }

    let g = global_res.flatten();
    let v = verbatim_res.flatten();

    match (v, g) {
        (Some(vl), Some(gl)) => {
            let v_verbatim = vl.lines.iter().any(|l| !l.words.is_empty());
            let v_bilingual = vl.lines.iter().any(|l| l.translation.is_some());
            // Same-origin rule: when listening to NetEase / Tencent players, prefer the
            // same-ecosystem lyric source (exact audio-version timeline match) over LRCLIB!
            if same_origin_ea
                || v_verbatim
                || (v_bilingual && (has_east_asian || clues.prefer_east_asian_sources()))
            {
                vl
            } else {
                gl
            }
        }
        (Some(vl), None) => vl,
        (None, Some(gl)) => gl,
        (None, None) => SyncedLyrics::default(),
    }
}

fn fetch_east_asian_lyrics(
    clues: &TrackClues,
    duration_sec: f64,
    mut ncm_id: Option<String>,
) -> Option<SyncedLyrics> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_millis(2600)))
        .build()
        .new_agent();

    let ncm_available = detective::source_is_available(SourceId::NetEase);

    // Resolve NetEase ID via public search for local files / Spotify / non-NetEase players
    if ncm_id.is_none() && ncm_available {
        ncm_id = search_netease_song_id(&agent, clues, duration_sec);
    }

    let mut lrc_fallback: Option<SyncedLyrics> = None;

    if let Some(ref id) = ncm_id {
        // Fetch NetEase lyric payload once (prefer local YesPlayMusic fast-path, else public API)
        let ncm_payload = if ncm_available {
            fetch_netease_lyric_payload(&agent, id)
        } else {
            None
        };
        let mut ncm_yrc: Option<SyncedLyrics> = None;

        if let Some(parsed) = ncm_payload {
            let tlyric_raw = parsed.tlyric.and_then(|t| t.lyric);
            if let Some(yrc_raw) = parsed.yrc.and_then(|y| y.lyric) {
                let mut yrc = parse_yrc(&yrc_raw);
                if !yrc.lines.is_empty() {
                    if let Some(ref tr) = tlyric_raw {
                        attach_translations(&mut yrc.lines, tr);
                    }
                    ncm_yrc = Some(yrc);
                }
            }
            if let Some(lrc_raw) = parsed.lrc.and_then(|l| l.lyric) {
                let mut lrc = parse_lrc(&lrc_raw);
                if !lrc.lines.is_empty() {
                    if let Some(ref tr) = tlyric_raw {
                        attach_translations(&mut lrc.lines, tr);
                    }
                    lrc_fallback = Some(lrc);
                }
            }
        }

        // Tier 1 (Verbatim): AMLL community TTML DB (skipped automatically if GitHub Raw is tripped!)
        if detective::source_is_available(SourceId::AmllGithub) {
            let ttml_agent = ureq::Agent::config_builder()
                .timeout_global(Some(Duration::from_millis(1600)))
                .build()
                .new_agent();
            let ttml_url = format!(
                "https://raw.githubusercontent.com/amll-dev/amll-ttml-db/main/ncm-lyrics/{id}.ttml"
            );
            let t0 = Instant::now();
            match ttml_agent
                .get(&ttml_url)
                .header("User-Agent", "PrismatonVisualizer/0.1")
                .call()
            {
                Ok(mut resp) => {
                    detective::record_source_success(SourceId::AmllGithub, t0.elapsed());
                    if let Ok(body) = resp.body_mut().read_to_string() {
                        let mut ttml = parse_ttml(&body);
                        if !ttml.lines.is_empty() {
                            if ttml.lines.iter().all(|l| l.translation.is_none()) {
                                if let Some(ref fb) = lrc_fallback {
                                    inherit_translations(&mut ttml.lines, &fb.lines);
                                }
                            }
                            return Some(ttml);
                        }
                    }
                }
                Err(ureq::Error::StatusCode(404)) => {
                    // 404 means GitHub is reachable, just no TTML entry for this track ID
                    detective::record_source_success(SourceId::AmllGithub, t0.elapsed());
                }
                Err(_) => {
                    detective::record_source_failure(SourceId::AmllGithub);
                }
            }
        }

        // Tier 2 (Verbatim): NetEase YRC word-by-word lyrics
        if let Some(mut yrc) = ncm_yrc {
            if !cfg!(feature = "onnx-align") {
                if let Some(lrc) = &lrc_fallback {
                    super::lite::pair(&mut yrc, lrc);
                }
            }
            return Some(yrc);
        }
    }

    // Tier 3 (Verbatim): Kugou Music KRC syllable-level lyrics (huge CN/JP/ACG/EN verbatim coverage!)
    if detective::source_is_available(SourceId::Kugou) {
        if let Some(mut krc) = fetch_kugou_krc(&agent, clues, duration_sec) {
            if krc.lines.iter().all(|l| l.translation.is_none()) {
                if let Some(ref fb) = lrc_fallback {
                    inherit_translations(&mut krc.lines, &fb.lines);
                }
            }
            return Some(krc);
        }
    }

    // Tier 4 (Line-level + Translation): NetEase LRC cached above
    lrc_fallback
}

fn fetch_lrclib_lyrics(clues: &TrackClues, duration_sec: f64) -> Option<SyncedLyrics> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_millis(3500)))
        .build()
        .new_agent();

    // 1. Public LRCLIB `/api/get` exact match (using cleaned title & primary artist)
    let mut req = agent
        .get("https://lrclib.net/api/get")
        .header("User-Agent", "PrismatonVisualizer/0.1")
        .query("track_name", &clues.clean_title);
    if !clues.primary_artist.is_empty() {
        req = req.query("artist_name", &clues.primary_artist);
    }
    if !clues.clean_album.is_empty() {
        req = req.query("album_name", &clues.clean_album);
    }
    if duration_sec > 1.0 {
        let dur_str = format!("{}", duration_sec.round() as u64);
        req = req.query("duration", &dur_str);
    }

    let t0 = Instant::now();
    match req.call() {
        Ok(mut resp) => {
            detective::record_source_success(SourceId::Lrclib, t0.elapsed());
            if let Ok(body) = resp.body_mut().read_to_string() {
                if let Ok(parsed) = serde_json::from_str::<LrcLibResponse>(&body) {
                    if let Some(raw) = parsed.synced_lyrics {
                        let lrc = parse_lrc(&raw);
                        if !lrc.lines.is_empty() {
                            return Some(lrc);
                        }
                    }
                }
            }
        }
        Err(ureq::Error::StatusCode(404)) => {
            detective::record_source_success(SourceId::Lrclib, t0.elapsed());
        }
        Err(_) => {
            detective::record_source_failure(SourceId::Lrclib);
            return None;
        }
    }

    // 2. Public LRCLIB `/api/search` fuzzy fallback with Detective candidate scoring
    let query_pairs = clues.search_query_pairs();
    for (t, a) in query_pairs.iter().take(2) {
        let search_q = if a.is_empty() {
            t.clone()
        } else {
            format!("{t} {a}")
        };
        let t1 = Instant::now();
        match agent
            .get("https://lrclib.net/api/search")
            .header("User-Agent", "PrismatonVisualizer/0.1")
            .query("q", &search_q)
            .call()
        {
            Ok(mut resp) => {
                detective::record_source_success(SourceId::Lrclib, t1.elapsed());
                if let Ok(body) = resp.body_mut().read_to_string() {
                    if let Ok(results) = serde_json::from_str::<Vec<LrcLibResponse>>(&body) {
                        let mut best: Option<(i32, SyncedLyrics)> = None;
                        for item in results {
                            let Some(raw) = item.synced_lyrics else {
                                continue;
                            };
                            let lrc = parse_lrc(&raw);
                            if lrc.lines.is_empty() {
                                continue;
                            }
                            let sc = detective::score_candidate(
                                clues,
                                &CandidateMeta {
                                    title: &item.track_name,
                                    artist: &item.artist_name,
                                    album: &item.album_name,
                                    duration_sec: item.duration,
                                    target_duration_sec: duration_sec,
                                },
                                false,
                            );
                            if sc >= 20 && best.as_ref().is_none_or(|(bs, _)| sc > *bs) {
                                best = Some((sc, lrc));
                            }
                        }
                        if let Some((_, lrc)) = best {
                            return Some(lrc);
                        }
                    }
                }
            }
            Err(_) => {
                detective::record_source_failure(SourceId::Lrclib);
                return None;
            }
        }
    }

    None
}

fn search_netease_song_id(
    agent: &ureq::Agent,
    clues: &TrackClues,
    duration_sec: f64,
) -> Option<String> {
    let query_pairs = clues.origin_query_pairs();
    for (t, a) in query_pairs.iter().take(2) {
        let query = if a.is_empty() {
            t.clone()
        } else {
            format!("{t} {a}")
        };
        let t0 = Instant::now();
        let Ok(mut resp) = agent
            .get("https://music.163.com/api/search/get/web")
            .header("User-Agent", "Mozilla/5.0")
            .header("Referer", "https://music.163.com/")
            .query("s", &query)
            .query("type", "1")
            .query("limit", "6")
            .call()
        else {
            detective::record_source_failure(SourceId::NetEase);
            return None;
        };
        detective::record_source_success(SourceId::NetEase, t0.elapsed());
        let Ok(body) = resp.body_mut().read_to_string() else {
            continue;
        };
        let Ok(parsed) = serde_json::from_str::<NcmSearchResp>(&body) else {
            continue;
        };
        let Some(songs) = parsed.result.and_then(|r| r.songs) else {
            continue;
        };
        let mut best: Option<(i32, u64)> = None;
        for s in songs {
            let artist_joined = s
                .artists
                .iter()
                .map(|ar| ar.name.as_str())
                .collect::<Vec<_>>()
                .join(" / ");
            let alb = s.album.as_ref().map(|al| al.name.as_str()).unwrap_or("");
            let sc = detective::score_candidate(
                clues,
                &CandidateMeta {
                    title: &s.name,
                    artist: &artist_joined,
                    album: alb,
                    duration_sec: Some(s.duration as f64 / 1000.0),
                    target_duration_sec: duration_sec,
                },
                false,
            );
            if sc >= 18 && best.as_ref().is_none_or(|(bs, _)| sc > *bs) {
                best = Some((sc, s.id));
            }
        }
        if let Some((_, id)) = best {
            return Some(id.to_string());
        }
    }
    None
}

fn fetch_netease_lyric_payload(agent: &ureq::Agent, id: &str) -> Option<YpmLyricResp> {
    // 1. Local YesPlayMusic fast-path (strict 150ms timeout so closed port never stalls)
    let local_agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_millis(150)))
        .build()
        .new_agent();
    let local_url = format!("http://127.0.0.1:27232/api/lyric?id={id}");
    if let Ok(mut resp) = local_agent.get(&local_url).call() {
        if let Ok(body) = resp.body_mut().read_to_string() {
            if let Ok(parsed) = serde_json::from_str::<YpmLyricResp>(&body) {
                return Some(parsed);
            }
        }
    }
    // 2. Public NetEase YRC + LRC + tlyric endpoint
    let pub_url = format!(
        "https://interface3.music.163.com/api/song/lyric?id={id}&lv=1&kv=1&tv=-1&yv=1&ytv=-1"
    );
    let t0 = Instant::now();
    let Ok(mut resp) = agent
        .get(&pub_url)
        .header("User-Agent", "Mozilla/5.0")
        .header("Referer", "https://music.163.com/")
        .call()
    else {
        detective::record_source_failure(SourceId::NetEase);
        return None;
    };
    detective::record_source_success(SourceId::NetEase, t0.elapsed());
    let body = resp.body_mut().read_to_string().ok()?;
    serde_json::from_str::<YpmLyricResp>(&body).ok()
}

fn fetch_kugou_krc(
    agent: &ureq::Agent,
    clues: &TrackClues,
    duration_sec: f64,
) -> Option<SyncedLyrics> {
    let (t, a) = clues.search_query_pairs().into_iter().next()?;
    let keyword = if a.is_empty() {
        t
    } else {
        format!("{a} - {t}")
    };
    let mut req = agent
        .get("https://lyrics.kugou.com/search")
        .header("User-Agent", "Mozilla/5.0")
        .query("ver", "1")
        .query("man", "yes")
        .query("client", "pc")
        .query("keyword", &keyword);
    let dur_ms_str = if duration_sec > 5.0 {
        format!("{}", (duration_sec * 1000.0).round() as u64)
    } else {
        String::new()
    };
    if !dur_ms_str.is_empty() {
        req = req.query("duration", &dur_ms_str);
    }

    let t0 = Instant::now();
    let Ok(mut resp) = req.call() else {
        detective::record_source_failure(SourceId::Kugou);
        return None;
    };
    detective::record_source_success(SourceId::Kugou, t0.elapsed());
    let body = resp.body_mut().read_to_string().ok()?;
    let search: KugouSearchResp = serde_json::from_str(&body).ok()?;
    if search.candidates.is_empty() {
        return None;
    }

    // Score candidates with Detective (artist + title + duration + Kugou confidence)
    let mut scored: Vec<(i32, KugouCandidate)> = search
        .candidates
        .into_iter()
        .map(|cand| {
            let det = detective::score_candidate(
                clues,
                &CandidateMeta {
                    title: &cand.song,
                    artist: &cand.singer,
                    album: "",
                    duration_sec: Some(cand.duration as f64 / 1000.0),
                    target_duration_sec: duration_sec,
                },
                false,
            );
            (det + (cand.score / 5).clamp(0, 12), cand)
        })
        .filter(|(sc, _)| *sc >= 16)
        .collect();
    scored.sort_by_key(|(score, _)| std::cmp::Reverse(*score));

    for (_, cand) in scored.into_iter().take(2) {
        if duration_sec > 5.0 && (cand.duration as f64 / 1000.0 - duration_sec).abs() > 12.0 {
            continue;
        }
        let Ok(mut dl) = agent
            .get("https://lyrics.kugou.com/download")
            .header("User-Agent", "Mozilla/5.0")
            .query("ver", "1")
            .query("client", "pc")
            .query("id", &cand.id)
            .query("accesskey", &cand.accesskey)
            .query("fmt", "krc")
            .query("charset", "utf8")
            .call()
        else {
            continue;
        };
        let Ok(dl_body) = dl.body_mut().read_to_string() else {
            continue;
        };
        let Ok(parsed_dl) = serde_json::from_str::<KugouDownloadResp>(&dl_body) else {
            continue;
        };
        if let Some(b64) = parsed_dl.content {
            if let Some(raw_bytes) = decode_base64(&b64) {
                if let Some(krc) = decode_and_parse_krc(&raw_bytes) {
                    if krc.lines.iter().any(|l| !l.words.is_empty()) {
                        return Some(krc);
                    }
                }
            }
        }
    }
    None
}

/// Decode a Kugou `.krc` payload (either encrypted `krc1` XOR+zlib binary or plain UTF-8 KRC text)
/// into syllable-level `SyncedLyrics` with embedded bilingual translations!
pub fn decode_and_parse_krc(bytes: &[u8]) -> Option<SyncedLyrics> {
    let text = if bytes.len() > 4 && &bytes[..4] == b"krc1" {
        const KRC_KEY: [u8; 16] = [
            64, 71, 97, 119, 94, 50, 116, 71, 81, 54, 49, 45, 206, 210, 110, 105,
        ];
        let xored: Vec<u8> = bytes[4..]
            .iter()
            .enumerate()
            .map(|(i, &b)| b ^ KRC_KEY[i & 15])
            .collect();
        let mut decoder = ZlibDecoder::new(xored.as_slice());
        let mut out = String::new();
        decoder.read_to_string(&mut out).ok()?;
        out
    } else {
        String::from_utf8(bytes.to_vec()).ok()?
    };
    let parsed = parse_krc(&text);
    if parsed.lines.is_empty() {
        None
    } else {
        Some(parsed)
    }
}

/// Parse decoded Kugou KRC text:
/// `[line_start_ms,line_dur_ms]<word_off_ms,word_dur_ms,0>word...`
/// plus optional `[language:<base64 JSON>]` bilingual translation!
pub fn parse_krc(raw: &str) -> SyncedLyrics {
    let mut offset_sec = 0.0_f64;
    let mut translations: Vec<String> = Vec::new();
    let mut lines: Vec<LyricLine> = Vec::new();
    let mut krc_line_idx = 0usize;

    for line in raw.lines() {
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if trimmed.is_empty() || !trimmed.starts_with('[') {
            continue;
        }
        let Some(end_b) = trimmed.find(']') else {
            continue;
        };
        let header = &trimmed[1..end_b];

        if let Some(off_s) = header
            .strip_prefix("offset:")
            .or_else(|| header.strip_prefix("OFFSET:"))
        {
            if let Ok(ms) = off_s.trim().parse::<f64>() {
                offset_sec = ms / 1000.0;
            }
            continue;
        }
        if let Some(lang_b64) = header.strip_prefix("language:") {
            if let Some(bytes) = decode_base64(lang_b64.trim()) {
                if let Ok(lang_str) = String::from_utf8(bytes) {
                    if let Ok(lang_json) = serde_json::from_str::<KrcLanguageJson>(&lang_str) {
                        if let Some(tr_entry) = lang_json.content.into_iter().find(|e| e.kind == 1)
                        {
                            translations = tr_entry
                                .lyric_content
                                .into_iter()
                                .map(|parts| parts.join("").trim().to_string())
                                .collect();
                        }
                    }
                }
            }
            continue;
        }

        let Some((start_s, dur_s)) = header.split_once(',') else {
            continue;
        };
        let (Ok(start_ms), Ok(dur_ms)) =
            (start_s.trim().parse::<f64>(), dur_s.trim().parse::<f64>())
        else {
            continue;
        };

        let my_idx = krc_line_idx;
        krc_line_idx += 1;

        let mut rest = &trimmed[end_b + 1..];
        let mut words = Vec::new();
        let mut full_text = String::new();

        while let Some(open_a) = rest.find('<') {
            let after_open = &rest[open_a + 1..];
            let Some(close_a) = after_open.find('>') else {
                break;
            };
            let meta = &after_open[..close_a];
            let after_meta = &after_open[close_a + 1..];
            let next_open = after_meta.find('<').unwrap_or(after_meta.len());
            let word_text = &after_meta[..next_open];
            rest = &after_meta[next_open..];

            let mut parts = meta.split(',');
            if let (Some(ws), Some(wd)) = (parts.next(), parts.next()) {
                if let (Ok(w_off_ms), Ok(w_dur_ms)) =
                    (ws.trim().parse::<f64>(), wd.trim().parse::<f64>())
                {
                    if !word_text.is_empty() {
                        full_text.push_str(word_text);
                        let w_start = (start_ms + w_off_ms) / 1000.0 + offset_sec;
                        let w_end =
                            (start_ms + w_off_ms + w_dur_ms.max(40.0)) / 1000.0 + offset_sec;
                        words.push(LyricWord {
                            start_sec: w_start.max(0.0),
                            end_sec: w_end.max(w_start + 0.04),
                            text: word_text.to_string(),
                        });
                    }
                }
            }
        }

        let clean = full_text.trim().to_string();
        if clean.is_empty() || is_credit_metadata_line(&clean) {
            continue;
        }
        // Skip opening `"Artist - Title"` banner line at t < 1.2s when it contains ` - `
        if start_ms < 1200.0 && clean.contains(" - ") && lines.is_empty() {
            continue;
        }

        let translation = translations
            .get(my_idx)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && *s != clean)
            .map(|s| s.to_string());

        let t0 = (start_ms / 1000.0 + offset_sec).max(0.0);
        let t1 = ((start_ms + dur_ms.max(400.0)) / 1000.0 + offset_sec).max(t0 + 0.4);
        lines.push(LyricLine {
            time_sec: t0,
            end_sec: t1,
            text: clean,
            words,
            translation,
        });
    }

    lines.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
    SyncedLyrics {
        lines,
        ..Default::default()
    }
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return None,
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    Some(out)
}

/// Parse NetEase YRC verbatim format: `[line_start_ms,line_dur_ms](word_start_ms,word_dur_ms,0)word...`
pub fn parse_yrc(raw: &str) -> SyncedLyrics {
    let mut lines = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if !trimmed.starts_with('[') {
            continue;
        }
        let Some(end_b) = trimmed.find(']') else {
            continue;
        };
        let header = &trimmed[1..end_b];
        let Some((start_s, dur_s)) = header.split_once(',') else {
            continue;
        };
        let (Ok(start_ms), Ok(dur_ms)) =
            (start_s.trim().parse::<f64>(), dur_s.trim().parse::<f64>())
        else {
            continue;
        };

        let mut rest = &trimmed[end_b + 1..];
        let mut words = Vec::new();
        let mut full_text = String::new();

        while let Some(open_p) = rest.find('(') {
            let after_open = &rest[open_p + 1..];
            let Some(close_p) = after_open.find(')') else {
                break;
            };
            let meta = &after_open[..close_p];
            let after_meta = &after_open[close_p + 1..];
            let next_open = after_meta.find('(').unwrap_or(after_meta.len());
            let word_text = &after_meta[..next_open];
            rest = &after_meta[next_open..];

            let mut parts = meta.split(',');
            if let (Some(ws), Some(wd)) = (parts.next(), parts.next()) {
                if let (Ok(w_start_ms), Ok(w_dur_ms)) =
                    (ws.trim().parse::<f64>(), wd.trim().parse::<f64>())
                {
                    if !word_text.is_empty() {
                        full_text.push_str(word_text);
                        words.push(LyricWord {
                            start_sec: w_start_ms / 1000.0,
                            end_sec: (w_start_ms + w_dur_ms.max(40.0)) / 1000.0,
                            text: word_text.to_string(),
                        });
                    }
                }
            }
        }

        let clean = full_text.trim();
        if clean.is_empty() || is_credit_metadata_line(clean) {
            continue;
        }
        let time_sec = start_ms / 1000.0;
        let end_sec = (start_ms + dur_ms.max(300.0)) / 1000.0;
        lines.push(LyricLine {
            time_sec,
            end_sec,
            text: clean.to_string(),
            words,
            translation: None,
        });
    }

    lines.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
    SyncedLyrics {
        lines,
        ..Default::default()
    }
}

/// Read common Apple Music and AMLL paragraph, word and translation cues.
/// Playback accepts incomplete fragments. The editor verifies XML structure separately.
pub fn parse_ttml(raw: &str) -> SyncedLyrics {
    let mut lines = Vec::new();
    let mut cursor = raw;

    while let Some(p_start) = cursor.find("<p ") {
        let from_p = &cursor[p_start..];
        let Some(tag_end) = from_p.find('>') else {
            break;
        };
        let open_tag = &from_p[..tag_end];
        let body_start = &from_p[tag_end + 1..];
        let Some(p_close) = body_start.find("</p>") else {
            break;
        };
        let inner = &body_start[..p_close];
        cursor = &body_start[p_close + 4..];

        let Some(line_begin) = extract_xml_attr(open_tag, "begin").and_then(parse_ttml_time) else {
            continue;
        };
        let line_end = extract_xml_attr(open_tag, "end")
            .and_then(parse_ttml_time)
            .unwrap_or(line_begin + 3.0);

        let mut words: Vec<LyricWord> = Vec::new();
        let mut main_text = String::new();
        let mut translation: Option<String> = None;

        if inner.contains("<span") {
            let mut s_cur = inner;
            while let Some(sp_start) = s_cur.find("<span") {
                // The primary text may be plain character data followed by
                // a translation span, or spaces between timed words.
                let between = decode_xml_entities(&s_cur[..sp_start]);
                if !between.is_empty() && (!words.is_empty() || !between.trim().is_empty()) {
                    if let Some(last_w) = words.last_mut() {
                        last_w.text.push_str(&between);
                    }
                    main_text.push_str(&between);
                }

                let from_sp = &s_cur[sp_start..];
                let Some(sp_tag_end) = from_sp.find('>') else {
                    break;
                };
                let sp_open = &from_sp[..sp_tag_end];
                let sp_body = &from_sp[sp_tag_end + 1..];
                let Some(sp_close) = sp_body.find("</span>") else {
                    break;
                };
                let sp_text = decode_xml_entities(&sp_body[..sp_close]);
                s_cur = &sp_body[sp_close + 7..];

                if sp_open.contains("x-translation") {
                    let tr = sp_text.trim();
                    if !tr.is_empty() {
                        translation = Some(tr.to_string());
                    }
                } else if sp_open.contains("x-roman") || sp_open.contains("x-bg") {
                    // Skip romanization / nested bg spans for clean primary display
                } else if let Some(wb) =
                    extract_xml_attr(sp_open, "begin").and_then(parse_ttml_time)
                {
                    let we = extract_xml_attr(sp_open, "end")
                        .and_then(parse_ttml_time)
                        .unwrap_or(wb + 0.25);
                    if !sp_text.is_empty() {
                        main_text.push_str(&sp_text);
                        words.push(LyricWord {
                            start_sec: wb,
                            end_sec: we.max(wb + 0.04),
                            text: sp_text,
                        });
                    }
                } else if !sp_open.contains("begin=") && words.is_empty() {
                    // A translation alongside an untimed primary span is a line cue.
                    main_text.push_str(&sp_text);
                }
            }
            if !s_cur.trim().is_empty() && !s_cur.contains('<') {
                main_text.push_str(&decode_xml_entities(s_cur));
            }
        } else {
            main_text = decode_xml_entities(inner);
        }

        let clean = main_text.trim();
        if clean.is_empty() || is_credit_metadata_line(clean) {
            continue;
        }
        lines.push(LyricLine {
            time_sec: line_begin,
            end_sec: line_end.max(line_begin + 0.3),
            text: clean.to_string(),
            words,
            translation,
        });
    }

    lines.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
    SyncedLyrics {
        lines,
        ..Default::default()
    }
}

/// Parse LRC line timestamps, offsets and repeated cues. Inline Enhanced-LRC
/// timestamps are stripped from the text without assigning word times.
pub fn parse_lrc(raw: &str) -> SyncedLyrics {
    let mut raw_lines: Vec<LyricLine> = Vec::new();
    let mut end_markers: Vec<f64> = Vec::new();
    let mut offset_sec = 0.0_f64;

    for line in raw.lines() {
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if trimmed.is_empty() || trimmed.starts_with('{') {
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
        if text.is_empty() {
            // Explicit empty-line timestamp (e.g. `[00:53.39]`) marks exact vocal phrase end!
            for t in timestamps {
                end_markers.push((t + offset_sec).max(0.0));
            }
            continue;
        }
        if is_credit_metadata_line(text) {
            continue;
        }

        for t in timestamps {
            let ts = (t + offset_sec).max(0.0);
            raw_lines.push(LyricLine {
                time_sec: ts,
                end_sec: ts + 6.0,
                text: text.to_string(),
                words: Vec::new(),
                translation: None,
            });
        }
    }

    raw_lines.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
    end_markers.sort_by(|a, b| a.total_cmp(b));

    // Deduplicate identical-timestamp entries
    let mut lines: Vec<LyricLine> = Vec::with_capacity(raw_lines.len());
    for item in raw_lines {
        if let Some(prev) = lines.last_mut() {
            if (item.time_sec - prev.time_sec).abs() < 0.05 {
                if prev.text != item.text && prev.text.len() < 4 && item.text.len() >= 4 {
                    prev.text = item.text;
                }
                continue;
            }
        }
        lines.push(item);
    }

    // Compute song-empirical singing pace (median seconds per sung unit across normal lines)
    // excluding all punctuation so unmarked interludes (`gap > 11.5s`) estimate exact sung duration!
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
    let is_kana = |c: char| -> bool { ('\u{3040}'..='\u{30FF}').contains(&c) || c == 'ー' };
    let is_kanji = |c: char| -> bool { ('\u{4E00}'..='\u{9FFF}').contains(&c) || c == '々' };
    let effective_units = |s: &str| -> f64 {
        let chars: Vec<char> = s.chars().collect();
        let mut units = 0.0_f64;
        let mut i = 0;
        while i < chars.len() {
            let ch = chars[i];
            // If a Kanji run is immediately followed by `(kana)` / `（kana）` furigana ruby,
            // count only the true ruby length instead of double-counting Kanji + ruby!
            if matches!(ch, '(' | '（') && i > 0 && is_kanji(chars[i - 1]) {
                let close = if ch == '(' { ')' } else { '）' };
                if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == close) {
                    let inner = &chars[i + 1..i + 1 + rel_end];
                    if !inner.is_empty() && inner.iter().all(|&c| is_kana(c)) {
                        i = i + 2 + rel_end;
                        continue;
                    }
                }
            }
            if ch.is_whitespace() {
                units += 1.5;
            } else if is_punct(ch) {
                // Punctuation is visual only — never counted into singing pace or duration!
            } else if ch.is_ascii_alphanumeric() {
                units += 0.45;
            } else {
                units += 1.0;
            }
            i += 1;
        }
        units.max(2.0)
    };
    let mut paces: Vec<f64> = Vec::new();
    for i in 0..lines.len().saturating_sub(1) {
        let gap = lines[i + 1].time_sec - lines[i].time_sec;
        if (1.2..=11.0).contains(&gap) {
            paces.push(gap / effective_units(&lines[i].text));
        }
    }
    paces.sort_by(|a, b| a.total_cmp(b));
    let median_pace = if paces.len() >= 3 {
        paces[paces.len() / 2].clamp(0.24, 0.95)
    } else {
        0.48
    };

    // Compute accurate line `end_sec`:
    // 1. Honor explicit empty-line end markers between this line and the next (exact interlude boundary!)
    // 2. For normal lines (`gap <= 11.5s`), use the full span until the next line.
    // 3. For unmarked interludes / outro (`gap > 11.5s`), estimate sung duration from this song's own pace
    //    so the sweep finishes with the singer and the 3-dot interlude wave enters right on cue!
    for i in 0..lines.len() {
        let t0 = lines[i].time_sec;
        let next_t = lines.get(i + 1).map(|l| l.time_sec).unwrap_or(t0 + 18.0);
        let explicit_end = end_markers
            .iter()
            .copied()
            .find(|&m| m > t0 + 0.4 && m < next_t - 0.1);
        lines[i].end_sec = match explicit_end {
            Some(m) => m,
            None => {
                let gap = next_t - t0;
                if gap <= 11.5 {
                    (next_t - 0.08).max(t0 + 0.4)
                } else {
                    let est_dur =
                        (effective_units(&lines[i].text) * median_pace * 1.12).clamp(3.2, 11.5);
                    (t0 + est_dur).min(next_t - 0.08)
                }
            }
        };
    }

    SyncedLyrics {
        lines,
        ..Default::default()
    }
}

/// Attach bilingual translations from an LRC `tlyric` string with robust median-offset calibration
/// and 1-to-1 monotonic timestamp matching (handles YRC/TTML/LRC drift without missing or duplicate lines).
pub fn attach_translations(main_lines: &mut [LyricLine], tlyric_raw: &str) {
    let trans = parse_lrc(tlyric_raw);
    inherit_translations(main_lines, &trans.lines);
}

fn inherit_translations(main_lines: &mut [LyricLine], source_lines: &[LyricLine]) {
    if main_lines.is_empty() || source_lines.is_empty() {
        return;
    }

    // 1. Estimate global timestamp offset between source_lines and main_lines (robust median within ±2.5s)
    let mut diffs = Vec::new();
    for line in main_lines.iter() {
        let mut best_abs = 2.5_f64;
        let mut best_signed = None;
        for src in source_lines {
            let tr_text = src
                .translation
                .as_deref()
                .unwrap_or(src.text.as_str())
                .trim();
            if tr_text.is_empty() || tr_text == line.text {
                continue;
            }
            let d = src.time_sec - line.time_sec;
            if d.abs() < best_abs {
                best_abs = d.abs();
                best_signed = Some(d);
            }
        }
        if let Some(d) = best_signed {
            diffs.push(d);
        }
    }
    let global_offset = if diffs.len() >= 3 {
        diffs.sort_by(|a, b| a.total_cmp(b));
        diffs[diffs.len() / 2]
    } else {
        0.0
    };

    // 2. Monotonic 1-to-1 closest-timestamp match with generous ±1.35s tolerance around global_offset
    let mut used = vec![false; source_lines.len()];
    let mut search_from = 0usize;
    for line in main_lines.iter_mut() {
        let target_t = line.time_sec + global_offset;
        let mut best_diff = 1.35_f64;
        let mut best_idx: Option<usize> = None;

        // Allow slight look-back (2 entries) in case two lines share near-identical timestamps
        let start = search_from.saturating_sub(2);
        for (idx, src) in source_lines.iter().enumerate().skip(start) {
            if used[idx] {
                continue;
            }
            let tr_text = src
                .translation
                .as_deref()
                .unwrap_or(src.text.as_str())
                .trim();
            if tr_text.is_empty() || tr_text == line.text {
                continue;
            }
            let d = (src.time_sec - target_t).abs();
            if d < best_diff {
                best_diff = d;
                best_idx = Some(idx);
            } else if src.time_sec > target_t + 1.5 {
                break;
            }
        }

        if let Some(idx) = best_idx {
            used[idx] = true;
            search_from = idx + 1;
            let tr_text = source_lines[idx]
                .translation
                .as_deref()
                .unwrap_or(source_lines[idx].text.as_str())
                .trim();
            line.translation = Some(tr_text.to_string());
        }
    }
}

fn extract_xml_attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let needle = format!("{name}=\"");
    let start = tag.find(&needle)? + needle.len();
    let rest = &tag[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn parse_ttml_time(s: &str) -> Option<f64> {
    let trimmed = s.trim();
    if let Some(sec_s) = trimmed.strip_suffix('s') {
        return sec_s.parse::<f64>().ok();
    }
    parse_lrc_timestamp(trimmed)
}

fn decode_xml_entities(s: &str) -> String {
    // Decode once so e.g. `&amp;lt;` remains the literal text `&lt;`.
    quick_xml::escape::unescape(s)
        .unwrap_or_else(|_| s.into())
        .into_owned()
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

fn is_credit_metadata_line(text: &str) -> bool {
    let prefixes = [
        "作词 :",
        "作词:",
        "作词：",
        "作曲 :",
        "作曲:",
        "作曲：",
        "编曲 :",
        "编曲:",
        "编曲：",
        "制作人 :",
        "制作人:",
        "混音 :",
        "混音:",
        "母带 :",
        "母带:",
        "词：",
        "曲：",
    ];
    prefixes.iter().any(|p| text.starts_with(p))
}

fn is_stage_credit(text: &str) -> bool {
    let Some((role, name)) = text.split_once([':', '：']) else {
        return false;
    };
    if name.trim().is_empty() {
        return false;
    }
    let role = role.trim();
    matches!(
        role,
        "作词"
            | "作詞"
            | "作曲"
            | "编曲"
            | "編曲"
            | "演唱"
            | "制作人"
            | "製作人"
            | "混音"
            | "母带"
            | "母帶"
    ) || [
        "Arranger",
        "Arrangement",
        "Composer",
        "Lyricist",
        "Lyrics",
        "Lyrics by",
        "Vocal",
        "Vocals",
        "Producer",
        "Mixing",
        "Mastering",
    ]
    .iter()
    .any(|credit| role.eq_ignore_ascii_case(credit))
}

fn is_only_instrumental_notice(lines: &[LyricLine]) -> bool {
    !lines.is_empty()
        && lines.iter().all(|line| {
            let text = line.text.trim().trim_end_matches(['。', '！', '.', '!']);
            text.eq_ignore_ascii_case("(Instrumental)")
                || text.eq_ignore_ascii_case("[Instrumental]")
                || text
                    .split_once([',', '，'])
                    .is_some_and(|(kind, invitation)| {
                        matches!(
                            (kind.trim(), invitation.trim()),
                            ("纯音乐", "请欣赏") | ("純音樂", "請欣賞")
                        )
                    })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_lines_trim_only_edge_credits() {
        let lyrics = parse_lrc(
            "[00:01]Arranger： Maurits\n\
             [00:02]vOcAlS : XXX\n\
             [00:03]作詞　： 林\n\
             [00:12]Listen: the tide is turning\n\
             [00:14]Vocals: XXX\n\
             [00:16]Still singing\n\
             [00:18]混音：林",
        );
        let lines = lyrics.stage_lines();
        assert_eq!(lyrics.lines.len(), 7);
        assert_eq!(lines.len(), 3);
        assert!(std::ptr::eq(&lines[0], &lyrics.lines[3]));
        assert_eq!(lines[0].time_sec, 12.0);
        assert_eq!(lines[1].text, "Vocals: XXX");
        assert_eq!(lines[2].text, "Still singing");
    }

    #[test]
    fn stage_lines_distinguish_instrumental_notice_from_missing_lyrics() {
        let instrumental =
            parse_lrc("[00:01]Arranger: Maurits\n[00:02]纯音乐，请欣赏\n[00:03]純音樂, 請欣賞。");
        assert!(instrumental.is_instrumental_notice());
        assert!(instrumental.stage_lines().is_empty());

        let credits = parse_lrc("[00:01]Arranger: Maurits");
        assert!(!credits.is_instrumental_notice());
        assert!(credits.stage_lines().is_empty());
        assert!(!SyncedLyrics::default().is_instrumental_notice());

        let lyric = parse_lrc("[00:01]纯音乐，请欣赏\n[00:02]Hear me sing");
        assert!(!lyric.is_instrumental_notice());
        assert_eq!(lyric.stage_lines().len(), 2);
    }

    #[test]
    fn active_phrase_preserves_index_and_uses_the_silence_before_each_line() {
        let mut lyrics = parse_lrc(
            "[00:01]Arranger: Maurits\n[00:03]Hold this note\n[00:16]Hear me sing\n[00:20]Vocals: XXX",
        );
        lyrics.lines[1].end_sec = 13.0;
        lyrics.lines[2].end_sec = 23.0;

        assert_eq!(lyrics.active_phrase_at(2.0), None);
        assert_eq!(lyrics.active_phrase_at(12.0), Some((1, 0.0)));
        assert_eq!(lyrics.active_phrase_at(14.0), None);
        assert_eq!(lyrics.active_phrase_at(16.0), Some((2, 3.0)));
        assert_eq!(lyrics.active_phrase_at(21.0), Some((2, 3.0)));
        assert_eq!(lyrics.active_phrase_at(24.0), None);
        assert_eq!(lyrics.active_index_at(24.0), Some(3));
    }

    #[test]
    fn active_phrase_ignores_instrumental_notices_and_unusable_gaps() {
        let instrumental = parse_lrc("[00:01]纯音乐，请欣赏");
        assert_eq!(instrumental.active_phrase_at(2.0), None);

        let mut lyrics = parse_lrc("[00:01]Hold this note\n[00:10]Hear me sing");
        lyrics.lines[0].end_sec = 12.0;
        assert_eq!(lyrics.active_phrase_at(11.0), Some((1, 0.0)));

        lyrics.lines[0].end_sec = 0.0;
        lyrics.lines[1].end_sec = f64::INFINITY;
        assert_eq!(lyrics.active_phrase_at(11.0), Some((1, 0.0)));
        assert_eq!(lyrics.active_phrase_at(17.0), None);
        assert_eq!(lyrics.active_phrase_at(f64::INFINITY), None);
    }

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

    #[test]
    fn test_parse_yrc_and_bilingual_translation() {
        let yrc_raw = "[12000,2500](12000,600,0)夜(12600,700,0)空(13300,1200,0)へ";
        let tlyric = "[00:12.05]飞向夜空";
        let mut lrc = parse_yrc(yrc_raw);
        attach_translations(&mut lrc.lines, tlyric);

        assert_eq!(lrc.lines.len(), 1);
        assert_eq!(lrc.lines[0].text, "夜空へ");
        assert_eq!(lrc.lines[0].words.len(), 3);
        assert!((lrc.lines[0].words[1].start_sec - 12.6).abs() < 1e-3);
        assert_eq!(lrc.lines[0].translation.as_deref(), Some("飞向夜空"));
    }

    #[test]
    fn test_parse_amll_ttml() {
        let ttml = r#"
<tt><body><div>
<p begin="00:08.500" end="00:12.000"><span begin="00:08.500" end="00:09.200">Fly</span> <span begin="00:09.300" end="00:11.000">high</span><span ttm:role="x-translation">高飞</span></p>
</div></body></tt>
"#;
        let parsed = parse_ttml(ttml);
        assert_eq!(parsed.lines.len(), 1);
        assert_eq!(parsed.lines[0].text, "Fly high");
        assert_eq!(parsed.lines[0].words.len(), 2);
        assert_eq!(parsed.lines[0].translation.as_deref(), Some("高飞"));
    }

    #[test]
    fn test_parse_krc_verbatim_and_translation() {
        // Base64 of `{"content":[{"type":1,"lyricContent":[["Like sinking"]]}]}`
        let sample = "\
[id:$00000000]
[language:eyJjb250ZW50IjpbeyJ0eXBlIjoxLCJseXJpY0NvbnRlbnQiOltbIkxpa2Ugc2lua2luZyJdXX1dfQ==]
[1671,1767]<0,469,0>沈<469,365,0>む<834,355,0>よ<1189,264,0>う<1453,314,0>に
";
        let krc = parse_krc(sample);
        assert_eq!(krc.lines.len(), 1);
        assert_eq!(krc.lines[0].text, "沈むように");
        assert_eq!(krc.lines[0].words.len(), 5);
        assert!((krc.lines[0].words[0].start_sec - 1.671).abs() < 0.002);
        assert!((krc.lines[0].words[1].start_sec - 2.140).abs() < 0.002);
        assert_eq!(krc.lines[0].translation.as_deref(), Some("Like sinking"));
    }
}
