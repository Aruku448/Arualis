//! Context, Track & Source Detective Engine for Arualis.
//!
//! Zero-permission, privacy-preserving local inference that combines:
//! 1. **Environment Detective**: system timezone offset / IANA zone + OS locale + active player
//!    fingerprint to infer default regional catalog priority (without any location permission).
//! 2. **Source Health Board**: passive per-source EWMA latency & circuit breaker that adapts
//!    automatically to real network reachability (direct vs VPN / overseas vs mainland).
//! 3. **Track & Artist Detective**: dirty-title cleaning (Bilibili / YouTube / browsers),
//!    local directory-path inference (`.../Artist/Album/Track.flac`), instrumental detection,
//!    multi-artist tokenization, and multi-dimensional candidate scoring to eliminate
//!    wrong-artist cover/lyric mismatches.
//! 4. **Album & Track Cover LRU Cache**: instant zero-network artwork reuse across tracks in
//!    the same album or repeated plays.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::color_extract::CoverAtmosphere;

// ---------------------------------------------------------------------------
// 1. Environment Detective (Timezone + Locale + Player Fingerprint)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionProfile {
    MainlandChina,
    GreaterChina,
    Japan,
    Korea,
    Global,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayerEcosystem {
    NetEase,
    Tencent,
    AppleMusic,
    GlobalStreaming,
    VideoOrBrowser,
    LocalFile,
    Generic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptHint {
    Japanese,
    Korean,
    Chinese,
    Latin,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct EnvironmentContext {
    pub utc_offset_min: Option<i32>,
    pub tz_name: String,
    pub locale: String,
    pub region: RegionProfile,
}

/// Detect the current OS timezone + locale locally (zero network, zero permissions).
pub fn detect_environment() -> EnvironmentContext {
    #[cfg(target_os = "android")]
    {
        let (off, tz, loc) = crate::android_bridge::locale_env();
        let region = infer_region(off, &tz, &loc);
        return EnvironmentContext {
            utc_offset_min: off,
            tz_name: tz,
            locale: loc,
            region,
        };
    }

    #[cfg(not(target_os = "android"))]
    {
        static CACHED: OnceLock<EnvironmentContext> = OnceLock::new();
        CACHED
            .get_or_init(|| {
                let (utc_offset_min, tz_name) = detect_desktop_timezone();
                let locale = detect_desktop_locale();
                let region = infer_region(utc_offset_min, &tz_name, &locale);
                log::info!(
                    "Detective env: tz='{}' (utc_min={:?}), locale='{}' -> {:?}",
                    tz_name,
                    utc_offset_min,
                    locale,
                    region
                );
                EnvironmentContext {
                    utc_offset_min,
                    tz_name,
                    locale,
                    region,
                }
            })
            .clone()
    }
}

/// Pure inference rule combining UTC offset, IANA timezone name, and OS locale tag.
pub fn infer_region(utc_offset_min: Option<i32>, tz_name: &str, locale: &str) -> RegionProfile {
    let tz = tz_name.to_ascii_lowercase();
    let loc = locale.to_ascii_lowercase().replace('_', "-");

    // 1. Explicit IANA timezone match (strongest geographic clock clue)
    if tz.contains("shanghai")
        || tz.contains("chongqing")
        || tz.contains("harbin")
        || tz.contains("urumqi")
        || tz.contains("prc")
    {
        return RegionProfile::MainlandChina;
    }
    if tz.contains("taipei") || tz.contains("hong_kong") || tz.contains("macau") {
        return RegionProfile::GreaterChina;
    }
    if tz.contains("tokyo") || tz.contains("osaka") || tz == "japan" {
        return RegionProfile::Japan;
    }
    if tz.contains("seoul") || tz.contains("pyongyang") {
        return RegionProfile::Korea;
    }

    // 2. UTC offset + locale cross-check (works on Windows & systems without IANA zoneinfo)
    if let Some(off) = utc_offset_min {
        if off == 480 {
            // UTC+8 is shared by CN / TW / HK / SG / MY / Perth -> disambiguate with locale
            if loc.starts_with("zh-tw")
                || loc.starts_with("zh-hk")
                || loc.starts_with("zh-mo")
                || loc.contains("hant")
            {
                return RegionProfile::GreaterChina;
            }
            if loc.starts_with("zh-cn") || loc.starts_with("zh-hans") || loc == "zh" {
                return RegionProfile::MainlandChina;
            }
            return RegionProfile::Global;
        }
        if off == 540 {
            // UTC+9: Japan vs Korea
            if loc.starts_with("ko") {
                return RegionProfile::Korea;
            }
            if loc.starts_with("ja") {
                return RegionProfile::Japan;
            }
            // Default UTC+9 with non-local language still leans JP catalog for CJK/anime
            return RegionProfile::Japan;
        }
        // Explicitly outside East Asia timezones -> stay Global even if user locale is zh-CN
        if !(-60..=660).contains(&off) || off < 360 {
            return RegionProfile::Global;
        }
    }

    // 3. Fallback to locale only when timezone is unavailable
    if loc.starts_with("zh-cn") || loc.starts_with("zh-hans") {
        RegionProfile::MainlandChina
    } else if loc.starts_with("zh-tw") || loc.starts_with("zh-hk") || loc.contains("hant") {
        RegionProfile::GreaterChina
    } else if loc.starts_with("ja") {
        RegionProfile::Japan
    } else if loc.starts_with("ko") {
        RegionProfile::Korea
    } else {
        RegionProfile::Global
    }
}

#[cfg(target_os = "linux")]
fn detect_desktop_timezone() -> (Option<i32>, String) {
    let tz_name = std::env::var("TZ")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::fs::read_link("/etc/localtime").ok().and_then(|p| {
                let s = p.to_string_lossy().to_string();
                s.split("zoneinfo/").nth(1).map(|z| z.to_string())
            })
        })
        .or_else(|| {
            std::fs::read_to_string("/etc/timezone")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_default();

    let offset = infer_offset_from_iana(&tz_name);
    (offset, tz_name)
}

#[cfg(target_os = "windows")]
fn detect_desktop_timezone() -> (Option<i32>, String) {
    use windows::Win32::System::Time::{GetTimeZoneInformation, TIME_ZONE_INFORMATION};
    let mut tzi = TIME_ZONE_INFORMATION::default();
    let _ = unsafe { GetTimeZoneInformation(&mut tzi) };
    // Windows `Bias` is UTC = local + Bias, so UTC offset = -Bias (minutes)
    let utc_offset_min = Some(-tzi.Bias);
    let end = tzi
        .StandardName
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(tzi.StandardName.len());
    let tz_name = String::from_utf16_lossy(&tzi.StandardName[..end]);
    (utc_offset_min, tz_name)
}

#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "android")))]
fn detect_desktop_timezone() -> (Option<i32>, String) {
    let tz = std::env::var("TZ").unwrap_or_default();
    (infer_offset_from_iana(&tz), tz)
}

#[cfg(not(target_os = "android"))]
fn detect_desktop_locale() -> String {
    #[cfg(target_os = "windows")]
    {
        use windows::Win32::Globalization::GetUserDefaultLocaleName;
        let mut buf = [0u16; 85];
        let len = unsafe { GetUserDefaultLocaleName(&mut buf) };
        if len > 1 {
            return String::from_utf16_lossy(&buf[..(len as usize - 1)]);
        }
    }
    for key in ["LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"] {
        if let Ok(v) = std::env::var(key) {
            let clean = v.split('.').next().unwrap_or("").trim();
            if !clean.is_empty() && clean != "C" && clean != "POSIX" {
                return clean.to_string();
            }
        }
    }
    String::new()
}

#[cfg(not(any(target_os = "windows", target_os = "android")))]
fn infer_offset_from_iana(tz_name: &str) -> Option<i32> {
    let t = tz_name.to_ascii_lowercase();
    if t.contains("shanghai")
        || t.contains("chongqing")
        || t.contains("harbin")
        || t.contains("urumqi")
        || t.contains("taipei")
        || t.contains("hong_kong")
        || t.contains("macau")
        || t.contains("singapore")
        || t.contains("kuala_lumpur")
        || t.contains("perth")
    {
        Some(480)
    } else if t.contains("tokyo") || t.contains("seoul") || t.contains("osaka") {
        Some(540)
    } else if t.starts_with("america/") {
        Some(-300)
    } else if t.starts_with("europe/") {
        Some(60)
    } else {
        None
    }
}

pub fn classify_player(player_name: &str, is_local: bool) -> PlayerEcosystem {
    if is_local {
        return PlayerEcosystem::LocalFile;
    }
    let p = player_name.to_ascii_lowercase();
    if p.contains("yesplay")
        || p.contains("netease")
        || p.contains("cloudmusic")
        || p.contains("163")
        || p.contains("网易")
    {
        PlayerEcosystem::NetEase
    } else if p.contains("qqmusic")
        || p.contains("qq音乐")
        || p.contains("tencent")
        || p.contains("kugou")
        || p.contains("酷狗")
        || p.contains("kuwo")
        || p.contains("酷我")
    {
        PlayerEcosystem::Tencent
    } else if p.contains("apple") || p.contains("itunes") {
        PlayerEcosystem::AppleMusic
    } else if p.contains("spotify")
        || p.contains("tidal")
        || p.contains("qobuz")
        || p.contains("deezer")
        || p.contains("youtube music")
        || p.contains("ytmusic")
    {
        PlayerEcosystem::GlobalStreaming
    } else if p.contains("bilibili")
        || p.contains("chrome")
        || p.contains("chromium")
        || p.contains("firefox")
        || p.contains("edge")
        || p.contains("safari")
        || p.contains("youtube")
        || p.contains("mpv")
        || p.contains("vlc")
    {
        PlayerEcosystem::VideoOrBrowser
    } else {
        PlayerEcosystem::Generic
    }
}

// ---------------------------------------------------------------------------
// 2. Passive Source Health Board (EWMA Latency + Circuit Breaker)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceId {
    Lrclib = 0,
    AmllGithub = 1,
    NetEase = 2,
    Kugou = 3,
    Itunes = 4,
    Deezer = 5,
}

const SOURCE_COUNT: usize = 6;
const CIRCUIT_FAILURE_THRESHOLD: u32 = 3;
const CIRCUIT_COOLDOWN_SECS: u64 = 180;

#[derive(Debug, Clone, Copy)]
struct SourceStats {
    ewma_ms: f32,
    consecutive_failures: u32,
    cooldown_until: Option<Instant>,
}

impl Default for SourceStats {
    fn default() -> Self {
        Self {
            ewma_ms: 450.0,
            consecutive_failures: 0,
            cooldown_until: None,
        }
    }
}

static SOURCE_HEALTH: OnceLock<Mutex<[SourceStats; SOURCE_COUNT]>> = OnceLock::new();

fn health_table() -> &'static Mutex<[SourceStats; SOURCE_COUNT]> {
    SOURCE_HEALTH.get_or_init(|| Mutex::new([SourceStats::default(); SOURCE_COUNT]))
}

pub fn source_is_available(src: SourceId) -> bool {
    let guard = health_table().lock().unwrap_or_else(|e| e.into_inner());
    match guard[src as usize].cooldown_until {
        Some(until) => Instant::now() >= until,
        None => true,
    }
}

pub fn record_source_success(src: SourceId, elapsed: Duration) {
    let ms = (elapsed.as_millis() as f32).clamp(10.0, 10_000.0);
    let mut guard = health_table().lock().unwrap_or_else(|e| e.into_inner());
    let s = &mut guard[src as usize];
    s.ewma_ms = s.ewma_ms * 0.70 + ms * 0.30;
    s.consecutive_failures = 0;
    s.cooldown_until = None;
}

pub fn record_source_failure(src: SourceId) {
    let mut guard = health_table().lock().unwrap_or_else(|e| e.into_inner());
    let s = &mut guard[src as usize];
    s.consecutive_failures = s.consecutive_failures.saturating_add(1);
    if s.consecutive_failures >= CIRCUIT_FAILURE_THRESHOLD {
        s.cooldown_until = Some(Instant::now() + Duration::from_secs(CIRCUIT_COOLDOWN_SECS));
        log::info!(
            "Detective circuit-breaker: {:?} tripped ({} consecutive failures), cooling down {}s",
            src,
            s.consecutive_failures,
            CIRCUIT_COOLDOWN_SECS
        );
    }
}

#[allow(dead_code)]
pub fn source_ewma_ms(src: SourceId) -> u32 {
    let guard = health_table().lock().unwrap_or_else(|e| e.into_inner());
    guard[src as usize].ewma_ms.round() as u32
}

// ---------------------------------------------------------------------------
// 3. Track & Artist Detective (Cleaning, Path Inference, Scoring)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VersionFlags {
    pub live: bool,
    pub acoustic: bool,
    pub remix: bool,
    pub cover: bool,
    pub instrumental: bool,
    pub tv_size: bool,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct TrackClues {
    pub raw_title: String,
    pub raw_artist: String,
    pub raw_album: String,
    pub clean_title: String,
    pub core_title: String,
    pub clean_artist: String,
    pub primary_artist: String,
    pub artist_tokens: Vec<String>,
    pub clean_album: String,
    pub is_instrumental: bool,
    pub version_flags: VersionFlags,
    pub script_hint: ScriptHint,
    pub ecosystem: PlayerEcosystem,
    pub region: RegionProfile,
}

impl TrackClues {
    pub fn analyze(
        title: &str,
        artist: &str,
        album: &str,
        player_name: &str,
        source_path: Option<&Path>,
    ) -> Self {
        let env = detect_environment();
        let ecosystem = classify_player(player_name, source_path.is_some());

        let mut work_title = title.trim().to_string();
        let mut work_artist = artist.trim().to_string();
        let mut work_album = album.trim().to_string();

        // 1. Infer missing artist / album from local directory hierarchy (`.../Artist/Album/Track.flac`)
        if let Some(path) = source_path {
            infer_from_local_path(path, &mut work_artist, &mut work_album);
        }

        // 2. Dirty video/browser title splitting (e.g. `【Hi-Res】YOASOBI - アイドル (Official MV) - 哔哩哔哩`)
        if ecosystem == PlayerEcosystem::VideoOrBrowser || work_artist.is_empty() {
            split_dirty_video_title(&mut work_title, &mut work_artist);
        }

        let version_flags = detect_version_flags(&work_title, &work_album);
        let is_instrumental = version_flags.instrumental;

        let clean_title = strip_title_noise(&work_title);
        let core_title = strip_parentheticals(&clean_title);
        let clean_artist = strip_artist_noise(&work_artist);
        let artist_tokens = extract_artist_tokens(&clean_artist);
        let primary_artist = artist_tokens
            .first()
            .cloned()
            .unwrap_or_else(|| clean_artist.clone());
        let clean_album = strip_album_noise(&work_album);

        let combined = format!("{clean_title} {clean_artist} {clean_album}");
        let script_hint = detect_script_hint(&combined);

        Self {
            raw_title: title.trim().to_string(),
            raw_artist: artist.trim().to_string(),
            raw_album: album.trim().to_string(),
            clean_title: if clean_title.is_empty() {
                title.trim().to_string()
            } else {
                clean_title
            },
            core_title: if core_title.is_empty() {
                title.trim().to_string()
            } else {
                core_title
            },
            clean_artist,
            primary_artist,
            artist_tokens,
            clean_album,
            is_instrumental,
            version_flags,
            script_hint,
            ecosystem,
            region: env.region,
        }
    }

    pub fn has_east_asian(&self) -> bool {
        matches!(
            self.script_hint,
            ScriptHint::Japanese | ScriptHint::Korean | ScriptHint::Chinese
        )
    }

    /// True when East Asian verbatim/bilingual sources (NetEase/Kugou/AMLL) should take priority.
    pub fn prefer_east_asian_sources(&self) -> bool {
        self.has_east_asian()
            || matches!(
                self.ecosystem,
                PlayerEcosystem::NetEase | PlayerEcosystem::Tencent
            )
            || matches!(
                self.region,
                RegionProfile::MainlandChina
                    | RegionProfile::GreaterChina
                    | RegionProfile::Japan
                    | RegionProfile::Korea
            )
    }

    /// Ordered iTunes Storefronts tailored to both the track's language AND the user's region.
    pub fn ordered_itunes_storefronts(&self) -> Vec<&'static str> {
        let mut list: Vec<&'static str> = Vec::with_capacity(3);
        let mut push_unique = |cc: &'static str| {
            if !list.contains(&cc) {
                list.push(cc);
            }
        };

        // 1. Track script strongly predicts regional catalog availability
        match self.script_hint {
            ScriptHint::Japanese => push_unique("jp"),
            ScriptHint::Korean => push_unique("kr"),
            ScriptHint::Chinese => match self.region {
                RegionProfile::GreaterChina => {
                    push_unique("tw");
                    push_unique("cn");
                }
                _ => push_unique("cn"),
            },
            ScriptHint::Latin => {}
        }

        // 2. User's inferred region storefront
        match self.region {
            RegionProfile::MainlandChina => push_unique("cn"),
            RegionProfile::GreaterChina => push_unique("tw"),
            RegionProfile::Japan => push_unique("jp"),
            RegionProfile::Korea => push_unique("kr"),
            RegionProfile::Global => push_unique("us"),
        }

        // 3. Always keep US global catalog as safety net
        push_unique("us");
        list
    }

    /// Adaptive grace window to wait for verbatim/bilingual Track B after LRCLIB responds.
    pub fn lyric_grace_window(&self) -> Duration {
        if self.ecosystem == PlayerEcosystem::NetEase || self.has_east_asian() {
            Duration::from_millis(2500)
        } else if matches!(
            self.region,
            RegionProfile::MainlandChina | RegionProfile::GreaterChina
        ) {
            Duration::from_millis(1800)
        } else {
            Duration::from_millis(1000)
        }
    }

    /// Progressive `(title, artist)` query pairs from most specific to broader fallback.
    pub fn search_query_pairs(&self) -> Vec<(String, String)> {
        let mut pairs = Vec::with_capacity(3);
        let mut push_pair = |t: String, a: String| {
            let t = t.trim().to_string();
            let a = a.trim().to_string();
            if !t.is_empty() && !pairs.iter().any(|(pt, pa)| pt == &t && pa == &a) {
                pairs.push((t, a));
            }
        };

        push_pair(self.clean_title.clone(), self.primary_artist.clone());
        if self.core_title != self.clean_title {
            push_pair(self.core_title.clone(), self.primary_artist.clone());
        }
        if self.clean_artist != self.primary_artist && !self.clean_artist.is_empty() {
            push_pair(self.core_title.clone(), self.clean_artist.clone());
        }
        pairs
    }

    /// Same-origin query pairs: when the active player IS the target catalog (e.g. NetEase Cloud
    /// Music), try the verbatim `(raw_title, raw_artist)` first so platform-native versions/tags
    /// match 1:1 before falling back to normalized queries.
    pub fn origin_query_pairs(&self) -> Vec<(String, String)> {
        let mut pairs = Vec::with_capacity(4);
        if self.ecosystem == PlayerEcosystem::NetEase && !self.raw_title.is_empty() {
            pairs.push((self.raw_title.clone(), self.raw_artist.clone()));
        }
        for pair in self.search_query_pairs() {
            if !pairs.contains(&pair) {
                pairs.push(pair);
            }
        }
        pairs
    }
}

/// Metadata of a candidate returned by an online cover/lyrics API.
#[derive(Debug, Clone, Default)]
pub struct CandidateMeta<'a> {
    pub title: &'a str,
    pub artist: &'a str,
    pub album: &'a str,
    pub duration_sec: Option<f64>,
    pub target_duration_sec: f64,
}

/// Score a search candidate on `[−100, +120]`.
/// Strictly enforces artist correlation so unrelated covers/lyrics are rejected.
pub fn score_candidate(clues: &TrackClues, cand: &CandidateMeta<'_>, for_cover: bool) -> i32 {
    let mut score = 0i32;

    // 1. Artist match (HIGHEST WEIGHT — cover art & vocal lyrics are artist-bound!)
    let cand_artist_tokens = extract_artist_tokens(&strip_artist_noise(cand.artist));
    if !clues.artist_tokens.is_empty() {
        let mut best_artist_sim = 0.0_f32;
        for qa in &clues.artist_tokens {
            let qn = normalize_match_str(qa);
            if qn.is_empty() {
                continue;
            }
            for ca in &cand_artist_tokens {
                let cn = normalize_match_str(ca);
                if cn.is_empty() {
                    continue;
                }
                let sim = token_similarity(&qn, &cn);
                if sim > best_artist_sim {
                    best_artist_sim = sim;
                }
            }
            // Also compare against full candidate artist string (handles joined names)
            let full_cn = normalize_match_str(cand.artist);
            let full_sim = token_similarity(&qn, &full_cn);
            if full_sim > best_artist_sim {
                best_artist_sim = full_sim;
            }
        }

        if best_artist_sim >= 0.92 {
            score += 46;
        } else if best_artist_sim >= 0.65 {
            score += 30;
        } else if best_artist_sim >= 0.40 {
            score += 10;
        } else {
            // Known artist completely absent from candidate -> hard penalty!
            score -= 48;
        }
    }

    // 2. Title match (compare both clean_title and core_title)
    let qt1 = normalize_match_str(&clues.clean_title);
    let qt2 = normalize_match_str(&clues.core_title);
    let ct_clean = strip_title_noise(cand.title);
    let ct1 = normalize_match_str(&ct_clean);
    let ct2 = normalize_match_str(&strip_parentheticals(&ct_clean));

    let title_sim = [
        token_similarity(&qt1, &ct1),
        token_similarity(&qt2, &ct2),
        token_similarity(&qt2, &ct1),
    ]
    .into_iter()
    .fold(0.0_f32, f32::max);

    if title_sim >= 0.92 {
        score += 38;
    } else if title_sim >= 0.72 {
        score += 24;
    } else if title_sim >= 0.48 {
        score += 8;
    } else {
        score -= 32;
    }

    // 3. Album match (crucial for cover artwork accuracy across singles / albums / OSTs)
    if !clues.clean_album.is_empty() && !cand.album.is_empty() {
        let qa = normalize_match_str(&clues.clean_album);
        let ca = normalize_match_str(&strip_album_noise(cand.album));
        let alb_sim = token_similarity(&qa, &ca);
        let alb_weight = if for_cover { 24 } else { 10 };
        if alb_sim >= 0.85 {
            score += alb_weight;
        } else if alb_sim >= 0.55 {
            score += alb_weight / 2;
        }
    }

    // 4. Version conflict penalty (avoid matching Live/Remix/Cover/Karaoke to Studio Original)
    let cand_flags = detect_version_flags(cand.title, cand.album);
    if !clues.version_flags.live && cand_flags.live {
        score -= 18;
    }
    if !clues.version_flags.remix && cand_flags.remix {
        score -= 22;
    }
    if !clues.version_flags.cover && cand_flags.cover {
        score -= 26;
    }
    if !clues.version_flags.instrumental && cand_flags.instrumental {
        score -= if for_cover { 16 } else { 36 };
    }

    // 5. Duration gate (vital for synced lyrics alignment)
    if let Some(cdur) = cand.duration_sec {
        if cdur > 10.0 && cand.target_duration_sec > 10.0 {
            let diff = (cdur - cand.target_duration_sec).abs();
            if diff <= 3.0 {
                score += 14;
            } else if diff <= 8.0 {
                score += 6;
            } else if diff > 15.0 {
                score -= if for_cover { 8 } else { 36 };
            }
        }
    }

    score
}

// ---------------------------------------------------------------------------
// 4. In-Memory LRU Cover Cache (Same-Album & Repeated-Track Instant Hit)
// ---------------------------------------------------------------------------

const COVER_CACHE_CAP: usize = 64;

static COVER_CACHE: OnceLock<Mutex<VecDeque<(String, CoverAtmosphere)>>> = OnceLock::new();

fn cover_cache() -> &'static Mutex<VecDeque<(String, CoverAtmosphere)>> {
    COVER_CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(COVER_CACHE_CAP)))
}

fn cover_cache_keys(clues: &TrackClues) -> (Option<String>, Option<String>) {
    let na = normalize_match_str(&clues.primary_artist);
    let nalb = normalize_match_str(&clues.clean_album);
    let nt = normalize_match_str(&clues.core_title);

    let album_key =
        if !nalb.is_empty() && nalb.len() >= 2 && nalb != "single" && nalb != "unknownalbum" {
            Some(format!("alb:{na}|{nalb}"))
        } else {
            None
        };
    let track_key = if !nt.is_empty() {
        Some(format!("trk:{na}|{nt}"))
    } else {
        None
    };
    (album_key, track_key)
}

pub fn lookup_cached_cover(clues: &TrackClues) -> Option<CoverAtmosphere> {
    let (alb_k, trk_k) = cover_cache_keys(clues);
    let mut cache = cover_cache().lock().unwrap_or_else(|e| e.into_inner());
    for key in [trk_k, alb_k].into_iter().flatten() {
        if let Some(pos) = cache.iter().position(|(k, _)| k == &key) {
            if let Some(entry) = cache.remove(pos) {
                let cloned = entry.1.clone();
                cache.push_front(entry);
                return Some(cloned);
            }
        }
    }
    None
}

pub fn store_cached_cover(clues: &TrackClues, atmo: &CoverAtmosphere) {
    let (alb_k, trk_k) = cover_cache_keys(clues);
    let mut cache = cover_cache().lock().unwrap_or_else(|e| e.into_inner());
    for key in [alb_k, trk_k].into_iter().flatten() {
        if let Some(pos) = cache.iter().position(|(k, _)| k == &key) {
            cache.remove(pos);
        }
        cache.push_front((key, atmo.clone()));
        while cache.len() > COVER_CACHE_CAP {
            cache.pop_back();
        }
    }
}

// ---------------------------------------------------------------------------
// Text Normalization, Cleaning & Tokenization Helpers
// ---------------------------------------------------------------------------

fn detect_script_hint(s: &str) -> ScriptHint {
    if s.chars().any(|c| ('\u{3040}'..='\u{30FF}').contains(&c)) {
        ScriptHint::Japanese
    } else if s.chars().any(|c| ('\u{AC00}'..='\u{D7AF}').contains(&c)) {
        ScriptHint::Korean
    } else if s.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)) {
        ScriptHint::Chinese
    } else {
        ScriptHint::Latin
    }
}

fn infer_from_local_path(path: &Path, artist: &mut String, album: &mut String) {
    let is_generic_dir = |name: &str| -> bool {
        let l = name.to_ascii_lowercase();
        matches!(
            l.as_str(),
            "music"
                | "downloads"
                | "download"
                | "audio"
                | "imports"
                | "songs"
                | "tracks"
                | "flac"
                | "mp3"
                | "desktop"
                | "home"
                | "storage"
                | "emulated"
                | "0"
                | "sdcard"
                | "cache"
                | "files"
                | "音乐"
                | "下载"
        )
    };

    let parent = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty() && !is_generic_dir(s));

    let grandparent = path
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty() && !is_generic_dir(s));

    if album.is_empty() {
        if let Some(p) = parent {
            *album = p.to_string();
        }
    }
    if artist.is_empty() {
        if let Some(gp) = grandparent {
            *artist = gp.to_string();
        }
    }
}

fn split_dirty_video_title(title: &mut String, artist: &mut String) {
    // Strip common site suffixes (` - 哔哩哔哩`, ` - YouTube`, ` _ bilibili`, etc.)
    for suffix in [
        " - 哔哩哔哩",
        "_哔哩哔哩_bilibili",
        " - bilibili",
        " - YouTube",
        " | YouTube",
        " - NetEase Cloud Music",
    ] {
        if let Some(idx) = title
            .to_ascii_lowercase()
            .find(&suffix.to_ascii_lowercase())
        {
            title.truncate(idx);
        }
    }

    // Strip leading bracket tags like `【Hi-Res】`, `[4K]`, `【MV】`
    loop {
        let trimmed = title.trim_start();
        if let Some(rest) = trimmed.strip_prefix('【') {
            if let Some(end) = rest.find('】') {
                *title = rest[end + '】'.len_utf8()..].trim().to_string();
                continue;
            }
        }
        if let Some(rest) = trimmed.strip_prefix('[') {
            if let Some(end) = rest.find(']') {
                *title = rest[end + 1..].trim().to_string();
                continue;
            }
        }
        break;
    }

    // Pattern 1: `Artist「Title」...` (common on Japanese YouTube/Bilibili uploads)
    if artist.is_empty() {
        if let Some(open) = title.find('「') {
            if let Some(close_rel) = title[open + '「'.len_utf8()..].find('」') {
                let left = title[..open].trim();
                let inner =
                    title[open + '「'.len_utf8()..open + '「'.len_utf8() + close_rel].trim();
                if !left.is_empty() && !inner.is_empty() {
                    *artist = left.to_string();
                    *title = inner.to_string();
                    return;
                }
            }
        }
    }

    // Pattern 2: `Artist - Title`
    if artist.is_empty() {
        if let Some((left, right)) = title.split_once(" - ") {
            let l = left.trim();
            let r = right.trim();
            if !l.is_empty() && !r.is_empty() {
                *artist = l.to_string();
                *title = r.to_string();
            }
        }
    }
}

fn detect_version_flags(title: &str, album: &str) -> VersionFlags {
    let s = format!("{} {}", title, album).to_ascii_lowercase();
    VersionFlags {
        live: s.contains("live")
            || s.contains("现场")
            || s.contains("演唱会")
            || s.contains("concert")
            || s.contains("unplugged"),
        acoustic: s.contains("acoustic") || s.contains("不插电"),
        remix: s.contains("remix")
            || s.contains("dj版")
            || s.contains("mashup")
            || s.contains("bootleg")
            || s.contains("sped up")
            || s.contains("nightcore"),
        cover: s.contains("cover")
            || s.contains("翻唱")
            || s.contains("piano ver")
            || s.contains("钢琴版")
            || s.contains("music box")
            || s.contains("八音盒"),
        instrumental: s.contains("instrumental")
            || s.contains("off vocal")
            || s.contains("off-vocal")
            || s.contains("karaoke")
            || s.contains("backing track")
            || s.contains("inst.")
            || s.contains("(inst)")
            || s.contains("[inst]")
            || s.contains("伴奏")
            || s.contains("纯音乐")
            || s.contains("カラオケ"),
        tv_size: s.contains("tv size") || s.contains("tv-size") || s.contains("tv ver"),
    }
}

fn strip_title_noise(s: &str) -> String {
    let mut out = s.trim().to_string();
    // Remove common noisy bracketed/parenthesized tags (preserving meaningful song subtitles)
    let noise_keywords = [
        "official music video",
        "official video",
        "official mv",
        "music video",
        "lyric video",
        "official audio",
        "hi-res",
        "hires",
        "4k",
        "8k",
        "flac",
        "无损",
        "高音质",
        "hq",
        "mv",
        "remaster",
        "remastered",
        "explicit",
        "deluxe",
    ];

    for (open, close) in [('(', ')'), ('[', ']'), ('（', '）'), ('【', '】')] {
        let mut rebuilt = String::with_capacity(out.len());
        let mut rest = out.as_str();
        while let Some(oi) = rest.find(open) {
            rebuilt.push_str(&rest[..oi]);
            let after_open = &rest[oi + open.len_utf8()..];
            if let Some(ci) = after_open.find(close) {
                let inner = &after_open[..ci];
                let inner_low = inner.to_ascii_lowercase();
                let is_noise = noise_keywords.iter().any(|k| inner_low.contains(k));
                if !is_noise {
                    rebuilt.push(open);
                    rebuilt.push_str(inner);
                    rebuilt.push(close);
                }
                rest = &after_open[ci + close.len_utf8()..];
            } else {
                rebuilt.push_str(&rest[oi..]);
                rest = "";
                break;
            }
        }
        rebuilt.push_str(rest);
        out = rebuilt;
    }

    // Collapse repeated whitespace
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_parentheticals(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth = 0i32;
    for ch in s.chars() {
        match ch {
            '(' | '[' | '（' | '【' => depth += 1,
            ')' | ']' | '）' | '】' => depth = (depth - 1).max(0),
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    // Also strip trailing `feat. ...` / `ft. ...` outside parentheses
    let low = out.to_ascii_lowercase();
    for marker in [" feat.", " ft.", " featuring "] {
        if let Some(idx) = low.find(marker) {
            out.truncate(idx);
            break;
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_artist_noise(s: &str) -> String {
    let mut out = s.trim().to_string();
    for suffix in [" - Topic", " VEVO", "VEVO", " Official"] {
        if let Some(stripped) = out.strip_suffix(suffix) {
            out = stripped.trim().to_string();
        }
    }
    out
}

fn strip_album_noise(s: &str) -> String {
    let mut out = strip_title_noise(s);
    for suffix in [" - Single", " - EP", " (Single)", " (EP)"] {
        if out
            .to_ascii_lowercase()
            .ends_with(&suffix.to_ascii_lowercase())
        {
            let new_len = out.len().saturating_sub(suffix.len());
            out.truncate(new_len);
            out = out.trim().to_string();
        }
    }
    out
}

/// Split multi-artist credits (`A / B`, `A & B`, `A、B`, `A feat. B`, `周杰伦 (Jay Chou)`)
/// into normalized searchable artist tokens.
pub fn extract_artist_tokens(artist: &str) -> Vec<String> {
    fn push_tok(out: &mut Vec<String>, raw: &str) {
        let mut t = raw.trim().to_string();
        for pfx in ["CV.", "CV:", "cv.", "cv:", "Feat.", "feat.", "Ft.", "ft."] {
            if let Some(rest) = t.strip_prefix(pfx) {
                t = rest.trim().to_string();
            }
        }
        if !t.is_empty() && !out.iter().any(|x: &String| x.eq_ignore_ascii_case(&t)) {
            out.push(t);
        }
    }

    let mut aliases = Vec::new();
    let mut base = String::with_capacity(artist.len());
    let mut cur_paren = String::new();
    let mut in_paren = false;
    for ch in artist.chars() {
        match ch {
            '(' | '（' => {
                in_paren = true;
                cur_paren.clear();
            }
            ')' | '）' => {
                if in_paren {
                    in_paren = false;
                    let alias = cur_paren.trim();
                    if !alias.is_empty() {
                        push_tok(&mut aliases, alias);
                    }
                }
            }
            _ if in_paren => cur_paren.push(ch),
            _ => base.push(ch),
        }
    }

    // Split base string by common artist delimiters
    let replaced = base
        .replace(" feat. ", "\n")
        .replace(" Feat. ", "\n")
        .replace(" ft. ", "\n")
        .replace(" Ft. ", "\n")
        .replace(" featuring ", "\n")
        .replace(" & ", "\n")
        .replace(" / ", "\n")
        .replace(['/', '、', ';', '；'], "\n")
        .replace(" × ", "\n")
        .replace(" x ", "\n");

    let mut tokens = Vec::new();
    for part in replaced.split('\n') {
        let p = part.trim();
        if !p.is_empty() {
            push_tok(&mut tokens, p);
        }
    }
    for a in aliases {
        push_tok(&mut tokens, &a);
    }
    tokens
}

pub fn normalize_match_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        // Convert fullwidth ASCII (`Ａ`..`ｚ`, `０`..`９`) to halfwidth
        let c = if ('\u{FF01}'..='\u{FF5E}').contains(&ch) {
            char::from_u32(ch as u32 - 0xFEE0).unwrap_or(ch)
        } else {
            ch
        };
        if c.is_alphanumeric() {
            for lc in c.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

fn token_similarity(a: &str, b: &str) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    if a == b {
        return 1.0;
    }
    if a.contains(b) || b.contains(a) {
        let short = a.chars().count().min(b.chars().count()) as f32;
        let long = a.chars().count().max(b.chars().count()) as f32;
        return (0.65 + 0.35 * (short / long)).clamp(0.0, 0.99);
    }
    // Character bigram Dice coefficient (works equally well for CJK & Latin!)
    let ca: Vec<char> = a.chars().collect();
    let cb: Vec<char> = b.chars().collect();
    if ca.len() < 2 || cb.len() < 2 {
        let common = ca.iter().filter(|c| cb.contains(c)).count();
        return (2.0 * common as f32) / (ca.len() + cb.len()) as f32;
    }
    let mut hits = 0usize;
    for win in ca.windows(2) {
        if cb.windows(2).any(|w| w == win) {
            hits += 1;
        }
    }
    (2.0 * hits as f32) / ((ca.len() - 1) + (cb.len() - 1)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_infer_region_signals() {
        assert_eq!(
            infer_region(Some(480), "Asia/Shanghai", "zh_CN"),
            RegionProfile::MainlandChina
        );
        assert_eq!(
            infer_region(Some(480), "Asia/Taipei", "zh_TW"),
            RegionProfile::GreaterChina
        );
        assert_eq!(
            infer_region(Some(480), "", "zh-CN"),
            RegionProfile::MainlandChina
        );
        assert_eq!(infer_region(Some(480), "", "en-SG"), RegionProfile::Global);
        assert_eq!(
            infer_region(Some(540), "Asia/Tokyo", "ja-JP"),
            RegionProfile::Japan
        );
        assert_eq!(
            infer_region(Some(-300), "America/New_York", "zh-CN"),
            RegionProfile::Global
        );
    }

    #[test]
    fn test_dirty_video_title_and_local_path_inference() {
        let c1 = TrackClues::analyze(
            "【Hi-Res】YOASOBI「アイドル」Official Music Video - 哔哩哔哩",
            "",
            "",
            "Firefox",
            None,
        );
        assert_eq!(c1.primary_artist, "YOASOBI");
        assert_eq!(c1.clean_title, "アイドル");
        assert_eq!(c1.script_hint, ScriptHint::Japanese);

        let p = Path::new("/home/user/Music/Keiki Kobayashi/Ace Combat 04 OST/01 - Megalith.flac");
        let c2 = TrackClues::analyze("Megalith -Agnus Dei-", "", "", "", Some(p));
        assert_eq!(c2.primary_artist, "Keiki Kobayashi");
        assert_eq!(c2.clean_album, "Ace Combat 04 OST");
    }

    #[test]
    fn test_instrumental_detection() {
        let c1 = TrackClues::analyze("夜に駆ける (Off Vocal)", "YOASOBI", "", "", None);
        assert!(c1.is_instrumental);
        let c2 = TrackClues::analyze("晴天 (伴奏)", "周杰伦", "", "", None);
        assert!(c2.is_instrumental);
        let c3 = TrackClues::analyze("夜に駆ける", "YOASOBI", "", "", None);
        assert!(!c3.is_instrumental);
    }

    #[test]
    fn test_candidate_scoring_rejects_wrong_artist() {
        let clues = TrackClues::analyze(
            "Stay",
            "The Kid LAROI / Justin Bieber",
            "F*CK LOVE 3",
            "Spotify",
            None,
        );
        let right = score_candidate(
            &clues,
            &CandidateMeta {
                title: "STAY",
                artist: "The Kid LAROI & Justin Bieber",
                album: "F*CK LOVE 3",
                duration_sec: Some(141.0),
                target_duration_sec: 141.8,
            },
            true,
        );
        let wrong_artist = score_candidate(
            &clues,
            &CandidateMeta {
                title: "Stay",
                artist: "Rihanna",
                album: "Unapologetic",
                duration_sec: Some(240.0),
                target_duration_sec: 141.8,
            },
            true,
        );
        assert!(
            right >= 80,
            "Right candidate should score high, got {right}"
        );
        assert!(
            wrong_artist < 25,
            "Wrong artist should be heavily penalized, got {wrong_artist}"
        );
    }

    #[test]
    fn test_bilingual_artist_tokens() {
        let toks = extract_artist_tokens("周杰伦 (Jay Chou) feat. 梁心颐");
        assert!(toks.iter().any(|t| t == "周杰伦"));
        assert!(toks.iter().any(|t| t == "梁心颐"));
        assert!(toks.iter().any(|t| t == "Jay Chou"));
    }

    #[test]
    fn test_netease_origin_priority_and_package_classification() {
        assert_eq!(
            classify_player("网易云音乐 com.netease.cloudmusic", false),
            PlayerEcosystem::NetEase
        );
        assert_eq!(
            classify_player("QQ音乐 com.tencent.qqmusic", false),
            PlayerEcosystem::Tencent
        );
        let clues = TrackClues::analyze(
            "晴天 (Live) [无损]",
            "周杰伦",
            "无与伦比演唱会",
            "网易云音乐 com.netease.cloudmusic",
            None,
        );
        assert_eq!(clues.ecosystem, PlayerEcosystem::NetEase);
        let origin_pairs = clues.origin_query_pairs();
        assert_eq!(origin_pairs[0].0, "晴天 (Live) [无损]");
        assert_eq!(origin_pairs[0].1, "周杰伦");
    }
}
