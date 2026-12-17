use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::Vec3;
use image::imageops::FilterType;

use super::detective::{
    self, CandidateMeta, PlayerEcosystem, ScriptHint, SourceId, TrackClues,
};

pub const SCAN_GRID_W: usize = 64;
pub const SCAN_GRID_H: usize = 64;

/// Visual psychology mood profile extracted directly from the album cover artwork,
/// guiding the CameraDirector's cinematographic personality.
#[derive(Debug, Clone, Copy)]
pub struct CoverVisualMood {
    /// 0.0 = calm pastel / minimalist, 1.0 = high-contrast dramatic / fiery / cyberpunk
    pub drama: f32,
    /// -1.0 = icy cool (blue/cyan/violet), +1.0 = fiery warm (red/amber/gold)
    pub warmth: f32,
    /// 0.0 = minimalist clean artwork, 1.0 = intricate high-detail artwork
    pub density: f32,
}

impl Default for CoverVisualMood {
    fn default() -> Self {
        Self {
            drama: 0.50,
            warmth: 0.15,
            density: 0.45,
        }
    }
}

impl CoverVisualMood {
    pub fn style_label(self) -> &'static str {
        if self.drama > 0.58 {
            "凌厉航空 (Kinetic)"
        } else if self.drama < 0.36 {
            "诗意克制 (Poetic)"
        } else if self.warmth > 0.22 {
            "温暖叙事 (Intimate)"
        } else if self.warmth < -0.22 {
            "冷峻宏大 (Ethereal)"
        } else {
            "均衡电影 (Balanced)"
        }
    }
}

/// Extracted atmospheric palette, 64×64 cover scanline grid, visual mood, and thumbnail
/// from a streaming track's album cover.
#[derive(Debug, Clone)]
pub struct CoverAtmosphere {
    /// 3 harmonious color stops `[left/shadow, center/primary base, right/highlight]`.
    pub stops: [[f32; 3]; 3],
    /// 64×64 area-averaged RGB cover grid for silky rotational color compensation (Arc: zero-copy @ 180Hz).
    pub scan_grid: Arc<Vec<[f32; 3]>>,
    /// Subtle deep linear night-sky background tint matching the cover's mood.
    pub bg_rgba: [f64; 4],
    /// Visual psychology mood extracted from the cover for camera choreography.
    pub mood: CoverVisualMood,
    /// Decoded 512×512 RGBA8 cover artwork for Glass Dock & Sky Showcase (Arc: zero-copy @ 180Hz).
    pub thumb_rgba: Option<(usize, usize, Arc<Vec<u8>>)>,
}

impl Default for CoverAtmosphere {
    fn default() -> Self {
        let base = [1.00, 0.72, 0.18];
        Self {
            stops: [[0.85, 0.42, 0.08], base, [1.00, 0.95, 0.70]],
            scan_grid: Arc::new(vec![base; SCAN_GRID_W * SCAN_GRID_H]),
            bg_rgba: [0.0008, 0.0005, 0.0002, 1.0],
            mood: CoverVisualMood::default(),
            thumb_rgba: None,
        }
    }
}

/// Fetch cover image bytes from `https://...` or `file://...` and extract a vibrant 3-stop
/// 3D atmosphere palette + 64×64 RGBA thumbnail.
pub fn fetch_and_extract_cover(art_url: &str) -> Result<CoverAtmosphere, String> {
    let bytes = if let Some(path_str) = art_url.strip_prefix("file://") {
        #[allow(unused_mut)]
        let mut decoded = percent_decode(path_str);
        // On Windows, `file:///C:/Users/...` decodes to `/C:/Users/...` — strip the leading `/`.
        #[cfg(target_os = "windows")]
        if decoded.starts_with('/') && decoded.as_bytes().get(2) == Some(&b':') {
            decoded.remove(0);
        }
        std::fs::read(Path::new(&decoded)).map_err(|e| format!("read local cover: {e}"))?
    } else if art_url.starts_with("http://") || art_url.starts_with("https://") {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(6)))
            .build()
            .new_agent();
        let mut resp = agent
            .get(art_url)
            .header("User-Agent", "PrismatonVisualizer/0.1")
            .call()
            .map_err(|e| format!("fetch cover http: {e}"))?;
        resp.body_mut()
            .read_to_vec()
            .map_err(|e| format!("read cover body: {e}"))?
    } else {
        return Err("unsupported artUrl scheme".to_string());
    };

    extract_atmosphere_from_bytes(&bytes)
}

#[derive(serde::Deserialize)]
struct ItunesSearchResp {
    #[serde(default)]
    results: Vec<ItunesItem>,
}

#[derive(serde::Deserialize)]
struct ItunesItem {
    #[serde(rename = "trackName")]
    track_name: Option<String>,
    #[serde(rename = "artistName")]
    artist_name: Option<String>,
    #[serde(rename = "collectionName")]
    collection_name: Option<String>,
    #[serde(rename = "trackTimeMillis")]
    track_time_millis: Option<u64>,
    #[serde(rename = "artworkUrl100")]
    artwork_url_100: Option<String>,
}

#[derive(serde::Deserialize)]
struct DeezerSearchResp {
    #[serde(default)]
    data: Vec<DeezerTrackItem>,
}

#[derive(serde::Deserialize)]
struct DeezerTrackItem {
    title: Option<String>,
    duration: Option<u64>,
    artist: Option<DeezerArtist>,
    album: Option<DeezerAlbum>,
}

#[derive(serde::Deserialize)]
struct DeezerArtist {
    name: Option<String>,
}

#[derive(serde::Deserialize)]
struct DeezerAlbum {
    title: Option<String>,
    cover_xl: Option<String>,
    cover_big: Option<String>,
}

#[derive(serde::Deserialize)]
struct NcmCoverSearchResp {
    result: Option<NcmCoverSearchResult>,
}

#[derive(serde::Deserialize)]
struct NcmCoverSearchResult {
    #[serde(default)]
    songs: Vec<NcmCoverSong>,
}

#[derive(serde::Deserialize)]
struct NcmCoverSong {
    name: Option<String>,
    duration: Option<u64>,
    #[serde(default)]
    artists: Vec<NcmCoverArtist>,
    album: Option<NcmCoverAlbum>,
}

#[derive(serde::Deserialize)]
struct NcmCoverArtist {
    name: Option<String>,
}

#[derive(serde::Deserialize)]
struct NcmCoverAlbum {
    name: Option<String>,
    #[serde(rename = "picUrl")]
    pic_url: Option<String>,
}

/// Backward-compatible wrapper using Detective analysis with default context.
#[allow(dead_code)]
pub fn fetch_online_cover(title: &str, artist: &str, album: &str) -> Result<CoverAtmosphere, String> {
    let clues = TrackClues::analyze(title, artist, album, "", None);
    fetch_online_cover_with_clues(&clues, 0.0)
}

/// Context-aware online cover resolver powered by the Detective engine:
/// - Same-album & repeated-track LRU cache (0 ms hit)
/// - Multi-dimensional candidate scoring (strict artist correlation, album match, version check)
/// - Adaptive source routing across Apple iTunes (song + album fallback), NetEase, and Deezer
pub fn fetch_online_cover_with_clues(
    clues: &TrackClues,
    duration_sec: f64,
) -> Result<CoverAtmosphere, String> {
    if let Some(cached) = detective::lookup_cached_cover(clues) {
        return Ok(cached);
    }
    let query_pairs = clues.search_query_pairs();
    if query_pairs.is_empty() && clues.clean_album.is_empty() {
        return Err("empty search query".to_string());
    }

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(4)))
        .build()
        .new_agent();

    const MIN_ACCEPT_SCORE: i32 = 22;
    const HIGH_CONFIDENCE_SCORE: i32 = 68;

    let mut best: Option<(i32, String)> = None;
    let consider = |best: &mut Option<(i32, String)>, score: i32, url: String| {
        if score >= MIN_ACCEPT_SCORE && best.as_ref().is_none_or(|(bs, _)| score > *bs) {
            *best = Some((score, url));
        }
    };

    let netease_first = clues.ecosystem == PlayerEcosystem::NetEase
        || (clues.ecosystem != PlayerEcosystem::AppleMusic
            && clues.prefer_east_asian_sources()
            && clues.script_hint == ScriptHint::Chinese);

    // 1. NetEase fast path for NetEase ecosystem & Chinese / ACG tracks
    if netease_first && detective::source_is_available(SourceId::NetEase) {
        let ncm_pairs = clues.origin_query_pairs();
        if let Some((sc, url)) = search_netease_cover(&agent, clues, &ncm_pairs, duration_sec) {
            consider(&mut best, sc, url);
        }
    }

    // 2. Apple iTunes Search API (region- & script-ordered storefronts, candidate-scored)
    if best.as_ref().is_none_or(|(s, _)| *s < HIGH_CONFIDENCE_SCORE)
        && detective::source_is_available(SourceId::Itunes)
    {
        for country in clues.ordered_itunes_storefronts() {
            if let Some((sc, url)) =
                search_itunes_cover(&agent, clues, &query_pairs, country, duration_sec)
            {
                consider(&mut best, sc, url);
                if sc >= HIGH_CONFIDENCE_SCORE {
                    break;
                }
            }
        }
    }

    // 3. Album-entity iTunes fallback (ideal for game OSTs, classical symphonies, album-only releases)
    if best.as_ref().is_none_or(|(s, _)| *s < 46)
        && !clues.clean_album.is_empty()
        && detective::source_is_available(SourceId::Itunes)
    {
        for country in clues.ordered_itunes_storefronts().into_iter().take(2) {
            if let Some((sc, url)) = search_itunes_album_cover(&agent, clues, country) {
                consider(&mut best, sc, url);
                if sc >= HIGH_CONFIDENCE_SCORE {
                    break;
                }
            }
        }
    }

    // 4. Deezer Public API (1000×1000 cover_xl, strong global/EU/JP/KR catalog)
    if best.as_ref().is_none_or(|(s, _)| *s < HIGH_CONFIDENCE_SCORE)
        && detective::source_is_available(SourceId::Deezer)
    {
        if let Some((sc, url)) = search_deezer_cover(&agent, clues, &query_pairs, duration_sec) {
            consider(&mut best, sc, url);
        }
    }

    // 5. NetEase fallback for non-Chinese East Asian / doujin tracks if iTunes+Deezer missed
    if !netease_first
        && best.as_ref().is_none_or(|(s, _)| *s < 48)
        && clues.prefer_east_asian_sources()
        && detective::source_is_available(SourceId::NetEase)
    {
        let ncm_pairs = clues.origin_query_pairs();
        if let Some((sc, url)) = search_netease_cover(&agent, clues, &ncm_pairs, duration_sec) {
            consider(&mut best, sc, url);
        }
    }

    if let Some((score, url)) = best {
        log::debug!(
            "Detective cover winner (score={score}) for '{}' - '{}': {url}",
            clues.clean_artist,
            clues.clean_title
        );
        let atmo = fetch_and_extract_cover(&url)?;
        detective::store_cached_cover(clues, &atmo);
        return Ok(atmo);
    }

    Err("no confident online cover match".to_string())
}

fn search_itunes_cover(
    agent: &ureq::Agent,
    clues: &TrackClues,
    query_pairs: &[(String, String)],
    country: &str,
    duration_sec: f64,
) -> Option<(i32, String)> {
    let mut best: Option<(i32, String)> = None;
    for (t, a) in query_pairs.iter().take(2) {
        let query = if a.is_empty() {
            t.clone()
        } else {
            format!("{a} {t}")
        };
        let t0 = Instant::now();
        match agent
            .get("https://itunes.apple.com/search")
            .header("User-Agent", "PrismatonVisualizer/0.1")
            .query("term", &query)
            .query("country", country)
            .query("entity", "song")
            .query("limit", "6")
            .call()
        {
            Ok(mut resp) => {
                detective::record_source_success(SourceId::Itunes, t0.elapsed());
                if let Ok(body) = resp.body_mut().read_to_string() {
                    if let Ok(parsed) = serde_json::from_str::<ItunesSearchResp>(&body) {
                        for item in parsed.results {
                            let Some(url100) = item.artwork_url_100 else {
                                continue;
                            };
                            let sc = detective::score_candidate(
                                clues,
                                &CandidateMeta {
                                    title: item.track_name.as_deref().unwrap_or(""),
                                    artist: item.artist_name.as_deref().unwrap_or(""),
                                    album: item.collection_name.as_deref().unwrap_or(""),
                                    duration_sec: item
                                        .track_time_millis
                                        .map(|ms| ms as f64 / 1000.0),
                                    target_duration_sec: duration_sec,
                                },
                                true,
                            );
                            let hi_res = url100.replace("100x100bb", "600x600bb");
                            if best.as_ref().is_none_or(|(bs, _)| sc > *bs) {
                                best = Some((sc, hi_res));
                            }
                        }
                    }
                }
            }
            Err(_) => {
                detective::record_source_failure(SourceId::Itunes);
                return best;
            }
        }
        if best.as_ref().is_some_and(|(s, _)| *s >= 60) {
            break;
        }
    }
    best
}

fn search_itunes_album_cover(
    agent: &ureq::Agent,
    clues: &TrackClues,
    country: &str,
) -> Option<(i32, String)> {
    let query = if clues.primary_artist.is_empty() {
        clues.clean_album.clone()
    } else {
        format!("{} {}", clues.primary_artist, clues.clean_album)
    };
    let t0 = Instant::now();
    let Ok(mut resp) = agent
        .get("https://itunes.apple.com/search")
        .header("User-Agent", "PrismatonVisualizer/0.1")
        .query("term", &query)
        .query("country", country)
        .query("entity", "album")
        .query("limit", "5")
        .call()
    else {
        detective::record_source_failure(SourceId::Itunes);
        return None;
    };
    detective::record_source_success(SourceId::Itunes, t0.elapsed());
    let body = resp.body_mut().read_to_string().ok()?;
    let parsed: ItunesSearchResp = serde_json::from_str(&body).ok()?;
    let mut best: Option<(i32, String)> = None;
    for item in parsed.results {
        let Some(url100) = item.artwork_url_100 else {
            continue;
        };
        // For album entity, match against album title + artist (use clean_album as title proxy)
        let alb = item.collection_name.as_deref().unwrap_or("");
        let sc = detective::score_candidate(
            clues,
            &CandidateMeta {
                title: &clues.clean_title,
                artist: item.artist_name.as_deref().unwrap_or(""),
                album: alb,
                duration_sec: None,
                target_duration_sec: 0.0,
            },
            true,
        ) - 14; // Slightly below exact song+album match so exact track matches still win
        let hi_res = url100.replace("100x100bb", "600x600bb");
        if best.as_ref().is_none_or(|(bs, _)| sc > *bs) {
            best = Some((sc, hi_res));
        }
    }
    best
}

fn search_deezer_cover(
    agent: &ureq::Agent,
    clues: &TrackClues,
    query_pairs: &[(String, String)],
    duration_sec: f64,
) -> Option<(i32, String)> {
    let (t, a) = query_pairs.first()?;
    let query = if a.is_empty() {
        t.clone()
    } else {
        format!("{a} {t}")
    };
    let t0 = Instant::now();
    let Ok(mut resp) = agent
        .get("https://api.deezer.com/search")
        .header("User-Agent", "PrismatonVisualizer/0.1")
        .query("q", &query)
        .query("limit", "6")
        .call()
    else {
        detective::record_source_failure(SourceId::Deezer);
        return None;
    };
    detective::record_source_success(SourceId::Deezer, t0.elapsed());
    let body = resp.body_mut().read_to_string().ok()?;
    let parsed: DeezerSearchResp = serde_json::from_str(&body).ok()?;
    let mut best: Option<(i32, String)> = None;
    for item in parsed.data {
        let Some(alb) = item.album else {
            continue;
        };
        let Some(url) = alb.cover_xl.or(alb.cover_big) else {
            continue;
        };
        let sc = detective::score_candidate(
            clues,
            &CandidateMeta {
                title: item.title.as_deref().unwrap_or(""),
                artist: item
                    .artist
                    .as_ref()
                    .and_then(|ar| ar.name.as_deref())
                    .unwrap_or(""),
                album: alb.title.as_deref().unwrap_or(""),
                duration_sec: item.duration.map(|s| s as f64),
                target_duration_sec: duration_sec,
            },
            true,
        );
        if best.as_ref().is_none_or(|(bs, _)| sc > *bs) {
            best = Some((sc, url));
        }
    }
    best
}

fn search_netease_cover(
    agent: &ureq::Agent,
    clues: &TrackClues,
    query_pairs: &[(String, String)],
    duration_sec: f64,
) -> Option<(i32, String)> {
    let mut best: Option<(i32, String)> = None;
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
            return best;
        };
        detective::record_source_success(SourceId::NetEase, t0.elapsed());
        let Ok(body) = resp.body_mut().read_to_string() else {
            continue;
        };
        let Ok(parsed) = serde_json::from_str::<NcmCoverSearchResp>(&body) else {
            continue;
        };
        let Some(songs) = parsed.result.map(|r| r.songs) else {
            continue;
        };
        for s in songs {
            let Some(alb) = s.album else {
                continue;
            };
            let Some(pic) = alb.pic_url.filter(|u| !u.is_empty()) else {
                continue;
            };
            let artist_joined = s
                .artists
                .iter()
                .filter_map(|ar| ar.name.as_deref())
                .collect::<Vec<_>>()
                .join(" / ");
            let sc = detective::score_candidate(
                clues,
                &CandidateMeta {
                    title: s.name.as_deref().unwrap_or(""),
                    artist: &artist_joined,
                    album: alb.name.as_deref().unwrap_or(""),
                    duration_sec: s.duration.map(|ms| ms as f64 / 1000.0),
                    target_duration_sec: duration_sec,
                },
                true,
            );
            let hi_res = if pic.starts_with("http://") {
                format!("https://{}?param=600y600", &pic[7..])
            } else {
                format!("{pic}?param=600y600")
            };
            if best.as_ref().is_none_or(|(bs, _)| sc > *bs) {
                best = Some((sc, hi_res));
            }
        }
        if best.as_ref().is_some_and(|(s, _)| *s >= 60) {
            break;
        }
    }
    best
}

/// Perceptual chroma-weighted 36-bin hue-histogram dominant color extractor.
/// Guarantees 3 luminous, hue-separated stops tailored for HDR additive 3D rendering.
pub fn extract_atmosphere_from_bytes(bytes: &[u8]) -> Result<CoverAtmosphere, String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("decode cover image: {e}"))?;

    // High-resolution crisp 512×512 cover artwork (center-cropped square, Lanczos3)
    // so both the 48px dock icon and the 260px+ sky gallery sleeve render Retina-sharp!
    let thumb = img.resize_to_fill(512, 512, FilterType::Lanczos3).to_rgba8();
    let thumb_rgba = Some((512usize, 512usize, Arc::new(thumb.into_raw())));

    // Downscale to 48×48 for fast perceptual focal-accent & salience detection
    let small = img.resize_exact(48, 48, FilterType::Triangle).to_rgb8();

    // Pass 1: Compute cover's mean ambient RGB so we can measure how strongly each pixel
    // "pops" (contrasts) against the surrounding background!
    let mut mean_rgb = Vec3::ZERO;
    let total_px = (small.width() * small.height()).max(1) as f32;
    for px in small.pixels() {
        mean_rgb += Vec3::new(
            px[0] as f32 / 255.0,
            px[1] as f32 / 255.0,
            px[2] as f32 / 255.0,
        );
    }
    mean_rgb /= total_px;

    // Pass 2: Accumulate 36-bin hue histogram weighted by "Intentional Focal Salience":
    //   salience = chroma^2.6 * brightness^1.3 * color_pop_contrast * center_composition_weight
    // This reliably surfaces the designer's deliberately highlighted focal colors (e.g. bright
    // gold hair, glowing crimson heart, neon kanji) instead of dull 60%-area backgrounds!
    const BINS: usize = 36; // 10° hue buckets
    let mut bin_salience = [0.0_f64; BINS];
    let mut bin_count = [0.0_f64; BINS];
    let mut bin_sat_sum = [0.0_f64; BINS];
    let mut bin_val_sum = [0.0_f64; BINS];
    let mut total_salience = 0.0_f64;

    let w_f = small.width() as f32;
    let h_f = small.height() as f32;
    for (py, row) in small.enumerate_rows() {
        let ny = (py as f32 + 0.5) / h_f - 0.5;
        for (px_x, _, px) in row {
            let nx = (px_x as f32 + 0.5) / w_f - 0.5;
            let rgb = Vec3::new(
                px[0] as f32 / 255.0,
                px[1] as f32 / 255.0,
                px[2] as f32 / 255.0,
            );
            let (h, s, v) = rgb_to_hsv(rgb.x, rgb.y, rgb.z);

            // Ignore near-black shadows & pure neutral white/grey
            if v < 0.14 || s < 0.12 {
                continue;
            }
            // Color contrast ("pop") against the cover's average ambient tone
            let pop = (rgb - mean_rgb).length().max(0.08) as f64;
            // Soft focal composition weight (favors inner 75% subject over decorative outer borders)
            let center_w = (-2.4 * (nx * nx + ny * ny)).exp() as f64;
            let w = (s as f64).powf(2.6) * (v as f64).powf(1.3) * (0.35 + 1.65 * pop) * center_w;

            let bin = ((h * BINS as f32).floor() as usize) % BINS;
            bin_salience[bin] += w;
            bin_count[bin] += 1.0;
            bin_sat_sum[bin] += s as f64 * w;
            bin_val_sum[bin] += v as f64 * w;
            total_salience += w;
        }
    }

    // Balanced 64×64 area-averaged cover scan grid
    let scan_img = img
        .resize_exact(
            SCAN_GRID_W as u32,
            SCAN_GRID_H as u32,
            FilterType::Triangle,
        )
        .to_rgb8();

    if total_salience < 1e-4 {
        let mono_base = [0.75, 0.86, 0.98];
        let scan_grid = Arc::new(build_scan_grid(&scan_img, Vec3::from_array(mono_base)));
        return Ok(CoverAtmosphere {
            stops: [
                [0.42, 0.56, 0.78],
                mono_base,
                [0.98, 0.98, 1.00],
            ],
            scan_grid,
            bg_rgba: [0.0004, 0.0006, 0.0012, 1.0],
            mood: extract_visual_mood(&small),
            thumb_rgba,
        });
    }

    // Sub-linear area compression + circular 3-tap smoothing:
    // prevents a massive muted background from outscoring a vivid 5-12% deliberate accent!
    let mut bin_score = [0.0_f64; BINS];
    for i in 0..BINS {
        if bin_salience[i] > 0.0 && bin_count[i] >= 3.0 {
            let avg_sat = bin_sat_sum[i] / bin_salience[i];
            bin_score[i] = bin_salience[i].powf(0.62) * (0.25 + avg_sat.powf(1.4));
        }
    }
    let mut smooth_w = [0.0_f64; BINS];
    for i in 0..BINS {
        let prev = (i + BINS - 1) % BINS;
        let next = (i + 1) % BINS;
        smooth_w[i] = 0.25 * bin_score[prev] + 0.50 * bin_score[i] + 0.25 * bin_score[next];
    }

    let max_score = smooth_w.iter().copied().fold(0.0_f64, f64::max).max(1e-9);

    // Extract top deliberate focal accent hues:
    // - peaks[0] = #1 deliberately highlighted focal color (primary anchor)
    // - peaks[1] = #2 distinct focal accent (only if >= 28% of top salience score)
    let mut peaks: Vec<(f32, f32, f32)> = Vec::with_capacity(3);
    let mut used = [false; BINS];

    for rank in 0..3 {
        let mut best_bin = None;
        let mut best_w = 0.0;
        for i in 0..BINS {
            if !used[i] && smooth_w[i] > best_w {
                best_w = smooth_w[i];
                best_bin = Some(i);
            }
        }
        let Some(b) = best_bin else { break };
        if rank > 0 && best_w < max_score * 0.28 {
            break;
        }
        let hue = (b as f32 + 0.5) / BINS as f32;
        let raw_s = if bin_salience[b] > 0.0 {
            (bin_sat_sum[b] / bin_salience[b]) as f32
        } else {
            0.78
        };
        let raw_v = if bin_salience[b] > 0.0 {
            (bin_val_sum[b] / bin_salience[b]) as f32
        } else {
            0.90
        };
        peaks.push((hue, raw_s, raw_v));

        for d in -4_i32..=4 {
            let idx = ((b as i32 + d).rem_euclid(BINS as i32)) as usize;
            used[idx] = true;
        }
    }

    let (h0, s0, v0) = peaks[0];
    let primary = hsv_to_rgb(h0, s0.clamp(0.55, 0.96), v0.clamp(0.82, 1.00));

    let left_stop = if peaks.len() >= 2 {
        let (h1, s1, v1) = peaks[1];
        hsv_to_rgb(h1, s1.clamp(0.50, 0.95), v1.clamp(0.76, 0.98))
    } else {
        hsv_to_rgb(
            (h0 - 0.035).rem_euclid(1.0),
            (s0 * 1.05).clamp(0.55, 0.96),
            (v0 * 0.80).clamp(0.60, 0.88),
        )
    };

    // High-energy focal accent stop (stops[2]): #2 deliberate accent if present, else luminous highlight of #1
    let right_stop = if peaks.len() >= 2 {
        let (h1, s1, v1) = peaks[1];
        hsv_to_rgb(h1, s1.clamp(0.58, 0.96), v1.clamp(0.86, 1.00))
    } else {
        hsv_to_rgb(
            (h0 + 0.025).rem_euclid(1.0),
            (s0 * 0.65).clamp(0.32, 0.78),
            (v0 + 0.14).clamp(0.90, 1.00),
        )
    };

    // Deep abyssal linear sky tint derived from primary hue
    let sky = hsv_to_rgb(h0, 0.55, 1.0);
    let bg_rgba = [
        (sky.x as f64) * 0.0012 + 0.0002,
        (sky.y as f64) * 0.0012 + 0.0003,
        (sky.z as f64) * 0.0015 + 0.0005,
        1.0,
    ];

    let scan_grid = Arc::new(build_scan_grid(&scan_img, primary));
    let mood = extract_visual_mood(&small);

    Ok(CoverAtmosphere {
        stops: [
            left_stop.to_array(),
            primary.to_array(),
            right_stop.to_array(),
        ],
        scan_grid,
        bg_rgba,
        mood,
        thumb_rgba,
    })
}

/// Extract visual psychology features (`drama`, `warmth`, `density`) from the 48×48 cover image.
fn extract_visual_mood(img: &image::RgbImage) -> CoverVisualMood {
    let w = img.width().max(1);
    let h = img.height().max(1);
    let n = (w * h) as f32;

    let mut luma_sum = 0.0_f32;
    let mut luma_sq_sum = 0.0_f32;
    let mut dark_frac = 0.0_f32;
    let mut high_sat_frac = 0.0_f32;
    let mut warm_acc = 0.0_f32;
    let mut sat_w_acc = 0.0_f32;
    let mut grad_sum = 0.0_f32;

    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y);
            let r = p[0] as f32 / 255.0;
            let g = p[1] as f32 / 255.0;
            let b = p[2] as f32 / 255.0;
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            luma_sum += luma;
            luma_sq_sum += luma * luma;
            if luma < 0.22 {
                dark_frac += 1.0;
            }
            let (_, s, _) = rgb_to_hsv(r, g, b);
            if s > 0.55 {
                high_sat_frac += 1.0;
            }
            let sw = 0.15 + s;
            warm_acc += (r - b) * sw;
            sat_w_acc += sw;

            if x + 1 < w && y + 1 < h {
                let pr = img.get_pixel(x + 1, y);
                let pd = img.get_pixel(x, y + 1);
                let dx = ((p[0] as f32 - pr[0] as f32).abs()
                    + (p[1] as f32 - pr[1] as f32).abs()
                    + (p[2] as f32 - pd[2] as f32).abs())
                    / (3.0 * 255.0);
                grad_sum += dx;
            }
        }
    }

    let mean_luma = luma_sum / n;
    let std_luma = (luma_sq_sum / n - mean_luma * mean_luma).max(0.0).sqrt();
    let dark_ratio = dark_frac / n;
    let sat_ratio = high_sat_frac / n;

    // High contrast + dark atmospheric tone + strong saturation => dramatic/kinetic cover!
    let drama = (std_luma * 1.95 + dark_ratio * 0.42 + sat_ratio * 0.35 - 0.18).clamp(0.0, 1.0);
    let warmth = ((warm_acc / sat_w_acc.max(1e-4)) * 2.2).clamp(-1.0, 1.0);
    let density = (grad_sum / n * 5.0).clamp(0.0, 1.0);

    CoverVisualMood {
        drama,
        warmth,
        density,
    }
}

/// Convert the 64×64 cover image into vivid, saturation-biased scanline RGB samples:
/// - Applies a smooth perceptual gamma curve `s^0.72` that lifts muted mid-low saturations
///   without over-clipping already-vivid regions;
/// - Softly pulls near-neutral grey/white/beige pixels toward the album's dominant vivid `primary`
///   color so the 3D photon matrix always reflects the cover's rich chromatic identity.
fn build_scan_grid(scan_img: &image::RgbImage, primary: Vec3) -> Vec<[f32; 3]> {
    let mut grid = Vec::with_capacity(SCAN_GRID_W * SCAN_GRID_H);
    for px in scan_img.pixels() {
        let raw = Vec3::new(
            px[0] as f32 / 255.0,
            px[1] as f32 / 255.0,
            px[2] as f32 / 255.0,
        );
        let (h, s, v) = rgb_to_hsv(raw.x, raw.y, raw.z);

        // Smooth perceptual chroma lift: boosts muted colors (0.2 -> 0.31, 0.4 -> 0.52)
        // while leaving already-vivid colors (0.85 -> 0.89) natural and unclipped!
        let s_rich = s.powf(0.72).clamp(0.28, 0.94);
        let v_rich = v.clamp(0.58, 0.98);
        let vivid_px = hsv_to_rgb(h, s_rich, v_rich);

        // Gently pull very dark shadows or near-achromatic grey/white pixels toward the album's vivid primary
        let dark_pull = if v < 0.24 {
            (1.0 - v / 0.24).clamp(0.0, 1.0) * 0.65
        } else {
            0.0
        };
        let neutral_pull = if s < 0.38 {
            ((0.38 - s) / 0.38).powf(1.4) * 0.52
        } else {
            0.0
        };
        let pull = (dark_pull + neutral_pull).clamp(0.0, 0.72);
        let sample = vivid_px.lerp(primary, pull);

        grid.push(sample.to_array());
    }
    grid
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let s = if max > 1e-5 { d / max } else { 0.0 };
    let h = if d < 1e-5 {
        0.0
    } else if (max - r).abs() < 1e-5 {
        ((g - b) / d).rem_euclid(6.0) / 6.0
    } else if (max - g).abs() < 1e-5 {
        ((b - r) / d + 2.0) / 6.0
    } else {
        ((r - g) / d + 4.0) / 6.0
    };
    (h, s, max)
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> Vec3 {
    let h6 = (h.fract() + 1.0).fract() * 6.0;
    let c = v * s;
    let x = c * (1.0 - (h6 % 2.0 - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h6 as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    Vec3::new(r + m, g + m, b + m)
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
