mod inspector;
pub mod lyrics;

use std::path::PathBuf;
#[cfg(not(any(target_os = "windows", target_os = "android")))]
use std::process::Command;
use std::time::Instant;

use egui::{
    Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Pos2, Rect, RichText,
    Sense, Stroke, Vec2,
};

use crate::audio::AudioEngine;
use crate::dsp::AudioFrameMetrics;
use crate::render::{DockGlassSpec, HudGlassSpecs};
use crate::streaming::{MprisCommand, StreamingHub, StreamingSnapshot};
use crate::visual::{ColorPalette, DockPosition, VisualizerScene};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DrawerTab {
    Queue,
    Studio,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SettingsPage {
    Root,
    ColorOptics,
    WavePhysics,
    CameraLyrics,
    Appearance,
    DspEngine,
    AudioSync,
    #[cfg(target_os = "android")]
    AndroidPrivacy,
}

pub struct HudState {
    pub drawer_open: bool,
    pub drawer_tab: DrawerTab,
    pub settings_page: SettingsPage,
    pub show_lyrics: bool,
    pub zen_mode: bool,
    pub inspected_band: usize,
    pub status_toast: Option<String>,
    toast_shown_at: Option<Instant>,
    last_toast_text: String,
    pub cover_texture: Option<egui::TextureHandle>,
    pub prev_cover_texture: Option<egui::TextureHandle>,
    cover_transition: f32,
    pub loaded_cover_version: u64,
    loaded_cover_hash: u64,
    /// Subtle text-only transition when switching tracks (especially within the same album!)
    last_title_text: String,
    title_transition: f32,
    /// Pending UI scale while dragging slider (shows live preview, commits on pointer release!)
    pub pending_ui_scale: Option<f32>,
    /// Live drag-scrub fraction on the progress bar (shows preview time while dragging, commits on release!)
    scrub_frac: Option<f32>,
    pub lyrics_renderer: lyrics::AmllLyricsRenderer,
    pub glass_specs: HudGlassSpecs,
    // Cinema low-intrusion auto-fade & unified snappy UI animation curves (never block input!)
    /// Two-phase droplet morph progress (`0.0` = dissolved into border, `1.0` = full dock)
    hud_alpha: f32,
    /// Two-phase droplet morph progress (`0.0` = dissolved into border, `1.0` = full drawer)
    drawer_alpha: f32,
    /// Unified upper-sky stage mix: `0.0` = Lyrics Stage, `1.0` = Album Showcase Stage
    stage_mix: f32,
    stage_mix_vel: f32,
    /// Smooth gliding segmented-tab pill position (`0.0` = Queue, `1.0` = Studio)
    tab_slide: f32,
    /// Snappy settings sub-page transition (`0.0..1.0`) & slide direction (`+1` forward, `-1` back)
    pub page_anim: f32,
    pub page_dir: f32,
    last_settings_page: SettingsPage,
    /// Album color-infusion radial wavefront state (`0.0..1.0`)
    ripple_prog: f32,
    ripple_origin: [f32; 2],
    ripple_scale: f32,
    /// Adaptive track loudness EMA + outro calm accumulator + long-interlude chord-drift tracker
    track_avg_rms: f32,
    outro_calm_secs: f32,
    last_interlude_key: u64,
    /// Per-episode active-playback showcase cap so the 3D photon sea ALWAYS remains the star!
    showcase_episode_key: u64,
    showcase_episode_secs: f32,
    was_want_showcase: bool,
    was_in_long_interlude: bool,
    last_pointer_pos: Option<Pos2>,
    pub last_interaction: Instant,
    /// Current detected audio output device key (for per-device latency profiles).
    pub active_audio_device: String,
    /// Tap-to-Sync calibration samples in milliseconds.
    pub cal_taps_ms: Vec<f32>,
    pub cal_last_recorded_tick: u64,
    pub cal_last_sample_ms: Option<f32>,
    cal_last_visual_tick: u64,
    last_palette_seen: Option<ColorPalette>,
    last_param_hash: u64,
    last_pluck_at: Instant,
    #[cfg(target_os = "android")]
    loopback_enabled_at: Option<Instant>,
}

impl HudState {
    pub fn toggle_drawer(&mut self, tab: DrawerTab) {
        if self.drawer_open && self.drawer_tab == tab {
            self.drawer_open = false;
        } else {
            self.drawer_tab = tab;
            self.drawer_open = true;
            self.last_interaction = Instant::now();
        }
    }

    /// Restore HUD / drawer visibility cleanly when returning from another Android app or
    /// system permission dialog so controls never get stuck invisible mid-retreat animation.
    pub fn reset_on_resume(&mut self) {
        self.last_interaction = Instant::now();
        self.last_pointer_pos = None;
        self.scrub_frac = None;
        self.pending_ui_scale = None;
        if self.drawer_open {
            self.drawer_alpha = self.drawer_alpha.max(0.88);
        } else {
            self.hud_alpha = self.hud_alpha.max(0.88);
        }
    }
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            drawer_open: false,
            drawer_tab: DrawerTab::Studio,
            settings_page: SettingsPage::Root,
            show_lyrics: true,
            zen_mode: false,
            inspected_band: 57, // A4 = 440 Hz
            status_toast: None,
            toast_shown_at: None,
            last_toast_text: String::new(),
            cover_texture: None,
            prev_cover_texture: None,
            cover_transition: 1.0,
            loaded_cover_version: 0,
            loaded_cover_hash: 0,
            last_title_text: String::new(),
            title_transition: 1.0,
            pending_ui_scale: None,
            scrub_frac: None,
            lyrics_renderer: lyrics::AmllLyricsRenderer::default(),
            glass_specs: HudGlassSpecs::default(),
            hud_alpha: 1.0,
            drawer_alpha: 0.0,
            stage_mix: 0.0,
            stage_mix_vel: 0.0,
            tab_slide: 1.0,
            page_anim: 1.0,
            page_dir: 1.0,
            last_settings_page: SettingsPage::Root,
            ripple_prog: 1.0,
            ripple_origin: [0.32, 0.28],
            ripple_scale: 0.0,
            track_avg_rms: 0.08,
            outro_calm_secs: 0.0,
            last_interlude_key: 0,
            showcase_episode_key: 0,
            showcase_episode_secs: 0.0,
            was_want_showcase: false,
            was_in_long_interlude: false,
            last_pointer_pos: None,
            last_interaction: Instant::now(),
            active_audio_device: "default".to_string(),
            cal_taps_ms: Vec::new(),
            cal_last_recorded_tick: 0,
            cal_last_sample_ms: None,
            cal_last_visual_tick: 0,
            last_palette_seen: None,
            last_param_hash: 0,
            last_pluck_at: Instant::now(),
            #[cfg(target_os = "android")]
            loopback_enabled_at: None,
        }
    }
}

/// Discover and load installed system `.ttf`/`.ttc` fonts as a multi-script fallback chain
/// (Latin/Cyrillic/Greek -> Simplified Chinese -> Korean Hangul -> Japanese -> Traditional Chinese
/// -> Thai/Indic/Symbols) so multilingual track titles & lyrics render crisply with zero `□□` tofu.
/// Note: `egui`'s `ab_glyph` rasterizer requires TrueType outlines (CFF `.otf` fails silently).
pub fn install_system_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let mut seen_paths = std::collections::HashSet::<String>::new();
    let mut loaded_summary: Vec<String> = Vec::new();

    let mut load_font = |key: &str, path: &PathBuf| -> bool {
        let norm = path.to_string_lossy().to_ascii_lowercase();
        if !seen_paths.insert(norm) {
            return false;
        }
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert(key.to_string(), FontData::from_owned(bytes).into());
            loaded_summary.push(format!(
                "{key}={}",
                path.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("?")
            ));
            true
        } else {
            false
        }
    };

    #[cfg(target_os = "windows")]
    let (sans_font, fallback_fonts): (Option<PathBuf>, Vec<(&'static str, PathBuf)>) = {
        let mut dirs: Vec<PathBuf> = Vec::new();
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                dirs.push(PathBuf::from(local).join("Microsoft").join("Windows").join("Fonts"));
            }
        }
        if let Ok(windir) = std::env::var("WINDIR") {
            if !windir.trim().is_empty() {
                dirs.push(PathBuf::from(windir).join("Fonts"));
            }
        }
        let fallback_dir = PathBuf::from(r"C:\Windows\Fonts");
        if !dirs.iter().any(|d| d == &fallback_dir) {
            dirs.push(fallback_dir);
        }

        let find_first = |names: &[&str]| -> Option<PathBuf> {
            for name in names {
                for dir in &dirs {
                    let p = dir.join(name);
                    if p.is_file() {
                        return Some(p);
                    }
                }
            }
            None
        };

        let sans = find_first(&["segoeui.ttf", "arial.ttf", "calibri.ttf", "tahoma.ttf"]);
        let slots: &[(&'static str, &[&str])] = &[
            // Simplified Chinese
            (
                "sys_zh_sc",
                &[
                    "msyh.ttc",
                    "msyh.ttf",
                    "simhei.ttf",
                    "simsun.ttc",
                    "NotoSansSC-Regular.ttf",
                    "NotoSansCJK-Regular.ttc",
                    "wqy-microhei.ttc",
                    "wqy-zenhei.ttc",
                    "DroidSansFallbackFull.ttf",
                ],
            ),
            // Korean Hangul (Malgun Gothic is bundled with Windows 7/8/10/11)
            (
                "sys_ko",
                &[
                    "malgun.ttf",
                    "gulim.ttc",
                    "batang.ttc",
                    "NotoSansKR-Regular.ttf",
                    "NotoSansCJK-Regular.ttc",
                ],
            ),
            // Japanese Kana & JIS Kanji
            (
                "sys_ja",
                &[
                    "YuGothR.ttc",
                    "YuGothM.ttc",
                    "meiryo.ttc",
                    "msgothic.ttc",
                    "NotoSansJP-Regular.ttf",
                    "NotoSansCJK-Regular.ttc",
                ],
            ),
            // Traditional Chinese (fills HK/TW glyphs missing from msyh)
            (
                "sys_zh_tc",
                &[
                    "msjh.ttc",
                    "msjh.ttf",
                    "mingliu.ttc",
                    "NotoSansTC-Regular.ttf",
                ],
            ),
            // Thai / Lao / Khmer, Indic scripts, and musical/UI symbols
            ("sys_th", &["leelawui.ttf", "tahoma.ttf"]),
            ("sys_indic", &["Nirmala.ttf"]),
            ("sys_sym", &["seguisym.ttf"]),
        ];

        let mut list = Vec::new();
        for &(key, candidates) in slots {
            if let Some(p) = find_first(candidates) {
                list.push((key, p));
            }
        }
        (sans, list)
    };

    #[cfg(target_os = "android")]
    let (sans_font, fallback_fonts): (Option<PathBuf>, Vec<(&'static str, PathBuf)>) = {
        let pick_first = |candidates: &[&str]| -> Option<PathBuf> {
            candidates
                .iter()
                .map(PathBuf::from)
                .find(|p| p.is_file())
        };
        let sans = pick_first(&[
            "/system/fonts/Roboto-Regular.ttf",
            "/system/fonts/RobotoStatic-Regular.ttf",
            "/system/fonts/DroidSans.ttf",
        ]);
        let mut list = Vec::new();
        if let Some(p) = pick_first(&[
            "/system/fonts/NotoSansCJK-Regular.ttc",
            "/system/fonts/NotoSerifCJK-Regular.ttc",
            "/system/fonts/DroidSansFallback.ttf",
        ]) {
            list.push(("sys_cjk", p));
        }
        if let Some(p) = pick_first(&[
            "/system/fonts/NotoSansThai-Regular.ttf",
            "/system/fonts/NotoSansThaiUI-Regular.ttf",
        ]) {
            list.push(("sys_th", p));
        }
        if let Some(p) = pick_first(&[
            "/system/fonts/NotoSansArabic-Regular.ttf",
            "/system/fonts/NotoNaskhArabic-Regular.ttf",
        ]) {
            list.push(("sys_ar", p));
        }
        (sans, list)
    };

    #[cfg(not(any(target_os = "windows", target_os = "android")))]
    let (sans_font, fallback_fonts): (Option<PathBuf>, Vec<(&'static str, PathBuf)>) = {
        let query_fc_match = |pattern: &str| -> Option<PathBuf> {
            let out = Command::new("fc-match")
                .args(["-f", "%{file}\n", pattern])
                .output()
                .ok()?;
            if !out.status.success() {
                return None;
            }
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if s.is_empty() { None } else { Some(PathBuf::from(s)) }
        };

        // Find a TrueType (.ttf/.ttc) font for a given fontconfig language tag (preferring Regular)
        let find_lang_ttf = |lang_query: &str, fallbacks: &[&str]| -> Option<PathBuf> {
            if let Ok(out) = Command::new("fc-list")
                .args([lang_query, "file"])
                .output()
            {
                if out.status.success() {
                    let text = String::from_utf8_lossy(&out.stdout);
                    let mut ttf_paths: Vec<PathBuf> = text
                        .lines()
                        .filter_map(|l| l.split(':').next())
                        .map(|p| p.trim())
                        .filter(|p| {
                            let lower = p.to_ascii_lowercase();
                            lower.ends_with(".ttf") || lower.ends_with(".ttc")
                        })
                        .map(PathBuf::from)
                        .collect();
                    // Prefer .ttf + Regular, non-italic, non-bold weights first
                    ttf_paths.sort_by_key(|p| {
                        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
                        let mut score = 10;
                        if name.ends_with(".ttc") { score += 1; }
                        if name.contains("regular") { score -= 6; }
                        if name.contains("italic") { score += 5; }
                        if name.contains("bold") || name.contains("thin") || name.contains("extra") || name.contains("light") { score += 3; }
                        score
                    });
                    if let Some(best) = ttf_paths.into_iter().next() {
                        return Some(best);
                    }
                }
            }
            for p in fallbacks {
                let pb = PathBuf::from(p);
                if pb.exists() {
                    return Some(pb);
                }
            }
            None
        };

        let sans = query_fc_match("sans-serif:style=Regular")
            .or_else(|| query_fc_match("sans-serif"))
            .filter(|p| {
                let lower = p.to_string_lossy().to_ascii_lowercase();
                lower.ends_with(".ttf") || lower.ends_with(".ttc")
            });

        let mut list = Vec::new();
        let zh_fallbacks = [
            "/usr/share/fonts/MapleMono-CN/MapleMono-CN-Regular.ttf",
            "/usr/share/fonts/MapleMono-CN-unhinted/MapleMono-CN-Regular.ttf",
            "/usr/share/fonts/wenquanyi/wqy-zenhei/wqy-zenhei.ttf",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        ];
        if let Some(p) = find_lang_ttf(":lang=zh", &zh_fallbacks) {
            list.push(("sys_zh", p));
        }
        if let Some(p) = find_lang_ttf(":lang=ko", &[]) {
            list.push(("sys_ko", p));
        }
        if let Some(p) = find_lang_ttf(":lang=ja", &[]) {
            list.push(("sys_ja", p));
        }
        if let Some(p) = find_lang_ttf(":lang=th", &[]) {
            list.push(("sys_th", p));
        }
        (sans, list)
    };

    // 1. Load system Sans (if TTF/TTC) for clean Latin/Cyrillic/Greek proportional UI
    let mut prop_insert_pos = 0usize;
    if let Some(p) = sans_font {
        if load_font("sys_sans", &p) {
            fonts
                .families
                .entry(FontFamily::Proportional)
                .or_default()
                .insert(0, "sys_sans".to_string());
            prop_insert_pos = 1;
        }
    }

    // 2. Append multilingual TrueType fallback chain (ZH -> KO -> JA -> TC -> extra)
    //    for BOTH Proportional and Monospace so CJK/Hangul/etc. always resolve before built-in Latin-only fonts.
    let mut mono_insert_pos = 0usize;
    for (key, path) in fallback_fonts {
        if load_font(key, &path) {
            fonts
                .families
                .entry(FontFamily::Proportional)
                .or_default()
                .insert(prop_insert_pos, key.to_string());
            prop_insert_pos += 1;

            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .insert(mono_insert_pos, key.to_string());
            mono_insert_pos += 1;
        }
    }

    if !loaded_summary.is_empty() {
        log::info!("Loaded system fonts: {}", loaded_summary.join(", "));
    }

    ctx.set_fonts(fonts);
    // Disable integer pixel snapping on text quads so slow 180 Hz spring scrolling & word
    // float-up glide with true GPU sub-pixel bilinear precision instead of 15–30 Hz 1px steps!
    ctx.tessellation_options_mut(|opts| {
        opts.round_text_to_pixels = false;
    });
}

/// Draw the clean desktop-native floating Glass Dock HUD, floating synced lyrics,
/// and optional Playlist (`[P]`) & Math/DSP Inspector (`[M]`) drawers.
#[allow(clippy::too_many_arguments)]
pub fn draw_hud(
    ctx: &egui::Context,
    hud: &mut HudState,
    audio: &AudioEngine,
    streaming: &mut StreamingHub,
    stream_snap: &StreamingSnapshot,
    scene: &mut VisualizerScene,
    metrics: &AudioFrameMetrics,
    frame_dt: f32,
    fps: f32,
) {
    // Apply user-tunable UI & font scale ONLY when it actually changes (avoids per-frame layout invalidation!)
    let desired_zoom = scene.config.ui_scale.clamp(0.85, 1.60);
    if (ctx.zoom_factor() - desired_zoom).abs() > 1e-4 {
        ctx.set_zoom_factor(desired_zoom);
    }

    // Upload new album cover ONLY when the artwork bytes actually changed (content hash):
    // - Different album: smooth 0.48s cover crossfade + full GPU album color-infusion radial wave!
    // - Same album (next track on same album): cover stays grounded (zero redundant animation!), only text glides!
    let mut new_album_arrived = false;
    let cover_key = (stream_snap.atmosphere_version << 1) | u64::from(streaming.loopback_active);
    if cover_key != hud.loaded_cover_version {
        hud.loaded_cover_version = cover_key;
        let new_hash = stream_snap
            .atmosphere
            .thumb_rgba
            .as_ref()
            .map(|(w, h, rgba)| hash_cover_rgba(*w, *h, rgba))
            .unwrap_or(0);
        if new_hash != hud.loaded_cover_hash {
            let had_prev = hud.loaded_cover_hash != 0;
            hud.loaded_cover_hash = new_hash;
            hud.prev_cover_texture = hud.cover_texture.take();
            hud.cover_transition = 0.0;
            if let Some((w, h, ref rgba)) = stream_snap.atmosphere.thumb_rgba {
                let color_img = egui::ColorImage::from_rgba_unmultiplied([w, h], rgba);
                hud.cover_texture = Some(ctx.load_texture(
                    format!("album_cover_{new_hash}"),
                    color_img,
                    egui::TextureOptions::LINEAR,
                ));
                if had_prev {
                    new_album_arrived = true;
                }
            } else {
                hud.cover_texture = None;
            }
        }
    }
    if hud.cover_transition < 1.0 {
        hud.cover_transition = (hud.cover_transition + frame_dt.clamp(1e-4, 0.05) / 0.48).min(1.0);
        if hud.cover_transition >= 1.0 {
            hud.prev_cover_texture = None;
        }
    }
    let cover_t = ease_out_cubic(hud.cover_transition);

    let screen = ctx.screen_rect();
    if !screen.is_finite() || screen.width() < 2.0 || screen.height() < 2.0 {
        return;
    }

    // Auto-stop the calibration metronome if the user leaves the AudioSync subpage or closes the drawer
    let (cal_active, _, cal_tick_count, cal_beat_in_bar) = audio.calibration_tick_info();
    if (!hud.drawer_open
        || hud.drawer_tab != DrawerTab::Studio
        || hud.settings_page != SettingsPage::AudioSync)
        && cal_active
    {
        audio.stop_calibration_metronome();
        hud.cal_taps_ms.clear();
        hud.cal_last_sample_ms = None;
    } else if cal_active && cal_tick_count > 0 && cal_tick_count != hud.cal_last_visual_tick {
        hud.cal_last_visual_tick = cal_tick_count;
        scene.trigger_calibration_beat(cal_beat_in_bar);
    }

    // Trigger radial color-infusion ripple from the right settings drawer whenever user switches palette
    if let Some(prev_pal) = hud.last_palette_seen {
        if prev_pal != scene.config.palette {
            hud.ripple_prog = 0.0;
            hud.ripple_origin = [0.82, 0.45];
            hud.ripple_scale = 0.85;
            scene.trigger_param_pluck(0.32);
        }
    }
    hud.last_palette_seen = Some(scene.config.palette);

    // Detect wave/optical parameter tweaks while idle -> inject throttled virtual pluck wave!
    {
        let mut h: u64 = 0xcbf29ce484222325;
        for bits in [
            scene.config.wave_speed.to_bits() as u64,
            scene.config.height_scale.to_bits() as u64,
            scene.config.spatial_decay.to_bits() as u64,
            scene.config.attack_tau.to_bits() as u64,
            scene.config.decay_tau.to_bits() as u64,
            scene.config.bloom_intensity.to_bits() as u64,
            scene.config.brightness_gain.to_bits() as u64,
            scene.config.layout as u64,
            scene.config.wave_physics as u64,
        ] {
            h ^= bits;
            h = h.wrapping_mul(0x100000001b3);
        }
        if hud.last_param_hash != 0
            && h != hud.last_param_hash
            && hud.last_pluck_at.elapsed().as_secs_f32() > 0.18
        {
            hud.last_pluck_at = Instant::now();
            scene.trigger_param_pluck(0.46);
        }
        hud.last_param_hash = h;
    }
    let is_streaming = streaming.loopback_active;

    let need_playlist = hud.drawer_open && hud.drawer_tab == DrawerTab::Queue;
    let (
        playing,
        mut volume,
        playlist_titles,
        playlist_len,
        local_title,
        local_artist,
        current_track,
        playhead,
        total_samples,
        track_sr,
        local_pos_smooth,
    ) = {
        let ctrl = audio.lock_control();
        let len = ctrl.playlist.len();
        let titles: Vec<String> = if need_playlist {
            ctrl.playlist
                .iter()
                .map(|t| format!("{}  ({:.1} kHz)", t.title, t.sample_rate as f32 / 1000.0))
                .collect()
        } else {
            Vec::new()
        };
        let track = ctrl.active_track.clone();
        let entry = ctrl.playlist.get(ctrl.current_track);
        let l_title = track
            .as_ref()
            .map(|t| t.title.clone())
            .or_else(|| entry.map(|e| e.title.clone()))
            .unwrap_or_default();
        let l_artist = if ctrl.loading_track && track.is_none() {
            "正在解码...".to_string()
        } else {
            track
                .as_ref()
                .map(|t| t.artist.clone())
                .or_else(|| entry.map(|e| e.artist.clone()))
                .unwrap_or_default()
        };
        let total = track.as_ref().map(|t| t.samples.len()).unwrap_or(0);
        let sr = track
            .as_ref()
            .map(|t| t.sample_rate)
            .or_else(|| entry.map(|e| e.sample_rate))
            .unwrap_or(48_000);
        let smooth_pos = track.as_ref().map(|tr| {
            let base = ctrl.playhead_sample as f64 / tr.sample_rate.max(1) as f64;
            if ctrl.playing {
                (base + ctrl.playhead_updated_at.elapsed().as_secs_f64().min(0.08))
                    .min(tr.duration_sec())
            } else {
                base
            }
        });
        (
            ctrl.playing,
            ctrl.volume,
            titles,
            len,
            l_title,
            l_artist,
            ctrl.current_track,
            ctrl.playhead_sample,
            total,
            sr,
            smooth_pos,
        )
    };

    // Unified playback & identity snapshot shared by Lyrics, Cinematic Showcase, and Floating Dock
    let active_playing = if is_streaming {
        stream_snap.track.as_ref().map(|t| t.is_playing).unwrap_or(false)
    } else {
        playing
    };
    let (cur_sec, total_sec, progress) = if is_streaming {
        if let Some(ref tr) = stream_snap.track {
            let p = tr.interpolated_position();
            let frac = if tr.length_sec > 0.1 {
                (p / tr.length_sec).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            (p, tr.length_sec, frac)
        } else {
            (0.0, 0.0, 0.0)
        }
    } else {
        let sr = track_sr.max(1) as f64;
        let c = local_pos_smooth.unwrap_or(playhead as f64 / sr);
        let tot = total_samples as f64 / sr;
        let frac = if total_samples > 0 {
            (playhead as f32 / total_samples as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (c, tot, frac)
    };
    let (title_txt, sub_txt, has_track) = if is_streaming {
        if let Some(ref tr) = stream_snap.track {
            let sub = if tr.artist.is_empty() {
                format!("{} · {:.1} kHz", tr.player_name, metrics.sample_rate / 1000.0)
            } else {
                format!("{} · {}", tr.artist, tr.player_name)
            };
            (tr.title.clone(), sub, !tr.title.is_empty())
        } else {
            ("等待播放器".to_string(), streaming.loopback_status.clone(), false)
        }
    } else if !local_title.is_empty() {
        let sub = if local_artist.is_empty() {
            format!("本地无损 · {:.1} kHz", track_sr as f32 / 1000.0)
        } else {
            format!("{} · {:.1} kHz", local_artist, track_sr as f32 / 1000.0)
        };
        (local_title.clone(), sub, true)
    } else {
        #[cfg(target_os = "android")]
        let hint = "点击右侧设置导入音频或开启监听".to_string();
        #[cfg(not(target_os = "android"))]
        let hint = "拖入音频文件或开启监听".to_string();
        ("Arualis".to_string(), hint, false)
    };

    // Cover-adaptive pearlescent accent color (zero hard-coded cyan-blue!)
    let raw_acc = stream_snap.atmosphere.stops[1];
    let acc_r = ((raw_acc[0].clamp(0.0, 1.0) * 0.65 + 0.35) * 255.0) as u8;
    let acc_g = ((raw_acc[1].clamp(0.0, 1.0) * 0.65 + 0.35) * 255.0) as u8;
    let acc_b = ((raw_acc[2].clamp(0.0, 1.0) * 0.65 + 0.35) * 255.0) as u8;
    let accent_col = |a: f32| -> Color32 {
        Color32::from_rgba_unmultiplied(acc_r, acc_g, acc_b, (a.clamp(0.0, 1.0) * 255.0) as u8)
    };

    // Responsive Desktop vs Mobile/Narrow-Window layout detection (foundation for mobile port!)
    // Dragging the desktop window narrow (< 560pt or portrait aspect) switches seamlessly to Mobile UI.
    let is_compact = screen.width() < 560.0
        || (screen.width() < 760.0 && screen.width() < screen.height() * 0.80);
    let is_short_landscape = !is_compact && screen.height() < 500.0;

    // Compute drawer two-phase droplet morph progress up front (snappy open 0.26s, graceful close 0.46s)
    // so BOTH the sky Album Showcase AND Lyrics smoothly glide aside on desktop!
    let dt_clamped = frame_dt.clamp(1e-4, 0.05);
    let drawer_want = hud.drawer_open && !hud.zen_mode;
    if drawer_want {
        hud.drawer_alpha = (hud.drawer_alpha + dt_clamped / 0.26).min(1.0);
    } else {
        hud.drawer_alpha = (hud.drawer_alpha - dt_clamped / 0.46).max(0.0);
    }
    let da = hud.drawer_alpha.clamp(0.0, 1.0);
    let da_eased = ease_out_cubic(((da - 0.25) / 0.75).clamp(0.0, 1.0));
    let drawer_w = if is_compact {
        (screen.width() - 20.0).max(260.0).round()
    } else if is_short_landscape {
        (screen.width() * 0.42)
            .clamp(290.0, 360.0)
            .min((screen.width() - 48.0).max(260.0))
            .round()
    } else {
        (screen.width() * 0.28)
            .clamp(336.0, 396.0)
            .min((screen.width() - 36.0).max(280.0))
            .round()
    };
    let avail_w = if is_compact {
        screen.width()
    } else {
        (screen.width() - da_eased * (drawer_w + 26.0)).max(360.0)
    };

    // Feed continuous UI context to the 3D optical sea & critically-damped camera gimbal
    let drawer_right_shift = if is_compact { 0.0 } else { da_eased };
    let in_studio = hud.drawer_open && hud.drawer_tab == DrawerTab::Studio && !hud.zen_mode;
    let preview_elevate = in_studio
        && matches!(
            hud.settings_page,
            SettingsPage::WavePhysics | SettingsPage::DspEngine | SettingsPage::AudioSync
        );
    let inspected_band_u = if in_studio && hud.settings_page == SettingsPage::DspEngine {
        let denom = metrics.active_bands.saturating_sub(1).max(1) as f32;
        Some((hud.inspected_band as f32 / denom).clamp(0.05, 0.95))
    } else {
        None
    };
    scene.set_ui_interaction_context(
        drawer_right_shift,
        preview_elevate,
        hud.zen_mode,
        inspected_band_u,
    );

    // Musical BPM & Energy-Aware Upper-Sky Stage Choreography (`stage_mix`: 0.0 = Lyrics, 1.0 = Album Showcase):
    // 1) Instrumental / No-lyrics tracks: opening title card for 16 beats (6.5s..10.5s), then pure 3D wave
    // 2) Songs with lyrics:
    //    - Intro: only if first lyric >= max(8 beats, 4.5s), yielding 1.6s before singing starts
    //    - Long Interlude: if gap between lines >= max(16 beats, 14s), reveal showcase mid-bridge + gently drift cover color chord!
    //    - Outro: never interrupt an energetic instrumental outro; wait until music actually calms down or final 2s!
    //    - Paused: always showcase gracefully
    let audio_delay_sec = scene.config.audio_sync_delay_ms.clamp(0.0, 500.0) as f64 / 1000.0;
    let adj_pos = (cur_sec - audio_delay_sec + scene.config.lyric_offset_sec as f64).max(0.0);
    let bpm = metrics.estimated_bpm.clamp(55.0, 200.0) as f64;
    let beat_sec = 60.0 / bpm;

    // Track-info text-only micro-transition (runs cleanly even on same-album track switches!)
    if title_txt != hud.last_title_text {
        hud.last_title_text = title_txt.clone();
        hud.title_transition = 0.0;
        hud.track_avg_rms = 0.08;
        hud.outro_calm_secs = 0.0;
    }
    if hud.title_transition < 1.0 {
        hud.title_transition = (hud.title_transition + dt_clamped / 0.28).min(1.0);
    }
    let title_t = ease_out_cubic(hud.title_transition);

    // Adaptive loudness baseline for this track (so quiet classical/acoustic tracks are NEVER misclassified as silent!)
    if active_playing && metrics.rms > 0.008 {
        let rms_k = 1.0 - (-dt_clamped * 0.45).exp();
        hud.track_avg_rms += (metrics.rms - hud.track_avg_rms) * rms_k;
    }
    let calm_thresh = (hud.track_avg_rms * 0.28).clamp(0.007, 0.032);
    if metrics.rms < calm_thresh {
        hud.outro_calm_secs = (hud.outro_calm_secs + dt_clamped).min(12.0);
    } else {
        hud.outro_calm_secs = (hud.outro_calm_secs - dt_clamped * 3.5).max(0.0);
    }

    let is_finished = total_sec > 5.0 && cur_sec >= total_sec - 2.0;
    let has_lyrics_lines = !stream_snap.lyrics.lines.is_empty();
    let has_lyrics_stage = hud.show_lyrics && has_lyrics_lines;

    let mut is_long_interlude = false;
    let mut interlude_key: u64 = 0;
    // Maximum showcase hold while actively playing (~16 beats, 7.0s..11.0s) so the 3D photon sea
    // always remains the undisputed star! (Paused / finished tracks stay open indefinitely.)
    let max_showcase_secs = (beat_sec * 16.0).clamp(7.0, 11.0) as f32;

    let (raw_want_showcase, episode_key) = if !has_track {
        (false, 0u64)
    } else if !active_playing || is_finished {
        // Paused or finished: unlimited gallery showcase (key 0 = uncapped)
        (true, 0u64)
    } else if !has_lyrics_lines {
        // Pure instrumental / niche no-lyrics track: opening showcase + quiet ending (capped!)
        let near_end_calm =
            total_sec > 20.0 && cur_sec >= total_sec - 5.0 && hud.outro_calm_secs > 1.2;
        if cur_sec < max_showcase_secs as f64 {
            (true, (stream_snap.track_version << 8) | 1)
        } else if near_end_calm {
            (true, (stream_snap.track_version << 8) | 2)
        } else {
            (false, 0)
        }
    } else {
        let lines = &stream_snap.lyrics.lines;
        let first_t = lines[0].time_sec;
        // Musical 4-beat lyric preparation runway (clamped 2.8s..3.8s) so the cover exits cleanly
        // and lyrics + 3-dot prelude finish their entrance animation before the vocalist enters!
        let lyric_prep = (beat_sec * 4.0).clamp(2.8, 3.8);
        let min_intro = (beat_sec * 8.0).max(lyric_prep + 2.8);
        let is_intro = first_t >= min_intro && adj_pos < (first_t - lyric_prep);

        // Check for an extended instrumental bridge (>= max(16 beats, 14s))
        let min_bridge = (beat_sec * 16.0).max(14.0);
        for (i, pair) in lines.windows(2).enumerate() {
            let gap_start = pair[0].end_sec.max(pair[0].time_sec + 1.5);
            let gap_end = pair[1].time_sec;
            if gap_end - gap_start >= min_bridge
                && adj_pos > gap_start + 2.6
                && adj_pos < gap_end - lyric_prep
            {
                is_long_interlude = true;
                interlude_key = (stream_snap.track_version << 16) ^ (i as u64 + 1);
                break;
            }
        }

        // Post-lyrics outro: only enter if the band has actually calmed down (>= 3 beats quiet)
        let last_end = lines
            .last()
            .map(|l| l.end_sec.max(l.time_sec + 2.5))
            .unwrap_or(0.0);
        let outro_wait = (beat_sec * 6.0).clamp(3.0, 5.5);
        let calm_need = (beat_sec * 3.0).clamp(1.2, 2.5) as f32;
        let is_calm_outro = adj_pos > last_end + outro_wait && hud.outro_calm_secs >= calm_need;

        if is_intro {
            (true, (stream_snap.track_version << 8) | 1)
        } else if is_long_interlude {
            (true, (interlude_key << 8) | 3)
        } else if is_calm_outro {
            (true, (stream_snap.track_version << 8) | 2)
        } else {
            (false, 0)
        }
    };

    let want_showcase = if !raw_want_showcase {
        false
    } else if episode_key == 0 {
        // Paused or song finished: stay visible without timeout
        true
    } else {
        if episode_key != hud.showcase_episode_key {
            hud.showcase_episode_key = episode_key;
            hud.showcase_episode_secs = 0.0;
        }
        hud.showcase_episode_secs += dt_clamped;
        hud.showcase_episode_secs < max_showcase_secs
    };

    // Trigger GPU album color-infusion radial wave on:
    // 1) Genuinely new album cover arriving (full 1.0 wave from cover)
    // 2) Post-long-interlude climax (vocals re-entering after a long bridge -> aggressive color surge + horizon wave!)
    // 3) Sky Album Showcase emerging (intro / long interlude / pause / outro -> soft 0.72 wave radiating from cover!)
    let showcase_just_emerged = want_showcase && !hud.was_want_showcase && hud.stage_mix < 0.25;
    let long_interlude_just_ended =
        hud.was_in_long_interlude && !is_long_interlude && active_playing && !is_finished;

    if new_album_arrived && has_track {
        hud.ripple_prog = 0.0;
        hud.ripple_scale = 1.0;
        hud.ripple_origin = if want_showcase { [0.34, 0.25] } else { [0.27, 0.90] };
    } else if long_interlude_just_ended && has_track {
        // Emotional post-bridge climax: richer, bolder cover color sampling + horizon wave!
        scene.trigger_climax_color_surge();
        hud.ripple_prog = 0.0;
        hud.ripple_scale = 0.92;
        hud.ripple_origin = [0.50, 0.46];
    } else if is_long_interlude && interlude_key != hud.last_interlude_key {
        hud.last_interlude_key = interlude_key;
        scene.nudge_cover_chord();
        hud.ripple_prog = 0.0;
        hud.ripple_scale = 0.72;
        hud.ripple_origin = [0.34, 0.25];
    } else if showcase_just_emerged && has_track {
        hud.ripple_prog = 0.0;
        hud.ripple_scale = 0.72;
        hud.ripple_origin = [0.34, 0.25];
    }
    hud.was_want_showcase = want_showcase;
    hud.was_in_long_interlude = is_long_interlude;
    if hud.ripple_prog < 1.0 {
        hud.ripple_prog = (hud.ripple_prog + dt_clamped / 1.45).min(1.0);
    }
    let rip_eased = {
        let u = 1.0 - hud.ripple_prog.clamp(0.0, 1.0);
        1.0 - u * u * u * u
    };
    let rip_strength = if hud.ripple_prog < 1.0 {
        hud.ripple_scale * (1.0 - smoothstep_unit((hud.ripple_prog - 0.72) / 0.28))
    } else {
        0.0
    };

    // Critically-damped spring for silky, interruptible upper-sky stage handoff
    let mix_target = if want_showcase { 1.0_f32 } else { 0.0_f32 };
    let omega = if want_showcase { 6.2_f32 } else { 8.4_f32 };
    let f = 1.0 + 2.0 * dt_clamped * omega;
    let oo = omega * omega;
    let hoo = dt_clamped * oo;
    let hhoo = dt_clamped * hoo;
    let det_inv = 1.0 / (f + hhoo);
    let next_x = (f * hud.stage_mix + dt_clamped * hud.stage_mix_vel + hhoo * mix_target) * det_inv;
    let next_v = (hud.stage_mix_vel + hoo * (mix_target - hud.stage_mix)) * det_inv;
    hud.stage_mix = next_x.clamp(0.0, 1.0);
    hud.stage_mix_vel = next_v;
    if (hud.stage_mix - mix_target).abs() < 0.003 && hud.stage_mix_vel.abs() < 0.01 {
        hud.stage_mix = mix_target;
        hud.stage_mix_vel = 0.0;
    }

    // Choreographed non-overlapping handoff curves:
    // Showcase exits cleanly (stage_mix: 1.0 -> 0.34), leaving a breath before Lyrics float in (0.62 -> 0.0)
    let sa = smoothstep_unit((hud.stage_mix - 0.34) / 0.66);
    let lyrics_vis = if has_lyrics_stage {
        smoothstep_unit((0.62 - hud.stage_mix) / 0.62)
    } else {
        0.0
    };

    // AMLL-style Spring-Physics Floating Lyrics (unified with Album Showcase handoff!)
    if lyrics_vis > 0.01 {
        let pos_opt = if is_streaming {
            stream_snap.track.as_ref().map(|tr| tr.interpolated_position())
        } else {
            local_pos_smooth
        };
        if let Some(pos) = pos_opt {
            let lyr_pos = (pos + scene.config.lyric_offset_sec as f64).max(0.0);
            let version_key =
                (stream_snap.track_version << 1) | u64::from(is_streaming);
            let lyr_y_offset = ((1.0 - lyrics_vis) * 16.0).round();
            hud.lyrics_renderer.draw(
                ctx,
                &stream_snap.lyrics,
                version_key,
                lyr_pos,
                frame_dt,
                stream_snap.atmosphere.stops[1],
                metrics,
                scene.config.verbatim_lyrics,
                scene.config.show_translation,
                lyrics_vis,
                lyr_y_offset,
                avail_w,
            );
        }
    }

    // Draw Borderless Gallery Album Showcase (unified with Lyrics handoff!):
    // - Desktop: Horizontal split (large left sleeve + right Title & Artist)
    // - Mobile / Narrow Portrait: Vertical centered sleeve + crisp Title & Artist underneath!
    if sa > 0.01 {
        let lift_y = ((1.0 - sa) * -14.0).round();
        let showcase_artist = if is_streaming {
            stream_snap
                .track
                .as_ref()
                .map(|tr| {
                    if tr.artist.is_empty() {
                        tr.player_name.clone()
                    } else {
                        tr.artist.clone()
                    }
                })
                .unwrap_or_default()
        } else {
            local_artist.clone()
        };

        let mut cover_clicked = false;
        let mut cover_right_clicked = false;

        if is_compact {
            let cover_sz = (screen.width() * 0.56).clamp(148.0, 236.0).round();
            let stage_w = (screen.width() - 32.0).max(240.0).round();
            let stage_h = (cover_sz + 92.0).round();
            let stage_x = ((screen.width() - stage_w) * 0.5).round();
            let stage_y = (screen.height() * 0.08).clamp(32.0, 96.0).round() + lift_y;
            let stage_rect =
                Rect::from_min_size(Pos2::new(stage_x, stage_y), Vec2::new(stage_w, stage_h));

            egui::Area::new(egui::Id::new("arualis_album_showcase"))
                .order(egui::Order::Background)
                .fixed_pos(stage_rect.min)
                .default_size(stage_rect.size())
                .show(ctx, |ui| {
                    ui.set_clip_rect(stage_rect);
                    let _ = ui.allocate_exact_size(stage_rect.size(), Sense::hover());
                    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(stage_rect), |ui| {
                        ui.set_clip_rect(stage_rect);
                        ui.vertical_centered(|ui| {
                            ui.spacing_mut().item_spacing.y = 0.0;
                            let (cover_rect, cover_resp) =
                                ui.allocate_exact_size(Vec2::splat(cover_sz), Sense::click());
                            let cover_resp = cover_resp
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(if is_streaming {
                                    "左键：唤起媒体播放器\n右键：复制曲目信息"
                                } else {
                                    "左键：打开播放队列\n右键：复制曲目信息"
                                });
                            let draw_rect = if cover_resp.hovered() {
                                cover_rect.expand(1.5)
                            } else {
                                cover_rect
                            };
                            paint_crossfade_cover(
                                ui,
                                draw_rect,
                                22,
                                hud.cover_texture.as_ref(),
                                hud.prev_cover_texture.as_ref(),
                                cover_t,
                                sa,
                                accent_col(sa),
                            );
                            if cover_resp.clicked() {
                                cover_clicked = true;
                            } else if cover_resp.secondary_clicked() {
                                cover_right_clicked = true;
                            }

                            let txt_a = sa * title_t;
                            ui.add_space(14.0 + ((1.0 - title_t) * 6.0).round());
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&title_txt)
                                        .size(19.5)
                                        .strong()
                                        .color(Color32::from_rgba_unmultiplied(
                                            250,
                                            252,
                                            255,
                                            (txt_a * 250.0) as u8,
                                        )),
                                )
                                .wrap(),
                            );
                            if !showcase_artist.is_empty() {
                                ui.add_space(4.0);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&showcase_artist)
                                            .size(13.5)
                                            .color(Color32::from_rgba_unmultiplied(
                                                222,
                                                230,
                                                244,
                                                (txt_a * 185.0) as u8,
                                            )),
                                    )
                                    .wrap(),
                                );
                            }
                        });
                    });
                });
        } else {
            let cover_sz = if is_short_landscape {
                (screen.height() * 0.34)
                    .clamp(96.0, 140.0)
                    .min((avail_w * 0.30).max(96.0))
                    .round()
            } else {
                (screen.height() * 0.29)
                    .clamp(180.0, 260.0)
                    .min((avail_w * 0.36).max(140.0))
                    .round()
            };
            let stage_w = (avail_w * 0.78)
                .clamp(300.0, 740.0)
                .min((avail_w - 32.0).max(280.0))
                .round();
            let stage_h = (cover_sz + 24.0).round();
            let stage_x = ((avail_w - stage_w) * 0.5).max(16.0).round();
            let stage_y = if is_short_landscape {
                (screen.height() * 0.08).clamp(16.0, 34.0).round() + lift_y
            } else {
                (screen.height() * 0.12).clamp(44.0, 124.0).round() + lift_y
            };
            let stage_rect =
                Rect::from_min_size(Pos2::new(stage_x, stage_y), Vec2::new(stage_w, stage_h));

            egui::Area::new(egui::Id::new("arualis_album_showcase"))
                .order(egui::Order::Background)
                .fixed_pos(stage_rect.min)
                .default_size(stage_rect.size())
                .show(ctx, |ui| {
                    ui.set_clip_rect(stage_rect);
                    let _ = ui.allocate_exact_size(stage_rect.size(), Sense::hover());
                    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(stage_rect), |ui| {
                        ui.set_clip_rect(stage_rect);
                        ui.horizontal_centered(|ui| {
                            ui.spacing_mut().item_spacing.x = 30.0;

                            // LEFT: Large commanding borderless 512px HD rounded album sleeve
                            let (cover_rect, cover_resp) =
                                ui.allocate_exact_size(Vec2::splat(cover_sz), Sense::click());
                            let cover_resp = cover_resp
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(if is_streaming {
                                    "左键：唤起媒体播放器\n右键：复制曲目信息"
                                } else {
                                    "左键：打开播放队列\n右键：复制曲目信息"
                                });
                            let draw_rect = if cover_resp.hovered() {
                                cover_rect.expand(1.5)
                            } else {
                                cover_rect
                            };
                            paint_crossfade_cover(
                                ui,
                                draw_rect,
                                24,
                                hud.cover_texture.as_ref(),
                                hud.prev_cover_texture.as_ref(),
                                cover_t,
                                sa,
                                accent_col(sa),
                            );
                            if cover_resp.clicked() {
                                cover_clicked = true;
                            } else if cover_resp.secondary_clicked() {
                                cover_right_clicked = true;
                            }

                            // RIGHT: Pure poetic Title + Artist (smooth text-only glide on same-album track change!)
                            let info_w = (stage_w - cover_sz - 34.0).max(150.0);
                            let txt_a = sa * title_t;
                            let txt_slide = ((1.0 - title_t) * 8.0).round();
                            ui.vertical(|ui| {
                                ui.set_width(info_w);
                                ui.set_max_width(info_w);
                                ui.add_space((cover_sz * 0.26).round() + txt_slide);
                                ui.spacing_mut().item_spacing.y = 10.0;

                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&title_txt)
                                            .size(26.0)
                                            .strong()
                                            .color(Color32::from_rgba_unmultiplied(
                                                250,
                                                252,
                                                255,
                                                (txt_a * 250.0) as u8,
                                            )),
                                    )
                                    .wrap(),
                                );
                                if !showcase_artist.is_empty() {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&showcase_artist)
                                                .size(15.5)
                                                .color(Color32::from_rgba_unmultiplied(
                                                    222,
                                                    230,
                                                    244,
                                                    (txt_a * 185.0) as u8,
                                                )),
                                        )
                                        .wrap(),
                                    );
                                }
                            });
                        });
                    });
                });
        }
        if cover_clicked {
            #[cfg(target_os = "android")]
            {
                // On touchscreens, tapping the large upper album showcase wakes the dock instead
                // of abruptly jumping out of Arualis into another app by accident.
                hud.last_interaction = Instant::now();
            }
            #[cfg(not(target_os = "android"))]
            if is_streaming {
                streaming.send_command(MprisCommand::Raise);
                let name = stream_snap
                    .track
                    .as_ref()
                    .map(|t| t.player_name.as_str())
                    .unwrap_or("播放器");
                hud.status_toast = Some(format!("已唤起 {name}"));
            } else {
                hud.toggle_drawer(DrawerTab::Queue);
            }
        } else if cover_right_clicked && has_track {
            let copy_str = if showcase_artist.is_empty() {
                title_txt.clone()
            } else {
                format!("{title_txt} - {showcase_artist}")
            };
            ctx.copy_text(copy_str);
            hud.status_toast = Some("已复制曲目信息".to_string());
        }
    }

    hud.glass_specs = HudGlassSpecs {
        showcase_boost: sa,
        color_ripple: [hud.ripple_origin[0], hud.ripple_origin[1], rip_eased, rip_strength],
        ..Default::default()
    };
    if hud.zen_mode {
        return;
    }

    // Track toast expiration (auto-dismiss after 3.6s so chrome stays spotless)
    if let Some(ref msg) = hud.status_toast {
        if *msg != hud.last_toast_text {
            hud.last_toast_text = msg.clone();
            hud.toast_shown_at = Some(Instant::now());
        } else if hud
            .toast_shown_at
            .is_some_and(|t| t.elapsed().as_secs_f32() > 3.6)
        {
            hud.status_toast = None;
            hud.last_toast_text.clear();
            hud.toast_shown_at = None;
        }
    }

    // Cinema Idle Auto-Fade: wake smoothly on pointer movement/click/scroll or open drawer;
    // gently dissolve into the 3D stage after 3.2s of stillness!
    let (ptr_pos, ptr_active) = ctx.input(|i| {
        let p = i.pointer.hover_pos().or_else(|| i.pointer.interact_pos());
        let act = i.pointer.any_down()
            || i.pointer.any_pressed()
            || i.pointer.any_released()
            || i.raw_scroll_delta.length_sq() > 0.1
            || i.events.iter().any(|e| matches!(e, egui::Event::Touch { .. }));
        (p, act)
    });
    let moved = match (ptr_pos, hud.last_pointer_pos) {
        (Some(a), Some(b)) => a.distance_sq(b) > 2.0,
        (Some(_), None) => true,
        _ => false,
    };
    if moved || ptr_active {
        hud.last_pointer_pos = ptr_pos;
        hud.last_interaction = Instant::now();
    }
    // Compute floating dock target rect & border droplet anchor from Desktop DockPosition or Mobile Compact layout
    let dock_h = if is_compact {
        136.0_f32
    } else if is_short_landscape {
        82.0_f32
    } else {
        86.0_f32
    };
    let dock_w = if is_compact {
        (screen.width() - 24.0).max(260.0).round()
    } else if is_short_landscape {
        (screen.width() * 0.76)
            .clamp(520.0, 660.0)
            .min((screen.width() - 32.0).max(320.0))
            .round()
    } else {
        (screen.width() * 0.56)
            .clamp(520.0, 720.0)
            .min((screen.width() - 36.0).max(320.0))
            .round()
    };
    let (safe_l, safe_t, safe_r, safe_b) = safe_area_insets(ctx);
    let _ = safe_l;
    let (dock_x, dock_y, dock_border_anchor) = if is_compact {
        let x = ((screen.width() - dock_w) * 0.5).round();
        let y = (screen.height() - dock_h - 16.0_f32.max(safe_b + 8.0)).round();
        (x, y, Pos2::new(x + dock_w * 0.5, screen.bottom() + 10.0))
    } else if is_short_landscape {
        let x = ((screen.width() - dock_w) * 0.5).round();
        let y = (screen.height() - dock_h - 10.0_f32.max(safe_b * 0.5 + 8.0))
            .max(10.0_f32.max(safe_t * 0.5 + 6.0))
            .round();
        (x, y, Pos2::new(x + dock_w * 0.5, screen.bottom() + 10.0))
    } else {
        match scene.config.dock_position {
            DockPosition::BottomCenter => {
                let x = ((screen.width() - dock_w) * 0.5).round();
                let y = (screen.height() - dock_h - 20.0).round();
                (x, y, Pos2::new(x + dock_w * 0.5, screen.bottom() + 10.0))
            }
            DockPosition::BottomRaised => {
                let x = ((screen.width() - dock_w) * 0.5).round();
                let y = (screen.height() - dock_h - 92.0).max(20.0).round();
                (x, y, Pos2::new(x + dock_w * 0.5, screen.bottom() + 10.0))
            }
            DockPosition::TopCenter => {
                let x = ((screen.width() - dock_w) * 0.5).round();
                let y = 20.0_f32;
                (x, y, Pos2::new(x + dock_w * 0.5, -10.0))
            }
            DockPosition::BottomLeft => {
                let x = 22.0_f32;
                let y = (screen.height() - dock_h - 22.0).round();
                (x, y, Pos2::new(-10.0, y + dock_h * 0.5))
            }
            DockPosition::BottomRight => {
                let x = (screen.width() - dock_w - 22.0).max(18.0).round();
                let y = (screen.height() - dock_h - 22.0).round();
                (x, y, Pos2::new(screen.right() + 10.0, y + dock_h * 0.5))
            }
        }
    };
    let dock_rect = Rect::from_min_size(Pos2::new(dock_x, dock_y), Vec2::new(dock_w, dock_h));
    let hovering_dock_zone = ptr_pos.is_some_and(|p| dock_rect.expand(24.0).contains(p));
    // In compact portrait OR short landscape mobile mode, yield the bottom dock whenever the drawer is open!
    // On touch devices (Android / compact mobile), give a generous 6.0s idle window before auto-fade
    // so controls never vanish mid-operation, and wake immediately on any tap.
    let idle_timeout = if cfg!(target_os = "android") || is_compact || is_short_landscape {
        6.0
    } else {
        3.2
    };
    let keep_awake = if (is_compact || is_short_landscape) && hud.drawer_open {
        false
    } else {
        hud.drawer_open
            || !active_playing
            || hovering_dock_zone
            || hud.last_interaction.elapsed().as_secs_f32() < idle_timeout
    };
    // Two-phase asymmetric droplet morph for bottom dock:
    // Snappy wake (0.26s) so controls are immediately clickable; poetic unhurried condensation (0.48s) into bottom edge!
    if keep_awake {
        hud.hud_alpha = (hud.hud_alpha + dt_clamped / 0.26).min(1.0);
    } else {
        hud.hud_alpha = (hud.hud_alpha - dt_clamped / 0.48).max(0.0);
    }

    // Unified Borderless Soft-Rounded Frosted Glass Theme (ZERO harsh wireframe strokes!)
    // Surfaces are separated purely by soft tonal luminance & generous rounded pill/squircle corners.
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgba_unmultiplied(14, 16, 24, 242);
    visuals.window_stroke = Stroke::NONE;
    visuals.window_corner_radius = CornerRadius::same(16);
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.extreme_bg_color = Color32::from_rgba_unmultiplied(10, 12, 19, 238);
    visuals.faint_bg_color = Color32::from_rgba_unmultiplied(20, 24, 34, 200);

    visuals.widgets.noninteractive.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 10);
    visuals.widgets.noninteractive.bg_stroke = Stroke::NONE;
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(232, 238, 248));
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(12);

    visuals.widgets.inactive.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 14);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 12);
    visuals.widgets.inactive.bg_stroke = Stroke::NONE;
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(242, 246, 254));
    visuals.widgets.inactive.corner_radius = CornerRadius::same(12);

    visuals.widgets.hovered.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 26);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 22);
    visuals.widgets.hovered.bg_stroke = Stroke::NONE;
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.2_f32, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(12);

    visuals.widgets.active.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 38);
    visuals.widgets.active.bg_stroke = Stroke::NONE;
    visuals.widgets.active.fg_stroke = Stroke::new(1.5_f32, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(12);

    visuals.widgets.open.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 24);
    visuals.widgets.open.bg_stroke = Stroke::NONE;
    visuals.widgets.open.fg_stroke = Stroke::new(1.2_f32, Color32::WHITE);
    visuals.widgets.open.corner_radius = CornerRadius::same(12);

    visuals.selection.bg_fill = accent_col(0.65);
    visuals.selection.stroke = Stroke::NONE;
    visuals.slider_trailing_fill = true;
    ctx.set_visuals(visuals);

    #[cfg_attr(target_os = "android", allow(unused_mut))]
    let mut open_files: Option<Vec<PathBuf>> = None;
    let ha = hud.hud_alpha.clamp(0.0, 1.0);
    let _ = fps;

    // Subtle auto-fading toast pill positioned dynamically to NEVER overlap dock, drawer, or notch!
    if let Some(ref toast) = hud.status_toast {
        let age = hud.toast_shown_at.map(|t| t.elapsed().as_secs_f32()).unwrap_or(0.0);
        let t_alpha = if age < 0.2 {
            age / 0.2
        } else if age > 3.0 {
            ((3.6 - age) / 0.6).clamp(0.0, 1.0)
        } else {
            1.0
        };
        if t_alpha > 0.02 {
            let max_toast_w = (avail_w - 36.0).clamp(180.0, 420.0);
            let toast_area = if is_compact {
                if hud.drawer_open {
                    egui::Area::new(egui::Id::new("arualis_toast_pill"))
                        .order(egui::Order::Tooltip)
                        .anchor(Align2::CENTER_TOP, Vec2::new(0.0, 34.0_f32.max(safe_t + 10.0)))
                } else {
                    let y_off = -(screen.height() - dock_rect.top() + 14.0).max(28.0);
                    egui::Area::new(egui::Id::new("arualis_toast_pill"))
                        .order(egui::Order::Tooltip)
                        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, y_off))
                }
            } else if scene.config.dock_position == DockPosition::TopCenter {
                let x_off = (avail_w - screen.width()) * 0.5;
                let y_off = dock_rect.bottom() + 14.0;
                egui::Area::new(egui::Id::new("arualis_toast_pill"))
                    .order(egui::Order::Tooltip)
                    .anchor(Align2::CENTER_TOP, Vec2::new(x_off, y_off))
            } else {
                let x_off = (avail_w - screen.width()) * 0.5;
                let y_off = if hud.hud_alpha > 0.1 {
                    -(screen.height() - dock_rect.top() + 14.0).max(24.0)
                } else {
                    -24.0
                };
                egui::Area::new(egui::Id::new("arualis_toast_pill"))
                    .order(egui::Order::Tooltip)
                    .anchor(Align2::CENTER_BOTTOM, Vec2::new(x_off, y_off))
            };
            toast_area
                .interactable(false)
                .show(ctx, |ui| {
                    ui.set_max_width(max_toast_w);
                    egui::Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(10, 12, 18, (t_alpha * 220.0) as u8))
                        .stroke(Stroke::new(
                            1.0_f32,
                            Color32::from_rgba_unmultiplied(255, 255, 255, (t_alpha * 48.0) as u8),
                        ))
                        .corner_radius(CornerRadius::same(14))
                        .inner_margin(egui::Margin::symmetric(14, 6))
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(toast)
                                        .size(11.5)
                                        .color(Color32::from_rgba_unmultiplied(
                                            242,
                                            246,
                                            254,
                                            (t_alpha * 240.0) as u8,
                                        )),
                                )
                                .wrap(),
                            );
                        });
                });
        }
    }

    // ==================== 2. GPU-FROSTED GLASS CAPSULE DOCK (Two-Phase Droplet Morph) ====================
    let dock_top_y = if scene.config.dock_position == DockPosition::TopCenter {
        screen.height() - 18.0
    } else {
        dock_rect.top()
    };
    if ha > 0.004 {
        // Phase 1 (0..0.36): frosted droplet emerges from / melts into the nearest screen border
        // Phase 2 (0.30..1.0): droplet smoothly expands into full capsule / condenses back into droplet
        let dock_morph = eval_droplet_morph(
            ha,
            dock_rect,
            dock_border_anchor,
            Vec2::new(56.0, 34.0),
            26.0,
        );
        hud.glass_specs.dock = dock_morph.glass;

        let ha_ui = dock_morph.content_alpha;
        if ha_ui > 0.02 {
            let ha = ha_ui;
            let dock_inner = Rect::from_min_max(
                Pos2::new(dock_rect.left() + 18.0, dock_rect.top() + 10.0),
                Pos2::new(dock_rect.right() - 18.0, dock_rect.bottom() - 10.0),
            );

            egui::Area::new(egui::Id::new("floating_player_dock"))
                .fixed_pos(dock_rect.min)
                .default_size(dock_rect.size())
                .show(ctx, |ui| {
                    ui.set_clip_rect(dock_rect);
                    let _ = ui.allocate_exact_size(dock_rect.size(), Sense::hover());
                    let prepared = ui.allocate_new_ui(
                        egui::UiBuilder::new().max_rect(dock_inner),
                        |ui| {
                            ui.set_clip_rect(dock_inner);
                            if is_compact {
                                // === MOBILE / PORTRAIT 3-TIER THUMB-ERGONOMIC DOCK ===
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 7.0;

                                    // Tier 1 (fixed 44px height!): Album Cover + Identity + 3 Quick Vector Icons
                                    ui.allocate_ui_with_layout(
                                        Vec2::new(dock_inner.width(), 44.0),
                                        egui::Layout::left_to_right(egui::Align::Center),
                                        |ui| {
                                            ui.spacing_mut().item_spacing.x = 10.0;
                                            let (art_r, art_resp) =
                                                ui.allocate_exact_size(Vec2::splat(42.0), Sense::click());
                                            let art_resp = art_resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                                            paint_crossfade_cover(
                                                ui,
                                                if art_resp.hovered() { art_r.expand(1.0) } else { art_r },
                                                11,
                                                hud.cover_texture.as_ref(),
                                                hud.prev_cover_texture.as_ref(),
                                                cover_t,
                                                ha,
                                                accent_col(ha),
                                            );
                                            if art_resp.clicked() {
                                                if is_streaming {
                                                    #[cfg(target_os = "android")]
                                                    let allow_raise = ha > 0.96
                                                        && hud.loopback_enabled_at.map_or(true, |t| {
                                                            t.elapsed().as_secs_f32() > 1.8
                                                        });
                                                    #[cfg(not(target_os = "android"))]
                                                    let allow_raise = true;
                                                    if allow_raise {
                                                        streaming.send_command(MprisCommand::Raise);
                                                        let name = stream_snap
                                                            .track
                                                            .as_ref()
                                                            .map(|t| t.player_name.as_str())
                                                            .unwrap_or("播放器");
                                                        hud.status_toast = Some(format!("已唤起 {name}"));
                                                    }
                                                } else {
                                                    hud.toggle_drawer(DrawerTab::Queue);
                                                }
                                            } else if art_resp.secondary_clicked() && has_track {
                                                ctx.copy_text(format!("{title_txt} - {sub_txt}"));
                                                hud.status_toast = Some("已复制曲目信息".to_string());
                                            }

                                            let info_w = (dock_inner.width() - 42.0 - 116.0).max(80.0);
                                            let dock_txt_a = ha * title_t;
                                            ui.vertical(|ui| {
                                                ui.set_width(info_w);
                                                ui.add_space(4.0);
                                                ui.spacing_mut().item_spacing.y = 2.0;
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(&title_txt)
                                                            .size(13.0)
                                                            .strong()
                                                            .color(Color32::from_rgba_unmultiplied(
                                                                248,
                                                                250,
                                                                255,
                                                                (dock_txt_a * 248.0) as u8,
                                                            )),
                                                    )
                                                    .truncate(),
                                                );
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(&sub_txt)
                                                            .size(10.5)
                                                            .color(Color32::from_rgba_unmultiplied(
                                                                208,
                                                                216,
                                                                232,
                                                                (dock_txt_a * 155.0) as u8,
                                                            )),
                                                    )
                                                    .truncate(),
                                                );
                                            });

                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                ui.spacing_mut().item_spacing.x = 4.0;
                                                if vec_action_icon(ui, ActionIcon::ControlCenter, hud.drawer_open, accent_col(ha), ha).clicked() {
                                                    hud.drawer_open = !hud.drawer_open;
                                                    hud.last_interaction = Instant::now();
                                                }
                                                let lyr_resp = vec_action_icon(ui, ActionIcon::Lyrics, hud.show_lyrics, accent_col(ha), ha);
                                                if lyr_resp.clicked() {
                                                    hud.show_lyrics = !hud.show_lyrics;
                                                } else if lyr_resp.secondary_clicked() {
                                                    scene.config.verbatim_lyrics = !scene.config.verbatim_lyrics;
                                                }
                                                if vec_action_icon(ui, ActionIcon::StreamWave, is_streaming, accent_col(ha), ha).clicked() {
                                                    if is_streaming {
                                                        streaming.disable_loopback();
                                                        hud.status_toast = Some("已切换至本地文件模式".to_string());
                                                    } else {
                                                        audio.lock_control().playing = false;
                                                        audio.release_output_stream();
                                                        if let Ok(msg) = streaming.enable_loopback() {
                                                            scene.config.palette = ColorPalette::CoverAuto;
                                                            hud.status_toast = Some(msg);
                                                        }
                                                    }
                                                }
                                            });
                                        },
                                    );

                                    // Tier 2: Full-width interactive progress rail (supports BOTH Local & Streaming MPRIS seek!)
                                    draw_progress_rail(
                                        ui,
                                        dock_inner.width(),
                                        cur_sec,
                                        total_sec,
                                        progress,
                                        is_streaming,
                                        total_samples,
                                        &mut hud.scrub_frac,
                                        audio,
                                        streaming,
                                        stream_snap,
                                        accent_col(ha * 0.96),
                                        ha,
                                    );

                                    // Tier 3: Centered thumb-friendly transport controls
                                    ui.horizontal(|ui| {
                                        let pad = ((dock_inner.width() - 134.0) * 0.5).max(0.0).round();
                                        ui.add_space(pad);
                                        ui.spacing_mut().item_spacing.x = 18.0;
                                        if vec_transport_btn(ui, TransportIcon::Prev, 30.0, false, ha).clicked() {
                                            if is_streaming {
                                                streaming.send_command(MprisCommand::Previous);
                                            } else {
                                                switch_track(audio, -1);
                                            }
                                        }
                                        if vec_transport_btn(
                                            ui,
                                            if active_playing { TransportIcon::Pause } else { TransportIcon::Play },
                                            38.0,
                                            true,
                                            ha,
                                        )
                                        .clicked()
                                        {
                                            if is_streaming {
                                                streaming.send_command(MprisCommand::PlayPause);
                                            } else {
                                                audio.lock_control().playing = !playing;
                                            }
                                        }
                                        if vec_transport_btn(ui, TransportIcon::Next, 30.0, false, ha).clicked() {
                                            if is_streaming {
                                                streaming.send_command(MprisCommand::Next);
                                            } else {
                                                switch_track(audio, 1);
                                            }
                                        }
                                    });
                                });
                            } else {
                            ui.horizontal_centered(|ui| {
                            ui.spacing_mut().item_spacing.x = 14.0;

                            // --- LEFT: 48×48 Interactive Album Cover (click raises media source; right-click copies info!) ---
                            let (art_r, art_resp) =
                                ui.allocate_exact_size(Vec2::splat(48.0), Sense::click());
                            let art_resp = art_resp
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(if is_streaming {
                                    "左键：唤起媒体播放器\n右键：复制曲目信息"
                                } else {
                                    "左键：打开播放队列\n右键：复制曲目信息"
                                });
                            let draw_art_r = if art_resp.hovered() {
                                art_r.expand(1.0)
                            } else {
                                art_r
                            };
                            paint_crossfade_cover(
                                ui,
                                draw_art_r,
                                13,
                                hud.cover_texture.as_ref(),
                                hud.prev_cover_texture.as_ref(),
                                cover_t,
                                ha,
                                accent_col(ha),
                            );
                            if art_resp.clicked() {
                                if is_streaming {
                                    streaming.send_command(MprisCommand::Raise);
                                    let name = stream_snap
                                        .track
                                        .as_ref()
                                        .map(|t| t.player_name.as_str())
                                        .unwrap_or("播放器");
                                    hud.status_toast = Some(format!("已唤起 {name}"));
                                } else {
                                    hud.toggle_drawer(DrawerTab::Queue);
                                }
                            } else if art_resp.secondary_clicked() && has_track {
                                let copy_str = if sub_txt.is_empty() {
                                    title_txt.clone()
                                } else {
                                    format!("{title_txt} - {sub_txt}")
                                };
                                ctx.copy_text(copy_str);
                                hud.status_toast = Some("已复制曲目信息".to_string());
                            }

                            let info_w = (dock_w * 0.30).clamp(156.0, 224.0).round();
                            let dock_txt_a = ha * title_t;
                            ui.vertical(|ui| {
                                ui.set_width(info_w);
                                ui.add_space(12.0 + ((1.0 - title_t) * 3.0).round());
                                ui.spacing_mut().item_spacing.y = 4.0;

                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&title_txt)
                                            .size(13.5)
                                            .strong()
                                            .color(Color32::from_rgba_unmultiplied(248, 250, 255, (dock_txt_a * 248.0) as u8)),
                                    )
                                    .truncate(),
                                );
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&sub_txt)
                                            .size(11.0)
                                            .color(Color32::from_rgba_unmultiplied(208, 216, 232, (dock_txt_a * 155.0) as u8)),
                                    )
                                    .truncate(),
                                );
                            });

                            // --- CENTER: Pure Vector Transport + Balanced Dynamic Progress Rail ---
                            let right_reserve = if is_streaming { 116.0 } else { 180.0 };
                            let center_w = (dock_w - info_w - right_reserve - 112.0).max(180.0).round();
                            ui.vertical(|ui| {
                                ui.set_width(center_w);
                                ui.add_space(4.0);
                                ui.spacing_mut().item_spacing.y = 7.0;

                                ui.horizontal(|ui| {
                                    let pad = ((center_w - 114.0) * 0.5).max(0.0).round();
                                    ui.add_space(pad);
                                    ui.spacing_mut().item_spacing.x = 12.0;

                                    if vec_transport_btn(ui, TransportIcon::Prev, 28.0, false, ha)
                                        .on_hover_text("上一首 (A)")
                                        .clicked()
                                    {
                                        scene.trigger_track_sweep(-1.0);
                                        if is_streaming {
                                            streaming.send_command(MprisCommand::Previous);
                                        } else {
                                            switch_track(audio, -1);
                                        }
                                    }
                                    if vec_transport_btn(
                                        ui,
                                        if active_playing {
                                            TransportIcon::Pause
                                        } else {
                                            TransportIcon::Play
                                        },
                                        34.0,
                                        true,
                                        ha,
                                    )
                                    .on_hover_text("播放 / 暂停 (Space)")
                                    .clicked()
                                    {
                                        if is_streaming {
                                            streaming.send_command(MprisCommand::PlayPause);
                                        } else {
                                            audio.lock_control().playing = !playing;
                                        }
                                    }
                                    if vec_transport_btn(ui, TransportIcon::Next, 28.0, false, ha)
                                        .on_hover_text("下一首 (D)")
                                        .clicked()
                                    {
                                        scene.trigger_track_sweep(1.0);
                                        if is_streaming {
                                            streaming.send_command(MprisCommand::Next);
                                        } else {
                                            switch_track(audio, 1);
                                        }
                                    }
                                });

                                draw_progress_rail(
                                    ui,
                                    center_w,
                                    cur_sec,
                                    total_sec,
                                    progress,
                                    is_streaming,
                                    total_samples,
                                    &mut hud.scrub_frac,
                                    audio,
                                    streaming,
                                    stream_snap,
                                    accent_col(ha * 0.96),
                                    ha,
                                );
                            });

                            // --- RIGHT: 3 Consolidated Borderless Pure-Vector Icons ---
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;

                            // Unified Control Center (Queue + Studio/DSP consolidated!)
                            if vec_action_icon(ui, ActionIcon::ControlCenter, hud.drawer_open, accent_col(ha), ha)
                                .on_hover_text("控制中心：播放队列 · 声学与视觉 (P / M)")
                                .clicked()
                            {
                                hud.drawer_open = !hud.drawer_open;
                                hud.last_interaction = Instant::now();
                            }

                            let lyr_resp = vec_action_icon(
                                ui,
                                ActionIcon::Lyrics,
                                hud.show_lyrics,
                                accent_col(ha),
                                ha,
                            )
                            .on_hover_text(if scene.config.verbatim_lyrics {
                                "左键：显示/隐藏歌词\n右键：切换逐字扫光 (当前：开启)"
                            } else {
                                "左键：显示/隐藏歌词\n右键：切换逐字扫光 (当前：关闭)"
                            });
                            if lyr_resp.clicked() {
                                hud.show_lyrics = !hud.show_lyrics;
                            } else if lyr_resp.secondary_clicked() {
                                scene.config.verbatim_lyrics = !scene.config.verbatim_lyrics;
                                hud.status_toast = Some(if scene.config.verbatim_lyrics {
                                    "逐字扫光已开启".to_string()
                                } else {
                                    "已切换为纯净整行歌词".to_string()
                                });
                            }

                            if vec_action_icon(ui, ActionIcon::StreamWave, is_streaming, accent_col(ha), ha)
                                .on_hover_text(if is_streaming {
                                    "当前：系统流媒体监听（点击切换本地模式）"
                                } else {
                                    "当前：本地音频模式（点击开启流媒体监听）"
                                })
                                .clicked()
                            {
                                if is_streaming {
                                    streaming.disable_loopback();
                                    hud.status_toast = Some("已切换至本地文件模式".to_string());
                                } else {
                                    audio.lock_control().playing = false;
                                    audio.release_output_stream();
                                    match streaming.enable_loopback() {
                                        Ok(msg) => {
                                            scene.config.palette = ColorPalette::CoverAuto;
                                            hud.status_toast = Some(msg);
                                            scene.trigger_sonar_pulse();
                                            #[cfg(target_os = "android")]
                                            {
                                                hud.loopback_enabled_at = Some(Instant::now());
                                            }
                                        }
                                        Err(e) => {
                                            hud.status_toast = Some(format!("监听失败: {e}"))
                                        }
                                    }
                                }
                            }

                            if !is_streaming {
                                ui.spacing_mut().slider_width = 50.0;
                                ui.add(
                                    egui::Slider::new(&mut volume, 0.0..=1.2)
                                        .show_value(false)
                                        .trailing_fill(true),
                                );
                                audio.lock_control().volume = volume;
                            }
                        });
                            });
                            }
                        },
                    );
                    let _ = prepared;
                });
        }
    }

    // ==================== 3. CONSOLIDATED FLOATING FROSTED-GLASS CONTROL CENTER (`[P]` / `[M]`) ====================
    // Snappy interruptible UI curves: gliding segmented-tab pill & sub-page entrance slide
    let tab_target = if hud.drawer_tab == DrawerTab::Studio { 1.0_f32 } else { 0.0_f32 };
    let tab_k = 1.0 - (-dt_clamped * 18.0).exp();
    hud.tab_slide += (tab_target - hud.tab_slide) * tab_k;
    if (hud.tab_slide - tab_target).abs() < 0.004 {
        hud.tab_slide = tab_target;
    }
    if hud.settings_page != hud.last_settings_page {
        hud.page_dir = if hud.settings_page == SettingsPage::Root { -1.0 } else { 1.0 };
        hud.page_anim = 0.0;
        hud.last_settings_page = hud.settings_page;
    }
    if hud.page_anim < 1.0 {
        hud.page_anim = (hud.page_anim + dt_clamped / 0.18).min(1.0);
    }

    if da > 0.004 {
        let (drawer_rect, drawer_border_anchor, drawer_droplet_sz, drawer_radius) = if is_compact {
            // Mobile iOS-style Floating Bottom Sheet emerging from bottom screen edge!
            let bot_pad = 12.0_f32.max(safe_b + 6.0);
            let top_pad = 20.0_f32.max(safe_t + 12.0);
            let sheet_h = (screen.height() * 0.64)
                .clamp(280.0, 560.0)
                .min((screen.height() - top_pad - bot_pad).max(220.0))
                .round();
            let sheet_x = ((screen.width() - drawer_w) * 0.5).round();
            let sheet_y = (screen.height() - sheet_h - bot_pad).max(top_pad).round();
            let r = Rect::from_min_size(Pos2::new(sheet_x, sheet_y), Vec2::new(drawer_w, sheet_h));
            (r, Pos2::new(r.center().x, screen.bottom() + 10.0), Vec2::new(64.0, 36.0), 28.0_f32)
        } else if is_short_landscape {
            // Mobile landscape: full-height right-side Floating Control Center (bottom dock yields cleanly)
            let pad_r = 12.0_f32.max(safe_r + 6.0);
            let pad_t = 12.0_f32.max(safe_t * 0.5 + 6.0);
            let pad_b = 12.0_f32.max(safe_b * 0.5 + 6.0);
            let drawer_h = (screen.height() - pad_t - pad_b).max(180.0).round();
            let drawer_x = (screen.width() - drawer_w - pad_r).max(12.0).round();
            let r = Rect::from_min_size(Pos2::new(drawer_x, pad_t), Vec2::new(drawer_w, drawer_h));
            (r, Pos2::new(screen.right() + 10.0, r.center().y), Vec2::new(32.0, 60.0), 22.0_f32)
        } else {
            let top_bound = if scene.config.dock_position == DockPosition::TopCenter {
                dock_rect.bottom() + 18.0
            } else {
                18.0
            };
            let bot_bound = dock_top_y - 16.0;
            let max_drawer_h = (bot_bound - top_bound).max(160.0).round();
            let min_drawer_h = 280.0_f32.min(max_drawer_h);
            let target_ratio = if screen.height() < 520.0 { 0.88 } else { 0.62 };
            let drawer_h = (screen.height() * target_ratio)
                .clamp(min_drawer_h, max_drawer_h)
                .round();
            let drawer_x = (screen.width() - drawer_w - 18.0).max(12.0).round();
            let drawer_y = (top_bound + ((bot_bound - top_bound) - drawer_h) * 0.5)
                .max(top_bound)
                .round();
            let r = Rect::from_min_size(Pos2::new(drawer_x, drawer_y), Vec2::new(drawer_w, drawer_h));
            (r, Pos2::new(screen.right() + 10.0, r.center().y), Vec2::new(38.0, 56.0), 26.0_f32)
        };

        // Consistent two-phase droplet morph emerging from / melting into the screen border!
        let drawer_morph = eval_droplet_morph(
            da,
            drawer_rect,
            drawer_border_anchor,
            drawer_droplet_sz,
            drawer_radius,
        );
        hud.glass_specs.drawer = drawer_morph.glass;

        let da_ui = drawer_morph.content_alpha;
        if da_ui > 0.02 {
            let da = da_ui;
            let drawer_inner = drawer_rect.shrink(16.0);

            egui::Area::new(egui::Id::new("arualis_floating_control_center"))
                .order(egui::Order::Foreground)
                .fixed_pos(drawer_rect.min)
                .default_size(drawer_rect.size())
                .show(ctx, |ui| {
                    ui.set_clip_rect(drawer_rect);
                    let _ = ui.allocate_exact_size(drawer_rect.size(), Sense::hover());
                    let prepared = ui.allocate_new_ui(
                        egui::UiBuilder::new().max_rect(drawer_inner),
                        |ui| {
                            ui.set_clip_rect(drawer_inner);
                            ui.set_opacity(da);

                    // Mobile Bottom-Sheet top grabber pill (click to dismiss!)
                    if is_compact {
                        let (bar_r, bar_resp) = ui.allocate_exact_size(
                            Vec2::new(drawer_inner.width(), 12.0),
                            Sense::click(),
                        );
                        let pill = Rect::from_center_size(bar_r.center(), Vec2::new(38.0, 4.0));
                        ui.painter().rect_filled(
                            pill,
                            CornerRadius::same(2),
                            Color32::from_rgba_unmultiplied(255, 255, 255, (da * 68.0) as u8),
                        );
                        if bar_resp.clicked() {
                            hud.drawer_open = false;
                        }
                        ui.add_space(4.0);
                    }

                    // Top borderless soft-pill segmented tab bar with smooth gliding indicator + close button
                    ui.horizontal(|ui| {
                        let seg_w = 178.0_f32;
                        let seg_h = 30.0_f32;
                        let (seg_rect, seg_resp) = ui.allocate_exact_size(Vec2::new(seg_w, seg_h), Sense::click());
                        let p = ui.painter();
                        p.rect_filled(
                            seg_rect,
                            CornerRadius::same(15),
                            Color32::from_rgba_unmultiplied(255, 255, 255, (da * 14.0) as u8),
                        );
                        // Smooth gliding pearl indicator pill
                        let half_w = (seg_w - 6.0) * 0.5;
                        let pill_x = seg_rect.left() + 3.0 + hud.tab_slide * half_w;
                        let pill_rect = Rect::from_min_size(
                            Pos2::new(pill_x, seg_rect.top() + 3.0),
                            Vec2::new(half_w, seg_h - 6.0),
                        );
                        p.rect_filled(
                            pill_rect,
                            CornerRadius::same(12),
                            Color32::from_rgba_unmultiplied(244, 247, 255, (da * 246.0) as u8),
                        );

                        let dark_ink = Color32::from_rgba_unmultiplied(12, 14, 20, (da * 255.0) as u8);
                        let light_ink = Color32::from_rgba_unmultiplied(220, 228, 244, (da * 210.0) as u8);
                        let q_col = if hud.tab_slide < 0.5 { dark_ink } else { light_ink };
                        let s_col = if hud.tab_slide >= 0.5 { dark_ink } else { light_ink };
                        p.text(
                            Pos2::new(seg_rect.left() + 3.0 + half_w * 0.5, seg_rect.center().y),
                            Align2::CENTER_CENTER,
                            "播放队列",
                            egui::FontId::new(12.5, FontFamily::Proportional),
                            q_col,
                        );
                        p.text(
                            Pos2::new(seg_rect.left() + 3.0 + half_w * 1.5, seg_rect.center().y),
                            Align2::CENTER_CENTER,
                            "声学与视觉",
                            egui::FontId::new(12.5, FontFamily::Proportional),
                            s_col,
                        );
                        if seg_resp.clicked() {
                            if let Some(pos) = seg_resp.interact_pointer_pos() {
                                hud.drawer_tab = if pos.x < seg_rect.center().x {
                                    DrawerTab::Queue
                                } else {
                                    DrawerTab::Studio
                                };
                            }
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if vec_close_btn(ui, da).clicked() {
                                hud.drawer_open = false;
                            }
                        });
                    });

                    ui.add_space(12.0);

                    egui::ScrollArea::vertical()
                        .max_width(drawer_inner.width())
                        .max_height((drawer_inner.height() - 48.0).max(120.0))
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_max_width(drawer_inner.width() - 8.0);
                            match hud.drawer_tab {
                            DrawerTab::Queue => {
                                // Borderless large-radius source card (HDR-safe dark-tinted fill)
                                egui::Frame::NONE
                                    .fill(Color32::from_rgba_unmultiplied(108, 116, 136, (da * 22.0) as u8))
                                    .stroke(Stroke::NONE)
                                    .corner_radius(CornerRadius::same(20))
                                    .inner_margin(egui::Margin::symmetric(14, 12))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.vertical(|ui| {
                                                ui.label(
                                                    RichText::new(if is_streaming {
                                                        "流媒体实时监听"
                                                    } else {
                                                        "本地无损引擎"
                                                    })
                                                    .size(13.0)
                                                    .strong()
                                                    .color(Color32::from_rgba_unmultiplied(248, 250, 255, (da * 250.0) as u8)),
                                                );
                                                ui.label(
                                                    RichText::new(format!(
                                                        "{:.1} kHz · {} 首本地曲目",
                                                        metrics.sample_rate / 1000.0,
                                                        playlist_len
                                                    ))
                                                    .size(11.0)
                                                    .color(Color32::from_rgba_unmultiplied(190, 200, 220, (da * 205.0) as u8)),
                                                );
                                            });
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                let add_btn = egui::Button::new(
                                                    RichText::new("+ 导入音频")
                                                        .size(11.5)
                                                        .strong()
                                                        .color(Color32::from_rgba_unmultiplied(12, 14, 20, (da * 255.0) as u8)),
                                                )
                                                .fill(Color32::from_rgba_unmultiplied(242, 246, 255, (da * 238.0) as u8))
                                                .stroke(Stroke::NONE)
                                                .corner_radius(CornerRadius::same(13));
                                                if ui.add(add_btn).clicked() {
                                                    #[cfg(not(target_os = "android"))]
                                                    {
                                                        open_files = rfd::FileDialog::new()
                                                            .add_filter(
                                                                "Audio",
                                                                &["mp3", "flac", "wav", "ogg", "m4a", "aac"],
                                                            )
                                                            .pick_files();
                                                    }
                                                    #[cfg(target_os = "android")]
                                                    {
                                                        crate::android_bridge::request_open_audio_files();
                                                    }
                                                }
                                                if playlist_len > 0 {
                                                    let clear_btn = egui::Button::new(
                                                        RichText::new("清空")
                                                            .size(11.0)
                                                            .color(Color32::from_rgba_unmultiplied(210, 218, 232, (da * 215.0) as u8)),
                                                    )
                                                    .fill(Color32::from_rgba_unmultiplied(112, 120, 140, (da * 36.0) as u8))
                                                    .stroke(Stroke::NONE)
                                                    .corner_radius(CornerRadius::same(13));
                                                    if ui.add(clear_btn).clicked() {
                                                        audio.clear_playlist();
                                                        hud.status_toast = Some("已清空本地播放队列".into());
                                                    }
                                                }
                                            });
                                        });
                                    });

                                ui.add_space(10.0);

                                if playlist_titles.is_empty() {
                                    ui.add_space(24.0);
                                    ui.vertical_centered(|ui| {
                                        #[cfg(target_os = "android")]
                                        let empty_hint = "点击上方「+ 导入音频」选择本地无损音乐\n或开启系统内录联动正在播放的音乐 App";
                                        #[cfg(not(target_os = "android"))]
                                        let empty_hint = "拖入 FLAC / WAV / MP3 到窗口\n或点击上方「+ 导入音频」";
                                        ui.label(
                                            RichText::new(empty_hint)
                                                .size(12.0)
                                                .color(Color32::from_rgba_unmultiplied(185, 195, 212, (da * 135.0) as u8)),
                                        );
                                        #[cfg(target_os = "android")]
                                        {
                                            ui.add_space(10.0);
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new("扫描本机音乐库（一键导入）")
                                                            .size(11.5)
                                                            .strong()
                                                            .color(Color32::from_rgba_unmultiplied(12, 14, 20, (da * 245.0) as u8)),
                                                    )
                                                    .fill(Color32::from_rgba_unmultiplied(238, 244, 255, (da * 235.0) as u8))
                                                    .stroke(Stroke::NONE)
                                                    .corner_radius(CornerRadius::same(13)),
                                                )
                                                .clicked()
                                            {
                                                crate::android_bridge::request_scan_local_music();
                                            }
                                        }
                                    });
                                } else {
                                    for (idx, title) in playlist_titles.iter().enumerate() {
                                        let sel = !is_streaming && idx == current_track;
                                        let (row_rect, row_resp) = ui.allocate_exact_size(
                                            Vec2::new(ui.available_width(), 34.0),
                                            Sense::click(),
                                        );
                                        let bg = if sel {
                                            accent_col(da * 0.22)
                                        } else if row_resp.hovered() {
                                            Color32::from_rgba_unmultiplied(255, 255, 255, (da * 18.0) as u8)
                                        } else {
                                            Color32::TRANSPARENT
                                        };
                                        ui.painter().rect_filled(row_rect, CornerRadius::same(9), bg);
                                        if sel {
                                            let bar = Rect::from_min_size(
                                                Pos2::new(row_rect.left() + 4.0, row_rect.top() + 8.0),
                                                Vec2::new(2.5, row_rect.height() - 16.0),
                                            );
                                            ui.painter().rect_filled(bar, CornerRadius::same(2), accent_col(da));
                                        }
                                        let txt_col = if sel {
                                            Color32::from_rgba_unmultiplied(250, 252, 255, (da * 250.0) as u8)
                                        } else {
                                            Color32::from_rgba_unmultiplied(215, 222, 236, (da * 195.0) as u8)
                                        };
                                        ui.painter().text(
                                            Pos2::new(row_rect.left() + 14.0, row_rect.center().y),
                                            Align2::LEFT_CENTER,
                                            title,
                                            egui::FontId::new(12.0, FontFamily::Proportional),
                                            txt_col,
                                        );
                                        if row_resp.clicked() {
                                            streaming.disable_loopback();
                                            audio.select_track(idx);
                                        }
                                    }
                                }
                            }
                            DrawerTab::Studio => {
                                let p_t = {
                                    let u = 1.0 - hud.page_anim.clamp(0.0, 1.0);
                                    1.0 - u * u * u
                                };
                                ui.set_opacity((da_eased * (0.25 + 0.75 * p_t)).clamp(0.0, 1.0));
                                let indent = ((1.0 - p_t) * 10.0 * hud.page_dir.max(0.0)).round();
                                if indent > 0.5 {
                                    ui.add_space(indent * 0.25);
                                }
                                inspector::draw_math_inspector(
                                    ui,
                                    hud,
                                    audio,
                                    scene,
                                    metrics,
                                    accent_col(da_eased),
                                );
                            }
                        }
                        });
                    },
                );
                let _ = prepared;
            });
        }
    }

    if let Some(paths) = open_files {
        if !paths.is_empty() {
            streaming.disable_loopback();
            let (added, err) = audio.enqueue_files(&paths);
            if added > 0 {
                hud.status_toast = Some(format!("已加入 {added} 首本地曲目，正在解码播放"));
            } else if let Some(e) = err {
                hud.status_toast = Some(format!("加载失败: {e}"));
            }
        }
    }
}

/// Logical-point display cutout & system bar safe-area insets: `(left, top, right, bottom)`.
pub(crate) fn safe_area_insets(ctx: &egui::Context) -> (f32, f32, f32, f32) {
    #[cfg(target_os = "android")]
    {
        let ppp = ctx.pixels_per_point().max(1.0);
        let px = crate::android_bridge::window_insets_px();
        (
            (px[0] / ppp).clamp(0.0, 96.0),
            (px[1] / ppp).clamp(0.0, 96.0),
            (px[2] / ppp).clamp(0.0, 96.0),
            (px[3] / ppp).clamp(0.0, 96.0),
        )
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = ctx;
        (0.0, 0.0, 0.0, 0.0)
    }
}

pub fn switch_track(audio: &AudioEngine, delta: i32) {
    let next = {
        let ctrl = audio.lock_control();
        if ctrl.playlist.is_empty() {
            return;
        }
        let len = ctrl.playlist.len() as i32;
        (ctrl.current_track as i32 + delta).rem_euclid(len) as usize
    };
    audio.select_track(next);
}

fn smoothstep_unit(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn ease_out_cubic(x: f32) -> f32 {
    let u = 1.0 - x.clamp(0.0, 1.0);
    1.0 - u * u * u
}

struct DropletMorph {
    glass: DockGlassSpec,
    content_alpha: f32,
}

/// Consistent two-phase frosted-glass droplet morph:
/// - Phase 1 (`p ∈ [0.00..0.36]`): liquid droplet emerges from / dissolves seamlessly into screen border
/// - Phase 2 (`p ∈ [0.30..1.00]`): droplet expands smoothly into full capsule/drawer (and fades UI content cleanly)
fn eval_droplet_morph(
    p: f32,
    target_rect: Rect,
    border_anchor: Pos2,
    droplet_size: Vec2,
    target_radius: f32,
) -> DropletMorph {
    let p = p.clamp(0.0, 1.0);
    let edge_t = smoothstep_unit(p / 0.36);
    let expand_t = ease_out_cubic((p - 0.30) / 0.70);

    let cx = border_anchor.x + (target_rect.center().x - border_anchor.x) * edge_t;
    let cy = border_anchor.y + (target_rect.center().y - border_anchor.y) * edge_t;
    let w = droplet_size.x + (target_rect.width() - droplet_size.x) * expand_t;
    let h = droplet_size.y + (target_rect.height() - droplet_size.y) * expand_t;
    let drop_r = (droplet_size.x.min(droplet_size.y) * 0.5).max(12.0);
    let r = drop_r + (target_radius - drop_r) * expand_t;

    DropletMorph {
        glass: DockGlassSpec {
            center_x: cx,
            center_y: cy,
            half_w: w * 0.5,
            half_h: h * 0.5,
            corner_radius: r,
            alpha: edge_t,
        },
        // Content materializes cleanly once the droplet has nearly finished expanding (zero edge clipping!)
        content_alpha: smoothstep_unit((p - 0.62) / 0.38),
    }
}

/// Fast strided FNV-1a content hash of cover artwork RGBA bytes so same-album track changes
/// are recognized accurately without redundant cover crossfade or duplicate color ripples!
fn hash_cover_rgba(w: usize, h: usize, rgba: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for v in [w as u64, h as u64, rgba.len() as u64] {
        hash ^= v;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let step = (rgba.len() / 2048).max(1);
    let mut i = 0usize;
    while i < rgba.len() {
        hash ^= rgba[i] as u64;
        hash = hash.wrapping_mul(0x100000001b3);
        i += step;
    }
    hash
}

/// Unified interactive progress rail supporting BOTH Local Audio AND Streaming MPRIS2 seeking
/// (live preview while dragging, commits cleanly on release or click without D-Bus spam!).
#[allow(clippy::too_many_arguments)]
fn draw_progress_rail(
    ui: &mut egui::Ui,
    total_w: f32,
    cur_sec: f64,
    total_sec: f64,
    progress: f32,
    is_streaming: bool,
    total_samples: usize,
    scrub_frac: &mut Option<f32>,
    audio: &AudioEngine,
    streaming: &StreamingHub,
    stream_snap: &StreamingSnapshot,
    accent: Color32,
    ha: f32,
) {
    let display_frac = scrub_frac.unwrap_or(progress).clamp(0.0, 1.0);
    let display_cur = if let Some(sf) = *scrub_frac {
        total_sec * sf as f64
    } else {
        cur_sec
    };

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let time_col = Color32::from_rgba_unmultiplied(224, 230, 244, (ha * 190.0) as u8);
        ui.add_sized(
            Vec2::new(38.0, 16.0),
            egui::Label::new(
                RichText::new(format_mmss(display_cur))
                    .size(10.5)
                    .monospace()
                    .color(time_col),
            ),
        );

        let rail_w = (total_w - 90.0).max(56.0);
        let (hit_rect, rail_resp) =
            ui.allocate_exact_size(Vec2::new(rail_w, 16.0), Sense::click_and_drag());
        let rail_resp = rail_resp.on_hover_cursor(egui::CursorIcon::PointingHand);
        let rail_active = rail_resp.hovered() || rail_resp.dragged();
        let rail_h = if rail_active { 4.8_f32 } else { 2.8_f32 };
        let track_rect = Rect::from_center_size(
            hit_rect.center(),
            Vec2::new(hit_rect.width(), rail_h),
        );
        let cr = CornerRadius::same((rail_h * 0.5).ceil() as u8);
        ui.painter().rect_filled(
            track_rect,
            cr,
            Color32::from_rgba_unmultiplied(255, 255, 255, (ha * 42.0) as u8),
        );
        let fill_w = (track_rect.width() * display_frac).clamp(0.0, track_rect.width());
        if fill_w > 0.5 {
            ui.painter().rect_filled(
                Rect::from_min_size(track_rect.min, Vec2::new(fill_w.max(rail_h), rail_h)),
                cr,
                accent,
            );
        }
        if rail_active {
            ui.painter().circle_filled(
                Pos2::new(track_rect.left() + fill_w, track_rect.center().y),
                4.8,
                Color32::from_rgba_unmultiplied(252, 254, 255, (ha * 245.0) as u8),
            );
        }

        let ptr_frac = rail_resp.interact_pointer_pos().map(|pos| {
            ((pos.x - track_rect.left()) / track_rect.width().max(1.0)).clamp(0.0, 1.0)
        });

        if rail_resp.dragged() {
            if let Some(f) = ptr_frac {
                *scrub_frac = Some(f);
            }
        } else if rail_resp.drag_stopped() || rail_resp.clicked() {
            let commit_frac = scrub_frac.take().or(ptr_frac);
            if let Some(frac) = commit_frac {
                if is_streaming {
                    if let Some(ref tr) = stream_snap.track {
                        if tr.length_sec > 0.1 {
                            let target_sec = tr.length_sec * frac as f64;
                            let pos_us = (target_sec * 1_000_000.0).round() as i64;
                            let off_us = ((target_sec - cur_sec) * 1_000_000.0).round() as i64;
                            streaming.send_command(MprisCommand::SeekTo {
                                track_id: tr.track_id.clone(),
                                position_us: pos_us,
                                offset_us: off_us,
                            });
                        }
                    }
                } else if total_samples > 0 {
                    let target = (frac * total_samples as f32) as usize;
                    let mut ctrl = audio.lock_control();
                    ctrl.pending_seek = Some(target);
                    ctrl.playhead_sample = target;
                    ctrl.playhead_updated_at = Instant::now();
                }
            }
        }

        ui.add_sized(
            Vec2::new(38.0, 16.0),
            egui::Label::new(
                RichText::new(format_mmss(total_sec))
                    .size(10.5)
                    .monospace()
                    .color(time_col),
            ),
        );
    });
}

fn format_mmss(sec: f64) -> String {
    let s = sec.max(0.0) as u64;
    format!("{:02}:{:02}", s / 60, s % 60)
}

#[derive(Clone, Copy)]
enum TransportIcon {
    Prev,
    Play,
    Pause,
    Next,
}

/// Crisp pure-vector Apple-style transport controls (zero ugly Unicode emojis!).
fn vec_transport_btn(
    ui: &mut egui::Ui,
    icon: TransportIcon,
    size: f32,
    primary: bool,
    alpha: f32,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::click());
    let hovered = resp.hovered();
    let pressed = resp.is_pointer_button_down_on();
    let c = rect.center();
    let p = ui.painter();

    if primary {
        let r = size * 0.5 * if pressed { 0.93 } else { 1.0 };
        let bg_a = if hovered { 235.0 } else { 215.0 };
        p.circle_filled(c, r, Color32::from_rgba_unmultiplied(248, 250, 255, (alpha * bg_a) as u8));
    } else if hovered {
        p.circle_filled(
            c,
            size * 0.5,
            Color32::from_rgba_unmultiplied(255, 255, 255, (alpha * 26.0) as u8),
        );
    }

    let fg = if primary {
        Color32::from_rgba_unmultiplied(12, 14, 20, (alpha * 245.0) as u8)
    } else {
        Color32::from_rgba_unmultiplied(240, 244, 252, (alpha * if hovered { 250.0 } else { 195.0 }) as u8)
    };

    match icon {
        TransportIcon::Play => {
            let s = 6.2;
            let ox = 1.2;
            p.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(c.x - s * 0.65 + ox, c.y - s),
                    Pos2::new(c.x + s * 0.95 + ox, c.y),
                    Pos2::new(c.x - s * 0.65 + ox, c.y + s),
                ],
                fg,
                Stroke::NONE,
            ));
        }
        TransportIcon::Pause => {
            let bw = 3.2;
            let bh = 11.5;
            let gap = 2.6;
            p.rect_filled(
                Rect::from_center_size(Pos2::new(c.x - gap - bw * 0.5, c.y), Vec2::new(bw, bh)),
                CornerRadius::same(1),
                fg,
            );
            p.rect_filled(
                Rect::from_center_size(Pos2::new(c.x + gap + bw * 0.5, c.y), Vec2::new(bw, bh)),
                CornerRadius::same(1),
                fg,
            );
        }
        TransportIcon::Prev => {
            // Crisp bar + left-pointing triangle
            p.rect_filled(
                Rect::from_center_size(Pos2::new(c.x - 5.4, c.y), Vec2::new(2.0, 10.5)),
                CornerRadius::same(1),
                fg,
            );
            p.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(c.x + 5.2, c.y - 5.2),
                    Pos2::new(c.x - 3.6, c.y),
                    Pos2::new(c.x + 5.2, c.y + 5.2),
                ],
                fg,
                Stroke::NONE,
            ));
        }
        TransportIcon::Next => {
            // Crisp right-pointing triangle + bar
            p.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(c.x - 5.2, c.y - 5.2),
                    Pos2::new(c.x + 3.6, c.y),
                    Pos2::new(c.x - 5.2, c.y + 5.2),
                ],
                fg,
                Stroke::NONE,
            ));
            p.rect_filled(
                Rect::from_center_size(Pos2::new(c.x + 5.4, c.y), Vec2::new(2.0, 10.5)),
                CornerRadius::same(1),
                fg,
            );
        }
    }
    resp
}

/// Pure borderless album sleeve with smooth cubic crossfade transition on track change (ZERO picture-frame borders!).
#[allow(clippy::too_many_arguments)]
fn paint_crossfade_cover(
    ui: &mut egui::Ui,
    rect: Rect,
    radius: u8,
    cur_tex: Option<&egui::TextureHandle>,
    prev_tex: Option<&egui::TextureHandle>,
    t_eased: f32,
    alpha: f32,
    accent: Color32,
) {
    let cr = CornerRadius::same(radius);

    // Outgoing album cover gently dissolving
    if t_eased < 0.999 {
        if let Some(prev) = prev_tex {
            let out_a = ((1.0 - t_eased) * alpha * 255.0).clamp(0.0, 255.0) as u8;
            if out_a > 2 {
                let shrink = (t_eased * if radius >= 18 { 6.0 } else { 2.0 }).round();
                egui::Image::new(prev)
                    .corner_radius(cr)
                    .tint(Color32::from_rgba_unmultiplied(255, 255, 255, out_a))
                    .paint_at(ui, rect.shrink(shrink));
            }
        }
    }

    // Incoming album cover smoothly gliding in
    if let Some(cur) = cur_tex {
        let in_a = (t_eased * alpha * 255.0).clamp(0.0, 255.0) as u8;
        let offset_y = ((1.0 - t_eased) * if radius >= 18 { 5.0 } else { 2.0 }).round();
        egui::Image::new(cur)
            .corner_radius(cr)
            .tint(Color32::from_rgba_unmultiplied(255, 255, 255, in_a))
            .paint_at(ui, rect.translate(Vec2::new(0.0, offset_y)));
    } else {
        let p = ui.painter();
        p.rect_filled(
            rect,
            cr,
            Color32::from_rgba_unmultiplied(255, 255, 255, (alpha * 16.0) as u8),
        );
        p.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "♪",
            egui::FontId::new(if radius >= 18 { 56.0 } else { 18.0 }, FontFamily::Proportional),
            accent,
        );
    }
}

fn vec_close_btn(ui: &mut egui::Ui, alpha: f32) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::click());
    let hovered = resp.hovered();
    let c = rect.center();
    let p = ui.painter();
    if hovered {
        p.circle_filled(
            c,
            12.0,
            Color32::from_rgba_unmultiplied(255, 255, 255, (alpha * 28.0) as u8),
        );
    }
    let col = Color32::from_rgba_unmultiplied(
        232,
        238,
        248,
        (alpha * if hovered { 245.0 } else { 155.0 }) as u8,
    );
    let st = Stroke::new(1.5_f32, col);
    let r = 4.2;
    p.line_segment([Pos2::new(c.x - r, c.y - r), Pos2::new(c.x + r, c.y + r)], st);
    p.line_segment([Pos2::new(c.x + r, c.y - r), Pos2::new(c.x - r, c.y + r)], st);
    resp
}

#[derive(Clone, Copy)]
enum ActionIcon {
    StreamWave,
    Lyrics,
    ControlCenter,
}

/// Minimal borderless SF-Symbol-style vector icon with a 3px luminous active dot underneath.
fn vec_action_icon(
    ui: &mut egui::Ui,
    kind: ActionIcon,
    active: bool,
    accent: Color32,
    alpha: f32,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::click());
    let hovered = resp.hovered();
    let c = Pos2::new(rect.center().x, rect.center().y - 1.5);
    let p = ui.painter();

    if hovered {
        p.circle_filled(
            rect.center(),
            14.5,
            Color32::from_rgba_unmultiplied(255, 255, 255, (alpha * 24.0) as u8),
        );
    }

    let col = if active {
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), (alpha * 250.0) as u8)
    } else {
        Color32::from_rgba_unmultiplied(222, 228, 240, (alpha * if hovered { 235.0 } else { 155.0 }) as u8)
    };
    let st = Stroke::new(1.5_f32, col);

    match kind {
        ActionIcon::StreamWave => {
            // 3 vertical audio-wave bars (iconic streaming / live signal glyph)
            for (dx, h) in [(-4.2, 6.0), (0.0, 11.0), (4.2, 7.5)] {
                p.line_segment(
                    [Pos2::new(c.x + dx, c.y - h * 0.5), Pos2::new(c.x + dx, c.y + h * 0.5)],
                    Stroke::new(1.8_f32, col),
                );
            }
        }
        ActionIcon::Lyrics => {
            // Rounded speech-bubble + 2 inner text lines (Apple Music lyrics icon!)
            let r = Rect::from_center_size(c, Vec2::new(13.5, 11.0));
            p.rect_stroke(r, CornerRadius::same(3), st, egui::StrokeKind::Middle);
            p.line_segment([Pos2::new(c.x - 3.6, c.y - 1.6), Pos2::new(c.x + 3.6, c.y - 1.6)], Stroke::new(1.3_f32, col));
            p.line_segment([Pos2::new(c.x - 3.6, c.y + 1.8), Pos2::new(c.x + 1.6, c.y + 1.8)], Stroke::new(1.3_f32, col));
        }
        ActionIcon::ControlCenter => {
            // Refined macOS/iOS Control Center dual-capsule slider glyph
            p.line_segment([Pos2::new(c.x - 6.2, c.y - 3.2), Pos2::new(c.x + 6.2, c.y - 3.2)], Stroke::new(1.4_f32, col));
            p.circle_filled(Pos2::new(c.x - 2.2, c.y - 3.2), 2.2, col);
            p.line_segment([Pos2::new(c.x - 6.2, c.y + 3.2), Pos2::new(c.x + 6.2, c.y + 3.2)], Stroke::new(1.4_f32, col));
            p.circle_filled(Pos2::new(c.x + 2.4, c.y + 3.2), 2.2, col);
        }
    }

    // Subtle 3px luminous active indicator dot underneath (Apple Music style)
    if active {
        p.circle_filled(
            Pos2::new(rect.center().x, rect.bottom() - 2.5),
            1.7,
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), (alpha * 230.0) as u8),
        );
    }
    resp
}
