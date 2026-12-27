mod cover;
mod inspector;
mod logo;
pub(crate) mod lyric_editor;
pub mod lyrics;
mod queue;
mod stage;
mod word_sweep;

use std::path::PathBuf;
#[cfg(not(any(target_os = "windows", target_os = "android")))]
use std::process::Command;
use std::time::Instant;

use egui::{
    Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Pos2, Rect, RichText,
    Sense, Stroke, Vec2,
};

use crate::audio::{AudioEngine, PlaybackSnapshot};
use crate::dsp::AudioFrameMetrics;
use crate::render::logo::LogoSlot;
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
    pub fullscreen: bool,
    pub inspected_band: usize,
    pub status_toast: Option<String>,
    toast_shown_at: Option<Instant>,
    last_toast_text: String,
    cover: cover::Cover,
    logo: logo::Logo,
    stage: stage::Stage,
    /// UI scale preview, committed on slider release.
    pub pending_ui_scale: Option<f32>,
    /// Seek preview as a fraction of the track duration.
    scrub_frac: Option<f32>,
    pub lyrics_renderer: lyrics::AmllLyricsRenderer,
    pub glass_specs: HudGlassSpecs,
    /// Two-phase droplet morph progress (`0.0` = dissolved into border, `1.0` = full dock)
    hud_alpha: f32,
    /// Two-phase droplet morph progress (`0.0` = dissolved into border, `1.0` = full drawer)
    drawer_alpha: f32,
    /// Tab indicator position (0 = Queue, 1 = Studio).
    tab_slide: f32,
    /// Page transition progress and direction (+1 forward, -1 back).
    pub page_anim: f32,
    pub page_dir: f32,
    last_settings_page: SettingsPage,
    last_pointer_pos: Option<Pos2>,
    pub last_interaction: Instant,
    /// Current detected audio output device key (for per-device latency profiles).
    pub active_audio_device: String,
    pub system_sample_rate: Option<u32>,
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

    /// Reset stale pointer gestures after switching apps or closing a permission dialog.
    pub fn reset_on_resume(&mut self) {
        self.last_interaction = Instant::now();
        self.last_pointer_pos = None;
        self.scrub_frac = None;
        self.pending_ui_scale = None;
        if self.drawer_open {
            self.drawer_alpha = 1.0;
        } else {
            self.hud_alpha = 1.0;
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
            fullscreen: false,
            inspected_band: 57, // A4 = 440 Hz
            status_toast: None,
            toast_shown_at: None,
            last_toast_text: String::new(),
            cover: cover::Cover::default(),
            logo: logo::Logo::default(),
            stage: stage::Stage::default(),
            pending_ui_scale: None,
            scrub_frac: None,
            lyrics_renderer: lyrics::AmllLyricsRenderer::default(),
            glass_specs: HudGlassSpecs::default(),
            hud_alpha: 1.0,
            drawer_alpha: 0.0,
            tab_slide: 1.0,
            page_anim: 1.0,
            page_dir: 1.0,
            last_settings_page: SettingsPage::Root,
            last_pointer_pos: None,
            last_interaction: Instant::now(),
            active_audio_device: "default".to_string(),
            system_sample_rate: None,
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

/// Load installed TrueType fonts for multilingual labels and lyrics.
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
                path.file_name().and_then(|n| n.to_str()).unwrap_or("?")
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
                dirs.push(
                    PathBuf::from(local)
                        .join("Microsoft")
                        .join("Windows")
                        .join("Fonts"),
                );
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
            candidates.iter().map(PathBuf::from).find(|p| p.is_file())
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
            if s.is_empty() {
                None
            } else {
                Some(PathBuf::from(s))
            }
        };

        // Find a TrueType (.ttf/.ttc) font for a given fontconfig language tag (preferring Regular)
        let find_lang_ttf = |lang_query: &str, fallbacks: &[&str]| -> Option<PathBuf> {
            if let Ok(out) = Command::new("fc-list").args([lang_query, "file"]).output() {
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
                        let name = p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        let mut score = 10;
                        if name.ends_with(".ttc") {
                            score += 1;
                        }
                        if name.contains("regular") {
                            score -= 6;
                        }
                        if name.contains("italic") {
                            score += 5;
                        }
                        if name.contains("bold")
                            || name.contains("thin")
                            || name.contains("extra")
                            || name.contains("light")
                        {
                            score += 3;
                        }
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
    //    for both proportional and monospaced text.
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
    // Allow slow lyric motion to advance by fractions of a pixel.
    ctx.tessellation_options_mut(|opts| {
        opts.round_text_to_pixels = false;
    });
}

/// Render the cover, lyrics and controls from the same playback clock as the scene.
#[allow(clippy::too_many_arguments)]
pub fn draw_hud(
    ctx: &egui::Context,
    hud: &mut HudState,
    audio: &AudioEngine,
    streaming: &mut StreamingHub,
    stream_snap: &StreamingSnapshot,
    playback: &PlaybackSnapshot,
    timeline: &crate::PlaybackTimeline,
    scene: &mut VisualizerScene,
    metrics: &AudioFrameMetrics,
    frame_dt: f32,
    _fps: f32,
) {
    // Setting zoom invalidates the layout.
    let desired_zoom = scene.config.ui_scale.clamp(0.85, 1.60);
    if (ctx.zoom_factor() - desired_zoom).abs() > 1e-4 {
        ctx.set_zoom_factor(desired_zoom);
    }

    let screen = ctx.screen_rect();
    if !screen.is_finite() || screen.width() < 2.0 || screen.height() < 2.0 {
        return;
    }

    update_interactions(hud, audio, playback, scene);
    let track = NowPlaying::new(
        playback,
        stream_snap,
        timeline,
        streaming,
        metrics.sample_rate,
    );
    let active_playing = track.playing;
    // egui can request another layout pass for this same audio frame.
    let first_pass = ctx.output(|o| o.num_completed_passes == 0);
    let new_album_arrived = first_pass && hud.cover.update(ctx, &track, frame_dt);
    if first_pass {
        let cover = stream_snap
            .atmosphere
            .thumb_rgba
            .as_ref()
            .map(|_| stream_snap.atmosphere.stops);
        let listening = track.streaming && stream_snap.track.is_none();
        hud.logo.update(
            frame_dt,
            cover,
            metrics,
            scene.beat_pulse(),
            active_playing || listening,
        );
    }
    let cur_sec = timeline.position.unwrap_or_default();
    let total_sec = timeline.duration.unwrap_or_default();

    // Lighten the middle cover color to keep controls visible on dark artwork.
    let raw_acc = stream_snap.atmosphere.stops[1];
    let acc_r = ((raw_acc[0].clamp(0.0, 1.0) * 0.65 + 0.35) * 255.0) as u8;
    let acc_g = ((raw_acc[1].clamp(0.0, 1.0) * 0.65 + 0.35) * 255.0) as u8;
    let acc_b = ((raw_acc[2].clamp(0.0, 1.0) * 0.65 + 0.35) * 255.0) as u8;
    let accent_col = |a: f32| -> Color32 {
        Color32::from_rgba_unmultiplied(acc_r, acc_g, acc_b, (a.clamp(0.0, 1.0) * 255.0) as u8)
    };

    // Compute the drawer animation first so the cover and lyrics move together.
    let dt_clamped = frame_dt.clamp(1e-4, 0.05);
    let drawer_want = hud.drawer_open && !hud.zen_mode;
    if drawer_want {
        hud.drawer_alpha = (hud.drawer_alpha + dt_clamped / 0.22).min(1.0);
    } else {
        hud.drawer_alpha = (hud.drawer_alpha - dt_clamped / 0.42).max(0.0);
    }
    let da = hud.drawer_alpha.clamp(0.0, 1.0);
    let da_eased = ease_out_cubic(((da - 0.25) / 0.75).clamp(0.0, 1.0));
    let (_, safe_t, safe_r, safe_b) = safe_area_insets(ctx);
    let layout = HudLayout::new(screen, da_eased, safe_t, safe_b);
    let HudLayout {
        is_compact,
        is_short_landscape,
        drawer_w,
        avail_w,
        ..
    } = layout;
    // Shift the camera to keep the active controls clear of the scene preview.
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

    let adj_pos = timeline.lyric_pos.unwrap_or_default();
    let stage_frame = stage::Frame {
        title: track.title,
        track_version: stream_snap.track_version,
        lines: stream_snap.lyrics.stage_lines(),
        show_lyrics: hud.show_lyrics
            && timeline.lyric_pos.is_some()
            && !stream_snap.lyrics.lines.is_empty(),
        local_cues: stream_snap.local_cues.map(|cues| {
            if hud.cover.has_album() {
                cues
            } else {
                Default::default()
            }
        }),
        has_track: track.has_track,
        active_playing,
        new_album_arrived,
        cur_sec,
        total_sec,
        adj_pos,
        bpm: metrics.estimated_bpm,
        rms: metrics.rms,
    };
    let presentation = hud.stage.update(stage_frame, dt_clamped);
    let stage::Presentation {
        cover_alpha: sa,
        lyrics_alpha: lyrics_vis,
        title_progress: title_t,
        color_ripple,
        ref cue,
    } = presentation;
    match cue {
        stage::Cue::NudgeChord => scene.nudge_cover_chord(),
        stage::Cue::Climax => scene.trigger_climax_color_surge(),
        stage::Cue::None => {}
    }

    if let Some(lyr_pos) = timeline.lyric_pos.filter(|_| lyrics_vis > 0.01) {
        let version_key = (stream_snap.track_version << 1) | u64::from(track.streaming);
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

    if sa > 0.01 {
        draw_showcase(ctx, hud, &track, streaming, layout, &presentation);
    }

    hud.glass_specs = HudGlassSpecs {
        showcase_boost: sa,
        color_ripple,
        ..Default::default()
    };
    // Keep pointer wake independent of the dock, including in zen mode.
    let (ptr_pos, ptr_active) = ctx.input(|i| {
        let p = i.pointer.hover_pos().or_else(|| i.pointer.interact_pos());
        let act = i.pointer.any_down()
            || i.pointer.any_pressed()
            || i.pointer.any_released()
            || i.raw_scroll_delta.length_sq() > 0.1
            || i.events
                .iter()
                .any(|e| matches!(e, egui::Event::Touch { .. }));
        (p, act)
    });
    let moved = match (ptr_pos, hud.last_pointer_pos) {
        (Some(a), Some(b)) => a.distance_sq(b) > if hud.fullscreen { 16.0 } else { 2.0 },
        (Some(_), None) => true,
        _ => false,
    };
    if moved || ptr_active {
        hud.last_pointer_pos = ptr_pos;
        hud.last_interaction = Instant::now();
    }
    let fullscreen_idle = hud.fullscreen
        && (hud.zen_mode || !hud.drawer_open)
        && hud.last_interaction.elapsed().as_secs_f32() >= 2.0;
    if fullscreen_idle {
        ctx.set_cursor_icon(egui::CursorIcon::None);
    }
    if hud.zen_mode {
        return;
    }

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

    let (dock_rect, dock_border_anchor) =
        layout.dock_target(scene.config.dock_position, safe_t, safe_b);
    let hovering_dock_zone = ptr_pos.is_some_and(|p| dock_rect.expand(24.0).contains(p));
    // On smaller displays the drawer takes the space normally occupied by the dock.
    let idle_timeout = if cfg!(target_os = "android") || is_compact || is_short_landscape {
        6.0
    } else {
        3.2
    };
    let keep_awake = if (is_compact || is_short_landscape) && hud.drawer_open {
        false
    } else if hud.fullscreen {
        // A paused song or a parked pointer should not pin controls over the cover.
        !fullscreen_idle
    } else {
        hud.drawer_open
            || !active_playing
            || hovering_dock_zone
            || hud.last_interaction.elapsed().as_secs_f32() < idle_timeout
    };
    // Wake promptly and fade out more slowly.
    if keep_awake {
        hud.hud_alpha = (hud.hud_alpha + dt_clamped / 0.22).min(1.0);
    } else {
        hud.hud_alpha = (hud.hud_alpha - dt_clamped / 0.42).max(0.0);
    }

    apply_theme(ctx, accent_col(0.65));
    let ha = hud.hud_alpha.clamp(0.0, 1.0);

    draw_toast(
        ctx,
        hud,
        layout,
        dock_rect,
        safe_t,
        scene.config.dock_position,
    );

    let dock_top_y = if scene.config.dock_position == DockPosition::TopCenter {
        screen.height() - 18.0
    } else {
        dock_rect.top()
    };
    if ha > 0.004 {
        let dock_morph = eval_droplet_morph(
            ha,
            dock_rect,
            dock_border_anchor,
            Vec2::new(56.0, 34.0),
            26.0,
        );
        hud.glass_specs.dock = dock_morph.glass;

        let alpha = dock_morph.content_alpha;
        if alpha > 0.02 {
            PlayerDock {
                track: &track,
                hud,
                scene,
                audio,
                streaming,
                compact: is_compact,
                alpha,
                title_progress: title_t,
                accent: accent_col(alpha),
            }
            .show(ctx, dock_rect);
        }
    }

    // Animate the drawer tab independently from the settings page transition.
    let tab_target = if hud.drawer_tab == DrawerTab::Studio {
        1.0_f32
    } else {
        0.0_f32
    };
    let tab_k = 1.0 - (-dt_clamped * 18.0).exp();
    hud.tab_slide += (tab_target - hud.tab_slide) * tab_k;
    if (hud.tab_slide - tab_target).abs() < 0.004 {
        hud.tab_slide = tab_target;
    }
    if hud.settings_page != hud.last_settings_page {
        hud.page_dir = if hud.settings_page == SettingsPage::Root {
            -1.0
        } else {
            1.0
        };
        hud.page_anim = 0.0;
        hud.last_settings_page = hud.settings_page;
    }
    if hud.page_anim < 1.0 {
        hud.page_anim = (hud.page_anim + dt_clamped / 0.18).min(1.0);
    }

    let mut queue_action = None;
    if da > 0.004 {
        let (drawer_rect, drawer_border_anchor, drawer_droplet_sz, drawer_radius) = if is_compact {
            let r = layout.sheet;
            (
                r,
                Pos2::new(r.center().x, screen.bottom() + 10.0),
                Vec2::new(64.0, 36.0),
                28.0_f32,
            )
        } else if is_short_landscape {
            // Short landscape screens have room for a full-height side panel.
            let pad_r = 12.0_f32.max(safe_r + 6.0);
            let pad_t = 12.0_f32.max(safe_t * 0.5 + 6.0);
            let pad_b = 12.0_f32.max(safe_b * 0.5 + 6.0);
            let drawer_h = (screen.height() - pad_t - pad_b).max(180.0).round();
            let drawer_x = (screen.width() - drawer_w - pad_r).max(12.0).round();
            let r = Rect::from_min_size(Pos2::new(drawer_x, pad_t), Vec2::new(drawer_w, drawer_h));
            (
                r,
                Pos2::new(screen.right() + 10.0, r.center().y),
                Vec2::new(32.0, 60.0),
                22.0_f32,
            )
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
            let r =
                Rect::from_min_size(Pos2::new(drawer_x, drawer_y), Vec2::new(drawer_w, drawer_h));
            (
                r,
                Pos2::new(screen.right() + 10.0, r.center().y),
                Vec2::new(38.0, 56.0),
                26.0_f32,
            )
        };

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
                    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(drawer_inner), |ui| {
                        ui.set_clip_rect(drawer_inner);
                        ui.set_opacity(da);

                        draw_drawer_header(ui, hud, is_compact, drawer_inner.width(), da);
                        match hud.drawer_tab {
                            DrawerTab::Queue => {
                                let sample_rate = if track.streaming {
                                    metrics.sample_rate
                                } else {
                                    playback.track_sr as f32
                                };
                                queue_action = queue::draw(
                                    ui,
                                    playback,
                                    track.streaming,
                                    sample_rate,
                                    accent_col(1.0),
                                );
                            }
                            DrawerTab::Studio => {
                                egui::ScrollArea::vertical()
                                    .id_salt("studio_settings")
                                    .max_width(drawer_inner.width())
                                    .max_height((drawer_inner.height() - 48.0).max(120.0))
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        ui.set_max_width(drawer_inner.width() - 8.0);
                                        let p_t = ease_out_cubic(hud.page_anim.clamp(0.0, 1.0));
                                        ui.set_opacity(
                                            (da_eased * (0.25 + 0.75 * p_t)).clamp(0.0, 1.0),
                                        );
                                        let indent =
                                            ((1.0 - p_t) * 10.0 * hud.page_dir.max(0.0)).round();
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
                                    });
                            }
                        }
                    });
                });
        }
    }
    if let Some(action) = queue_action {
        action.apply(hud, audio, streaming);
    }
}

fn update_interactions(
    hud: &mut HudState,
    audio: &AudioEngine,
    playback: &PlaybackSnapshot,
    scene: &mut VisualizerScene,
) {
    // Auto-stop the calibration metronome if the user leaves the AudioSync subpage or closes the drawer
    let (cal_active, cal_tick_count, cal_beat_in_bar) = playback.calibration;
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

    if let Some(prev_pal) = hud.last_palette_seen {
        if prev_pal != scene.config.palette {
            hud.stage.palette_changed();
            scene.trigger_param_pluck(0.32);
        }
    }
    hud.last_palette_seen = Some(scene.config.palette);

    // Throttle wave previews while a slider is dragged.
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
}

#[derive(Clone, Copy)]
struct HudLayout {
    screen: Rect,
    sheet: Rect,
    is_compact: bool,
    is_short_landscape: bool,
    drawer_w: f32,
    avail_w: f32,
}

impl HudLayout {
    fn new(screen: Rect, da_eased: f32, safe_t: f32, safe_b: f32) -> Self {
        let is_compact = screen.width() < 560.0
            || (screen.width() < 760.0 && screen.width() < screen.height() * 0.80);
        let is_short_landscape = !is_compact && screen.height() < 500.0;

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

        let sheet = if is_compact {
            let bot_pad = 12.0_f32.max(safe_b + 6.0);
            let top_pad = 20.0_f32.max(safe_t + 12.0);
            let sheet_h = (screen.height() * 0.64)
                .clamp(280.0, 560.0)
                .min((screen.height() - top_pad - bot_pad).max(220.0))
                .round();
            let sheet_x = ((screen.width() - drawer_w) * 0.5).round();
            let sheet_y = (screen.height() - sheet_h - bot_pad).max(top_pad).round();
            Rect::from_min_size(Pos2::new(sheet_x, sheet_y), Vec2::new(drawer_w, sheet_h))
        } else {
            Rect::NOTHING
        };
        Self {
            screen,
            sheet,
            is_compact,
            is_short_landscape,
            drawer_w,
            avail_w,
        }
    }

    fn dock_target(self, position: DockPosition, safe_t: f32, safe_b: f32) -> (Rect, Pos2) {
        let Self {
            screen,
            is_compact,
            is_short_landscape,
            ..
        } = self;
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
            match position {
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
        (dock_rect, dock_border_anchor)
    }
}

fn draw_showcase(
    ctx: &egui::Context,
    hud: &mut HudState,
    track: &NowPlaying<'_>,
    _streaming: &StreamingHub,
    layout: HudLayout,
    presentation: &stage::Presentation,
) {
    let HudLayout {
        screen,
        is_compact,
        is_short_landscape,
        avail_w,
        ..
    } = layout;
    let sa = presentation.cover_alpha;
    let title_t = presentation.title_progress;
    let lift_y = ((1.0 - sa) * -14.0).round();
    let sheet_open = ease_out_cubic(hud.drawer_alpha);
    let mut draw_art = |ui: &mut egui::Ui, size, radius| {
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), Sense::click());
        let response = response
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(track.cover_hint());
        hud.cover.paint(
            ui,
            if response.hovered() {
                rect.expand(1.5)
            } else {
                rect
            },
            radius,
            cover::Placement::Showcase,
            sa,
        );
        if response.clicked() {
            #[cfg(target_os = "android")]
            {
                hud.last_interaction = Instant::now();
            }
            #[cfg(not(target_os = "android"))]
            track.open_source(hud, _streaming);
        } else if response.secondary_clicked() {
            track.copy_info(hud, ctx, track.artist);
        }
    };
    if is_compact {
        let stage_y = (screen.height() * 0.08).clamp(32.0, 96.0).round() + lift_y;
        // The bottom sheet is composited behind the HUD. Keep artwork and
        // titles clear of its controls even with a large UI scale.
        let full = (screen.width() * 0.56).clamp(148.0, 236.0).round();
        let room = (layout.sheet.top() - stage_y - 12.0).max(0.0);
        let cover_sz = egui::lerp(full..=full.min(room), sheet_open).round();
        if cover_sz < 1.0 {
            return;
        }
        let title_alpha = if room < full + 92.0 {
            1.0 - sheet_open
        } else {
            1.0
        };
        let stage_w = (screen.width() - 32.0).max(240.0).round();
        let stage_h = cover_sz + 92.0 * title_alpha;
        let stage_x = ((screen.width() - stage_w) * 0.5).round();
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
                        draw_art(ui, cover_sz, 22);

                        if title_alpha <= 0.0 {
                            return;
                        }
                        let txt_a = sa * title_t * title_alpha;
                        ui.add_space(14.0 + ((1.0 - title_t) * 6.0).round());
                        ui.add(
                            egui::Label::new(RichText::new(track.title).size(19.5).strong().color(
                                Color32::from_rgba_unmultiplied(
                                    250,
                                    252,
                                    255,
                                    (txt_a * 250.0) as u8,
                                ),
                            ))
                            .wrap(),
                        );
                        if !track.artist.is_empty() {
                            ui.add_space(4.0);
                            ui.add(
                                egui::Label::new(RichText::new(track.artist).size(13.5).color(
                                    Color32::from_rgba_unmultiplied(
                                        222,
                                        230,
                                        244,
                                        (txt_a * 185.0) as u8,
                                    ),
                                ))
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

                        draw_art(ui, cover_sz, 24);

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
                                    RichText::new(track.title).size(26.0).strong().color(
                                        Color32::from_rgba_unmultiplied(
                                            250,
                                            252,
                                            255,
                                            (txt_a * 250.0) as u8,
                                        ),
                                    ),
                                )
                                .wrap(),
                            );
                            if !track.artist.is_empty() {
                                ui.add(
                                    egui::Label::new(RichText::new(track.artist).size(15.5).color(
                                        Color32::from_rgba_unmultiplied(
                                            222,
                                            230,
                                            244,
                                            (txt_a * 185.0) as u8,
                                        ),
                                    ))
                                    .wrap(),
                                );
                            }
                        });
                    });
                });
            });
    }
}

fn apply_theme(ctx: &egui::Context, selection: Color32) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgba_unmultiplied(14, 16, 24, 242);
    visuals.window_stroke = Stroke::NONE;
    visuals.window_corner_radius = CornerRadius::same(16);
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.extreme_bg_color = Color32::from_rgba_unmultiplied(10, 12, 19, 238);
    visuals.faint_bg_color = Color32::from_rgba_unmultiplied(20, 24, 34, 200);

    visuals.widgets.noninteractive.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 10);
    visuals.widgets.noninteractive.bg_stroke = Stroke::NONE;
    visuals.widgets.noninteractive.fg_stroke =
        Stroke::new(1.0_f32, Color32::from_rgb(232, 238, 248));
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

    visuals.selection.bg_fill = selection;
    visuals.selection.stroke = Stroke::NONE;
    visuals.slider_trailing_fill = true;
    ctx.set_visuals(visuals);
}

fn draw_toast(
    ctx: &egui::Context,
    hud: &HudState,
    layout: HudLayout,
    dock_rect: Rect,
    safe_t: f32,
    position: DockPosition,
) {
    let HudLayout {
        screen,
        is_compact,
        avail_w,
        ..
    } = layout;
    if let Some(ref toast) = hud.status_toast {
        let age = hud
            .toast_shown_at
            .map(|t| t.elapsed().as_secs_f32())
            .unwrap_or(0.0);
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
                        .anchor(
                            Align2::CENTER_TOP,
                            Vec2::new(0.0, 34.0_f32.max(safe_t + 10.0)),
                        )
                } else {
                    let y_off = -(screen.height() - dock_rect.top() + 14.0).max(28.0);
                    egui::Area::new(egui::Id::new("arualis_toast_pill"))
                        .order(egui::Order::Tooltip)
                        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, y_off))
                }
            } else if position == DockPosition::TopCenter {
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
            toast_area.interactable(false).show(ctx, |ui| {
                ui.set_max_width(max_toast_w);
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(
                        10,
                        12,
                        18,
                        (t_alpha * 220.0) as u8,
                    ))
                    .stroke(Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(255, 255, 255, (t_alpha * 48.0) as u8),
                    ))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(egui::Margin::symmetric(14, 6))
                    .show(ui, |ui| {
                        ui.add(
                            egui::Label::new(RichText::new(toast).size(11.5).color(
                                Color32::from_rgba_unmultiplied(
                                    242,
                                    246,
                                    254,
                                    (t_alpha * 240.0) as u8,
                                ),
                            ))
                            .wrap(),
                        );
                    });
            });
        }
    }
}

fn draw_drawer_header(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    is_compact: bool,
    width: f32,
    da: f32,
) {
    // Tapping the grab handle dismisses the bottom sheet.
    if is_compact {
        let (bar_r, bar_resp) = ui.allocate_exact_size(Vec2::new(width, 12.0), Sense::click());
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

    ui.horizontal(|ui| {
        let seg_h = 30.0_f32;
        // Share the available row with the tabs and the 26-point close button.
        let available = width - 26.0 - 3.0 * ui.spacing().item_spacing.x;
        let mark = (available - 178.0).clamp(26.0, 38.0);
        let seg_w = (available - mark).min(178.0);
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(mark), Sense::hover());
        hud.logo.frame.paint(ui, rect, LogoSlot::Drawer, 1.0);
        response.on_hover_ui(|ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(160.0), Sense::hover());
            ui.painter()
                .rect_filled(rect.expand(5.0), 8, Color32::from_rgb(14, 16, 24));
            hud.logo.frame.paint(ui, rect, LogoSlot::Preview, 1.0);
        });
        let (seg_rect, seg_resp) = ui.allocate_exact_size(Vec2::new(seg_w, seg_h), Sense::click());
        let p = ui.painter();
        p.rect_filled(
            seg_rect,
            CornerRadius::same(15),
            Color32::from_rgba_unmultiplied(255, 255, 255, (da * 14.0) as u8),
        );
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
        let q_col = if hud.tab_slide < 0.5 {
            dark_ink
        } else {
            light_ink
        };
        let s_col = if hud.tab_slide >= 0.5 {
            dark_ink
        } else {
            light_ink
        };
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
}

struct NowPlaying<'a> {
    playback: &'a PlaybackSnapshot,
    snapshot: &'a StreamingSnapshot,
    timeline: &'a crate::PlaybackTimeline,
    streaming: bool,
    playing: bool,
    title: &'a str,
    artist: &'a str,
    subtitle: String,
    has_track: bool,
}

impl<'a> NowPlaying<'a> {
    fn new(
        playback: &'a PlaybackSnapshot,
        snapshot: &'a StreamingSnapshot,
        timeline: &'a crate::PlaybackTimeline,
        streaming: &StreamingHub,
        sample_rate: f32,
    ) -> Self {
        let (title, artist, subtitle, has_track, playing) = if streaming.loopback_active {
            if let Some(track) = &snapshot.track {
                let (artist, subtitle) = if track.artist.is_empty() {
                    (
                        track.player_name.as_str(),
                        format!("{} · {:.1} kHz", track.player_name, sample_rate / 1000.0),
                    )
                } else {
                    (
                        track.artist.as_str(),
                        format!("{} · {}", track.artist, track.player_name),
                    )
                };
                (
                    track.title.as_str(),
                    artist,
                    subtitle,
                    !track.title.is_empty(),
                    track.is_playing,
                )
            } else {
                (
                    "等待播放器",
                    "",
                    streaming.loopback_status.clone(),
                    false,
                    false,
                )
            }
        } else if !playback.title.is_empty() {
            let artist = playback.artist.as_str();
            let source = if artist.is_empty() {
                "本地无损"
            } else {
                artist
            };
            let subtitle = format!("{source} · {:.1} kHz", playback.track_sr as f32 / 1000.0);
            (
                playback.title.as_str(),
                artist,
                subtitle,
                true,
                playback.playing,
            )
        } else {
            let hint = if cfg!(target_os = "android") {
                "点击右侧设置导入音频或开启监听"
            } else {
                "拖入音频文件或开启监听"
            };
            ("Arualis", "", hint.to_owned(), false, playback.playing)
        };
        Self {
            playback,
            snapshot,
            timeline,
            streaming: streaming.loopback_active,
            title,
            artist,
            subtitle,
            has_track,
            playing,
        }
    }

    fn open_source(&self, hud: &mut HudState, streaming: &StreamingHub) {
        if self.streaming {
            streaming.send_command(MprisCommand::Raise);
            let name = self
                .snapshot
                .track
                .as_ref()
                .map(|t| t.player_name.as_str())
                .unwrap_or("播放器");
            hud.status_toast = Some(format!("已唤起 {name}"));
        } else {
            hud.toggle_drawer(DrawerTab::Queue);
        }
    }

    fn copy_info(&self, hud: &mut HudState, ctx: &egui::Context, detail: &str) {
        if self.has_track {
            ctx.copy_text(if detail.is_empty() {
                self.title.to_owned()
            } else {
                format!("{} - {detail}", self.title)
            });
            hud.status_toast = Some("已复制曲目信息".into());
        }
    }

    fn cover_hint(&self) -> &'static str {
        if self.streaming {
            "左键：唤起媒体播放器\n右键：复制曲目信息"
        } else {
            "左键：打开播放队列\n右键：复制曲目信息"
        }
    }
}

/// Both dock layouts render the same controls from the frame's playback snapshot.
struct PlayerDock<'a> {
    track: &'a NowPlaying<'a>,
    hud: &'a mut HudState,
    scene: &'a mut VisualizerScene,
    audio: &'a AudioEngine,
    streaming: &'a mut StreamingHub,
    compact: bool,
    alpha: f32,
    title_progress: f32,
    accent: Color32,
}

impl PlayerDock<'_> {
    fn show(&mut self, ctx: &egui::Context, rect: Rect) {
        let inner = rect.shrink2(Vec2::new(18.0, 10.0));
        egui::Area::new(egui::Id::new("floating_player_dock"))
            .fixed_pos(rect.min)
            .default_size(rect.size())
            .show(ctx, |ui| {
                ui.set_clip_rect(rect);
                ui.allocate_exact_size(rect.size(), Sense::hover());
                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(inner), |ui| {
                    ui.set_clip_rect(inner);
                    if self.compact {
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 7.0;
                            ui.allocate_ui_with_layout(
                                Vec2::new(inner.width(), 44.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.spacing_mut().item_spacing.x = 10.0;
                                    self.identity(ui, (inner.width() - 158.0).max(80.0));
                                    self.actions(ui);
                                },
                            );
                            self.progress(ui, inner.width());
                            self.transport(ui, inner.width());
                        });
                    } else {
                        ui.horizontal_centered(|ui| {
                            ui.spacing_mut().item_spacing.x = 14.0;
                            // Reserve the cover, gaps and action buttons before sizing the
                            // title so the progress rail stays usable in a narrow window.
                            let actions_w = if self.track.streaming { 102.0 } else { 158.0 };
                            let available = inner.width() - 48.0 - 3.0 * 14.0 - actions_w;
                            let info_w = (rect.width() * 0.30)
                                .clamp(156.0, 224.0)
                                .min(available - 146.0)
                                .round();
                            self.identity(ui, info_w);
                            let width = available - info_w;
                            ui.vertical(|ui| {
                                ui.set_width(width);
                                ui.add_space(4.0);
                                ui.spacing_mut().item_spacing.y = 7.0;
                                self.transport(ui, width);
                                self.progress(ui, width);
                            });
                            self.actions(ui);
                        });
                    }
                });
            });
    }

    fn identity(&mut self, ui: &mut egui::Ui, width: f32) {
        let (size, radius, spacing, title_size, subtitle_size) = if self.compact {
            (42.0, 11, 2.0, 13.0, 10.5)
        } else {
            (48.0, 13, 4.0, 13.5, 11.0)
        };
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), Sense::click());
        let response = response
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(self.track.cover_hint());
        self.hud.cover.paint(
            ui,
            if response.hovered() {
                rect.expand(1.0)
            } else {
                rect
            },
            radius,
            cover::Placement::Dock,
            self.alpha,
        );
        if response.clicked() {
            // Ignore accidental taps while returning from an Android capture permission dialog.
            #[cfg(target_os = "android")]
            let allow_open = !self.compact
                || !self.track.streaming
                || (self.alpha > 0.96
                    && self
                        .hud
                        .loopback_enabled_at
                        .is_none_or(|t| t.elapsed().as_secs_f32() > 1.8));
            #[cfg(not(target_os = "android"))]
            let allow_open = true;
            if allow_open {
                self.track.open_source(self.hud, self.streaming);
            }
        } else if response.secondary_clicked() {
            self.track
                .copy_info(self.hud, ui.ctx(), &self.track.subtitle);
        }
        let alpha = self.alpha * self.title_progress;
        ui.vertical(|ui| {
            ui.set_width(width);
            ui.add_space(if self.compact {
                4.0
            } else {
                12.0 + ((1.0 - self.title_progress) * 3.0).round()
            });
            ui.spacing_mut().item_spacing.y = spacing;
            ui.add(
                egui::Label::new(
                    RichText::new(self.track.title)
                        .size(title_size)
                        .strong()
                        .color(Color32::from_rgba_unmultiplied(
                            248,
                            250,
                            255,
                            (alpha * 248.0) as u8,
                        )),
                )
                .truncate(),
            );
            ui.add(
                egui::Label::new(
                    RichText::new(&self.track.subtitle)
                        .size(subtitle_size)
                        .color(Color32::from_rgba_unmultiplied(
                            208,
                            216,
                            232,
                            (alpha * 155.0) as u8,
                        )),
                )
                .truncate(),
            );
        });
    }

    fn transport(&mut self, ui: &mut egui::Ui, width: f32) {
        let (side, center, gap) = if self.compact {
            (30.0, 38.0, 18.0)
        } else {
            (28.0, 34.0, 12.0)
        };
        let show_pause = if self.track.streaming {
            self.track.playing
        } else {
            self.track.playback.play_requested
        };
        let play_icon = if show_pause {
            TransportIcon::Pause
        } else {
            TransportIcon::Play
        };
        ui.horizontal(|ui| {
            let controls_w = center + 2.0 * (side + gap);
            ui.add_space(((width - controls_w) * 0.5).max(0.0).round());
            ui.spacing_mut().item_spacing.x = gap;
            for (icon, cmd, tooltip) in [
                (TransportIcon::Prev, MprisCommand::Previous, "上一首 (A)"),
                (play_icon, MprisCommand::PlayPause, "播放 / 暂停 (Space)"),
                (TransportIcon::Next, MprisCommand::Next, "下一首 (D)"),
            ] {
                let primary = matches!(icon, TransportIcon::Pause | TransportIcon::Play);
                let size = if primary { center } else { side };
                if vec_transport_btn(ui, icon, size, primary, self.alpha)
                    .on_hover_text(tooltip)
                    .clicked()
                {
                    if !self.compact {
                        match icon {
                            TransportIcon::Prev => self.scene.trigger_track_sweep(-1.0),
                            TransportIcon::Next => self.scene.trigger_track_sweep(1.0),
                            _ => {}
                        }
                    }
                    crate::transport(self.audio, self.streaming, cmd);
                }
            }
        });
    }

    fn actions(&mut self, ui: &mut egui::Ui) {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = if self.compact { 4.0 } else { 6.0 };
            if vec_action_icon(
                ui,
                ActionIcon::ControlCenter,
                self.hud.drawer_open,
                self.accent,
                self.alpha,
            )
            .on_hover_text("控制中心：播放队列 · 声学与视觉 (P / M)")
            .clicked()
            {
                self.hud.drawer_open = !self.hud.drawer_open;
                self.hud.last_interaction = Instant::now();
            }
            let lyrics = vec_action_icon(
                ui,
                ActionIcon::Lyrics,
                self.hud.show_lyrics,
                self.accent,
                self.alpha,
            )
            .on_hover_text(if self.scene.config.verbatim_lyrics {
                "左键：显示/隐藏歌词\n右键：切换逐字扫光 (当前：开启)"
            } else {
                "左键：显示/隐藏歌词\n右键：切换逐字扫光 (当前：关闭)"
            });
            if lyrics.clicked() {
                self.hud.show_lyrics = !self.hud.show_lyrics;
            } else if lyrics.secondary_clicked() {
                self.scene.config.verbatim_lyrics = !self.scene.config.verbatim_lyrics;
                if !self.compact {
                    self.hud.status_toast = Some(if self.scene.config.verbatim_lyrics {
                        "逐字扫光已开启".to_string()
                    } else {
                        "已切换为纯净整行歌词".to_string()
                    });
                }
            }
            if vec_action_icon(
                ui,
                ActionIcon::StreamWave,
                self.track.streaming,
                self.accent,
                self.alpha,
            )
            .on_hover_text(if self.track.streaming {
                "当前：系统流媒体监听（点击切换本地模式）"
            } else {
                "当前：本地音频模式（点击开启流媒体监听）"
            })
            .clicked()
            {
                toggle_source(
                    self.audio,
                    self.streaming,
                    self.scene,
                    self.hud,
                    self.track.playback.playing,
                );
            }
            if !self.compact && !self.track.streaming {
                ui.spacing_mut().slider_width = 50.0;
                let mut volume = self.track.playback.volume;
                if ui
                    .add(
                        egui::Slider::new(&mut volume, 0.0..=1.2)
                            .show_value(false)
                            .trailing_fill(true),
                    )
                    .changed()
                {
                    self.audio.lock_control().volume = volume;
                }
            }
        });
    }

    /// Preview the seek while dragging. Only send a command on click or release.
    fn progress(&mut self, ui: &mut egui::Ui, total_w: f32) {
        let cur_sec = self.track.timeline.position.unwrap_or_default();
        let total_sec = self.track.timeline.duration.unwrap_or_default();
        let progress = if total_sec > 0.0 {
            (cur_sec / total_sec) as f32
        } else {
            0.0
        };
        let scrub_frac = &mut self.hud.scrub_frac;
        let total_samples = self.track.playback.total_samples;
        let accent = self.accent.gamma_multiply(0.96);
        let ha = self.alpha;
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
            let track_rect =
                Rect::from_center_size(hit_rect.center(), Vec2::new(hit_rect.width(), rail_h));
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
                    if self.track.streaming {
                        if let Some(ref tr) = self.track.snapshot.track {
                            if total_sec > 0.1 {
                                let target_sec = total_sec * frac as f64;
                                let pos_us = (target_sec * 1_000_000.0).round() as i64;
                                let off_us = ((target_sec - cur_sec) * 1_000_000.0).round() as i64;
                                self.streaming.send_command(MprisCommand::SeekTo {
                                    track_id: tr.track_id.clone(),
                                    position_us: pos_us,
                                    offset_us: off_us,
                                });
                            }
                        }
                    } else if total_samples > 0 {
                        let target = (f64::from(frac) * total_samples as f64) as usize;
                        self.audio.seek_to_sample(target);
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
}

fn toggle_source(
    audio: &AudioEngine,
    streaming: &mut StreamingHub,
    scene: &mut VisualizerScene,
    hud: &mut HudState,
    was_playing: bool,
) {
    if streaming.loopback_active {
        streaming.disable_loopback();
        hud.status_toast = Some("已切换至本地文件模式".into());
        return;
    }
    audio.suspend_output();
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
            if was_playing {
                audio.set_playing(true);
            }
            hud.status_toast = Some(format!("监听失败 · {e}"));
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

/// Drive the GPU glass geometry and egui opacity from one transition.
fn eval_droplet_morph(
    p: f32,
    target_rect: Rect,
    border_anchor: Pos2,
    droplet_size: Vec2,
    target_radius: f32,
) -> DropletMorph {
    let p = p.clamp(0.0, 1.0);
    let edge_t = smoothstep_unit(p / 0.34);
    let expand_t = ease_out_cubic((p - 0.10) / 0.90);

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
        // Content fades in smoothly right alongside glass expansion (starts at p=0.18, full by p=0.72)
        content_alpha: smoothstep_unit((p - 0.18) / 0.54),
    }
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
        p.circle_filled(
            c,
            r,
            Color32::from_rgba_unmultiplied(248, 250, 255, (alpha * bg_a) as u8),
        );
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
        Color32::from_rgba_unmultiplied(
            240,
            244,
            252,
            (alpha * if hovered { 250.0 } else { 195.0 }) as u8,
        )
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
    p.line_segment(
        [Pos2::new(c.x - r, c.y - r), Pos2::new(c.x + r, c.y + r)],
        st,
    );
    p.line_segment(
        [Pos2::new(c.x + r, c.y - r), Pos2::new(c.x - r, c.y + r)],
        st,
    );
    resp
}

#[derive(Clone, Copy)]
enum ActionIcon {
    StreamWave,
    Lyrics,
    ControlCenter,
}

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
        Color32::from_rgba_unmultiplied(
            222,
            228,
            240,
            (alpha * if hovered { 235.0 } else { 155.0 }) as u8,
        )
    };
    let st = Stroke::new(1.5_f32, col);

    match kind {
        ActionIcon::StreamWave => {
            for (dx, h) in [(-4.2, 6.0), (0.0, 11.0), (4.2, 7.5)] {
                p.line_segment(
                    [
                        Pos2::new(c.x + dx, c.y - h * 0.5),
                        Pos2::new(c.x + dx, c.y + h * 0.5),
                    ],
                    Stroke::new(1.8_f32, col),
                );
            }
        }
        ActionIcon::Lyrics => {
            let r = Rect::from_center_size(c, Vec2::new(13.5, 11.0));
            p.rect_stroke(r, CornerRadius::same(3), st, egui::StrokeKind::Middle);
            p.line_segment(
                [
                    Pos2::new(c.x - 3.6, c.y - 1.6),
                    Pos2::new(c.x + 3.6, c.y - 1.6),
                ],
                Stroke::new(1.3_f32, col),
            );
            p.line_segment(
                [
                    Pos2::new(c.x - 3.6, c.y + 1.8),
                    Pos2::new(c.x + 1.6, c.y + 1.8),
                ],
                Stroke::new(1.3_f32, col),
            );
        }
        ActionIcon::ControlCenter => {
            p.line_segment(
                [
                    Pos2::new(c.x - 6.2, c.y - 3.2),
                    Pos2::new(c.x + 6.2, c.y - 3.2),
                ],
                Stroke::new(1.4_f32, col),
            );
            p.circle_filled(Pos2::new(c.x - 2.2, c.y - 3.2), 2.2, col);
            p.line_segment(
                [
                    Pos2::new(c.x - 6.2, c.y + 3.2),
                    Pos2::new(c.x + 6.2, c.y + 3.2),
                ],
                Stroke::new(1.4_f32, col),
            );
            p.circle_filled(Pos2::new(c.x + 2.4, c.y + 3.2), 2.2, col);
        }
    }

    if active {
        p.circle_filled(
            Pos2::new(rect.center().x, rect.bottom() - 2.5),
            1.7,
            Color32::from_rgba_unmultiplied(
                accent.r(),
                accent.g(),
                accent.b(),
                (alpha * 230.0) as u8,
            ),
        );
    }
    resp
}
