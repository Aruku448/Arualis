mod inspector;

use std::path::PathBuf;
use std::process::Command;

use egui::{
    Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Pos2, Rect, RichText,
    Sense, Stroke, Vec2,
};

use crate::audio::{AudioEngine, LoopMode};
use crate::dsp::AudioFrameMetrics;
use crate::streaming::{MprisCommand, StreamingHub, StreamingSnapshot};
use crate::visual::{ColorPalette, VisualizerScene};

pub struct HudState {
    pub show_playlist: bool,
    pub show_inspector: bool,
    pub show_lyrics: bool,
    pub zen_mode: bool,
    pub inspected_band: usize,
    pub status_toast: Option<String>,
    pub cover_texture: Option<egui::TextureHandle>,
    pub loaded_cover_version: u64,
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            show_playlist: false,
            show_inspector: false,
            show_lyrics: true,
            zen_mode: false,
            inspected_band: 57, // A4 = 440 Hz
            status_toast: None,
            cover_texture: None,
            loaded_cover_version: 0,
        }
    }
}

/// Discover and load installed Linux system `.ttf` fonts (Sans + CJK + Monospace)
/// so Chinese/Japanese/Korean track titles and UI text render crisply with zero `□□` tofu.
/// Note: `egui`'s `ab_glyph` rasterizer requires TrueType (`.ttf`) outlines (CFF `.otf` fails silently).
pub fn install_system_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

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

    // Find a TrueType (.ttf) CJK font via `fc-list :lang=zh` (preferring Regular weight)
    let find_cjk_ttf = || -> Option<PathBuf> {
        if let Ok(out) = Command::new("fc-list")
            .args([":lang=zh", "file"])
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                let mut ttf_paths: Vec<PathBuf> = text
                    .lines()
                    .filter_map(|l| l.split(':').next())
                    .map(|p| p.trim())
                    .filter(|p| p.to_ascii_lowercase().ends_with(".ttf"))
                    .map(PathBuf::from)
                    .collect();
                // Prefer Regular, non-italic, non-bold weights first
                ttf_paths.sort_by_key(|p| {
                    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
                    let mut score = 10;
                    if name.contains("regular") { score -= 6; }
                    if name.contains("italic") { score += 5; }
                    if name.contains("bold") || name.contains("thin") || name.contains("extra") { score += 3; }
                    score
                });
                if let Some(best) = ttf_paths.into_iter().next() {
                    return Some(best);
                }
            }
        }
        // Fallback known Linux TTF paths
        for p in [
            "/usr/share/fonts/MapleMono-CN/MapleMono-CN-Regular.ttf",
            "/usr/share/fonts/MapleMono-CN-unhinted/MapleMono-CN-Regular.ttf",
            "/usr/share/fonts/wenquanyi/wqy-zenhei/wqy-zenhei.ttf",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        ] {
            let pb = PathBuf::from(p);
            if pb.exists() {
                return Some(pb);
            }
        }
        None
    };

    let mut load_font = |key: &str, path: &PathBuf| -> bool {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert(key.to_string(), FontData::from_owned(bytes).into());
            true
        } else {
            false
        }
    };

    // 1. Load system Sans (if TTF/TTC) for clean Latin proportional UI
    if let Some(p) = query_fc_match("sans-serif:style=Regular").or_else(|| query_fc_match("sans-serif")) {
        let lower = p.to_string_lossy().to_ascii_lowercase();
        if (lower.ends_with(".ttf") || lower.ends_with(".ttc")) && load_font("sys_sans", &p) {
            fonts
                .families
                .entry(FontFamily::Proportional)
                .or_default()
                .insert(0, "sys_sans".to_string());
        }
    }

    // 2. Load system TrueType (.ttf) CJK font for BOTH Proportional and Monospace fallback
    if let Some(cjk_ttf) = find_cjk_ttf() {
        if load_font("sys_cjk_ttf", &cjk_ttf) {
            let prop = fonts.families.entry(FontFamily::Proportional).or_default();
            // Insert right after sys_sans (or at front) so CJK glyphs ALWAYS resolve before built-in Latin-only fonts
            let insert_pos = usize::from(!prop.is_empty() && prop[0] == "sys_sans");
            prop.insert(insert_pos, "sys_cjk_ttf".to_string());

            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .insert(0, "sys_cjk_ttf".to_string());
        }
    }

    ctx.set_fonts(fonts);
}

/// Draw the clean desktop-native floating Glass Dock HUD, floating synced lyrics,
/// and optional Playlist (`[P]`) & Math/DSP Inspector (`[M]`) drawers.
pub fn draw_hud(
    ctx: &egui::Context,
    hud: &mut HudState,
    audio: &AudioEngine,
    streaming: &mut StreamingHub,
    stream_snap: &StreamingSnapshot,
    scene: &mut VisualizerScene,
    metrics: &AudioFrameMetrics,
    fps: f32,
) {
    // Upload new album cover thumbnail texture when cover art updates
    if stream_snap.atmosphere_version != hud.loaded_cover_version {
        hud.loaded_cover_version = stream_snap.atmosphere_version;
        if let Some((w, h, ref rgba)) = stream_snap.atmosphere.thumb_rgba {
            let color_img = egui::ColorImage::from_rgba_unmultiplied([w, h], rgba);
            hud.cover_texture = Some(ctx.load_texture(
                "album_cover_thumb",
                color_img,
                egui::TextureOptions::LINEAR,
            ));
        }
    }

    let screen = ctx.screen_rect();

    // Floating Synced Lyrics in the upper dark sky (visible even in Zen mode if enabled!)
    if hud.show_lyrics && streaming.loopback_active {
        if let Some(ref tr) = stream_snap.track {
            let pos = tr.interpolated_position();
            let (cur, next) = stream_snap.lyrics.active_at(pos);
            if cur.is_some() || next.is_some() {
                egui::Area::new(egui::Id::new("floating_synced_lyrics"))
                    .anchor(Align2::CENTER_TOP, Vec2::new(0.0, 56.0))
                    .interactable(false)
                    .show(ctx, |ui| {
                        ui.vertical_centered(|ui| {
                            if let Some(line) = cur {
                                ui.label(
                                    RichText::new(line)
                                        .size(21.0)
                                        .strong()
                                        .color(Color32::from_rgba_unmultiplied(245, 248, 255, 232)),
                                );
                            }
                            if let Some(next_line) = next {
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(next_line)
                                        .size(14.0)
                                        .color(Color32::from_rgba_unmultiplied(170, 188, 210, 150)),
                                );
                            }
                        });
                    });
            }
        }
    }

    if hud.zen_mode {
        return;
    }

    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgba_unmultiplied(8, 12, 22, 220);
    visuals.panel_fill = Color32::from_rgba_unmultiplied(7, 11, 20, 220);
    visuals.widgets.inactive.bg_fill = Color32::from_rgba_unmultiplied(24, 34, 52, 170);
    visuals.widgets.hovered.bg_fill = Color32::from_rgba_unmultiplied(40, 58, 86, 210);
    visuals.widgets.active.bg_fill = Color32::from_rgba_unmultiplied(55, 130, 175, 230);
    ctx.set_visuals(visuals);

    let mut open_files: Option<Vec<PathBuf>> = None;

    let (
        playing,
        mut volume,
        loop_mode,
        playlist_titles,
        current_track,
        playhead,
        total_samples,
        track_sr,
        thumbnail,
    ) = {
        let ctrl = audio.lock_control();
        let titles: Vec<String> = ctrl
            .playlist
            .iter()
            .map(|t| format!("{}  ({:.1} kHz)", t.title, t.sample_rate as f32 / 1000.0))
            .collect();
        let track = ctrl.playlist.get(ctrl.current_track).cloned();
        let total = track.as_ref().map(|t| t.samples.len()).unwrap_or(0);
        let sr = track.as_ref().map(|t| t.sample_rate).unwrap_or(48_000);
        let thumb = track.as_ref().map(|t| t.thumbnail.clone());
        (
            ctrl.playing,
            ctrl.volume,
            ctrl.loop_mode,
            titles,
            ctrl.current_track,
            ctrl.playhead_sample,
            total,
            sr,
            thumb,
        )
    };

    // ==================== 1. MINIMAL TOP-LEFT TELEMETRY PILL ====================
    egui::Area::new(egui::Id::new("top_telemetry_pill"))
        .fixed_pos(Pos2::new(18.0, 16.0))
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(8, 12, 22, 165))
                .stroke(Stroke::new(
                    1.0_f32,
                    Color32::from_rgba_unmultiplied(95, 145, 195, 75),
                ))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(egui::Margin::symmetric(12, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("PRISMATON")
                                .size(12.5)
                                .strong()
                                .color(Color32::from_rgb(95, 220, 250))
                                .monospace(),
                        );
                        ui.label(
                            RichText::new(format!(
                                "· {:.1} kHz · {}-Band · {:.0} BPM · {:.0} FPS",
                                metrics.sample_rate / 1000.0,
                                metrics.active_bands,
                                metrics.estimated_bpm,
                                fps
                            ))
                            .size(12.0)
                            .color(Color32::from_rgba_unmultiplied(195, 210, 228, 210))
                            .monospace(),
                        );
                        if let Some(toast) = &hud.status_toast {
                            ui.separator();
                            ui.label(
                                RichText::new(toast)
                                    .size(11.5)
                                    .color(Color32::from_rgb(255, 200, 95)),
                            );
                        }
                    });
                });
        });

    // ==================== 2. FLOATING BOTTOM GLASS PLAYER DOCK ====================
    let is_streaming = streaming.loopback_active;
    let dock_w = (screen.width() - 48.0).clamp(680.0, 1140.0);
    egui::Area::new(egui::Id::new("floating_player_dock"))
        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -18.0))
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(8, 13, 24, 198))
                .stroke(Stroke::new(
                    1.0_f32,
                    Color32::from_rgba_unmultiplied(110, 155, 205, 85),
                ))
                .corner_radius(CornerRadius::same(12))
                .inner_margin(egui::Margin::symmetric(16, 10))
                .show(ui, |ui| {
                    ui.set_width(dock_w);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;

                        // Streaming vs Local mode toggle
                        let mode_label = if is_streaming { "流媒体" } else { "本地" };
                        if ui
                            .selectable_label(is_streaming, RichText::new(mode_label).size(12.5))
                            .on_hover_text("切换 PipeWire 系统流媒体监听 / 本地音频文件模式")
                            .clicked()
                        {
                            if is_streaming {
                                streaming.disable_loopback();
                                hud.status_toast = Some("已切换至本地文件模式".to_string());
                            } else {
                                audio.lock_control().playing = false;
                                match streaming.enable_loopback() {
                                    Ok(msg) => {
                                        scene.config.palette = ColorPalette::CoverAuto;
                                        hud.status_toast = Some(msg);
                                    }
                                    Err(e) => hud.status_toast = Some(format!("监听失败: {e}")),
                                }
                            }
                        }

                        // Album cover thumbnail when streaming
                        if is_streaming {
                            if let Some(ref tex) = hud.cover_texture {
                                ui.add(
                                    egui::Image::new(tex)
                                        .fit_to_exact_size(Vec2::splat(38.0))
                                        .corner_radius(CornerRadius::same(6)),
                                );
                            }
                        }

                        // Transport cluster (controls MPRIS player in Streaming mode, or local AudioEngine)
                        let active_playing = if is_streaming {
                            stream_snap.track.as_ref().map(|t| t.is_playing).unwrap_or(false)
                        } else {
                            playing
                        };
                        if ui
                            .button(RichText::new(if active_playing { "⏸" } else { "▶" }).size(15.0))
                            .on_hover_text("播放 / 暂停 (Space)")
                            .clicked()
                        {
                            if is_streaming {
                                streaming.send_command(MprisCommand::PlayPause);
                            } else {
                                audio.lock_control().playing = !playing;
                            }
                        }
                        if ui
                            .button(RichText::new("⏮").size(14.0))
                            .on_hover_text("上一首 (A)")
                            .clicked()
                        {
                            if is_streaming {
                                streaming.send_command(MprisCommand::Previous);
                            } else {
                                switch_track(audio, -1);
                            }
                        }
                        if ui
                            .button(RichText::new("⏭").size(14.0))
                            .on_hover_text("下一首 (D)")
                            .clicked()
                        {
                            if is_streaming {
                                streaming.send_command(MprisCommand::Next);
                            } else {
                                switch_track(audio, 1);
                            }
                        }

                        if !is_streaming {
                            let loop_icon = match loop_mode {
                                LoopMode::NoneLoop => "➡",
                                LoopMode::SingleLoop => "🔂",
                                LoopMode::AllLoop => "🔁",
                            };
                            if ui
                                .button(RichText::new(loop_icon).size(14.0))
                                .on_hover_text(format!("循环模式: {} (R)", loop_mode.label()))
                                .clicked()
                            {
                                let mut ctrl = audio.lock_control();
                                ctrl.loop_mode = ctrl.loop_mode.next();
                            }
                        }

                        if ui
                            .button(RichText::new("打开音频").size(12.5))
                            .on_hover_text("加载本地音乐文件 (L)，或直接拖入窗口")
                            .clicked()
                        {
                            open_files = rfd::FileDialog::new()
                                .add_filter("Audio", &["mp3", "flac", "wav", "ogg", "m4a", "aac"])
                                .pick_files();
                        }

                        ui.separator();

                        // Center: Track title + interactive WaveThumbnail / Streaming progress bar
                        let center_w = (dock_w - 500.0).max(180.0);
                        ui.vertical(|ui| {
                            ui.set_width(center_w);
                            ui.horizontal(|ui| {
                                let title = if is_streaming {
                                    if let Some(ref tr) = stream_snap.track {
                                        if tr.artist.is_empty() {
                                            format!("{}  [{}]", tr.title, tr.player_name)
                                        } else {
                                            format!("{} — {}  [{}]", tr.title, tr.artist, tr.player_name)
                                        }
                                    } else {
                                        format!("系统音频监听中 · 等待 MPRIS 播放器 ({})", streaming.loopback_status)
                                    }
                                } else {
                                    playlist_titles
                                        .get(current_track)
                                        .cloned()
                                        .unwrap_or_else(|| "拖放音频文件到窗口或点击「打开音频」".to_string())
                                };
                                ui.label(
                                    RichText::new(title)
                                        .size(13.0)
                                        .strong()
                                        .color(Color32::from_rgb(232, 240, 250)),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let time_txt = if is_streaming {
                                            if let Some(ref tr) = stream_snap.track {
                                                let cur = tr.interpolated_position();
                                                let tot = tr.length_sec;
                                                format!(
                                                    "{:02}:{:02} / {:02}:{:02}",
                                                    (cur / 60.0) as u32,
                                                    (cur % 60.0) as u32,
                                                    (tot / 60.0) as u32,
                                                    (tot % 60.0) as u32,
                                                )
                                            } else {
                                                "LIVE".to_string()
                                            }
                                        } else if total_samples > 0 {
                                            let cur = playhead as f32 / track_sr as f32;
                                            let tot = total_samples as f32 / track_sr as f32;
                                            format!(
                                                "{:02}:{:02} / {:02}:{:02}",
                                                (cur / 60.0) as u32,
                                                (cur % 60.0) as u32,
                                                (tot / 60.0) as u32,
                                                (tot % 60.0) as u32,
                                            )
                                        } else {
                                            "00:00 / 00:00".to_string()
                                        };
                                        ui.label(
                                            RichText::new(time_txt)
                                                .size(11.5)
                                                .monospace()
                                                .color(Color32::from_rgb(165, 185, 208)),
                                        );
                                    },
                                );
                            });

                            ui.add_space(3.0);

                            // Crisp WaveThumbnail (local) or Live Spectrum Progress Bar (streaming)
                            let (wave_rect, wave_resp) = ui.allocate_exact_size(
                                Vec2::new(center_w, 26.0),
                                Sense::click_and_drag(),
                            );
                            let painter = ui.painter_at(wave_rect);
                            let progress = if is_streaming {
                                stream_snap
                                    .track
                                    .as_ref()
                                    .filter(|t| t.length_sec > 0.5)
                                    .map(|t| (t.interpolated_position() / t.length_sec) as f32)
                                    .unwrap_or(1.0)
                                    .clamp(0.0, 1.0)
                            } else if total_samples > 0 {
                                (playhead as f32 / total_samples as f32).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };

                            let num_bars = 80usize;
                            let step = wave_rect.width() / num_bars as f32;
                            let bw = (step * 0.58).max(1.5);
                            for b in 0..num_bars {
                                let frac = b as f32 / num_bars as f32;
                                let amp = if is_streaming {
                                    let bi = (frac * metrics.active_bands.max(1) as f32) as usize;
                                    metrics.spectrum[bi.min(metrics.active_bands.saturating_sub(1))]
                                        .clamp(0.08, 1.0)
                                } else if let Some(thumb) = &thumbnail {
                                    let ti = (frac * thumb.bins.len() as f32) as usize;
                                    let (rms, peak) =
                                        thumb.bins[ti.min(thumb.bins.len().saturating_sub(1))];
                                    (0.35 * rms + 0.65 * peak).clamp(0.08, 1.0)
                                } else {
                                    0.12
                                };
                                let x = wave_rect.left() + b as f32 * step;
                                let h = (amp * wave_rect.height() * 0.92).max(2.0);
                                let col = if frac <= progress {
                                    Color32::from_rgb(100, 220, 250)
                                } else {
                                    Color32::from_rgba_unmultiplied(120, 140, 165, 115)
                                };
                                painter.rect_filled(
                                    Rect::from_min_max(
                                        Pos2::new(x, wave_rect.bottom() - h),
                                        Pos2::new(x + bw, wave_rect.bottom()),
                                    ),
                                    0.0,
                                    col,
                                );
                            }

                            if !is_streaming
                                && total_samples > 0
                                && (wave_resp.clicked() || wave_resp.dragged())
                            {
                                if let Some(pos) = wave_resp.interact_pointer_pos() {
                                    let frac = ((pos.x - wave_rect.left()) / wave_rect.width())
                                        .clamp(0.0, 1.0);
                                    let target = (frac * total_samples as f32) as usize;
                                    let mut ctrl = audio.lock_control();
                                    ctrl.pending_seek = Some(target);
                                    ctrl.playhead_sample = target;
                                }
                            }
                        });

                        ui.separator();

                        // Right cluster: Volume (local) + Lyrics / Playlist / DSP toggles
                        if !is_streaming {
                            ui.add(
                                egui::Slider::new(&mut volume, 0.0..=1.2)
                                    .show_value(false)
                                    .text("音量"),
                            );
                            audio.lock_control().volume = volume;
                        } else {
                            ui.toggle_value(&mut hud.show_lyrics, "歌词");
                        }

                        ui.toggle_value(&mut hud.show_playlist, "歌单 [P]");
                        ui.toggle_value(&mut hud.show_inspector, "DSP [M]");
                    });
                });
        });

    // ==================== 3. OPTIONAL LEFT PLAYLIST DRAWER (`[P]`) ====================
    if hud.show_playlist {
        egui::SidePanel::left("playlist_drawer")
            .default_width(280.0)
            .resizable(true)
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(8, 12, 22, 228))
                    .inner_margin(egui::Margin::same(12)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.colored_label(
                        Color32::from_rgb(95, 220, 250),
                        RichText::new("播放列表 / 信号源").strong(),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("✕").clicked() {
                            hud.show_playlist = false;
                        }
                    });
                });
                ui.separator();

                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.label(
                        RichText::new(format!("本地音频 ({})", playlist_titles.len()))
                            .small()
                            .color(Color32::from_rgb(145, 165, 190)),
                    );
                    if playlist_titles.is_empty() {
                        ui.label(
                            RichText::new("点击底部「打开音频」或直接拖放 FLAC / WAV / MP3 文件到窗口")
                                .small()
                                .italics()
                                .color(Color32::from_rgb(115, 130, 150)),
                        );
                    }
                    for (idx, title) in playlist_titles.iter().enumerate() {
                        let sel = !streaming.loopback_active && idx == current_track;
                        if ui.selectable_label(sel, title).clicked() {
                            streaming.disable_loopback();
                            let mut ctrl = audio.lock_control();
                            ctrl.current_track = idx;
                            ctrl.playhead_sample = 0;
                            ctrl.pending_seek = Some(0);
                            ctrl.playing = true;
                            ctrl.track_changed = true;
                        }
                    }
                });
            });
    }

    // ==================== 4. OPTIONAL RIGHT MATH & DSP INSPECTOR (`[M]`) ====================
    if hud.show_inspector {
        egui::SidePanel::right("math_inspector")
            .default_width(345.0)
            .resizable(true)
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(8, 12, 22, 228))
                    .inner_margin(egui::Margin::same(12)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    inspector::draw_math_inspector(ui, hud, audio, scene, metrics);
                });
            });
    }

    if let Some(paths) = open_files {
        for p in paths {
            streaming.disable_loopback();
            match audio.load_file(&p) {
                Ok((title, sr)) => {
                    hud.status_toast =
                        Some(format!("已加载: {title} ({:.1} kHz)", sr as f32 / 1000.0))
                }
                Err(e) => hud.status_toast = Some(format!("加载失败: {e}")),
            }
        }
    }
}

pub fn switch_track(audio: &AudioEngine, delta: i32) {
    let mut ctrl = audio.lock_control();
    if ctrl.playlist.is_empty() {
        return;
    }
    let len = ctrl.playlist.len() as i32;
    let next = (ctrl.current_track as i32 + delta).rem_euclid(len) as usize;
    ctrl.current_track = next;
    ctrl.playhead_sample = 0;
    ctrl.pending_seek = Some(0);
    ctrl.playing = true;
    ctrl.track_changed = true;
}
