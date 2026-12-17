use egui::{Align2, Color32, CornerRadius, FontFamily, Pos2, RichText, Sense, Stroke, Vec2};

use crate::audio::AudioEngine;
use crate::dsp::resonator::{
    band_note_name, compute_band_spec, map_normalized_x, BandRangeMode, CurveMode, FilterTopology,
};
use crate::dsp::{AudioFrameMetrics, NUM_BANDS};
use crate::visual::{
    CameraSequencePace, ColorPalette, DockPosition, OutputColorMode, SmoothingModel, VisualConfig,
    VisualLayout, VisualizerScene, WavePhysicsMode,
};

use super::{HudState, SettingsPage};

pub fn draw_math_inspector(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    audio: &AudioEngine,
    scene: &mut VisualizerScene,
    metrics: &AudioFrameMetrics,
    accent: Color32,
) {
    let active_bands = metrics.active_bands.max(12);
    let max_band_idx = active_bands - 1;
    if hud.inspected_band > max_band_idx {
        hud.inspected_band = max_band_idx;
    }

    let avail_w = ui.available_width();
    ui.spacing_mut().slider_width = (avail_w * 0.36).clamp(76.0, 126.0);
    ui.spacing_mut().combo_width = (avail_w * 0.62).clamp(132.0, 196.0);
    ui.spacing_mut().item_spacing.y = 7.0;

    // High-contrast secondary text tuned for WCAG AA / APCA Lc >= 65 over smoked dark glass
    let muted_col = Color32::from_rgb(202, 212, 230);

    match hud.settings_page {
        SettingsPage::Root => {
            ui.spacing_mut().item_spacing.y = 8.0;

            let entries: &[(SettingsPage, &str, &str)] = &[
                (
                    SettingsPage::ColorOptics,
                    "色彩与光学",
                    "HDR 输出 · 封面配色 · 亮度与辉光",
                ),
                (
                    SettingsPage::WavePhysics,
                    "波浪物理",
                    "点阵布局 · 弹性波 · 衰减与波速",
                ),
                (
                    SettingsPage::CameraLyrics,
                    "镜头与歌词",
                    "运镜导演 · 光柱倒影 · 逐字与偏移",
                ),
                (
                    SettingsPage::Appearance,
                    "毛玻璃与外观",
                    "UI 缩放 · 模糊半径 · 天幕氛围",
                ),
                (
                    SettingsPage::DspEngine,
                    "DSP 数学引擎",
                    "谐振拓扑 · 映射曲线 · 频段观测",
                ),
                (
                    SettingsPage::AudioSync,
                    "声路延迟与校准",
                    "蓝牙音画同步 · 听音点按校准 · 设备记忆",
                ),
            ];

            for &(page, title, subtitle) in entries {
                if draw_category_card(ui, page, title, subtitle, accent).clicked() {
                    hud.settings_page = page;
                }
            }

            #[cfg(target_os = "android")]
            {
                ui.add_space(6.0);
                ui.label(
                    RichText::new("ANDROID 系统与隐私")
                        .size(10.0)
                        .strong()
                        .color(Color32::from_rgba_unmultiplied(168, 182, 208, 175)),
                );
                if draw_category_card(
                    ui,
                    SettingsPage::AndroidPrivacy,
                    "权限与音频采集策略",
                    "通知同步 · 采集模式 · 系统隐私限制",
                    accent,
                )
                .clicked()
                {
                    hud.settings_page = SettingsPage::AndroidPrivacy;
                }
            }

            ui.add_space(12.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if soft_pill_btn(ui, "恢复默认视觉").clicked() {
                    let keep_palette = scene.config.palette;
                    let keep_hdr = scene.config.output_color;
                    let keep_scale = scene.config.ui_scale;
                    scene.config = VisualConfig {
                        palette: keep_palette,
                        output_color: keep_hdr,
                        ui_scale: keep_scale,
                        ..Default::default()
                    };
                }
                if soft_pill_btn(ui, "重置相机").clicked() {
                    scene.reset_camera();
                }
            });
        }

        SettingsPage::AudioSync => {
            if draw_subpage_header(ui, "声路延迟与校准", accent) {
                audio.stop_calibration_metronome();
                hud.cal_taps_ms.clear();
                hud.cal_last_sample_ms = None;
                hud.settings_page = SettingsPage::Root;
            }
            ui.add_space(4.0);
            draw_audio_sync_page(ui, hud, audio, scene, accent, muted_col);
        }

        #[cfg(target_os = "android")]
        SettingsPage::AndroidPrivacy => {
            if draw_subpage_header(ui, "权限与音频采集策略", accent) {
                hud.settings_page = SettingsPage::Root;
            }
            ui.add_space(4.0);
            draw_android_privacy_page(ui, accent, muted_col);
        }

        SettingsPage::ColorOptics => {
            if draw_subpage_header(ui, "色彩与光学", accent) {
                hud.settings_page = SettingsPage::Root;
            }
            ui.add_space(4.0);

            labeled_row(ui, "输出色彩空间");
            egui::ComboBox::from_id_salt("cb_output_color")
                .selected_text(scene.config.output_color.label())
                .show_ui(ui, |ui| {
                    for m in [OutputColorMode::SdrRec709, OutputColorMode::HdrBt2020Pq] {
                        ui.selectable_value(&mut scene.config.output_color, m, m.label());
                    }
                });

            labeled_row(ui, "配色方案");
            egui::ComboBox::from_id_salt("cb_palette")
                .selected_text(scene.config.palette.label())
                .show_ui(ui, |ui| {
                    for p in [
                        ColorPalette::CoverAuto,
                        ColorPalette::Ac8Official,
                        ColorPalette::StrangerealCyan,
                        ColorPalette::RazgrizCrimson,
                        ColorPalette::SolSquadronGold,
                        ColorPalette::PitchClassSpectral,
                    ] {
                        ui.selectable_value(&mut scene.config.palette, p, p.label());
                    }
                });

            ui.add_space(4.0);
            ui.add(
                egui::Slider::new(&mut scene.config.brightness_gain, 0.5..=3.5)
                    .fixed_decimals(2)
                    .text("亮度增益"),
            );
            ui.add(
                egui::Slider::new(&mut scene.config.chroma_compensation, 0.8..=1.8)
                    .fixed_decimals(2)
                    .text("色彩补偿"),
            );
            ui.add(
                egui::Slider::new(&mut scene.config.bloom_intensity, 0.0..=2.5)
                    .fixed_decimals(2)
                    .text("基础 Bloom"),
            );
            ui.checkbox(&mut scene.config.loudness_reactive_bloom, "瞬时响度驱动 Bloom");
            if scene.config.loudness_reactive_bloom {
                ui.add(
                    egui::Slider::new(&mut scene.config.bloom_reactivity, 0.2..=2.2)
                        .fixed_decimals(2)
                        .text("响度灵敏度"),
                );
                ui.label(
                    RichText::new(format!("当前实时 Bloom: {:.2}", scene.effective_bloom()))
                        .size(11.0)
                        .monospace()
                        .color(muted_col),
                );
            }
        }

        SettingsPage::WavePhysics => {
            if draw_subpage_header(ui, "波浪物理", accent) {
                hud.settings_page = SettingsPage::Root;
            }
            ui.add_space(4.0);

            labeled_row(ui, "点阵布局");
            egui::ComboBox::from_id_salt("cb_layout")
                .selected_text(scene.config.layout.label())
                .show_ui(ui, |ui| {
                    for l in [
                        VisualLayout::Ac8HorizonField,
                        VisualLayout::SemitoneHelix,
                        VisualLayout::HorizonRing,
                    ] {
                        ui.selectable_value(&mut scene.config.layout, l, l.label());
                    }
                });

            labeled_row(ui, "波浪物理模型");
            egui::ComboBox::from_id_salt("cb_wave_physics")
                .selected_text(scene.config.wave_physics.label())
                .show_ui(ui, |ui| {
                    for w in [
                        WavePhysicsMode::ContinuousCubicAdvection,
                        WavePhysicsMode::ElasticWavePde,
                    ] {
                        ui.selectable_value(&mut scene.config.wave_physics, w, w.label());
                    }
                });

            labeled_row(ui, "缓动动力学");
            egui::ComboBox::from_id_salt("cb_smoothing")
                .selected_text(scene.config.smoothing.label())
                .show_ui(ui, |ui| {
                    for s in [
                        SmoothingModel::CriticallyDampedSpring,
                        SmoothingModel::AsymmetricExponential,
                    ] {
                        ui.selectable_value(&mut scene.config.smoothing, s, s.label());
                    }
                });

            ui.add_space(4.0);
            ui.add(
                egui::Slider::new(&mut scene.config.height_scale, 4.0..=28.0)
                    .fixed_decimals(1)
                    .text("山脊高度"),
            );
            ui.add(
                egui::Slider::new(&mut scene.config.spatial_decay, 0.6..=6.0)
                    .fixed_decimals(2)
                    .text("空间衰减 α"),
            );
            ui.add(
                egui::Slider::new(&mut scene.config.attack_tau, 0.005..=0.080)
                    .fixed_decimals(4)
                    .text("上升时间 τ_a"),
            );
            ui.add(
                egui::Slider::new(&mut scene.config.decay_tau, 0.010..=0.250)
                    .fixed_decimals(3)
                    .text("衰减时间 τ_d"),
            );
            ui.add(
                egui::Slider::new(&mut scene.config.wave_speed, 0.5..=4.0)
                    .fixed_decimals(2)
                    .text("基准波速"),
            );
            ui.checkbox(&mut scene.config.auto_bpm_wave_speed, "BPM 自动联动波速");
            ui.label(
                RichText::new(format!(
                    "实际波速 {:.2}x  ·  实时 {:.0} BPM",
                    scene.effective_wave_speed(),
                    metrics.estimated_bpm
                ))
                .size(11.0)
                .monospace()
                .color(muted_col),
            );
        }

        SettingsPage::CameraLyrics => {
            if draw_subpage_header(ui, "镜头与歌词", accent) {
                hud.settings_page = SettingsPage::Root;
            }
            ui.add_space(4.0);

            labeled_row(ui, "运镜节奏");
            egui::ComboBox::from_id_salt("cb_camera_pace")
                .selected_text(scene.config.camera_pace.label())
                .show_ui(ui, |ui| {
                    for p in [
                        CameraSequencePace::Ac8Default,
                        CameraSequencePace::Short,
                        CameraSequencePace::Middle,
                        CameraSequencePace::Long,
                    ] {
                        ui.selectable_value(&mut scene.config.camera_pace, p, p.label());
                    }
                });

            let pause_tag = if scene.director.is_paused_by_silence {
                " [静音暂停]"
            } else {
                ""
            };
            let lyric_tag = if scene.director.lyric_sync_active {
                " · 断句同步"
            } else {
                ""
            };
            ui.label(
                RichText::new(format!(
                    "机位: {} · FOV {:.0}°{}\n情绪: {}{} · 风格: {}",
                    scene.director.current_shot.label(),
                    scene.director.fov_deg,
                    pause_tag,
                    scene.director.emotion.label(),
                    lyric_tag,
                    scene.director.cover_mood.style_label()
                ))
                .size(11.5)
                .color(muted_col),
            );

            ui.add_space(4.0);
            ui.checkbox(&mut scene.config.show_ridge_filaments, "地平线垂直光柱");
            ui.checkbox(&mut scene.config.show_floor_reflections, "地板镜面微倒影");
            ui.checkbox(&mut scene.config.verbatim_lyrics, "逐字歌词扫光 (含人声拟合)");
            ui.checkbox(&mut scene.config.show_translation, "显示歌词翻译");
            ui.horizontal(|ui| {
                ui.add(
                    egui::Slider::new(&mut scene.config.lyric_offset_sec, -5.0..=5.0)
                        .fixed_decimals(2)
                        .suffix(" s")
                        .text("歌词偏移"),
                );
                if scene.config.lyric_offset_sec.abs() > 0.005 && ui.small_button("归零").clicked() {
                    scene.config.lyric_offset_sec = 0.0;
                }
            });

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if ui.button("切下一镜 (N)").clicked() {
                    scene.next_camera_shot();
                }
                if ui.button("重置相机 (C)").clicked() {
                    scene.reset_camera();
                }
            });
        }

        SettingsPage::Appearance => {
            if draw_subpage_header(ui, "毛玻璃与外观", accent) {
                hud.settings_page = SettingsPage::Root;
            }
            ui.add_space(4.0);

            labeled_row(ui, "悬浮播控位置");
            egui::ComboBox::from_id_salt("cb_dock_position")
                .selected_text(scene.config.dock_position.label())
                .show_ui(ui, |ui| {
                    for pos in [
                        DockPosition::BottomCenter,
                        DockPosition::BottomRaised,
                        DockPosition::TopCenter,
                        DockPosition::BottomLeft,
                        DockPosition::BottomRight,
                    ] {
                        ui.selectable_value(&mut scene.config.dock_position, pos, pos.label());
                    }
                });
            ui.add_space(4.0);

            // Commit-on-release UI scale slider with live typography preview!
            let cur_scale = scene.config.ui_scale;
            let mut draft_scale = hud.pending_ui_scale.unwrap_or(cur_scale);
            let scale_resp = ui.add(
                egui::Slider::new(&mut draft_scale, 0.85..=1.60)
                    .fixed_decimals(2)
                    .suffix("x")
                    .text("UI 与字体缩放"),
            );
            if scale_resp.dragged() {
                hud.pending_ui_scale = Some(draft_scale);
            } else if scale_resp.drag_stopped() {
                scene.config.ui_scale = draft_scale;
                hud.pending_ui_scale = None;
            } else if scale_resp.changed() {
                // Direct click or keyboard entry commits immediately
                scene.config.ui_scale = draft_scale;
                hud.pending_ui_scale = None;
            }

            if let Some(preview_s) = hud.pending_ui_scale {
                let ratio = (preview_s / cur_scale.max(0.5)).clamp(0.55, 1.85);
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(255, 255, 255, 12))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(egui::Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!("松手后应用 {:.2}x 缩放预览", preview_s))
                                .size((13.0 * ratio).clamp(9.0, 22.0))
                                .strong()
                                .color(Color32::from_rgb(246, 250, 255)),
                        );
                        ui.label(
                            RichText::new("Aa Bb 歌词与界面清晰度预览 · 192.0 kHz")
                                .size((11.0 * ratio).clamp(8.0, 18.0))
                                .color(muted_col),
                        );
                    });
            }

            ui.add_space(4.0);
            ui.add(
                egui::Slider::new(&mut scene.config.glass_blur_radius, 0.5..=4.5)
                    .fixed_decimals(2)
                    .text("毛玻璃模糊半径"),
            );
            ui.add(
                egui::Slider::new(&mut scene.config.glass_opacity, 0.40..=0.99)
                    .fixed_decimals(2)
                    .text("毛玻璃遮罩浓度"),
            );
            ui.add(
                egui::Slider::new(&mut scene.config.glass_frost_gain, 0.0..=0.80)
                    .fixed_decimals(2)
                    .text("毛玻璃透光强度"),
            );
            ui.add(
                egui::Slider::new(&mut scene.config.glass_border_alpha, 0.0..=0.30)
                    .fixed_decimals(2)
                    .text("毛玻璃边框亮度"),
            );
            ui.add(
                egui::Slider::new(&mut scene.config.sky_wash_gain, 0.0..=0.16)
                    .fixed_decimals(3)
                    .text("天幕氛围亮度"),
            );
            ui.add(
                egui::Slider::new(&mut scene.config.ui_hdr_gain, 0.8..=2.4)
                    .fixed_decimals(2)
                    .text("HDR UI 亮度"),
            );
        }

        SettingsPage::DspEngine => {
            if draw_subpage_header(ui, "DSP 数学引擎", accent) {
                hud.settings_page = SettingsPage::Root;
            }
            ui.add_space(4.0);

            let mut cfg = audio.lock_control().dsp_config;

            labeled_row(ui, "频段范围");
            egui::ComboBox::from_id_salt("cb_range_mode")
                .selected_text(cfg.range_mode.label())
                .show_ui(ui, |ui| {
                    for r in [BandRangeMode::Canonical127, BandRangeMode::FullNyquist] {
                        ui.selectable_value(&mut cfg.range_mode, r, r.label());
                    }
                });

            labeled_row(ui, "谐振器拓扑");
            egui::ComboBox::from_id_salt("cb_topology")
                .selected_text(cfg.topology.label())
                .show_ui(ui, |ui| {
                    for t in [
                        FilterTopology::Ac8TwoPole,
                        FilterTopology::BiquadConstantPeak,
                        FilterTopology::ComplexAnalytic,
                    ] {
                        ui.selectable_value(&mut cfg.topology, t, t.label());
                    }
                });

            labeled_row(ui, "非线性映射");
            egui::ComboBox::from_id_salt("cb_curve_mode")
                .selected_text(cfg.curve_mode.label())
                .show_ui(ui, |ui| {
                    for c in [CurveMode::Ac8Exact, CurveMode::SmoothC1] {
                        ui.selectable_value(&mut cfg.curve_mode, c, c.label());
                    }
                });

            ui.add(
                egui::Slider::new(&mut cfg.offset_db, -12.0..=36.0)
                    .fixed_decimals(1)
                    .text("offset_dB"),
            );
            ui.add(
                egui::Slider::new(&mut cfg.q_factor, 4.0..=48.0)
                    .fixed_decimals(1)
                    .text("品质因数 Q"),
            );

            audio.lock_control().dsp_config = cfg;

            ui.add_space(6.0);
            ui.label(
                RichText::new("dB → x → f(x)  [x≥0.6: 2x-1 | x<0.6: 4.287x⁷]")
                    .size(10.5)
                    .color(muted_col),
            );
            draw_transfer_curve_plot(ui, cfg.curve_mode, cfg.offset_db, metrics, hud.inspected_band);

            ui.add_space(6.0);
            let spec = compute_band_spec(
                hud.inspected_band,
                metrics.sample_rate,
                cfg.q_factor,
                cfg.topology,
            );
            let band_tag = if hud.inspected_band >= NUM_BANDS {
                " [超声]"
            } else {
                ""
            };
            let inspect_label = format!("频段 {}{}", band_note_name(hud.inspected_band), band_tag);
            ui.add(egui::Slider::new(&mut hud.inspected_band, 0..=max_band_idx).text(inspect_label));
            ui.label(
                RichText::new(format!(
                    "f={:.2} Hz | T={:.2} smp | span={}\nc0={:.5}  c1={:.5}  c2={:.5}\n{:.1} dB → {:.3}",
                    spec.freq_hz,
                    spec.period_samples,
                    spec.span,
                    spec.c0,
                    spec.c1,
                    spec.c2,
                    metrics.spectrum_db[hud.inspected_band],
                    metrics.spectrum[hud.inspected_band]
                ))
                .size(10.5)
                .monospace()
                .color(muted_col),
            );
        }
    }
}

fn labeled_row(ui: &mut egui::Ui, text: &str) {
    ui.label(
        RichText::new(text)
            .size(11.5)
            .color(Color32::from_rgb(196, 206, 226)),
    );
}

fn soft_pill_btn(ui: &mut egui::Ui, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .size(12.0)
                .color(Color32::from_rgb(236, 242, 252)),
        )
        .fill(Color32::from_rgba_unmultiplied(255, 255, 255, 14))
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(14)),
    )
}

fn draw_subpage_header(ui: &mut egui::Ui, title: &str, accent: Color32) -> bool {
    let mut back = false;
    ui.horizontal(|ui| {
        if soft_pill_btn(ui, "‹ 返回").clicked() {
            back = true;
        }
        ui.add_space(8.0);
        ui.label(
            RichText::new(title)
                .size(15.0)
                .strong()
                .color(Color32::from_rgb(
                    (accent.r() as f32 * 0.25 + 255.0 * 0.75) as u8,
                    (accent.g() as f32 * 0.25 + 255.0 * 0.75) as u8,
                    (accent.b() as f32 * 0.25 + 255.0 * 0.75) as u8,
                )),
        );
    });
    back
}

fn draw_category_card(
    ui: &mut egui::Ui,
    page: SettingsPage,
    title: &str,
    subtitle: &str,
    accent: Color32,
) -> egui::Response {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 58.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();

    // Borderless soft-rounded squircle surface (ZERO wireframe strokes!)
    let bg = if hovered {
        Color32::from_rgba_unmultiplied(255, 255, 255, 22)
    } else {
        Color32::from_rgba_unmultiplied(255, 255, 255, 10)
    };
    p.rect_filled(rect, CornerRadius::same(16), bg);

    // Soft circular icon well + crisp pure-vector SF-Symbol-style glyph
    let ic = Pos2::new(rect.left() + 26.0, rect.center().y);
    p.circle_filled(
        ic,
        15.0,
        Color32::from_rgba_unmultiplied(
            accent.r(),
            accent.g(),
            accent.b(),
            if hovered { 42 } else { 24 },
        ),
    );
    let icon_col = Color32::from_rgba_unmultiplied(
        (accent.r() as f32 * 0.55 + 255.0 * 0.45) as u8,
        (accent.g() as f32 * 0.55 + 255.0 * 0.45) as u8,
        (accent.b() as f32 * 0.55 + 255.0 * 0.45) as u8,
        if hovered { 255 } else { 220 },
    );
    let st = Stroke::new(1.45_f32, icon_col);
    match page {
        SettingsPage::ColorOptics => {
            // Luminous sun / optical halo
            p.circle_stroke(ic, 3.6, st);
            for k in 0..8 {
                let ang = (k as f32) * std::f32::consts::FRAC_PI_4;
                let dir = Vec2::new(ang.cos(), ang.sin());
                p.line_segment([ic + dir * 5.8, ic + dir * 8.0], Stroke::new(1.3_f32, icon_col));
            }
        }
        SettingsPage::WavePhysics => {
            // Smooth 2-crest harmonic wave
            let mut pts = Vec::with_capacity(13);
            for i in 0..=12 {
                let u = i as f32 / 12.0;
                let x = ic.x - 7.5 + u * 15.0;
                let y = ic.y - (u * std::f32::consts::TAU).sin() * 4.2;
                pts.push(Pos2::new(x, y));
            }
            p.add(egui::Shape::line(pts, st));
        }
        SettingsPage::CameraLyrics => {
            // Minimal cinema viewfinder + center focus dot
            let r = egui::Rect::from_center_size(ic, Vec2::new(14.0, 10.5));
            p.rect_stroke(r, CornerRadius::same(3), st, egui::StrokeKind::Middle);
            p.circle_filled(ic, 2.0, icon_col);
        }
        SettingsPage::Appearance => {
            // Overlapping frosted-glass layers
            let back = egui::Rect::from_center_size(ic + Vec2::new(-2.0, -2.0), Vec2::splat(9.5));
            let front = egui::Rect::from_center_size(ic + Vec2::new(2.2, 2.2), Vec2::splat(9.5));
            p.rect_stroke(
                back,
                CornerRadius::same(3),
                Stroke::new(1.25_f32, Color32::from_rgba_unmultiplied(icon_col.r(), icon_col.g(), icon_col.b(), 145)),
                egui::StrokeKind::Middle,
            );
            p.rect_filled(
                front,
                CornerRadius::same(3),
                Color32::from_rgba_unmultiplied(icon_col.r(), icon_col.g(), icon_col.b(), 55),
            );
            p.rect_stroke(front, CornerRadius::same(3), st, egui::StrokeKind::Middle);
        }
        SettingsPage::AudioSync => {
            // Minimal clock / acoustic sync dial
            p.circle_stroke(ic, 6.8, st);
            p.line_segment([ic, Pos2::new(ic.x, ic.y - 4.0)], Stroke::new(1.5_f32, icon_col));
            p.line_segment([ic, Pos2::new(ic.x + 3.4, ic.y + 1.8)], Stroke::new(1.5_f32, icon_col));
            p.circle_filled(ic, 1.3, icon_col);
        }
        #[cfg(target_os = "android")]
        SettingsPage::AndroidPrivacy => {
            // Clean minimal shield outline
            let pts = vec![
                Pos2::new(ic.x, ic.y - 7.5),
                Pos2::new(ic.x + 6.2, ic.y - 4.6),
                Pos2::new(ic.x + 5.6, ic.y + 1.8),
                Pos2::new(ic.x, ic.y + 7.5),
                Pos2::new(ic.x - 5.6, ic.y + 1.8),
                Pos2::new(ic.x - 6.2, ic.y - 4.6),
                Pos2::new(ic.x, ic.y - 7.5),
            ];
            p.add(egui::Shape::line(pts, st));
            p.circle_filled(ic, 1.8, icon_col);
        }
        SettingsPage::DspEngine | SettingsPage::Root => {
            // 4 crisp vertical spectrum equalizer bars
            for (dx, h) in [(-5.4, 6.0), (-1.8, 12.0), (1.8, 8.5), (5.4, 10.5)] {
                p.line_segment(
                    [Pos2::new(ic.x + dx, ic.y + 5.5), Pos2::new(ic.x + dx, ic.y + 5.5 - h)],
                    Stroke::new(1.7_f32, icon_col),
                );
            }
        }
    }

    p.text(
        Pos2::new(rect.left() + 50.0, rect.top() + 20.0),
        Align2::LEFT_CENTER,
        title,
        egui::FontId::new(13.5, FontFamily::Proportional),
        Color32::from_rgb(248, 250, 255),
    );
    p.text(
        Pos2::new(rect.left() + 50.0, rect.bottom() - 17.0),
        Align2::LEFT_CENTER,
        subtitle,
        egui::FontId::new(11.0, FontFamily::Proportional),
        Color32::from_rgb(182, 192, 212),
    );

    // Soft right chevron ›
    let cx = rect.right() - 18.0;
    let cy = rect.center().y;
    let ch_col = Color32::from_rgba_unmultiplied(226, 232, 246, if hovered { 235 } else { 125 });
    p.line_segment([Pos2::new(cx - 3.0, cy - 4.5), Pos2::new(cx + 2.0, cy)], Stroke::new(1.5_f32, ch_col));
    p.line_segment([Pos2::new(cx + 2.0, cy), Pos2::new(cx - 3.0, cy + 4.5)], Stroke::new(1.5_f32, ch_col));

    resp
}

fn draw_transfer_curve_plot(
    ui: &mut egui::Ui,
    mode: CurveMode,
    offset_db: f32,
    metrics: &AudioFrameMetrics,
    inspected_band: usize,
) {
    let desired = Vec2::new(ui.available_width(), 92.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, 12.0, Color32::from_rgba_unmultiplied(255, 255, 255, 10));

    let plot = rect.shrink(8.0);
    let splice_x = plot.left() + 0.6 * plot.width();
    painter.line_segment(
        [Pos2::new(splice_x, plot.top()), Pos2::new(splice_x, plot.bottom())],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 190, 70, 110)),
    );

    let steps = 80;
    let mut pts = Vec::with_capacity(steps + 1);
    for s in 0..=steps {
        let x = s as f32 / steps as f32;
        let y = map_normalized_x(x, mode);
        pts.push(Pos2::new(
            plot.left() + x * plot.width(),
            plot.bottom() - y * plot.height(),
        ));
    }
    painter.add(egui::Shape::line(
        pts,
        Stroke::new(2.0_f32, Color32::from_rgb(85, 228, 250)),
    ));

    let db = metrics.spectrum_db[inspected_band];
    let x_cur = ((db + offset_db - 6.0) * 0.01 + 1.0).clamp(0.0, 1.0);
    let y_cur = map_normalized_x(x_cur, mode);
    let dot = Pos2::new(
        plot.left() + x_cur * plot.width(),
        plot.bottom() - y_cur * plot.height(),
    );
    painter.circle_filled(dot, 4.5, Color32::from_rgb(255, 195, 65));
}

#[cfg(target_os = "android")]
fn draw_android_privacy_page(ui: &mut egui::Ui, accent: Color32, muted_col: Color32) {
    use crate::android_bridge::{self, AndroidCaptureMode};

    let card_frame = || {
        egui::Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(255, 255, 255, 12))
            .stroke(Stroke::new(
                0.75_f32,
                Color32::from_rgba_unmultiplied(255, 255, 255, 24),
            ))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(egui::Margin::symmetric(12, 10))
    };

    let draw_perm_row = |ui: &mut egui::Ui,
                         title: &str,
                         desc: &str,
                         granted: bool,
                         action_label: &str,
                         on_click: &dyn Fn()| {
        card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(title)
                                .size(12.5)
                                .strong()
                                .color(Color32::from_rgb(246, 249, 255)),
                        );
                        let (badge_txt, badge_bg, badge_fg) = if granted {
                            (
                                "已授权",
                                Color32::from_rgba_unmultiplied(64, 210, 130, 42),
                                Color32::from_rgb(138, 240, 182),
                            )
                        } else {
                            (
                                "未授权",
                                Color32::from_rgba_unmultiplied(255, 186, 72, 42),
                                Color32::from_rgb(255, 212, 132),
                            )
                        };
                        egui::Frame::NONE
                            .fill(badge_bg)
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.label(RichText::new(badge_txt).size(10.0).color(badge_fg));
                            });
                    });
                    ui.add_space(2.0);
                    ui.add(
                        egui::Label::new(RichText::new(desc).size(10.8).color(muted_col)).wrap(),
                    );
                });
            });
            if !granted {
                ui.add_space(6.0);
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(action_label)
                                .size(11.0)
                                .strong()
                                .color(Color32::from_rgb(14, 16, 24)),
                        )
                        .fill(Color32::from_rgba_unmultiplied(240, 245, 255, 232))
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(11)),
                    )
                    .clicked()
                {
                    on_click();
                }
            }
        });
    };

    // --- Section 1: System Permissions ---
    ui.label(
        RichText::new("一 · 系统权限")
            .size(11.0)
            .strong()
            .color(accent),
    );
    ui.add_space(2.0);

    draw_perm_row(
        ui,
        "通知使用权",
        "同步其他音乐 App 的歌名、封面与进度，开启一次永久生效。",
        android_bridge::is_notification_listener_enabled(),
        "前往开启",
        &android_bridge::request_notification_listener_permission,
    );
    ui.add_space(6.0);

    draw_perm_row(
        ui,
        "音频分析权限",
        "用于实时驱动 3D 光海，仅首次弹窗确认。",
        android_bridge::is_record_audio_granted(),
        "授予权限",
        &android_bridge::request_record_audio_permission,
    );
    ui.add_space(6.0);

    draw_perm_row(
        ui,
        "本机音频读取",
        "一键扫描手机本地无损与 MP3 曲库，免去手动找文件夹。",
        android_bridge::is_read_audio_granted(),
        "授权并扫描",
        &android_bridge::request_scan_local_music,
    );

    ui.add_space(12.0);

    // --- Section 2: Audio Capture Mode ---
    ui.label(
        RichText::new("二 · 音频采集模式")
            .size(11.0)
            .strong()
            .color(accent),
    );
    ui.add_space(2.0);

    let cur_mode = android_bridge::capture_mode();
    let modes: &[(AndroidCaptureMode, &str, &[&str], &str)] = &[
        (
            AndroidCaptureMode::GlobalMix,
            "全局混音",
            &["推荐", "免弹窗"],
            "外放与有线耳机即开即用，部分蓝牙设备可能无信号。",
        ),
        (
            AndroidCaptureMode::Microphone,
            "麦克风拾音",
            &["免弹窗", "外放桌搭"],
            "采集环境声，不受蓝牙或音乐 App 限制，适合音箱外放。",
        ),
        (
            AndroidCaptureMode::PlaybackCapture,
            "高精度内录",
            &["支持蓝牙", "每次确认"],
            "48 kHz 立体声直采；按系统规定每次需确认，少数 App 会屏蔽。",
        ),
    ];

    for &(mode, title, tags, desc) in modes {
        let selected = cur_mode == mode;
        let fill = if selected {
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 34)
        } else {
            Color32::from_rgba_unmultiplied(255, 255, 255, 10)
        };
        let stroke = if selected {
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 150))
        } else {
            Stroke::new(0.75_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 20))
        };
        let resp = egui::Frame::NONE
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(14))
            .inner_margin(egui::Margin::symmetric(12, 9))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    let dot = if selected { "● " } else { "○ " };
                    ui.label(
                        RichText::new(format!("{dot}{title}"))
                            .size(12.0)
                            .strong()
                            .color(if selected {
                                Color32::from_rgb(250, 252, 255)
                            } else {
                                Color32::from_rgb(228, 234, 248)
                            }),
                    );
                    for tag in tags {
                        egui::Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(255, 255, 255, 22))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(egui::Margin::symmetric(5, 1))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(*tag)
                                        .size(9.5)
                                        .color(Color32::from_rgb(226, 234, 248)),
                                );
                            });
                    }
                });
                ui.add_space(3.0);
                ui.add(egui::Label::new(RichText::new(desc).size(10.8).color(muted_col)).wrap());
            })
            .response
            .interact(Sense::click());
        if resp.clicked() && !selected {
            android_bridge::set_capture_mode(mode);
        }
        ui.add_space(6.0);
    }

    ui.add_space(8.0);

    // --- Section 3: Quick Troubleshooting ---
    ui.label(
        RichText::new("三 · 常见问题指引")
            .size(11.0)
            .strong()
            .color(accent),
    );
    ui.add_space(2.0);

    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        let notes = "• 蓝牙无波动：切至「高精度内录」或「麦克风拾音」。\n\
                     • 内录无声：部分音乐 App 禁止系统内录，可播放本地文件替代。\n\
                     • 蓝牙音画不同步：前往「声路延迟与校准」做一次听音校准。";
        ui.add(egui::Label::new(RichText::new(notes).size(10.8).color(muted_col)).wrap());
    });

    ui.add_space(8.0);
    if soft_pill_btn(ui, "打开系统应用设置").clicked() {
        android_bridge::open_app_system_settings();
    }
}

fn format_device_label(raw: &str) -> String {
    if let Some(bt_name) = raw.strip_prefix("bluetooth:") {
        format!("蓝牙 · {bt_name}")
    } else {
        match raw {
            "bluetooth" => "蓝牙音频".to_string(),
            "wired" => "有线耳机".to_string(),
            "usb" => "USB 音频设备".to_string(),
            "speaker" => "本机扬声器".to_string(),
            _ => "默认输出设备".to_string(),
        }
    }
}

/// Interactive Tap-to-Sync Bluetooth / audio-path latency calibration & fine-tuning subpage.
fn draw_audio_sync_page(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    audio: &AudioEngine,
    scene: &mut VisualizerScene,
    accent: Color32,
    muted_col: Color32,
) {
    let card_frame = || {
        egui::Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(255, 255, 255, 12))
            .stroke(Stroke::new(
                0.75_f32,
                Color32::from_rgba_unmultiplied(255, 255, 255, 24),
            ))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(egui::Margin::symmetric(12, 10))
    };

    // 1. Active output device & current delay
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("当前输出")
                    .size(11.5)
                    .color(muted_col),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format_device_label(&hud.active_audio_device))
                        .size(12.0)
                        .strong()
                        .color(Color32::from_rgb(246, 250, 255)),
                );
            });
        });
        ui.add_space(4.0);
        ui.add(
            egui::Label::new(
                RichText::new("视觉光海与歌词会整体延后对应毫秒数，以对齐蓝牙耳机入耳时刻，并按设备自动记忆。")
                    .size(10.8)
                    .color(muted_col),
            )
            .wrap(),
        );
    });

    ui.add_space(10.0);

    // 2. Tap-to-Sync Interactive Calibration (Option B)
    ui.label(
        RichText::new("一 · 听音点按校准（推荐）")
            .size(11.0)
            .strong()
            .color(accent),
    );
    ui.add_space(2.0);

    let (cal_active, last_tick, tick_count) = audio.calibration_tick_info();
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        if !cal_active {
            ui.add(
                egui::Label::new(
                    RichText::new("播放 120 BPM 滴答节拍，跟着耳机里听到的声音轻点 8 下即可自动测算延迟。")
                        .size(10.8)
                        .color(muted_col),
                )
                .wrap(),
            );
            ui.add_space(8.0);
            if ui
                .add_sized(
                    Vec2::new(ui.available_width(), 38.0),
                    egui::Button::new(
                        RichText::new("开始听音校准")
                            .size(12.5)
                            .strong()
                            .color(Color32::from_rgb(14, 16, 24)),
                    )
                    .fill(Color32::from_rgba_unmultiplied(242, 246, 255, 242))
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(14)),
                )
                .clicked()
            {
                hud.cal_taps_ms.clear();
                hud.cal_last_recorded_tick = 0;
                hud.cal_last_sample_ms = None;
                audio.start_calibration_metronome();
            }
        } else {
            const TARGET_TAPS: usize = 8;
            let count = hud.cal_taps_ms.len();
            let pulse = last_tick
                .map(|t| (1.0 - (t.elapsed().as_secs_f32() / 0.14)).clamp(0.0, 1.0))
                .unwrap_or(0.0);

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("进度：{count} / {TARGET_TAPS}"))
                        .size(12.0)
                        .strong()
                        .color(Color32::from_rgb(246, 250, 255)),
                );
                if let Some(last_ms) = hud.cal_last_sample_ms {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("本次 {last_ms:.0} ms"))
                                .size(11.0)
                                .color(accent),
                        );
                    });
                }
            });
            ui.add_space(6.0);

            // Large accessible 56pt touch target for accurate rhythmic tapping
            let tap_fill = Color32::from_rgba_unmultiplied(
                accent.r(),
                accent.g(),
                accent.b(),
                (52.0 + pulse * 68.0) as u8,
            );
            let tap_btn = ui.add_sized(
                Vec2::new(ui.available_width(), 56.0),
                egui::Button::new(
                    RichText::new("听到滴答声时轻点此处")
                        .size(13.5)
                        .strong()
                        .color(Color32::from_rgb(252, 254, 255)),
                )
                .fill(tap_fill)
                .stroke(Stroke::new(1.2_f32, accent))
                .corner_radius(CornerRadius::same(16)),
            );

            if tap_btn.clicked() {
                if let Some(tick_t) = last_tick {
                    if tick_count != hud.cal_last_recorded_tick {
                        hud.cal_last_recorded_tick = tick_count;
                        let raw_ms = tick_t.elapsed().as_secs_f32() * 1000.0;
                        // Ignore extreme accidental double-taps (< 5 ms) or missed-beat tail (> 460 ms)
                        if (5.0..=460.0).contains(&raw_ms) {
                            // Compensate ~20 ms typical touch-reaction overhead for tighter ear lock
                            let est_ms = (raw_ms - 20.0).clamp(0.0, 450.0);
                            hud.cal_taps_ms.push(est_ms);
                            hud.cal_last_sample_ms = Some(est_ms);

                            if hud.cal_taps_ms.len() >= TARGET_TAPS {
                                let mut sorted = hud.cal_taps_ms.clone();
                                sorted.sort_by(|a, b| a.total_cmp(b));
                                // Trim lowest 1 and highest 1 outliers, take median of middle 6
                                let mid = &sorted[1..sorted.len() - 1];
                                let median = 0.5 * (mid[mid.len() / 2 - 1] + mid[mid.len() / 2]);
                                let rounded = (median / 5.0).round() * 5.0;
                                scene.config.audio_sync_delay_ms = rounded.clamp(0.0, 500.0);
                                audio.stop_calibration_metronome();
                                hud.status_toast =
                                    Some(format!("校准完成：声路延迟已设为 {:.0} ms", rounded));
                                hud.cal_taps_ms.clear();
                            }
                        }
                    }
                }
            }

            ui.add_space(6.0);
            if soft_pill_btn(ui, "停止校准").clicked() {
                audio.stop_calibration_metronome();
                hud.cal_taps_ms.clear();
                hud.cal_last_sample_ms = None;
            }
        }
    });

    ui.add_space(10.0);

    // 3. Fine adjustment (+/-5 ms) & presets
    ui.label(
        RichText::new("二 · 精细微调与预设")
            .size(11.0)
            .strong()
            .color(accent),
    );
    ui.add_space(2.0);

    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.add(
            egui::Slider::new(&mut scene.config.audio_sync_delay_ms, 0.0..=450.0)
                .step_by(1.0)
                .suffix(" ms")
                .text("视觉延后"),
        );
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
            for (label, delta) in [("-10", -10.0_f32), ("-5", -5.0), ("+5", 5.0), ("+10", 10.0)] {
                if soft_pill_btn(ui, &format!("{label} ms")).clicked() {
                    scene.config.audio_sync_delay_ms =
                        (scene.config.audio_sync_delay_ms + delta).clamp(0.0, 450.0);
                }
            }
        });
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
            for (label, val) in [
                ("外放 0ms", 0.0_f32),
                ("低延迟 60ms", 60.0),
                ("蓝牙 200ms", 200.0),
                ("LDAC 280ms", 280.0),
            ] {
                if soft_pill_btn(ui, label).clicked() {
                    scene.config.audio_sync_delay_ms = val;
                }
            }
        });
    });
}
