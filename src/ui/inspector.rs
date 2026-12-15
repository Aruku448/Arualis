use egui::{Color32, Pos2, RichText, Sense, Stroke, Vec2};

use crate::audio::AudioEngine;
use crate::dsp::resonator::{
    band_note_name, compute_band_spec, map_normalized_x, BandRangeMode, CurveMode, FilterTopology,
};
use crate::dsp::{AudioFrameMetrics, NUM_BANDS};
use crate::visual::{
    CameraSequencePace, ColorPalette, OutputColorMode, SmoothingModel, VisualConfig, VisualLayout,
    VisualizerScene, WavePhysicsMode,
};

use super::HudState;

pub fn draw_math_inspector(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    audio: &AudioEngine,
    scene: &mut VisualizerScene,
    metrics: &AudioFrameMetrics,
) {
    let active_bands = metrics.active_bands.max(12);
    let max_band_idx = active_bands - 1;
    if hud.inspected_band > max_band_idx {
        hud.inspected_band = max_band_idx;
    }

    // Top title bar
    ui.horizontal(|ui| {
        ui.colored_label(
            Color32::from_rgb(95, 220, 250),
            RichText::new(format!(
                "PRISMATON 控制面板  ({} 段 @ {:.1} kHz)",
                active_bands,
                metrics.sample_rate / 1000.0
            ))
            .strong(),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("✕").clicked() {
                hud.show_inspector = false;
            }
        });
    });
    ui.add_space(4.0);
    ui.separator();

    // ==================== 1. 色彩与光学 (HDR / 辉光) ====================
    egui::CollapsingHeader::new(
        RichText::new("1. 色彩与光学 (HDR / 辉光)")
            .strong()
            .color(Color32::from_rgb(130, 220, 255)),
    )
    .default_open(true)
    .show(ui, |ui| {
        egui::ComboBox::from_label("输出色彩空间")
            .selected_text(scene.config.output_color.label())
            .show_ui(ui, |ui| {
                for m in [OutputColorMode::SdrRec709, OutputColorMode::HdrBt2020Pq] {
                    ui.selectable_value(&mut scene.config.output_color, m, m.label());
                }
            });

        egui::ComboBox::from_label("配色方案")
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

        ui.add(
            egui::Slider::new(&mut scene.config.brightness_gain, 0.5..=3.5)
                .text("亮度增益 (Exposure)"),
        );
        ui.add(
            egui::Slider::new(&mut scene.config.chroma_compensation, 0.8..=1.8)
                .text("色彩补偿 (Chroma)"),
        );
        ui.add(
            egui::Slider::new(&mut scene.config.bloom_intensity, 0.0..=2.5)
                .text("基础 Bloom 强度"),
        );
        ui.checkbox(&mut scene.config.loudness_reactive_bloom, "瞬时响度驱动 Bloom");
        if scene.config.loudness_reactive_bloom {
            let bloom_label = format!("响度灵敏度 (实时 {:.2})", scene.effective_bloom());
            ui.indent("bloom_react_indent", |ui| {
                ui.add(
                    egui::Slider::new(&mut scene.config.bloom_reactivity, 0.2..=2.2)
                        .text(bloom_label),
                );
            });
        }
    });

    ui.add_space(3.0);

    // ==================== 2. 波浪物理与衰减 (155×77) ====================
    egui::CollapsingHeader::new(
        RichText::new("2. 波浪物理与衰减 (155×77)")
            .strong()
            .color(Color32::from_rgb(130, 220, 255)),
    )
    .default_open(true)
    .show(ui, |ui| {
        egui::ComboBox::from_label("点阵布局")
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

        egui::ComboBox::from_label("波浪物理模型")
            .selected_text(scene.config.wave_physics.label())
            .show_ui(ui, |ui| {
                for w in [
                    WavePhysicsMode::ContinuousCubicAdvection,
                    WavePhysicsMode::ElasticWavePde,
                ] {
                    ui.selectable_value(&mut scene.config.wave_physics, w, w.label());
                }
            });

        egui::ComboBox::from_label("缓动动力学")
            .selected_text(scene.config.smoothing.label())
            .show_ui(ui, |ui| {
                for s in [
                    SmoothingModel::CriticallyDampedSpring,
                    SmoothingModel::AsymmetricExponential,
                ] {
                    ui.selectable_value(&mut scene.config.smoothing, s, s.label());
                }
            });

        ui.add(egui::Slider::new(&mut scene.config.height_scale, 4.0..=28.0).text("山脊高度"));
        ui.add(
            egui::Slider::new(&mut scene.config.spatial_decay, 0.6..=6.0)
                .text("空间衰减 α (纵深)"),
        );
        ui.add(
            egui::Slider::new(&mut scene.config.attack_tau, 0.005..=0.080)
                .text("上升时间 τ_a (s)"),
        );
        ui.add(
            egui::Slider::new(&mut scene.config.decay_tau, 0.010..=0.250)
                .text("衰减时间 τ_d (s)"),
        );
        let speed_label = format!("基准波速 (实际 {:.2}x)", scene.effective_wave_speed());
        ui.add(egui::Slider::new(&mut scene.config.wave_speed, 0.5..=4.0).text(speed_label));
        ui.checkbox(
            &mut scene.config.auto_bpm_wave_speed,
            format!("BPM 自动联动波速 ({:.0} BPM)", metrics.estimated_bpm),
        );
    });

    ui.add_space(3.0);

    // ==================== 3. 场景元素与运镜 ====================
    egui::CollapsingHeader::new(
        RichText::new("3. 场景元素与运镜")
            .strong()
            .color(Color32::from_rgb(130, 220, 255)),
    )
    .default_open(false)
    .show(ui, |ui| {
        egui::ComboBox::from_label("运镜模式")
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
            "  [无音频暂停]"
        } else {
            ""
        };
        let lyric_tag = if scene.director.lyric_sync_active {
            " · 歌词断句同步"
        } else {
            ""
        };
        ui.label(
            RichText::new(format!(
                "当前机位: {}  |  FOV {:.0}°{}\n歌曲情绪: {}{}  |  封面风格: {}",
                scene.director.current_shot.label(),
                scene.director.fov_deg,
                pause_tag,
                scene.director.emotion.label(),
                lyric_tag,
                scene.director.cover_mood.style_label()
            ))
            .small()
            .color(Color32::from_rgb(160, 210, 235)),
        );

        ui.checkbox(&mut scene.config.show_ridge_filaments, "地平线垂直光柱");
        ui.checkbox(&mut scene.config.show_floor_reflections, "地板镜面微倒影");

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui.button("切下一镜 (N)").clicked() {
                scene.next_camera_shot();
            }
            if ui.button("重置相机视角 (C)").clicked() {
                scene.reset_camera();
            }
        });
    });

    ui.add_space(3.0);

    // ==================== 4. Prismaton DSP 数学引擎 ====================
    egui::CollapsingHeader::new(
        RichText::new("4. Prismaton DSP 数学引擎")
            .strong()
            .color(Color32::from_rgb(130, 220, 255)),
    )
    .default_open(false)
    .show(ui, |ui| {
        let mut cfg = audio.lock_control().dsp_config;

        egui::ComboBox::from_label("频段范围")
            .selected_text(cfg.range_mode.label())
            .show_ui(ui, |ui| {
                for r in [BandRangeMode::Canonical127, BandRangeMode::FullNyquist] {
                    ui.selectable_value(&mut cfg.range_mode, r, r.label());
                }
            });

        egui::ComboBox::from_label("谐振器拓扑")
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

        egui::ComboBox::from_label("非线性映射")
            .selected_text(cfg.curve_mode.label())
            .show_ui(ui, |ui| {
                for c in [CurveMode::Ac8Exact, CurveMode::SmoothC1] {
                    ui.selectable_value(&mut cfg.curve_mode, c, c.label());
                }
            });

        ui.add(egui::Slider::new(&mut cfg.offset_db, -12.0..=36.0).text("offset_dB (AC8=12)"));
        ui.add(egui::Slider::new(&mut cfg.q_factor, 4.0..=48.0).text("品质因数 Q"));

        audio.lock_control().dsp_config = cfg;

        ui.add_space(6.0);
        ui.label(
            RichText::new("映射曲线: dB → x → f(x)  [x≥0.6: 2x-1 | x<0.6: 4.287x⁷]")
                .small()
                .color(Color32::from_rgb(175, 200, 220)),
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
        let inspect_label = format!("观测频段 ({}{})", band_note_name(hud.inspected_band), band_tag);
        ui.add(egui::Slider::new(&mut hud.inspected_band, 0..=max_band_idx).text(inspect_label));
        ui.label(
            RichText::new(format!(
                "f={:.2} Hz | T={:.2} smp | span={} | ring={}/64\nc0={:.6}  c1(r²)={:.6}  c2={:.6}\n能量={:.1} dB → 输出={:.3}",
                spec.freq_hz,
                spec.period_samples,
                spec.span,
                spec.updates,
                spec.c0,
                spec.c1,
                spec.c2,
                metrics.spectrum_db[hud.inspected_band],
                metrics.spectrum[hud.inspected_band]
            ))
            .small()
            .monospace()
            .color(Color32::from_rgb(140, 220, 235)),
        );
    });

    ui.add_space(6.0);
    ui.separator();
    ui.horizontal(|ui| {
        if ui.button("恢复默认视觉参数").clicked() {
            let keep_palette = scene.config.palette;
            let keep_hdr = scene.config.output_color;
            scene.config = VisualConfig {
                palette: keep_palette,
                output_color: keep_hdr,
                ..Default::default()
            };
        }
        if ui.button("重置相机 (C)").clicked() {
            scene.reset_camera();
        }
    });
    ui.add_space(2.0);
    ui.label(
        RichText::new("快捷键: Space 播放 · N 切镜 · P 歌单 · M 面板 · H 全屏 · 拖拽旋转相机")
            .small()
            .color(Color32::from_rgb(135, 155, 180)),
    );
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

    painter.rect_filled(rect, 4.0, Color32::from_rgb(10, 18, 30));
    painter.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0_f32, Color32::from_rgb(40, 90, 125)),
        egui::StrokeKind::Inside,
    );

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
        Stroke::new(2.0_f32, Color32::from_rgb(65, 230, 250)),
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
