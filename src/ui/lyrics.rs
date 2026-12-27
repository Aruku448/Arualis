use egui::{Color32, FontFamily, FontId, Pos2, Rect, Vec2};

use crate::dsp::AudioFrameMetrics;
use crate::streaming::lyric_timing::{phrase_spans, LineCursor};
use crate::streaming::lyrics::SyncedLyrics;

#[derive(Clone, Copy)]
struct LineSpring {
    target_y: f32,
    y: f32,
    vy: f32,
    scale: f32,
    v_scale: f32,
    alpha: f32,
    blur: f32,
    delay_rem: f32,
    initialized: bool,
}

impl Default for LineSpring {
    fn default() -> Self {
        Self {
            target_y: 0.0,
            y: 0.0,
            vy: 0.0,
            scale: 0.84,
            v_scale: 0.0,
            alpha: 0.0,
            blur: 2.0,
            delay_rem: 0.0,
            initialized: false,
        }
    }
}

#[inline]
fn smootherstep(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

#[inline]
fn step_critically_damped(x: &mut f32, v: &mut f32, target: f32, omega: f32, dt: f32) {
    let x0 = *x - target;
    let v0 = *v;
    let e = (-omega * dt).exp();
    *x = target + (x0 + (v0 + omega * x0) * dt) * e;
    *v = (v0 - omega * (v0 + omega * x0) * dt) * e;
}

/// Native Rust + egui Apple Music-Like Lyrics (AMLL) renderer:
/// - Top-to-bottom staggered critically-damped spring cascade scrolling
/// - True left-to-right clipped luminous sweep (for BOTH YRC/TTML syllables & standard LRC lines!)
/// - Per-word kinetic float-up & subtle elastic scale pop
/// - 4-tap radial optical distance-blur bokeh on inactive neighbor lines
/// - Bilingual translation sub-lines (`tlyric` / TTML `x-translation`)
/// - Spring-scaled 3-dot interlude breathing wave during instrumental gaps
pub struct AmllLyricsRenderer {
    springs: Vec<LineSpring>,
    last_track_version: u64,
    last_line_count: usize,
    last_active: Option<usize>,
    interlude_scale: f32,
    interlude_vel: f32,
    cursor: LineCursor,
    live: crate::streaming::lite::Live,
    sweep: super::word_sweep::Sweep,
    pub motion_sweep: bool,
    pub prefer_live: bool,
    synth_line_idx: Option<usize>,
    synth_tokens: Vec<(String, f32, f32)>,
}

impl Default for AmllLyricsRenderer {
    fn default() -> Self {
        Self {
            springs: Vec::new(),
            last_track_version: 0,
            last_line_count: 0,
            last_active: None,
            interlude_scale: 0.0,
            interlude_vel: 0.0,
            cursor: LineCursor::default(),
            live: Default::default(),
            sweep: Default::default(),
            motion_sweep: true,
            prefer_live: false,
            synth_line_idx: None,
            synth_tokens: Vec::new(),
        }
    }
}

impl AmllLyricsRenderer {
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        ctx: &egui::Context,
        lyrics: &SyncedLyrics,
        track_version: u64,
        pos_sec: f64,
        dt: f32,
        accent_rgb: [f32; 3],
        metrics: &AudioFrameMetrics,
        verbatim_enabled: bool,
        show_translation: bool,
        master_alpha: f32,
        stage_y_offset: f32,
        avail_width: f32,
    ) {
        if lyrics.lines.is_empty() || master_alpha <= 0.01 {
            return;
        }

        if track_version != self.last_track_version || lyrics.lines.len() != self.last_line_count {
            self.sweep = Default::default();
            self.live = Default::default();
            self.last_track_version = track_version;
            self.last_line_count = lyrics.lines.len();
            self.last_active = None;
            self.synth_line_idx = None;
            self.synth_tokens.clear();
            self.springs.clear();
            self.springs
                .resize(lyrics.lines.len(), LineSpring::default());
        }

        let dt = dt.clamp(1e-4, 0.05);
        let active = lyrics.active_index_at(pos_sec);
        let interlude = lyrics.interlude_progress_at(pos_sec);

        // Authentic AMLL top-to-bottom staggered cascade: active line moves immediately (zero hitch!),
        // while lines below ripple smoothly behind without ever freezing a line mid-flight!
        if active != self.last_active {
            let anchor = active.unwrap_or(0) as isize;
            for (i, sp) in self.springs.iter_mut().enumerate() {
                if sp.initialized {
                    let rel = i as isize - anchor;
                    if rel >= 1 && sp.vy.abs() < 45.0 {
                        sp.delay_rem = (rel.min(4) as f32) * 0.032;
                    } else {
                        sp.delay_rem = 0.0;
                    }
                }
            }
            self.last_active = active;
            self.synth_line_idx = None;
        }

        // Advance audio-driven pseudo-verbatim cursor for active line-only LRC
        if let Some(idx) = active {
            let line = &lyrics.lines[idx];
            if (line.words.is_empty() || lyrics.lite.synthesized.get(idx) == Some(&true))
                && interlude.is_none()
            {
                if self.synth_line_idx != Some(idx) {
                    self.synth_tokens = phrase_spans(&line.text, line.end_sec - line.time_sec);
                    self.live
                        .begin(&self.synth_tokens, line.end_sec - line.time_sec);
                    self.synth_line_idx = Some(idx);
                    self.cursor = LineCursor::default();
                }
                self.cursor.update(
                    pos_sec - line.time_sec,
                    line.end_sec - line.time_sec,
                    metrics.spectral_motion,
                );
            }
        }

        let word_time = self
            .live
            .update(lyrics, active, pos_sec, metrics, &self.synth_tokens);
        self.sweep.sample(
            word_time,
            metrics.spectral_motion.unwrap_or(f64::NAN),
            metrics.vocal_presence,
            metrics.vocal_onset,
        );
        // Critically-damped spring scale for the 3-dot interlude wave
        let inter_target = if interlude.is_some() { 1.0_f32 } else { 0.0 };
        step_critically_damped(
            &mut self.interlude_scale,
            &mut self.interlude_vel,
            inter_target,
            7.5,
            dt,
        );
        self.interlude_scale = self.interlude_scale.clamp(0.0, 1.15);

        let screen = ctx.screen_rect();
        let (safe_l, safe_t, safe_r, _safe_b) = super::safe_area_insets(ctx);
        let is_portrait = screen.height() > screen.width() * 1.15;
        let is_short_landscape = !is_portrait && screen.height() < 480.0;

        let (stage_w, stage_top, stage_h, anchor_ratio) = if is_portrait {
            // Portrait mobile: generous vertical stage in the open upper sky, clear of notch/status bar
            let usable_w = (avail_width - safe_l - safe_r).max(220.0);
            let w = (usable_w - 36.0).clamp(220.0, 560.0);
            let top = (screen.height() * 0.13)
                .clamp(78.0, 140.0)
                .max(safe_t + 18.0)
                + stage_y_offset;
            let h = (screen.height() * 0.36).clamp(260.0, 380.0);
            (w, top, h, 0.42_f32)
        } else if is_short_landscape {
            // Landscape mobile: compact vertical stage above the bottom dock so lyrics never overlap controls
            let usable_w = (avail_width - safe_l - safe_r).max(240.0);
            let w = (usable_w * 0.86)
                .clamp(280.0, 760.0)
                .min((usable_w - 28.0).max(240.0));
            let top = (screen.height() * 0.05).clamp(16.0, 42.0).max(safe_t + 8.0) + stage_y_offset;
            let h = (screen.height() * 0.52).clamp(150.0, 220.0);
            (w, top, h, 0.42_f32)
        } else {
            let w = (avail_width * 0.84)
                .clamp(360.0, 1040.0)
                .min((avail_width - 28.0).max(320.0));
            let top = (screen.height() * 0.08).clamp(48.0, 96.0) + stage_y_offset;
            (w, top, 256.0_f32, 106.0 / 256.0)
        };
        let stage_x = safe_l + ((avail_width - safe_l - safe_r) - stage_w) * 0.5;
        let stage_rect = Rect::from_min_size(
            Pos2::new(stage_x.max(8.0), stage_top),
            Vec2::new(stage_w, stage_h),
        );

        let anchor_y = stage_rect.top() + stage_h * anchor_ratio;
        let center_x = stage_rect.center().x;

        let line_scale_hint = if is_portrait {
            (stage_w / 420.0).clamp(0.76, 0.96)
        } else if is_short_landscape {
            0.84
        } else {
            1.0
        };
        let anchor_idx = active.unwrap_or(0);
        let line_height = |i: usize| -> f32 {
            let base = if show_translation && lyrics.lines[i].translation.is_some() {
                68.0
            } else {
                46.0
            };
            base * line_scale_hint
        };

        // Keep targets in the persistent springs instead of allocating a vector every frame.
        self.springs[anchor_idx].target_y = anchor_y;
        let mut y_up = anchor_y;
        for (i, spring) in self.springs[..anchor_idx].iter_mut().enumerate().rev() {
            y_up -= (line_height(i) + line_height(i + 1)) * 0.5 + 12.0;
            spring.target_y = y_up;
        }
        let mut y_dn = anchor_y;
        for (i, spring) in self.springs.iter_mut().enumerate().skip(anchor_idx + 1) {
            y_dn += (line_height(i - 1) + line_height(i)) * 0.5 + 12.0;
            spring.target_y = y_dn;
        }

        // Step per-line staggered springs (y, scale, alpha, optical blur radius)
        for (i, sp) in self.springs.iter_mut().enumerate() {
            let rel = i as isize - anchor_idx as isize;
            let (t_scale, t_alpha, t_blur) = if active.is_none() {
                if i == 0 && interlude.is_none() {
                    (0.90, 0.52, 0.8)
                } else {
                    (0.82, 0.0, 2.5)
                }
            } else if interlude.is_some() {
                match rel {
                    0 => (0.88, 0.26, 1.4),
                    1 => (0.84, 0.22, 1.8),
                    _ => (0.78, 0.0, 2.6),
                }
            } else {
                match rel {
                    0 => (1.00, 1.00, 0.0),
                    -1 => (0.84, 0.28, 1.35),
                    1 => (0.87, 0.44, 1.15),
                    2 => (0.81, 0.18, 1.85),
                    _ => (0.76, 0.0, 2.4),
                }
            };

            let t_y = sp.target_y;
            if !sp.initialized {
                sp.y = t_y;
                sp.scale = t_scale;
                sp.alpha = t_alpha;
                sp.blur = t_blur;
                sp.initialized = true;
            } else if sp.delay_rem > 0.0 {
                sp.delay_rem = (sp.delay_rem - dt).max(0.0);
            } else {
                step_critically_damped(&mut sp.y, &mut sp.vy, t_y, 6.8, dt);
                step_critically_damped(&mut sp.scale, &mut sp.v_scale, t_scale, 7.6, dt);
                let a_k = 1.0 - (-dt * 7.2).exp();
                sp.alpha += (t_alpha - sp.alpha) * a_k;
                sp.blur += (t_blur - sp.blur) * a_k;
            }
        }

        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Background,
            egui::Id::new("amll_floating_lyrics"),
        ));
        let painter = painter.with_clip_rect(stage_rect);

        let max_line_w = (stage_w - 28.0).max(200.0);
        let lo = anchor_idx.saturating_sub(2);
        let hi = (anchor_idx + 4).min(lyrics.lines.len());
        for i in lo..hi {
            let sp = self.springs[i];
            if sp.alpha < 0.015 {
                continue;
            }
            let edge_top = ((sp.y - stage_rect.top()) / 30.0).clamp(0.0, 1.0);
            let edge_bot = ((stage_rect.bottom() - sp.y) / 38.0).clamp(0.0, 1.0);
            let alpha = (sp.alpha * edge_top * edge_bot * master_alpha).clamp(0.0, 1.0);
            if alpha < 0.015 {
                continue;
            }

            let line = &lyrics.lines[i];
            let is_active = active == Some(i) && interlude.is_none();
            // Always rasterize at a single fixed crisp font size (30.0 pt) and apply `sp.scale`
            // via pure GPU floating-point vertex scaling — ZERO font-atlas thrashing or 1px size snaps!
            let main_font = FontId::new(30.0 * line_scale_hint, FontFamily::Proportional);
            // Smoothly auto-fit ultra-long lines inside `max_line_w` so characters NEVER clip!
            let raw_main_w = painter
                .layout_no_wrap(line.text.clone(), main_font.clone(), Color32::WHITE)
                .size()
                .x
                * sp.scale;
            let main_fit = if raw_main_w > max_line_w {
                (max_line_w / raw_main_w).clamp(0.52, 1.0)
            } else {
                1.0
            };
            let eff_scale = sp.scale * main_fit;

            if is_active {
                if !verbatim_enabled {
                    // Clean full-line luminous Apple Music highlight (no per-word sweep)
                    draw_full_active_line(
                        &painter,
                        Pos2::new(center_x, sp.y),
                        &line.text,
                        &main_font,
                        eff_scale,
                        alpha,
                        accent_rgb,
                    );
                } else if !line.words.is_empty()
                    && !(self.prefer_live && lyrics.lite.synthesized.get(i) == Some(&true))
                {
                    draw_verbatim_line(
                        &painter,
                        stage_rect,
                        center_x,
                        sp.y,
                        max_line_w,
                        line,
                        word_time,
                        &mut self.sweep,
                        self.motion_sweep,
                        &main_font,
                        sp.scale,
                        alpha,
                        accent_rgb,
                    );
                } else if !self.synth_tokens.is_empty() {
                    // Audio-driven pseudo-verbatim syllables for plain LRC:
                    // rides playback position and spectral motion with per-syllable float-up & sweep!
                    draw_pseudo_verbatim_line(
                        &painter,
                        stage_rect,
                        center_x,
                        sp.y,
                        max_line_w,
                        &line.text,
                        &self.synth_tokens,
                        self.live
                            .position()
                            .unwrap_or_else(|| self.cursor.position()),
                        &main_font,
                        sp.scale,
                        alpha,
                        accent_rgb,
                    );
                } else {
                    let dur = (line.end_sec - line.time_sec).max(0.6);
                    let line_p = ((pos_sec - line.time_sec) / dur).clamp(0.0, 1.0) as f32;
                    draw_swept_line(
                        &painter, stage_rect, center_x, sp.y, &line.text, &main_font, eff_scale,
                        line_p, alpha, accent_rgb,
                    );
                }
            } else {
                // Inactive neighbor line with 4-tap radial optical distance-blur bokeh + GPU scale!
                draw_blurred_text(
                    &painter,
                    Pos2::new(center_x, sp.y),
                    &line.text,
                    main_font,
                    eff_scale,
                    alpha,
                    sp.blur,
                );
            }

            // Bilingual translation sub-line (`tlyric` / TTML `x-translation`) — fixed 16pt + GPU auto-fit!
            if show_translation {
                if let Some(ref tr) = line.translation {
                    let tr_alpha = alpha * if is_active { 0.78 } else { 0.48 };
                    let tr_pos = Pos2::new(center_x, sp.y + 28.0 * eff_scale.max(0.72));
                    let tr_font = FontId::new(16.0, FontFamily::Proportional);
                    let raw_tr_w = painter
                        .layout_no_wrap(tr.clone(), tr_font.clone(), Color32::WHITE)
                        .size()
                        .x
                        * sp.scale;
                    let tr_fit = if raw_tr_w > max_line_w {
                        (max_line_w / raw_tr_w).clamp(0.58, 1.0)
                    } else {
                        1.0
                    };
                    let tr_scale = sp.scale * tr_fit;
                    if is_active {
                        let tr_col = Color32::from_rgba_unmultiplied(
                            218,
                            230,
                            246,
                            (tr_alpha * 255.0) as u8,
                        );
                        draw_shadowed_scaled_text(
                            &painter, tr_pos, tr, tr_font, tr_col, tr_scale, tr_alpha,
                        );
                    } else {
                        draw_blurred_text(
                            &painter,
                            tr_pos,
                            tr,
                            tr_font,
                            tr_scale,
                            tr_alpha,
                            sp.blur * 0.85,
                        );
                    }
                }
            }
        }

        // Spring-scaled Apple Music 3-Dot Breathing Interlude Wave (`● ● ●`)
        if self.interlude_scale * master_alpha > 0.02 {
            let prog = interlude.unwrap_or(0.5);
            let dot_y = stage_rect.top() + 34.0;
            let spacing = 20.0_f32;
            let time_s = ctx.input(|i| i.time) as f32;
            let s_global = (self.interlude_scale * master_alpha).clamp(0.0, 1.0);

            for d in 0..3 {
                let seg_start = d as f32 / 3.0;
                let seg_prog = ((prog - seg_start) * 3.0).clamp(0.0, 1.0);
                let fill = smootherstep(seg_prog);
                let wave_phase = time_s * 3.4 - d as f32 * 0.75;
                let bob_y = wave_phase.sin() * 2.2 * s_global;
                let breath = 0.88 + 0.14 * wave_phase.cos();
                let r = (3.6 + 2.0 * fill) * breath * s_global;
                let a = s_global * (0.28 + 0.72 * fill);
                let x = center_x + (d as f32 - 1.0) * spacing;

                // Soft accent glow halo + crisp luminous core
                painter.circle_filled(
                    Pos2::new(x, dot_y + bob_y),
                    r + 3.0,
                    Color32::from_rgba_unmultiplied(
                        (accent_rgb[0].clamp(0.3, 1.0) * 255.0) as u8,
                        (accent_rgb[1].clamp(0.3, 1.0) * 255.0) as u8,
                        (accent_rgb[2].clamp(0.3, 1.0) * 255.0) as u8,
                        (a * fill * 65.0) as u8,
                    ),
                );
                painter.circle_filled(
                    Pos2::new(x, dot_y + bob_y),
                    r,
                    Color32::from_rgba_unmultiplied(248, 252, 255, (a * 250.0) as u8),
                );
            }
        }
    }
}

/// Draw a word-by-word timed line with true left-to-right clipped sweep + elastic float-up & scale pop!
#[allow(clippy::too_many_arguments)]
fn draw_verbatim_line(
    painter: &egui::Painter,
    stage_clip: Rect,
    center_x: f32,
    y: f32,
    max_width: f32,
    line: &crate::streaming::lyrics::LyricLine,
    pos_sec: f64,
    sweep: &mut super::word_sweep::Sweep,
    motion_sweep: bool,
    font: &FontId,
    scale: f32,
    line_alpha: f32,
    accent_rgb: [f32; 3],
) {
    let mut widths = Vec::with_capacity(line.words.len());
    let mut total_w = 0.0_f32;
    for w in &line.words {
        let galley = painter.layout_no_wrap(w.text.clone(), font.clone(), Color32::WHITE);
        let ww = galley.size().x * scale;
        widths.push(ww);
        total_w += ww;
    }

    // Smoothly auto-fit ultra-long verbatim lines so characters NEVER clip while keeping per-word animation!
    let fit = if total_w > max_width {
        (max_width / total_w).clamp(0.52, 1.0)
    } else {
        1.0
    };
    let scale = scale * fit;
    total_w *= fit;
    for w in &mut widths {
        *w *= fit;
    }

    let mut cur_x = center_x - total_w * 0.5;
    for (w, &ww) in line.words.iter().zip(widths.iter()) {
        let dur = (w.end_sec - w.start_sec).max(f64::EPSILON);
        let wp = ((pos_sec - w.start_sec) / dur).clamp(0.0, 1.0) as f32;
        let smooth_p = smootherstep(wp);

        // True continuous 180 Hz GPU vertex scaling (base scale * subtle elastic pop) — zero 1px snaps!
        let lift_y = -4.5 * smooth_p * scale;
        let pop = (wp * std::f32::consts::PI).sin();
        let word_scale = scale * (1.0 + 0.045 * pop);
        let word_center = Pos2::new(cur_x + ww * 0.5, y + lift_y);

        let dim_col =
            Color32::from_rgba_unmultiplied(215, 228, 245, (line_alpha * 0.36 * 255.0) as u8);
        let lit_col = Color32::from_rgba_unmultiplied(252, 253, 255, (line_alpha * 255.0) as u8);
        let pad_x = (ww * 0.14).max(6.0);

        let curved = sweep.progress(w.start_sec, w.end_sec, pos_sec);
        let wp = if motion_sweep { curved } else { wp };
        if wp <= 0.002 {
            // Unsung: draw dim base only (no dual-layer overlap)
            draw_shadowed_scaled_text(
                painter,
                word_center,
                &w.text,
                font.clone(),
                dim_col,
                word_scale,
                line_alpha * 0.55,
            );
        } else if wp >= 0.995 {
            // Fully sung: draw crisp luminous foreground only (zero dim-layer bleed!)
            draw_shadowed_scaled_text(
                painter,
                word_center,
                &w.text,
                font.clone(),
                lit_col,
                word_scale,
                line_alpha,
            );
        } else {
            // Active sweep: strictly complementary left (lit) and right (dim) clip rects -> ZERO overlap!
            let sweep_x = cur_x + ww * wp;
            let right_rect = Rect::from_min_max(
                Pos2::new(sweep_x, y - 42.0),
                Pos2::new(cur_x + ww + pad_x, y + 42.0),
            )
            .intersect(stage_clip);
            let right_painter = painter.with_clip_rect(right_rect);
            draw_shadowed_scaled_text(
                &right_painter,
                word_center,
                &w.text,
                font.clone(),
                dim_col,
                word_scale,
                line_alpha * 0.55,
            );

            let left_rect = Rect::from_min_max(
                Pos2::new(cur_x - pad_x, y - 42.0),
                Pos2::new(sweep_x, y + 42.0),
            )
            .intersect(stage_clip);
            let left_painter = painter.with_clip_rect(left_rect);
            if pop > 0.01 {
                draw_soft_glow_halo(
                    &left_painter,
                    word_center,
                    &w.text,
                    font,
                    word_scale,
                    pop * line_alpha * 0.38,
                    accent_rgb,
                );
            }
            draw_shadowed_scaled_text(
                &left_painter,
                word_center,
                &w.text,
                font.clone(),
                lit_col,
                word_scale,
                line_alpha,
            );
        }

        cur_x += ww;
    }
}

/// Soft same-size 4-tap luminous bloom halo (zero mismatched-scale ghosting!).
fn draw_soft_glow_halo(
    painter: &egui::Painter,
    pos: Pos2,
    text: &str,
    font: &FontId,
    scale: f32,
    strength: f32,
    accent_rgb: [f32; 3],
) {
    let a = (strength.clamp(0.0, 1.0) * 68.0) as u8;
    if a < 2 {
        return;
    }
    let glow_col = Color32::from_rgba_unmultiplied(
        (accent_rgb[0].clamp(0.35, 1.0) * 255.0) as u8,
        (accent_rgb[1].clamp(0.35, 1.0) * 255.0) as u8,
        (accent_rgb[2].clamp(0.35, 1.0) * 255.0) as u8,
        a,
    );
    let r = 1.15 * scale;
    for (ox, oy) in [(-r, 0.0), (r, 0.0), (0.0, -r), (0.0, r)] {
        draw_scaled_text_gpu(
            painter,
            Pos2::new(pos.x + ox, pos.y + oy),
            text,
            font.clone(),
            glow_col,
            scale,
        );
    }
}

/// Clean full-line luminous active highlight when verbatim sweep is turned off.
fn draw_full_active_line(
    painter: &egui::Painter,
    pos: Pos2,
    text: &str,
    font: &FontId,
    scale: f32,
    alpha: f32,
    accent_rgb: [f32; 3],
) {
    draw_soft_glow_halo(painter, pos, text, font, scale, alpha * 0.42, accent_rgb);
    let lit_col = Color32::from_rgba_unmultiplied(252, 253, 255, (alpha * 255.0) as u8);
    draw_shadowed_scaled_text(painter, pos, text, font.clone(), lit_col, scale, alpha);
}

/// Smooth left-to-right karaoke-style luminous sweep for standard LRC lines without word timestamps.
#[allow(clippy::too_many_arguments)]
fn draw_swept_line(
    painter: &egui::Painter,
    stage_clip: Rect,
    center_x: f32,
    y: f32,
    text: &str,
    font: &FontId,
    scale: f32,
    progress: f32,
    alpha: f32,
    accent_rgb: [f32; 3],
) {
    let galley = painter.layout_no_wrap(text.to_string(), font.clone(), Color32::WHITE);
    let w = galley.size().x * scale;
    let x0 = center_x - w * 0.5;
    let pos = Pos2::new(center_x, y);

    let dim_col = Color32::from_rgba_unmultiplied(212, 226, 244, (alpha * 0.42 * 255.0) as u8);
    let lit_col = Color32::from_rgba_unmultiplied(252, 253, 255, (alpha * 255.0) as u8);
    let sweep_x = x0 + w * smootherstep(progress);

    // Strictly complementary right (dim) and left (lit) clip rects -> ZERO dual-layer overlap!
    let right_rect = Rect::from_min_max(
        Pos2::new(sweep_x, y - 38.0),
        Pos2::new(x0 + w + 8.0, y + 38.0),
    )
    .intersect(stage_clip);
    let right_painter = painter.with_clip_rect(right_rect);
    draw_shadowed_scaled_text(
        &right_painter,
        pos,
        text,
        font.clone(),
        dim_col,
        scale,
        alpha * 0.65,
    );

    let left_rect = Rect::from_min_max(Pos2::new(x0 - 8.0, y - 38.0), Pos2::new(sweep_x, y + 38.0))
        .intersect(stage_clip);
    let left_painter = painter.with_clip_rect(left_rect);
    draw_soft_glow_halo(
        &left_painter,
        pos,
        text,
        font,
        scale,
        alpha * 0.34,
        accent_rgb,
    );
    draw_shadowed_scaled_text(
        &left_painter,
        pos,
        text,
        font.clone(),
        lit_col,
        scale,
        alpha,
    );
}

/// Simulate Apple Music distance-based optical soft blur using a unified dual-ring 8-tap
/// Gaussian-like radial bokeh across all out-of-focus lines (-1, +1, +2) with continuous
/// core-sharpness falloff (zero 4-corner split-ghost artifacts and zero threshold snaps!).
fn draw_blurred_text(
    painter: &egui::Painter,
    pos: Pos2,
    text: &str,
    font: FontId,
    scale: f32,
    alpha: f32,
    blur_radius: f32,
) {
    if blur_radius < 0.35 {
        let col = Color32::from_rgba_unmultiplied(208, 222, 240, (alpha * 235.0) as u8);
        draw_shadowed_scaled_text(painter, pos, text, font, col, scale, alpha);
        return;
    }
    let r = blur_radius;
    let blur_t = ((r - 0.35) / 1.8).clamp(0.0, 1.0);
    let r_in = r * 0.48;
    let r_out = r * 0.94;

    let in_a = (alpha * 0.21 * 255.0).clamp(0.0, 115.0) as u8;
    let out_a = (alpha * (0.12 + 0.03 * blur_t) * 255.0).clamp(0.0, 95.0) as u8;
    let core_w = 0.38 - 0.20 * blur_t;
    let core_a = (alpha * core_w * 255.0).clamp(0.0, 180.0) as u8;

    let in_col = Color32::from_rgba_unmultiplied(204, 218, 238, in_a);
    let out_col = Color32::from_rgba_unmultiplied(196, 212, 234, out_a);
    let core_col = Color32::from_rgba_unmultiplied(212, 226, 242, core_a);

    // Outer diagonal ring (soft bokeh skirt)
    let d = r_out * 0.707;
    for (ox, oy) in [
        (-d, -d * 0.85),
        (d, -d * 0.85),
        (-d, d * 0.85),
        (d, d * 0.85),
    ] {
        draw_scaled_text_gpu(
            painter,
            Pos2::new(pos.x + ox, pos.y + oy),
            text,
            font.clone(),
            out_col,
            scale,
        );
    }
    // Inner cardinal ring (fills gaps between outer taps so glyphs stay cohesive)
    for (ox, oy) in [
        (-r_in, 0.0),
        (r_in, 0.0),
        (0.0, -r_in * 0.85),
        (0.0, r_in * 0.85),
    ] {
        draw_scaled_text_gpu(
            painter,
            Pos2::new(pos.x + ox, pos.y + oy),
            text,
            font.clone(),
            in_col,
            scale,
        );
    }
    // Attenuated center core (smoothly softens as blur_radius grows)
    draw_scaled_text_gpu(painter, pos, text, font, core_col, scale);
}

/// Render synthesized syllables driven by the playback clock and spectral motion.
#[allow(clippy::too_many_arguments)]
fn draw_pseudo_verbatim_line(
    painter: &egui::Painter,
    stage_clip: Rect,
    center_x: f32,
    y: f32,
    max_width: f32,
    full_text: &str,
    tokens: &[(String, f32, f32)],
    cursor: f32,
    font: &FontId,
    scale: f32,
    line_alpha: f32,
    accent_rgb: [f32; 3],
) {
    let mut widths = Vec::with_capacity(tokens.len());
    let mut total_w = 0.0_f32;
    for (txt, _, _) in tokens {
        let galley = painter.layout_no_wrap(txt.clone(), font.clone(), Color32::WHITE);
        let ww = galley.size().x * scale;
        widths.push(ww);
        total_w += ww;
    }

    // Smoothly auto-fit ultra-long pseudo-verbatim lines so characters NEVER clip!
    let _ = full_text;
    let fit = if total_w > max_width {
        (max_width / total_w).clamp(0.52, 1.0)
    } else {
        1.0
    };
    let scale = scale * fit;
    total_w *= fit;
    for w in &mut widths {
        *w *= fit;
    }

    let mut cur_x = center_x - total_w * 0.5;
    for ((txt, s0, s1), &ww) in tokens.iter().zip(widths.iter()) {
        let raw_span = *s1 - *s0;
        let is_zero_weight = raw_span < 1e-5;
        let wp = if is_zero_weight {
            // Zero-weight punctuation: lights smoothly right with the adjacent sung character
            // without consuming any timing budget or getting stuck dim at line end!
            if *s0 <= 1e-5 {
                if cursor > 0.005 {
                    1.0
                } else {
                    0.0
                }
            } else {
                ((cursor - (*s0 - 0.012).max(0.0)) / 0.012).clamp(0.0, 1.0)
            }
        } else {
            ((cursor - *s0) / raw_span.max(0.015)).clamp(0.0, 1.0)
        };
        let smooth_p = smootherstep(wp);

        let lift_y = -4.2 * smooth_p * scale;
        let pop = if is_zero_weight {
            0.0
        } else {
            (wp * std::f32::consts::PI).sin()
        };
        let word_scale = scale * (1.0 + 0.042 * pop);
        let word_center = Pos2::new(cur_x + ww * 0.5, y + lift_y);

        let dim_col =
            Color32::from_rgba_unmultiplied(215, 228, 245, (line_alpha * 0.38 * 255.0) as u8);
        let lit_col = Color32::from_rgba_unmultiplied(252, 253, 255, (line_alpha * 255.0) as u8);
        let pad_x = (ww * 0.14).max(6.0);

        if wp <= 0.002 {
            draw_shadowed_scaled_text(
                painter,
                word_center,
                txt,
                font.clone(),
                dim_col,
                word_scale,
                line_alpha * 0.55,
            );
        } else if wp >= 0.995 {
            draw_shadowed_scaled_text(
                painter,
                word_center,
                txt,
                font.clone(),
                lit_col,
                word_scale,
                line_alpha,
            );
        } else {
            let sweep_x = cur_x + ww * wp;
            let right_rect = Rect::from_min_max(
                Pos2::new(sweep_x, y - 42.0),
                Pos2::new(cur_x + ww + pad_x, y + 42.0),
            )
            .intersect(stage_clip);
            let right_painter = painter.with_clip_rect(right_rect);
            draw_shadowed_scaled_text(
                &right_painter,
                word_center,
                txt,
                font.clone(),
                dim_col,
                word_scale,
                line_alpha * 0.55,
            );

            let left_rect = Rect::from_min_max(
                Pos2::new(cur_x - pad_x, y - 42.0),
                Pos2::new(sweep_x, y + 42.0),
            )
            .intersect(stage_clip);
            let left_painter = painter.with_clip_rect(left_rect);
            if pop > 0.01 {
                draw_soft_glow_halo(
                    &left_painter,
                    word_center,
                    txt,
                    font,
                    word_scale,
                    pop * line_alpha * 0.36,
                    accent_rgb,
                );
            }
            draw_shadowed_scaled_text(
                &left_painter,
                word_center,
                txt,
                font.clone(),
                lit_col,
                word_scale,
                line_alpha,
            );
        }

        cur_x += ww;
    }
}

/// Render text laid out at a fixed crisp base `FontId`, then continuously scaled on the GPU
/// via pure `f32` vertex transformation around `center` — completely eliminating integer
/// font-size snapping & font-atlas re-rasterization hitches during 180 Hz scrolling!
fn draw_scaled_text_gpu(
    painter: &egui::Painter,
    center: Pos2,
    text: &str,
    base_font: FontId,
    color: Color32,
    scale: f32,
) {
    let galley = painter.layout_no_wrap(text.to_string(), base_font, color);
    let top_left = Pos2::new(
        center.x - galley.size().x * 0.5,
        center.y - galley.size().y * 0.5,
    );
    if (scale - 1.0).abs() < 1e-4 {
        painter.galley(top_left, galley, color);
        return;
    }
    let clipped = egui::epaint::ClippedShape {
        clip_rect: Rect::EVERYTHING,
        shape: egui::Shape::galley(top_left, galley, color),
    };
    let ppp = painter.ctx().pixels_per_point();
    for prim in painter.ctx().tessellate(vec![clipped], ppp) {
        if let egui::epaint::Primitive::Mesh(mut mesh) = prim.primitive {
            for v in &mut mesh.vertices {
                v.pos = Pos2::new(
                    center.x + (v.pos.x - center.x) * scale,
                    center.y + (v.pos.y - center.y) * scale,
                );
            }
            painter.add(egui::Shape::Mesh(std::sync::Arc::new(mesh)));
        }
    }
}

fn draw_shadowed_scaled_text(
    painter: &egui::Painter,
    center: Pos2,
    text: &str,
    base_font: FontId,
    color: Color32,
    scale: f32,
    alpha: f32,
) {
    let shadow_a = (alpha * 165.0).clamp(0.0, 185.0) as u8;
    let shadow_col = Color32::from_rgba_unmultiplied(2, 5, 12, shadow_a);
    draw_scaled_text_gpu(
        painter,
        Pos2::new(center.x, center.y + 1.6 * scale),
        text,
        base_font.clone(),
        shadow_col,
        scale,
    );
    draw_scaled_text_gpu(painter, center, text, base_font, color, scale);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_furigana_ruby_unified_and_punctuation_zero_weight() {
        let tokens = phrase_spans("抱(かか)えた 暁(あかつき) 「--探(さが)して」", 5.0);
        assert!(tokens.iter().any(|(s, _, _)| s == "抱(かか)"));
        assert!(tokens.iter().any(|(s, _, _)| s == "暁(あかつき)"));
        assert!(tokens.iter().any(|(s, _, _)| s == "探(さが)"));

        // `暁(あかつき)` (4 morae) must span ~2x the duration of `抱(かか)` (2 morae)
        let d_kaka = tokens
            .iter()
            .find(|(s, _, _)| s == "抱(かか)")
            .map(|(_, a, b)| b - a)
            .unwrap();
        let d_aka = tokens
            .iter()
            .find(|(s, _, _)| s == "暁(あかつき)")
            .map(|(_, a, b)| b - a)
            .unwrap();
        assert!(
            (d_aka / d_kaka - 2.0).abs() < 0.05,
            "Expected 2x mora ratio, got {d_aka}/{d_kaka}"
        );

        // Leading/trailing/dash punctuation must have exact 0.0 duration span
        for (s, a, b) in &tokens {
            if matches!(s.as_str(), "「" | "-" | "」") {
                assert!(
                    (b - a).abs() < 1e-6,
                    "Punctuation '{s}' should have 0 weight"
                );
            }
        }
    }
}
