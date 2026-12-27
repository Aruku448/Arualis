use std::f32::consts::TAU;

use glam::Vec3;

use super::palette::{shift_rgb_hue, ColorPalette};
use super::{BillboardDot, CELL_X, CELL_Z, FIELD_COLS, HALF_COLS, HORIZON_ROW_Z};

pub const MAX_SPARKS: usize = 512;

#[derive(Clone, Copy)]
struct CrestSpark {
    pos: Vec3,
    vel: Vec3,
    color: [f32; 3],
    age: f32,
    life: f32,
    radius: f32,
    phase: f32,
    is_ballistic: bool,
}

/// Self-contained transient-driven spark & ember particle system:
/// - Ballistic fountain embers (gravity + curl wind + glossy obsidian floor bounce + motion streak)
/// - Buoyant ascending thermal cinders spiraling into the aurora sky
pub struct SparkSystem {
    sparks: Vec<CrestSpark>,
    rng_state: u32,
}

impl SparkSystem {
    pub fn new() -> Self {
        Self {
            sparks: Vec::with_capacity(MAX_SPARKS),
            rng_state: 0xA1CE_C08B,
        }
    }

    #[inline]
    fn rand_01(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x as f32) / (u32::MAX as f32)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update<F>(
        &mut self,
        dt: f32,
        time: f32,
        enabled: bool,
        driver: &[f32; FIELD_COLS],
        prev_driver: &[f32; FIELD_COLS],
        spectral_flux: f32,
        beat_impulse: f32,
        height_scale: f32,
        palette: ColorPalette,
        cover_stops: &[[f32; 3]; 3],
        track_hue: f32,
        track_rot: f32,
        #[cfg(feature = "kairo")] chapter: Option<&super::kairo::Chapter>,
        sample_cover: F,
    ) where
        F: Fn(f32, f32) -> [f32; 3],
    {
        // 1. Advance existing sparks
        self.sparks.retain_mut(|s| {
            s.age += dt;
            if s.is_ballistic {
                let wind_x = (time * 2.1 + s.pos.y * 0.35 + s.phase).sin() * 1.4;
                let wind_z = (time * 1.7 + s.pos.x * 0.18 - s.phase).cos() * 0.9;
                s.vel.y -= 7.2 * dt;
                s.vel.x += wind_x * dt;
                s.vel.z += wind_z * dt;
                let drag = (-dt * 0.72).exp();
                s.vel *= drag;
                s.pos += s.vel * dt;

                // Glossy obsidian floor skip/bounce
                if s.pos.y < 0.06 {
                    s.pos.y = 0.06;
                    if s.vel.y < -0.45 {
                        s.vel.y = -s.vel.y * 0.44;
                        s.vel.x *= 0.72;
                        s.vel.z *= 0.72;
                    } else {
                        s.vel.y = 0.0;
                    }
                }
            } else {
                let swirl_x = (time * 2.8 + s.phase + s.pos.y * 0.45).cos() * 1.65;
                let swirl_z = (time * 2.3 + s.phase * 1.3 + s.pos.x * 0.2).sin() * 1.15;
                s.vel.y += 1.05 * dt;
                s.vel.x += (swirl_x - s.vel.x) * (1.0 - (-dt * 2.2).exp());
                s.vel.z += (swirl_z - s.vel.z) * (1.0 - (-dt * 2.0).exp());
                s.pos += s.vel * dt;
            }
            s.age < s.life
        });

        if !enabled || self.sparks.len() >= MAX_SPARKS {
            return;
        }

        // 2. Measure per-column positive transient spikes (de/dt) + global dynamic punch
        let mut rise = [0.0_f32; FIELD_COLS];
        let mut max_rise = 0.0_f32;
        let mut sum_rise = 0.0_f32;
        for c in 0..FIELD_COLS {
            let r = (driver[c] - prev_driver[c]).max(0.0);
            rise[c] = r;
            if r > max_rise {
                max_rise = r;
            }
            sum_rise += r;
        }
        let mean_rise = sum_rise / FIELD_COLS as f32;

        let dynamic_punch =
            (max_rise * 7.5 + mean_rise * 26.0 + spectral_flux * 0.22 + beat_impulse * 1.15)
                .clamp(0.0, 3.2);

        if dynamic_punch < 0.20 {
            return;
        }

        let burst_f = ((dynamic_punch - 0.18).powf(1.45) * 14.0).clamp(1.0, 48.0);
        let spawn_budget = (burst_f.round() as usize).min(MAX_SPARKS - self.sparks.len());
        if spawn_budget == 0 {
            return;
        }

        let z_horizon = HORIZON_ROW_Z as f32 * CELL_Z;
        let base_foundation = shift_rgb_hue(cover_stops[1], track_hue);
        let focal_accent = shift_rgb_hue(cover_stops[2], track_hue);
        const ROTATE_PERIOD_SEC: f32 = 48.0;
        let (sin_h, cos_h) = (time * (TAU / ROTATE_PERIOD_SEC) + track_rot).sin_cos();

        let mut spawned = 0usize;
        for _ in 0..(spawn_budget * 5) {
            if spawned >= spawn_budget || self.sparks.len() >= MAX_SPARKS {
                break;
            }
            let c = ((self.rand_01() * FIELD_COLS as f32) as usize).min(FIELD_COLS - 1);
            let e = driver[c];
            let r_c = rise[c];
            let col_activity = r_c * 9.5 + e * (0.28 + beat_impulse * 0.65);
            if e < 0.14 || col_activity < 0.22 || self.rand_01() > col_activity.min(1.0) {
                continue;
            }

            let x = (c as i32 - HALF_COLS) as f32 * CELL_X;
            let u = c as f32 / (FIELD_COLS - 1) as f32;
            let u_color = ((u - 0.16) / 0.68).clamp(0.0, 1.0);
            let dyn_e = e * (0.78 + 0.58 * e.powf(1.35));
            let y = (0.12 + dyn_e * height_scale * 0.96).max(0.25);

            let col = if palette == ColorPalette::CoverAuto {
                let s = u_color * 2.0 - 1.0;
                let cu = 0.5 + 0.44 * s * cos_h;
                let cv = 0.5 + 0.44 * s * sin_h;
                let scan = shift_rgb_hue(sample_cover(cu, cv), track_hue);
                let mut rgb = [
                    base_foundation[0] * 0.18 + scan[0] * 0.82,
                    base_foundation[1] * 0.18 + scan[1] * 0.82,
                    base_foundation[2] * 0.18 + scan[2] * 0.82,
                ];
                let pop = (dynamic_punch * 0.30).clamp(0.0, 0.65);
                rgb[0] += (focal_accent[0] - rgb[0]) * pop;
                rgb[1] += (focal_accent[1] - rgb[1]) * pop;
                rgb[2] += (focal_accent[2] - rgb[2]) * pop;
                rgb
            } else {
                palette.sample_u_with_cover(u_color, c, e, cover_stops)
            };

            #[cfg(feature = "kairo")]
            let col = chapter.map_or(col, |page| page.color(e));
            let is_ballistic = self.rand_01() < 0.65;
            let power = (0.75 + 0.55 * dynamic_punch + 2.2 * r_c).clamp(0.75, 2.4);
            let (vx, vy, vz, life, radius) = if is_ballistic {
                (
                    (self.rand_01() - 0.5) * 6.8 * power,
                    (3.8 + self.rand_01() * 6.5) * power,
                    (0.8 + self.rand_01() * 5.8) * power,
                    1.35 + self.rand_01() * 1.45,
                    0.044 + self.rand_01() * 0.046,
                )
            } else {
                (
                    (self.rand_01() - 0.5) * 2.4 * power,
                    (1.2 + self.rand_01() * 2.6) * power,
                    (self.rand_01() - 0.2) * 2.2 * power,
                    1.8 + self.rand_01() * 2.0,
                    0.036 + self.rand_01() * 0.036,
                )
            };
            let phase = self.rand_01() * TAU;

            self.sparks.push(CrestSpark {
                pos: Vec3::new(x, y, z_horizon),
                vel: Vec3::new(vx, vy, vz),
                color: col,
                age: 0.0,
                life,
                radius,
                phase,
                is_ballistic,
            });
            spawned += 1;
        }
    }

    /// Emit incandescent ember billboards + subtle motion-streak tails into `dots`.
    pub fn emit_billboards(&self, dots: &mut Vec<BillboardDot>) {
        for s in &self.sparks {
            let life_t = (s.age / s.life).clamp(0.0, 1.0);
            let fade = (life_t * 6.0).min(1.0) * (1.0 - life_t).powf(1.35);
            let twinkle = 0.78 + 0.22 * (s.age * 19.0 + s.phase).sin();
            let hot = (1.0 - life_t / 0.22).clamp(0.0, 1.0) * 0.65;
            let col = [
                s.color[0] + (1.0 - s.color[0]) * hot,
                s.color[1] + (0.96 - s.color[1]) * hot,
                s.color[2] + (0.88 - s.color[2]) * hot,
            ];
            let amp = fade * twinkle * (1.35 + hot * 0.85);
            dots.push(BillboardDot {
                pos_radius: [s.pos.x, s.pos.y, s.pos.z, s.radius * (1.0 - 0.25 * life_t)],
                color_alpha: [col[0], col[1], col[2], amp],
                shape: [1.0, 1.0, 0.0, 1.0],
            });
            if s.is_ballistic && s.vel.length_squared() > 16.0 {
                let tail_pos = s.pos - s.vel * 0.024;
                dots.push(BillboardDot {
                    pos_radius: [
                        tail_pos.x,
                        tail_pos.y.max(0.04),
                        tail_pos.z,
                        s.radius * 0.65,
                    ],
                    color_alpha: [s.color[0], s.color[1], s.color[2], amp * 0.42],
                    shape: [1.0, 1.0, 0.0, 0.85],
                });
            }
        }
    }
}
