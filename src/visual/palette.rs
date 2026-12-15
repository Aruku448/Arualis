use std::f32::consts::TAU;

use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Color palettes (`LiveMusicPlayerColorInfo` / `AreaColorSettings`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorPalette {
    /// Dynamically extracted & smoothly cross-faded from streaming album cover art!
    CoverAuto,
    /// Exact ACE COMBAT 8 MusicPlayer gradient: Cyan → Violet/Magenta → Coral → Golden Amber.
    Ac8Official,
    StrangerealCyan,
    RazgrizCrimson,
    SolSquadronGold,
    PitchClassSpectral,
}

impl ColorPalette {
    pub fn label(self) -> &'static str {
        match self {
            Self::CoverAuto => "封面自适应氛围 (Cover Auto)",
            Self::Ac8Official => "AC8 Official (Cyan-Magenta-Amber)",
            Self::StrangerealCyan => "Strangereal HUD (Cyan/Ice)",
            Self::RazgrizCrimson => "Razgriz (Crimson/Ember)",
            Self::SolSquadronGold => "Sol Squadron (Gold/White)",
            Self::PitchClassSpectral => "Pitch-Class Octave Wheel",
        }
    }

    pub fn background_rgba(self) -> [f64; 4] {
        // True linear HDR dark sky values (after sRGB conversion -> deep abyssal #02050c)
        match self {
            Self::CoverAuto => [0.0005, 0.0006, 0.0014, 1.0],
            Self::Ac8Official => [0.0002, 0.0006, 0.0018, 1.0],
            Self::StrangerealCyan => [0.0002, 0.0007, 0.0020, 1.0],
            Self::RazgrizCrimson => [0.0010, 0.0002, 0.0005, 1.0],
            Self::SolSquadronGold => [0.0008, 0.0005, 0.0002, 1.0],
            Self::PitchClassSpectral => [0.0003, 0.0004, 0.0014, 1.0],
        }
    }

    /// Sample RGB color along normalized horizontal position `u ∈ [0, 1]` and energy `e ∈ [0, 1]`.
    pub fn sample_u_with_cover(
        self,
        u: f32,
        band_idx: usize,
        energy: f32,
        cover_stops: &[[f32; 3]; 3],
    ) -> [f32; 3] {
        let u = u.clamp(0.0, 1.0);
        let e = energy.clamp(0.0, 1.0);

        let base = match self {
            Self::CoverAuto => {
                let stops = [
                    (0.0, Vec3::from_array(cover_stops[0])),
                    (0.5, Vec3::from_array(cover_stops[1])),
                    (1.0, Vec3::from_array(cover_stops[2])),
                ];
                sample_gradient(&stops, u)
            }
            Self::Ac8Official => {
                const STOPS: [(f32, Vec3); 6] = [
                    (0.00, Vec3::new(0.10, 0.62, 1.00)),
                    (0.26, Vec3::new(0.28, 0.84, 1.00)),
                    (0.44, Vec3::new(0.84, 0.22, 0.72)),
                    (0.56, Vec3::new(1.00, 0.24, 0.36)),
                    (0.74, Vec3::new(1.00, 0.48, 0.10)),
                    (1.00, Vec3::new(1.00, 0.70, 0.16)),
                ];
                sample_gradient(&STOPS, u)
            }
            Self::StrangerealCyan => {
                const STOPS: [(f32, Vec3); 3] = [
                    (0.0, Vec3::new(0.08, 0.45, 0.95)),
                    (0.55, Vec3::new(0.15, 0.90, 1.00)),
                    (1.0, Vec3::new(0.95, 0.78, 0.35)),
                ];
                sample_gradient(&STOPS, u)
            }
            Self::RazgrizCrimson => {
                const STOPS: [(f32, Vec3); 3] = [
                    (0.0, Vec3::new(0.55, 0.08, 0.22)),
                    (0.55, Vec3::new(1.00, 0.18, 0.24)),
                    (1.0, Vec3::new(1.00, 0.68, 0.25)),
                ];
                sample_gradient(&STOPS, u)
            }
            Self::SolSquadronGold => {
                const STOPS: [(f32, Vec3); 3] = [
                    (0.0, Vec3::new(0.85, 0.42, 0.08)),
                    (0.55, Vec3::new(1.00, 0.72, 0.18)),
                    (1.0, Vec3::new(1.00, 0.95, 0.70)),
                ];
                sample_gradient(&STOPS, u)
            }
            Self::PitchClassSpectral => {
                let hue = (band_idx % 12) as f32 / 12.0;
                hsv_to_rgb(hue, 0.88, 0.95)
            }
        };

        let lifted = base.lerp(Vec3::ONE, (e - 0.85).max(0.0) * 0.25);
        lifted.to_array()
    }
}

/// Output color space / EOTF target from the Linear BT.2020 working pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputColorMode {
    /// Linear BT.2020 -> AgX -> Soft Gamut Map to SDR Rec.709 (sRGB display).
    SdrRec709,
    /// Linear BT.2020 -> AgX HDR -> Linear scRGB (`Rgba16Float`) native HDR output.
    HdrBt2020Pq,
}

impl OutputColorMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::SdrRec709 => "BT.2020 → SDR (Rec.709)",
            Self::HdrBt2020Pq => "BT.2020 → Native HDR (scRGB)",
        }
    }
}

/// Precomputed Rodrigues hue-rotation operator so inner per-dot loops execute ZERO `sin_cos()` calls!
#[derive(Clone, Copy)]
pub struct HueRotator {
    sin_a: f32,
    cos_a: f32,
    identity: bool,
}

impl HueRotator {
    #[inline]
    pub fn new(delta_turns: f32) -> Self {
        if delta_turns.abs() < 1e-4 {
            Self {
                sin_a: 0.0,
                cos_a: 1.0,
                identity: true,
            }
        } else {
            let (sin_a, cos_a) = (delta_turns * TAU).sin_cos();
            Self {
                sin_a,
                cos_a,
                identity: false,
            }
        }
    }

    #[inline]
    pub fn apply(self, rgb: [f32; 3]) -> [f32; 3] {
        if self.identity {
            return rgb;
        }
        const K: f32 = 1.0 / 3.0;
        const S3: f32 = 0.577_350_26; // 1 / sqrt(3)
        let dot_k = (rgb[0] + rgb[1] + rgb[2]) * K;
        let one_minus_c = 1.0 - self.cos_a;
        let cx = (rgb[2] - rgb[1]) * S3;
        let cy = (rgb[0] - rgb[2]) * S3;
        let cz = (rgb[1] - rgb[0]) * S3;
        [
            (rgb[0] * self.cos_a + cx * self.sin_a + dot_k * one_minus_c).clamp(0.0, 1.0),
            (rgb[1] * self.cos_a + cy * self.sin_a + dot_k * one_minus_c).clamp(0.0, 1.0),
            (rgb[2] * self.cos_a + cz * self.sin_a + dot_k * one_minus_c).clamp(0.0, 1.0),
        ]
    }
}

/// Fast Rodrigues hue rotation in RGB around the achromatic `(1,1,1)` axis.
#[inline]
pub fn shift_rgb_hue(rgb: [f32; 3], delta_turns: f32) -> [f32; 3] {
    HueRotator::new(delta_turns).apply(rgb)
}

#[inline]
pub fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn sample_gradient(stops: &[(f32, Vec3)], u: f32) -> Vec3 {
    for w in stops.windows(2) {
        if u <= w[1].0 {
            let t = ((u - w[0].0) / (w[1].0 - w[0].0).max(1e-5)).clamp(0.0, 1.0);
            return w[0].1.lerp(w[1].1, t);
        }
    }
    stops.last().map(|s| s.1).unwrap_or(Vec3::ONE)
}

pub fn hsv_to_rgb(h: f32, s: f32, v: f32) -> Vec3 {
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
