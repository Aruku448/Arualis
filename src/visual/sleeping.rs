//! Disc 2, track 12. Times are absolute seconds on the 2014 FLAC.
use super::{palette::smoothstep_f32 as ease, CameraUniform, FIELD_COLS, WAVE_HISTORY_ROWS};
use glam::{Mat4, Vec3};

#[derive(Clone, Copy, Default)]
struct Row {
    join: f32,
    pulse: f32,
    current: f32,
}

pub(crate) struct Score {
    rows: [Row; WAVE_HISTORY_ROWS],
    head: usize,
    pub particles: bool,
    pub camera: bool,
}
impl Default for Score {
    fn default() -> Self {
        Self {
            rows: [Row::default(); WAVE_HISTORY_ROWS],
            head: 0,
            particles: false,
            camera: false,
        }
    }
}

fn envelope(t: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
    ease(a, b, t) * (1.0 - ease(c, d, t))
}
fn bell(x: f32) -> f32 {
    (-0.5 * x * x).exp()
}

impl Score {
    pub(super) fn clear_history(&mut self) {
        self.rows.fill(Row::default());
    }

    pub(super) fn push(&mut self, t: f32, driver: &[f32; FIELD_COLS], bands: usize) {
        self.head = (self.head + WAVE_HISTORY_ROWS - 1) % WAVE_HISTORY_ROWS;
        let row = &mut self.rows[self.head];
        // No attribution has yet been confirmed. This cue displaces the sea only.
        let band_energy = |hz: f32| {
            let band = 57.0 + 12.0 * (hz / 440.0).log2();
            let c = ((band - 4.0) / (bands - 8) as f32 * (FIELD_COLS - 1) as f32).round() as usize;
            driver[c.min(FIELD_COLS - 1)]
        };
        let lead = (band_energy(495.) + band_energy(990.)) * 0.5;
        let bass = (band_energy(55.) + band_energy(110.) + band_energy(165.)) / 3.;
        row.join = envelope(t, 338.6, 340.04, 346.8, 354.);
        row.pulse = bell((t - 339.99) / 0.11) * bass + 0.45 * bell((t - 339.65) / 0.055) * lead;
        // First pass reaches out. The return retraces the same contour in reverse.
        row.current = lead
            * (envelope(t, 145.6, 146.4, 154.6, 156.)
                - envelope(t, 216.18, 216.98, 225.18, 226.58));
    }
    fn pair(&self, r: usize) -> (&Row, &Row) {
        (
            &self.rows[(self.head + r) % WAVE_HISTORY_ROWS],
            &self.rows[(self.head + r.saturating_sub(1)) % WAVE_HISTORY_ROWS],
        )
    }
    pub(super) fn displace(&self, r: usize, f: f32, x: f32, y: f32, e: f32) -> (f32, f32) {
        if !self.particles || r == 0 {
            return (x, y);
        }
        let (a, b) = self.pair(r);
        let join = a.join + (b.join - a.join) * f;
        let pulse = a.pulse + (b.pulse - a.pulse) * f;
        let current = a.current + (b.current - a.current) * f;
        if join + pulse + current.abs() == 0. {
            return (x, y);
        }
        let near = ease(0., 12., r as f32) * bell(x / 10.);
        let fold = join * near * (0.48 + 0.23 * e);
        let drift = current * near * (r as f32 * 0.07).sin() * (1. + 3. * e);
        (
            x * (1. - fold) + drift,
            y + near * (1.8 * join + 4.6 * pulse) * (0.35 + e),
        )
    }

    pub(crate) fn frame(&self, cam: &mut CameraUniform, t: f32, aspect: f32, orbit: [f32; 3]) {
        let [x, y, z, aim, h, fov] = pose(t);
        let eye = Vec3::new(x, y, z);
        let target = Vec3::new(aim, h, -19.0);
        let [yaw, pitch, zoom] = orbit;
        let d = eye - target;
        let angle = (d.y / d.length()).asin() + pitch;
        let az = d.x.atan2(d.z) + yaw;
        let eye = target
            + Vec3::new(az.sin() * angle.cos(), angle.sin(), az.cos() * angle.cos())
                * (d.length() * zoom);
        let eye = eye.max(Vec3::new(f32::NEG_INFINITY, 3.0, f32::NEG_INFINITY));
        let forward = (target - eye).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let projection = Mat4::perspective_rh(fov.to_radians(), aspect, 0.2, 280.0);
        cam.view_proj = (projection * Mat4::look_at_rh(eye, target, up)).to_cols_array_2d();
        let rack = envelope(t, 340.2, 344.4, 346.0, 350.0);
        cam.camera_pos = eye
            .extend((eye.distance(target) - rack * 19.0).max(12.0))
            .to_array();
        cam.camera_right = right.extend(0.0).to_array();
        cam.camera_up = up.extend(0.0).to_array();
    }
}

// Eye xyz, target xy and vertical field of view. Match the two returns in opposite directions.
fn pose(t: f32) -> [f32; 6] {
    const KEYS: &[(f32, [f32; 6])] = &[
        (0., [-12., 7., 35., -3., 6., 57.]),
        (28., [2., 5., 23., 2., 6., 53.]),
        (55., [25., 10., 17., -4., 5., 55.]),
        (84., [-6., 6., 22., -6., 6., 50.]),
        (90., [-12., 5., 19., -6., 6., 48.]),
        (94., [-17., 14., 28., -3., 6., 62.]),
        (120., [24., 19., 21., 4., 5., 56.]),
        (146., [-21., 7., 18., -4., 6., 49.]),
        (156., [21., 7., 18., 4., 6., 49.]),
        (162., [26., 9., 21., 5., 6., 55.]),
        (186., [-5., 17., 30., -4., 5., 58.]),
        (216.58, [21., 7., 18., 4., 6., 49.]),
        (226.58, [-21., 7., 18., -4., 6., 49.]),
        (242., [-30., 11., 12., 0., 5., 58.]),
        (267., [13., 19., 24., 3., 5., 56.]),
        (276., [20., 9., 18., 0., 6., 52.]),
        (300., [6., 5., 24., -3., 6., 47.]),
        (320., [-13., 6., 23., -6., 6., 48.]),
        (338.55, [0., 5., 16., 0., 5., 44.]),
        (339.95, [0., 5., 16., 0., 5., 44.]),
        (342.6, [0., 11., 30., 0., 6., 57.]),
        (346.8, [0., 11., 30., 0., 6., 57.]),
        (355., [29., 14., 14., 0., 5., 55.]),
        (370., [-5., 9., 26., -1., 6., 54.]),
        (382., [-24., 15., 21., 2., 6., 59.]),
        (395., [0., 7., 27., 0., 6., 54.]),
        (428.2, [0., 5., 42., 0., 5., 49.]),
    ];
    for w in KEYS.windows(2) {
        let [(a, p), (b, q)] = [w[0], w[1]];
        if t <= b {
            let k = ease(a, b, t);
            return std::array::from_fn(|i| p[i] + (q[i] - p[i]) * k);
        }
    }
    KEYS.last().unwrap().1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_phrase_changes_direction_without_changing_palette() {
        let mut score = Score {
            particles: true,
            ..Score::default()
        };
        for (t, sign) in [(149., 1.), (219.58, -1.)] {
            for _ in 0..20 {
                score.push(t, &[0.5; FIELD_COLS], 125);
            }
            assert!(score.displace(14, 0., 0., 3., 0.5).0 * sign > 0.);
            assert_eq!(score.displace(0, 0., 0., 3., 0.5), (0., 3.));
        }
    }

    #[test]
    fn the_return_is_mirrored() {
        for i in 0..=100 {
            let offset = i as f32 / 10.;
            let a = pose(146. + offset);
            let b = pose(216.58 + offset);
            assert!((a[0] + b[0]).abs() < 0.001);
            assert!((a[3] + b[3]).abs() < 0.001);
            assert_eq!(a[5], b[5]);
        }
    }
}
