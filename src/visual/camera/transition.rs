//! Transitions run in director space, before the user's orbit and zoom.
use super::{smootherstep, CameraPose, CameraSequencePace, Vec3};

pub(super) struct Transition {
    from: CameraPose,
    elapsed: f32,
    duration: f32,
    arc: bool,
}

impl Transition {
    /// None requests a clean edit. Avoid jump cuts between almost identical views.
    pub(super) fn plan(
        from: CameraPose,
        to: CameraPose,
        pace: CameraSequencePace,
        accent: bool,
    ) -> Option<Self> {
        let angle = (from.pos - from.target)
            .angle_between(to.pos - to.target)
            .to_degrees();
        let lens = (from.fov_deg - to.fov_deg).abs();
        let travel = from.pos.distance(to.pos);
        let distinct = angle > 12.0 || lens > 10.0 || travel > 12.0;
        let crisp =
            pace == CameraSequencePace::Short || (pace == CameraSequencePace::Middle && accent);
        if distinct && crisp {
            return None;
        }

        // Bound the apparent speed of large crosses and wide-to-telephoto moves.
        let span = (angle / 24.0).max(lens / 19.0).max(travel / 16.0);
        let duration = match pace {
            CameraSequencePace::Short => 0.65 + span * 0.45,
            CameraSequencePace::Long => 1.55 + span * 0.94,
            _ => 0.95 + span * 0.85,
        };
        Some(Self {
            from,
            elapsed: 0.0,
            duration: duration.min(4.0),
            arc: angle > 15.0 || travel > 17.0,
        })
    }

    /// Follow the moving destination, matching its velocity as the blend ends.
    pub(super) fn sample(&mut self, dt: f32, to: CameraPose) -> CameraPose {
        self.elapsed += dt;
        let t = smootherstep(self.elapsed / self.duration);
        let from = self.from;
        let target = from.target.lerp(to.target, t);
        let mix = |a: f32, b: f32| a + (b - a) * t;
        let pos = if self.arc {
            // Interpolate around the subject, not through it. Orbit offsets are
            // applied afterwards, so both endpoints are in front of the horizon.
            let a = from.pos - from.target;
            let b = to.pos - to.target;
            let yaw = mix(a.x.atan2(a.z), b.x.atan2(b.z));
            let radius = mix(a.x.hypot(a.z), b.x.hypot(b.z));
            target + Vec3::new(radius * yaw.sin(), mix(a.y, b.y), radius * yaw.cos())
        } else {
            from.pos.lerp(to.pos, t)
        };
        CameraPose {
            pos,
            target,
            fov_deg: mix(from.fov_deg, to.fov_deg),
            roll_rad: mix(from.roll_rad, to.roll_rad),
            focal_dist: mix(from.focal_dist, to.focal_dist),
            hard_cut: false,
        }
    }

    pub(super) fn finished(&self) -> bool {
        self.elapsed >= self.duration
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use CameraSequencePace::{Long, Middle, Short};

    fn pose(x: f32) -> CameraPose {
        let pos = Vec3::new(x, 5.0, 28.0);
        CameraPose {
            pos,
            target: Vec3::ZERO,
            fov_deg: 55.0,
            roll_rad: 0.0,
            focal_dist: pos.length(),
            hard_cut: false,
        }
    }

    #[test]
    fn close_views_blend_and_only_distinct_views_can_snap() {
        let from = pose(-17.0);
        let near = pose(-15.0);
        let far = pose(17.0);
        assert!(!Transition::plan(from, near, Short, true).unwrap().arc);
        assert!(Transition::plan(from, far, Short, false).is_none());
        assert!(Transition::plan(from, far, Middle, true).is_none());
        assert!(Transition::plan(from, far, Middle, false).unwrap().arc);
        assert!(Transition::plan(from, far, Long, true).unwrap().arc);
    }

    #[test]
    fn arc_keeps_distance_and_lands_on_the_moving_shot_at_any_refresh_rate() {
        let from = pose(-17.0);
        let mut to = pose(17.0);
        to.fov_deg = 35.0;
        for hz in [30, 60, 180] {
            let mut blend = Transition::plan(from, to, Long, false).unwrap();
            let dt = 1.0 / hz as f32;
            let mut last = from;
            while !blend.finished() {
                let next = blend.sample(dt, to);
                let step = last.pos.angle_between(next.pos).to_degrees();
                assert!(step < 45.0 * dt);
                assert!((next.pos.length() - from.pos.length()).abs() < 0.001);
                last = next;
            }
            assert!((last.fov_deg - 35.0).abs() < 0.001);
            to.pos.x += 0.25;
            assert!(blend.sample(dt, to).pos.distance(to.pos) < 0.001);
            to.pos.x -= 0.25;
        }
    }
}
