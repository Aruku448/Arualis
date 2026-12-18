use super::{CameraDirector, ShotKind};

impl CameraDirector {
    pub(super) fn can_leave_take(&self) -> bool {
        let exit_progress = match self.current_shot {
            // Let the climb and lens tightening settle after the low pass.
            ShotKind::OneTakeJetFlyover => 0.94,
            // Hold through the peak of the dolly zoom and most of its return.
            ShotKind::OneTakeDollyZoomArc => 0.95,
            // At this point smootherstep has covered about 97% of the sweep.
            ShotKind::OneTakeHorizonSweep => 0.85,
            _ => return true,
        };
        self.shot_elapsed >= self.shot_duration.max(1.0) * exit_progress
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visual::CameraSequencePace;

    #[test]
    fn long_takes_open_for_cuts_after_their_signature_move() {
        let mut director = CameraDirector::new();

        for (shot, exit_progress) in [
            (ShotKind::OneTakeJetFlyover, 0.94),
            (ShotKind::OneTakeDollyZoomArc, 0.95),
            (ShotKind::OneTakeHorizonSweep, 0.85),
        ] {
            director.current_shot = shot;
            for duration in [14.0, 26.0] {
                director.shot_duration = duration;
                let exit_time = duration * exit_progress;
                director.shot_elapsed = exit_time - 0.01;
                assert!(!director.can_leave_take(), "{shot:?}");
                director.shot_elapsed = exit_time;
                assert!(director.can_leave_take(), "{shot:?}");
            }
        }
    }

    #[test]
    fn ordinary_shot_can_leave_immediately() {
        let director = CameraDirector::new();
        assert!(director.can_leave_take());
    }

    #[test]
    fn manual_cut_skips_long_take_protection() {
        let mut director = CameraDirector::new();
        let shot = ShotKind::OneTakeJetFlyover;
        director.begin_shot(shot, CameraSequencePace::Middle);

        assert!(!director.can_leave_take());
        director.cut_next_shot(120.0, CameraSequencePace::Middle);
        assert_ne!(director.current_shot, shot);
        assert!(director.pending_cut);
    }

    fn tick(d: &mut CameraDirector, phrase: Option<(usize, f32)>, drag: bool) -> bool {
        let pose = d.step(
            1.0 / 60.0,
            0.0,
            CameraSequencePace::Long,
            120.0,
            0.2,
            0.0,
            0.0,
            true,
            0.7,
            phrase,
            None,
            -23.8,
            drag,
            0.0,
            0.0,
            1.0,
        );
        d.apply_pose(1.0 / 60.0, pose, 1.5);
        pose.hard_cut
    }

    #[test]
    fn late_lyrics_and_seek_do_not_cut_a_long_vocal() {
        let mut d = CameraDirector::new();
        let start = d.current_shot;
        d.shot_elapsed = 22.0;
        for idx in [8, 17, 3] {
            tick(&mut d, Some((idx, 8.0)), false);
            assert_eq!(d.current_shot, start);
        }
        d.resync_lyrics();
        tick(&mut d, None, false);
        for _ in 0..600 {
            tick(&mut d, Some((4, 8.0)), false);
            assert_eq!(d.current_shot, start);
        }
        tick(&mut d, Some((5, 8.0)), false);
        assert_ne!(d.current_shot, start);
    }

    #[test]
    fn manual_next_interrupts_a_glide_and_drag_suppresses_auto_cuts() {
        let mut d = CameraDirector::new();
        d.shot_elapsed = 22.0;
        tick(&mut d, None, true);
        assert_eq!(d.current_shot, ShotKind::HorizonEstablishing);
        assert!(!tick(&mut d, None, false));
        assert!(d.transition.is_some());
        d.cut_next_shot(120.0, CameraSequencePace::Long);
        assert!(tick(&mut d, None, false));
        assert!(d.transition.is_none());
    }
}
