//! Desktop output recovery. The event loop owns the stream. A route change
//! must not cancel an import, restart a decoder or act like a user pause.
use super::AudioEngine;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) struct Recovery {
    next: Instant,
    attempts: usize,
    pub(super) calibrating: bool,
}

impl AudioEngine {
    pub(super) fn disconnect_output(&self) {
        self.close_stream();
        let mut ctrl = self.lock_control();
        if ctrl.recovery.is_some() {
            return;
        }
        ctrl.play_after_load = ctrl.playing || (ctrl.loading_track && ctrl.play_after_load);
        if ctrl.loading_track || ctrl.playing || ctrl.pending_advance() || ctrl.calibration_active {
            ctrl.recovery = Some(Recovery {
                next: Instant::now() + Duration::from_millis(250),
                attempts: 0,
                calibrating: ctrl.calibration_active,
            });
        }
        ctrl.playing = false;
        ctrl.calibration_active = false;
        ctrl.prepared = None;
    }

    pub fn reopen_output(&self, route: &super::route::OutputRoute) {
        // A timed retry can beat the route monitor. Do not tear down a
        // working replacement when its notification finally reaches the UI.
        let bound = {
            let stream = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            if stream.as_ref().is_some_and(|s| s.route == *route) {
                return;
            }
            stream.is_some()
        };
        if bound {
            self.disconnect_output();
        }
        // A positive route notification can arrive before or after the old
        // stream's error callback. Both orders must converge on one restart.
        if let Some(recovery) = self.lock_control().recovery.as_mut() {
            recovery.next = Instant::now();
        }
        if let Some(err) = self.retry_output(Instant::now()) {
            self.lock_control().last_decode_error = Some(err);
        }
    }

    pub(super) fn retry_output(&self, now: Instant) -> Option<String> {
        let mut plan = {
            let mut ctrl = self.lock_control();
            let plan = ctrl.recovery?;
            // Let the decoder finish first. Its prepared converter may target
            // the old device, and a paused selection must stay paused.
            if ctrl.loading_track || now < plan.next {
                return None;
            }
            ctrl.recovery = None;
            if !plan.calibrating
                && !ctrl.pending_advance()
                && (!ctrl.play_after_load || ctrl.active_track.is_none())
            {
                return None;
            }
            plan
        };
        match self.ensure_output_stream() {
            Ok(_) => {
                let mut ctrl = self.lock_control();
                ctrl.playing = ctrl.play_after_load && ctrl.active_track.is_some();
                ctrl.playhead_updated_at = Instant::now();
                ctrl.calibration_active = plan.calibrating;
                ctrl.calibration_last_tick = None;
                ctrl.calibration_tick_count = 0;
                ctrl.calibration_beat_in_bar = 0;
                None
            }
            Err(err) => {
                // Avoid blocking sleeps or opening an absent device every frame.
                let delay = [500, 1_000, 2_000].get(plan.attempts).copied();
                if let Some(ms) = delay {
                    plan.next = Instant::now() + Duration::from_millis(ms);
                    plan.attempts += 1;
                    self.lock_control().recovery = Some(plan);
                    None
                } else {
                    let mut ctrl = self.lock_control();
                    ctrl.pending_auto_advance = None;
                    ctrl.play_after_load = false;
                    Some(format!("音频输出恢复失败 · {err}"))
                }
            }
        }
    }
}
