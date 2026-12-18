//! Timing for the cover/lyrics handoff. No window, renderer or wall clock required.
use super::{ease_out_cubic, smoothstep_unit};
use crate::streaming::{lyrics::LyricLine, LocalCoverCues};

#[derive(Clone, Copy)]
pub(super) struct Frame<'a> {
    pub title: &'a str,
    pub track_version: u64,
    pub lines: &'a [LyricLine],
    pub show_lyrics: bool,
    pub local_cues: Option<LocalCoverCues>,
    pub has_track: bool,
    pub active_playing: bool,
    pub new_album_arrived: bool,
    pub cur_sec: f64,
    pub total_sec: f64,
    pub adj_pos: f64,
    pub bpm: f32,
    pub rms: f32,
}

#[derive(Debug, PartialEq)]
pub(super) enum Cue {
    None,
    NudgeChord,
    Climax,
}

pub(super) struct Presentation {
    pub cover_alpha: f32,
    pub lyrics_alpha: f32,
    pub title_progress: f32,
    pub color_ripple: [f32; 4],
    pub cue: Cue,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Episode {
    Intro,
    QuietWindow,
    Interlude(usize),
    Outro,
}

impl Frame<'_> {
    fn episode(&self, beat: f64, limit: f32, calm: f32) -> Option<Episode> {
        let Some(first) = self.lines.first() else {
            return if self.cur_sec < limit as f64 {
                Some(Episode::Intro)
            } else if self.local_cues.is_some_and(|cues| {
                cues.instrumental
                    && cues
                        .quiet_window
                        .is_some_and(|(start, end)| self.cur_sec >= start && self.cur_sec < end)
            }) {
                Some(Episode::QuietWindow)
            } else if self.total_sec > 20.0 && self.cur_sec >= self.total_sec - 5.0 && calm > 1.2 {
                Some(Episode::Outro)
            } else {
                None
            };
        };

        // Leave time for the lyrics to appear before vocals resume.
        let prep = (beat * 4.0).clamp(2.8, 3.8);
        if first.time_sec >= (beat * 8.0).max(prep + 2.8) && self.adj_pos < first.time_sec - prep {
            return Some(Episode::Intro);
        }
        let min_bridge = (beat * 16.0).max(14.0);
        for (i, pair) in self.lines.windows(2).enumerate() {
            let start = pair[0].end_sec.max(pair[0].time_sec + 1.5);
            let end = pair[1].time_sec;
            if end - start >= min_bridge && self.adj_pos > start + 2.6 && self.adj_pos < end - prep
            {
                return Some(Episode::Interlude(i));
            }
        }
        let last = self.lines.last()?;
        let end = last.end_sec.max(last.time_sec + 2.5);
        let wait = (beat * 6.0).clamp(3.0, 5.5);
        let quiet = (beat * 3.0).clamp(1.2, 2.5) as f32;
        (self.adj_pos > end + wait && calm >= quiet).then_some(Episode::Outro)
    }
}

pub(super) struct Stage {
    last_title_text: String,
    title_transition: f32,
    /// `0.0` shows lyrics, `1.0` shows the cover.
    stage_mix: f32,
    stage_mix_vel: f32,
    ripple_prog: f32,
    ripple_origin: [f32; 2],
    ripple_scale: f32,
    track_avg_rms: f32,
    outro_calm_secs: f32,
    last_interlude_key: Option<(u64, usize)>,
    showcase_episode_key: Option<(u64, Episode)>,
    showcase_episode_secs: f32,
    was_want_showcase: bool,
    was_in_long_interlude: bool,
}

impl Default for Stage {
    fn default() -> Self {
        Self {
            last_title_text: String::new(),
            title_transition: 1.0,
            stage_mix: 0.0,
            stage_mix_vel: 0.0,
            ripple_prog: 1.0,
            ripple_origin: [0.32, 0.28],
            ripple_scale: 0.0,
            track_avg_rms: 0.08,
            outro_calm_secs: 0.0,
            last_interlude_key: None,
            showcase_episode_key: None,
            showcase_episode_secs: 0.0,
            was_want_showcase: false,
            was_in_long_interlude: false,
        }
    }
}

impl Stage {
    pub fn palette_changed(&mut self) {
        self.ripple_prog = 0.0;
        self.ripple_origin = [0.82, 0.45];
        self.ripple_scale = 0.85;
    }

    pub fn update(&mut self, frame: Frame<'_>, dt_clamped: f32) -> Presentation {
        let Frame {
            title,
            track_version,
            show_lyrics,
            has_track,
            active_playing,
            new_album_arrived,
            cur_sec,
            total_sec,
            bpm,
            rms,
            ..
        } = frame;
        let mut cue = Cue::None;
        let beat_sec = 60.0 / bpm.clamp(55.0, 200.0) as f64;
        if title != self.last_title_text {
            self.last_title_text = title.to_owned();
            self.title_transition = 0.0;
            self.track_avg_rms = 0.08;
            self.outro_calm_secs = 0.0;
        }
        if self.title_transition < 1.0 {
            self.title_transition = (self.title_transition + dt_clamped / 0.28).min(1.0);
        }
        let title_t = ease_out_cubic(self.title_transition);

        // Estimate track loudness from active playback above the noise floor.
        if active_playing && rms > 0.008 {
            let rms_k = 1.0 - (-dt_clamped * 0.45).exp();
            self.track_avg_rms += (rms - self.track_avg_rms) * rms_k;
        }
        let calm_thresh = (self.track_avg_rms * 0.28).clamp(0.007, 0.032);
        if rms < calm_thresh {
            self.outro_calm_secs = (self.outro_calm_secs + dt_clamped).min(12.0);
        } else {
            self.outro_calm_secs = (self.outro_calm_secs - dt_clamped * 3.5).max(0.0);
        }

        // Live sources retain the existing two-second fallback. For local
        // playback let a hard ending finish uninterrupted, even on the last beat.
        let hold_outro = match frame.local_cues {
            None => total_sec > 5.0 && cur_sec >= total_sec - 2.0,
            Some(cues) => {
                cues.fade_start.is_some_and(|start| cur_sec >= start)
                    && frame
                        .lines
                        .last()
                        .is_none_or(|last| frame.adj_pos > last.end_sec.max(last.time_sec + 2.5))
            }
        };

        let limit = (beat_sec * 16.0).clamp(7.0, 11.0) as f32;
        let mut interlude_key = None;
        let want_showcase = if !has_track {
            false
        } else if !active_playing || hold_outro {
            true
        } else if let Some(episode) = frame.episode(beat_sec, limit, self.outro_calm_secs) {
            if let Episode::Interlude(index) = episode {
                interlude_key = Some((track_version, index));
            }
            let key = Some((track_version, episode));
            if self.showcase_episode_key != key {
                self.showcase_episode_key = key;
                self.showcase_episode_secs = 0.0;
            }
            self.showcase_episode_secs += dt_clamped;
            self.showcase_episode_secs < limit
        } else {
            false
        };
        let is_long_interlude = interlude_key.is_some();

        let showcase_just_emerged =
            want_showcase && !self.was_want_showcase && self.stage_mix < 0.25;
        let long_interlude_just_ended =
            self.was_in_long_interlude && !is_long_interlude && active_playing && !hold_outro;

        // Higher-priority events also suppress cues from the branches below them.
        let ripple = if new_album_arrived && has_track {
            let origin = if want_showcase {
                [0.34, 0.25]
            } else {
                [0.27, 0.90]
            };
            Some((origin, 1.0))
        } else if long_interlude_just_ended && has_track {
            cue = Cue::Climax;
            Some(([0.50, 0.46], 0.92))
        } else if is_long_interlude && interlude_key != self.last_interlude_key {
            self.last_interlude_key = interlude_key;
            cue = Cue::NudgeChord;
            Some(([0.34, 0.25], 0.72))
        } else {
            (showcase_just_emerged && has_track).then_some(([0.34, 0.25], 0.72))
        };
        if let Some((origin, scale)) = ripple {
            self.ripple_prog = 0.0;
            self.ripple_origin = origin;
            self.ripple_scale = scale;
        }
        self.was_want_showcase = want_showcase;
        self.was_in_long_interlude = is_long_interlude;
        if self.ripple_prog < 1.0 {
            self.ripple_prog = (self.ripple_prog + dt_clamped / 1.45).min(1.0);
        }
        let rip_eased = {
            let u = 1.0 - self.ripple_prog.clamp(0.0, 1.0);
            1.0 - u * u * u * u
        };
        let rip_strength = if self.ripple_prog < 1.0 {
            self.ripple_scale * (1.0 - smoothstep_unit((self.ripple_prog - 0.72) / 0.28))
        } else {
            0.0
        };

        // Critically damped spring with a faster return to lyrics.
        let (mix_target, omega) = if want_showcase {
            (1.0, 6.2)
        } else {
            (0.0, 8.4)
        };
        let damping = 1.0 + 2.0 * dt_clamped * omega;
        let stiffness_dt = dt_clamped * (omega * omega);
        let stiffness_dt_sq = dt_clamped * stiffness_dt;
        let det_inv = 1.0 / (damping + stiffness_dt_sq);
        let next_mix = (damping * self.stage_mix
            + dt_clamped * self.stage_mix_vel
            + stiffness_dt_sq * mix_target)
            * det_inv;
        self.stage_mix_vel =
            (self.stage_mix_vel + stiffness_dt * (mix_target - self.stage_mix)) * det_inv;
        self.stage_mix = next_mix.clamp(0.0, 1.0);
        if (self.stage_mix - mix_target).abs() < 0.003 && self.stage_mix_vel.abs() < 0.01 {
            self.stage_mix = mix_target;
            self.stage_mix_vel = 0.0;
        }

        let cover_alpha = smoothstep_unit((self.stage_mix - 0.34) / 0.66);
        let lyrics_vis = if show_lyrics {
            smoothstep_unit((0.62 - self.stage_mix) / 0.62)
        } else {
            0.0
        };

        Presentation {
            cover_alpha,
            lyrics_alpha: lyrics_vis,
            title_progress: title_t,
            color_ripple: [
                self.ripple_origin[0],
                self.ripple_origin[1],
                rip_eased,
                rip_strength,
            ],
            cue,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(lines: &[LyricLine], pos: f64) -> Frame<'_> {
        Frame {
            title: "Track",
            track_version: 1,
            lines,
            show_lyrics: !lines.is_empty(),
            local_cues: None,
            has_track: true,
            active_playing: true,
            new_album_arrived: false,
            cur_sec: pos,
            total_sec: 100.0,
            adj_pos: pos,
            bpm: 120.0,
            rms: 0.2,
        }
    }

    fn line(start: f64) -> LyricLine {
        LyricLine {
            time_sec: start,
            end_sec: start + 3.0,
            text: "line".into(),
            words: vec![],
            translation: None,
        }
    }

    fn advance(stage: &mut Stage, input: Frame<'_>, seconds: usize) -> Presentation {
        (0..seconds * 60)
            .map(|_| stage.update(input, 1.0 / 60.0))
            .last()
            .unwrap()
    }

    #[test]
    fn opening_times_out_but_pause_and_end_hold_cover() {
        let mut stage = Stage::default();
        let mut input = frame(&[], 1.0);
        assert!(advance(&mut stage, input, 2).cover_alpha > 0.99);
        assert_eq!(advance(&mut stage, input, 9).cover_alpha, 0.0);
        input.active_playing = false;
        assert_eq!(advance(&mut stage, input, 12).cover_alpha, 1.0);
        assert_eq!(advance(&mut stage, frame(&[], 99.0), 12).cover_alpha, 1.0);
    }

    #[test]
    fn lyrics_prepare_before_vocals_and_respect_visibility() {
        let mut stage = Stage::default();
        let lines = [line(10.0)];
        assert_eq!(advance(&mut stage, frame(&lines, 1.0), 2).lyrics_alpha, 0.0);
        let mut input = frame(&lines, 7.5);
        assert_eq!(advance(&mut stage, input, 2).lyrics_alpha, 1.0);
        input.show_lyrics = false;
        assert_eq!(stage.update(input, 0.016).lyrics_alpha, 0.0);
    }

    #[test]
    fn interlude_cues_fire_once_even_after_cover_times_out() {
        let mut stage = Stage::default();
        let lines = [line(1.0), line(40.0)];
        let gap = frame(&lines, 10.0);
        assert_eq!(stage.update(gap, 0.016).cue, Cue::NudgeChord);
        assert_eq!(stage.update(gap, 0.016).cue, Cue::None);
        assert_eq!(advance(&mut stage, gap, 11).cover_alpha, 0.0);
        let vocals = frame(&lines, 38.0);
        assert_eq!(stage.update(vocals, 0.016).cue, Cue::Climax);
        assert_eq!(stage.update(vocals, 0.016).cue, Cue::None);
    }

    #[test]
    fn late_credits_do_not_interrupt_intro_or_restart_it_during_singing() {
        let lyrics = crate::streaming::lyrics::parse_lrc(
            "[00:01]Arranger： Maurits\n[00:17]First vocal line",
        );
        let mut stage = Stage::default();
        assert_eq!(advance(&mut stage, frame(&[], 0.0), 2).cover_alpha, 1.0);
        let lines = lyrics.stage_lines();
        assert_eq!(advance(&mut stage, frame(lines, 3.0), 2).cover_alpha, 1.0);
        let mut vocal = frame(lines, 17.0);
        vocal.new_album_arrived = true;
        assert_eq!(advance(&mut stage, vocal, 2).lyrics_alpha, 1.0);
    }

    #[test]
    fn local_quiet_window_requires_instrumental_evidence_and_yields_to_lyrics() {
        let mut input = frame(&[], 44.0);
        let mut cues = LocalCoverCues {
            quiet_window: Some((40.0, 53.0)),
            ..Default::default()
        };
        let mut stage = Stage::default();
        assert_eq!(advance(&mut stage, input, 2).cover_alpha, 0.0);
        input.local_cues = Some(cues);
        assert_eq!(advance(&mut stage, input, 2).cover_alpha, 0.0);
        cues.instrumental = true;
        input.local_cues = Some(cues);
        assert_eq!(advance(&mut stage, input, 2).cover_alpha, 1.0);
        let lines = [line(43.0)];
        let singing = Frame {
            local_cues: Some(cues),
            ..frame(&lines, 44.0)
        };
        assert_eq!(advance(&mut stage, singing, 2).lyrics_alpha, 1.0);
    }

    #[test]
    fn local_fade_respects_final_vocals_and_hard_endings() {
        let mut stage = Stage::default();
        let mut input = frame(&[], 99.0);
        input.local_cues = Some(LocalCoverCues::default());
        assert_eq!(advance(&mut stage, input, 2).cover_alpha, 0.0);
        let fade = Some(LocalCoverCues {
            fade_start: Some(93.0),
            ..Default::default()
        });
        let lines = [line(94.0)];
        let singing = Frame {
            local_cues: fade,
            ..frame(&lines, 95.0)
        };
        assert_eq!(advance(&mut stage, singing, 2).lyrics_alpha, 1.0);
        let ended = Frame {
            local_cues: fade,
            ..frame(&lines, 98.0)
        };
        assert_eq!(advance(&mut stage, ended, 2).cover_alpha, 1.0);
    }

    #[test]
    fn energetic_outro_waits_for_quiet() {
        let mut stage = Stage::default();
        let lines = [line(1.0)];
        let mut input = frame(&lines, 80.0);
        assert_eq!(advance(&mut stage, input, 4).cover_alpha, 0.0);
        input.rms = 0.0;
        assert_eq!(advance(&mut stage, input, 4).cover_alpha, 1.0);
    }
}
