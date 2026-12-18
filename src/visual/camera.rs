mod cutting;
mod transition;

use glam::{Mat4, Vec3};
use transition::Transition;

use crate::streaming::color_extract::CoverVisualMood;

use super::CameraSequencePace;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SongEmotion {
    Calm,
    Verse,
    BuildUp,
    Climax,
}

impl SongEmotion {
    pub fn label(self) -> &'static str {
        match self {
            SongEmotion::Calm => "静谧铺垫",
            SongEmotion::Verse => "主歌叙事",
            SongEmotion::BuildUp => "情绪蓄力",
            SongEmotion::Climax => "副歌高潮",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShotFraming {
    Wide,
    Telephoto,
    LongTake,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShotSide {
    Left,
    Center,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShotAltitude {
    Low,
    Mid,
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShotKind {
    // 7 Wide Shots (广角 / 情绪覆盖)
    HorizonEstablishing,
    WidePanoramicDrift,
    PoeticHorizonDrift,
    WideHighOverview,
    LowSeaSkim,
    WideWingSweep,
    OutroSlowPullBack,
    // 6 Compressed Telephoto Shots (长焦)
    WingmanDiagRight,
    WingmanDiagLeft,
    TelephotoCenterPush,
    WarmIntimateTelephoto,
    TelephotoLowCrestZoom,
    TelephotoHighSymmetric,
    // 3 Showstopper Continuous One-Take Long Shots (炫技长镜头)
    OneTakeJetFlyover,
    OneTakeDollyZoomArc,
    OneTakeHorizonSweep,
}

impl ShotKind {
    pub const ALL: [ShotKind; 16] = [
        ShotKind::HorizonEstablishing,
        ShotKind::WidePanoramicDrift,
        ShotKind::PoeticHorizonDrift,
        ShotKind::WideHighOverview,
        ShotKind::LowSeaSkim,
        ShotKind::WideWingSweep,
        ShotKind::OutroSlowPullBack,
        ShotKind::WingmanDiagRight,
        ShotKind::WingmanDiagLeft,
        ShotKind::TelephotoCenterPush,
        ShotKind::WarmIntimateTelephoto,
        ShotKind::TelephotoLowCrestZoom,
        ShotKind::TelephotoHighSymmetric,
        ShotKind::OneTakeJetFlyover,
        ShotKind::OneTakeDollyZoomArc,
        ShotKind::OneTakeHorizonSweep,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ShotKind::HorizonEstablishing => "广角 · 地平线推进",
            ShotKind::WidePanoramicDrift => "广角 · 地平线史诗横移",
            ShotKind::PoeticHorizonDrift => "广角 · 诗意静谧慢移",
            ShotKind::WideHighOverview => "广角 · 高位光海鸟瞰",
            ShotKind::LowSeaSkim => "广角 · 低空贴波掠飞",
            ShotKind::WideWingSweep => "广角 · 翼尖大弧切入",
            ShotKind::OutroSlowPullBack => "广角 · 片尾远景缓拉",
            ShotKind::WingmanDiagRight => "长焦 · 斜 40° 俯拍 (右)",
            ShotKind::WingmanDiagLeft => "长焦 · 斜 40° 俯拍 (左)",
            ShotKind::TelephotoCenterPush => "长焦 · 中轴压缩推进",
            ShotKind::WarmIntimateTelephoto => "长焦 · 暖调近景凝视",
            ShotKind::TelephotoLowCrestZoom => "长焦 · 贴海仰望主峰",
            ShotKind::TelephotoHighSymmetric => "长焦 · 高位对称缓降",
            ShotKind::OneTakeJetFlyover => "★长镜头 · 掠海俯冲压坡拉起",
            ShotKind::OneTakeDollyZoomArc => "★长镜头 · 螺旋变焦炫技",
            ShotKind::OneTakeHorizonSweep => "★长镜头 · 地平线大横掠",
        }
    }

    fn framing(self) -> ShotFraming {
        match self {
            ShotKind::HorizonEstablishing
            | ShotKind::WidePanoramicDrift
            | ShotKind::PoeticHorizonDrift
            | ShotKind::WideHighOverview
            | ShotKind::LowSeaSkim
            | ShotKind::WideWingSweep
            | ShotKind::OutroSlowPullBack => ShotFraming::Wide,
            ShotKind::WingmanDiagRight
            | ShotKind::WingmanDiagLeft
            | ShotKind::TelephotoCenterPush
            | ShotKind::WarmIntimateTelephoto
            | ShotKind::TelephotoLowCrestZoom
            | ShotKind::TelephotoHighSymmetric => ShotFraming::Telephoto,
            ShotKind::OneTakeJetFlyover
            | ShotKind::OneTakeDollyZoomArc
            | ShotKind::OneTakeHorizonSweep => ShotFraming::LongTake,
        }
    }

    fn side(self) -> ShotSide {
        match self {
            ShotKind::WingmanDiagLeft => ShotSide::Left,
            ShotKind::WingmanDiagRight | ShotKind::WideWingSweep => ShotSide::Right,
            _ => ShotSide::Center,
        }
    }

    fn altitude(self) -> ShotAltitude {
        match self {
            ShotKind::LowSeaSkim | ShotKind::TelephotoLowCrestZoom => ShotAltitude::Low,
            ShotKind::WideHighOverview
            | ShotKind::TelephotoHighSymmetric
            | ShotKind::WingmanDiagRight
            | ShotKind::WingmanDiagLeft
            | ShotKind::OutroSlowPullBack => ShotAltitude::High,
            _ => ShotAltitude::Mid,
        }
    }

    /// Sign of strong Dutch roll (`-1`, `0`, `+1`) so we never hard-cut opposite steep rolls!
    fn roll_sign(self) -> i8 {
        match self {
            ShotKind::WingmanDiagLeft => -1,
            ShotKind::WingmanDiagRight | ShotKind::WideWingSweep => 1,
            _ => 0,
        }
    }

    /// Anti-clash continuity guard: blocks jarring 180° Left<->Right flips, opposite steep rolls,
    /// and extreme Low+Wide <-> High+Telephoto spatial disconnects!
    fn clashes_with(self, next: ShotKind) -> bool {
        // 1. Never flip directly Left <-> Right (breaks spatial axis!)
        if matches!(
            (self.side(), next.side()),
            (ShotSide::Left, ShotSide::Right) | (ShotSide::Right, ShotSide::Left)
        ) {
            return true;
        }
        // 2. Never snap between opposite steep Dutch rolls
        if self.roll_sign() * next.roll_sign() < 0 {
            return true;
        }
        // 3. Avoid extreme Low <-> High + Wide <-> Telephoto double-jump disconnect
        let extreme_alt = matches!(
            (self.altitude(), next.altitude()),
            (ShotAltitude::Low, ShotAltitude::High) | (ShotAltitude::High, ShotAltitude::Low)
        );
        let framing_jump = self.framing() != next.framing()
            && self.framing() != ShotFraming::LongTake
            && next.framing() != ShotFraming::LongTake;
        if extreme_alt && framing_jump {
            return true;
        }
        false
    }

    /// Emotional affinity score for each of the 4 song sections.
    fn emotion_affinity(self, emo: SongEmotion) -> f32 {
        match (emo, self) {
            (
                SongEmotion::Calm,
                ShotKind::PoeticHorizonDrift
                | ShotKind::HorizonEstablishing
                | ShotKind::WideHighOverview
                | ShotKind::TelephotoHighSymmetric
                | ShotKind::OutroSlowPullBack,
            ) => 1.65,
            (SongEmotion::Calm, ShotKind::WidePanoramicDrift | ShotKind::OneTakeHorizonSweep) => {
                0.85
            }
            (SongEmotion::Calm, _) => -1.6,

            (
                SongEmotion::Verse,
                ShotKind::WidePanoramicDrift
                | ShotKind::TelephotoCenterPush
                | ShotKind::WarmIntimateTelephoto
                | ShotKind::TelephotoLowCrestZoom
                | ShotKind::HorizonEstablishing
                | ShotKind::PoeticHorizonDrift
                | ShotKind::OneTakeHorizonSweep,
            ) => 1.4,
            (SongEmotion::Verse, ShotKind::WideHighOverview | ShotKind::TelephotoHighSymmetric) => {
                0.65
            }
            (SongEmotion::Verse, ShotKind::OneTakeJetFlyover | ShotKind::OneTakeDollyZoomArc) => {
                -0.95
            }
            (SongEmotion::Verse, _) => 0.1,

            (
                SongEmotion::BuildUp,
                ShotKind::TelephotoCenterPush
                | ShotKind::WideWingSweep
                | ShotKind::LowSeaSkim
                | ShotKind::TelephotoLowCrestZoom,
            ) => 1.5,
            (SongEmotion::BuildUp, ShotKind::WingmanDiagRight | ShotKind::WingmanDiagLeft) => 0.8,
            (
                SongEmotion::BuildUp,
                ShotKind::WideHighOverview
                | ShotKind::PoeticHorizonDrift
                | ShotKind::OutroSlowPullBack,
            ) => -0.9,
            (SongEmotion::BuildUp, _) => 0.2,

            (
                SongEmotion::Climax,
                ShotKind::OneTakeJetFlyover
                | ShotKind::OneTakeDollyZoomArc
                | ShotKind::WingmanDiagRight
                | ShotKind::WingmanDiagLeft
                | ShotKind::LowSeaSkim,
            ) => 1.75,
            (SongEmotion::Climax, ShotKind::WideWingSweep | ShotKind::TelephotoLowCrestZoom) => 1.0,
            (
                SongEmotion::Climax,
                ShotKind::PoeticHorizonDrift
                | ShotKind::WideHighOverview
                | ShotKind::TelephotoHighSymmetric
                | ShotKind::OutroSlowPullBack,
            ) => -1.1,
            (SongEmotion::Climax, _) => 0.2,
        }
    }

    /// Cover visual psychology affinity: matches photographer personality to the album cover!
    fn cover_mood_affinity(self, mood: CoverVisualMood) -> f32 {
        let mut bonus = 0.0_f32;
        // High-drama covers (dark/high-contrast/fiery) favor aviation diagonals & jet flyovers;
        // low-drama pastel/minimalist covers favor poetic calm drifts & symmetric frames!
        if mood.drama > 0.58 {
            match self {
                ShotKind::WingmanDiagRight
                | ShotKind::WingmanDiagLeft
                | ShotKind::LowSeaSkim
                | ShotKind::OneTakeJetFlyover
                | ShotKind::OneTakeDollyZoomArc => bonus += 0.55,
                ShotKind::PoeticHorizonDrift => bonus -= 0.45,
                _ => {}
            }
        } else if mood.drama < 0.36 {
            match self {
                ShotKind::PoeticHorizonDrift
                | ShotKind::HorizonEstablishing
                | ShotKind::WidePanoramicDrift
                | ShotKind::TelephotoHighSymmetric
                | ShotKind::OutroSlowPullBack => bonus += 0.65,
                ShotKind::LowSeaSkim | ShotKind::OneTakeJetFlyover => bonus -= 0.65,
                _ => {}
            }
        }

        // Warm covers favor intimate lower telephoto & warm horizon framing;
        // cool covers favor high architectural symmetry & sweeping wide panoramas!
        if mood.warmth > 0.22 {
            match self {
                ShotKind::WarmIntimateTelephoto
                | ShotKind::TelephotoLowCrestZoom
                | ShotKind::HorizonEstablishing => bonus += 0.45,
                _ => {}
            }
        } else if mood.warmth < -0.22 {
            match self {
                ShotKind::TelephotoHighSymmetric
                | ShotKind::WideHighOverview
                | ShotKind::WidePanoramicDrift
                | ShotKind::TelephotoCenterPush => bonus += 0.45,
                _ => {}
            }
        }
        bonus
    }
}

/// Real-time evaluated cinematographic camera pose.
#[derive(Debug, Clone, Copy)]
pub struct CameraPose {
    pub pos: Vec3,
    pub target: Vec3,
    pub fov_deg: f32,
    pub roll_rad: f32,
    pub focal_dist: f32,
    /// True on the exact frame of a crisp Hard Cut.
    pub hard_cut: bool,
}

#[inline]
fn smootherstep(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

/// Emotion-arc, Cover-Mood, Song-Progress, and Lyric-phrase driven cinematic camera director
/// with strict anti-clash continuity rules.
pub struct CameraDirector {
    pub current_shot: ShotKind,
    prev_shot: ShotKind,
    pub emotion: SongEmotion,
    pub cover_mood: CoverVisualMood,
    emotion_hold_sec: f32,

    shot_elapsed: f32,
    shot_duration: f32,
    shot_flip: f32,
    shots_since_long_take: u32,
    pending_cut: bool,
    last_base_pose: Option<CameraPose>,
    transition: Option<Transition>,

    // Lyric phrase awareness
    last_lyric_idx: Option<usize>,
    lyric_lines_in_shot: u32,
    sync_hold: f32,
    accent_left: f32,
    pub lyric_sync_active: bool,

    // Integrated motion clock & silence pause state
    motion_time: f32,
    silence_sec: f32,
    motion_scale: f32,
    pub is_paused_by_silence: bool,

    // Live musical Protagonist anchor on the horizon ridge
    pub protagonist_x: f32,
    pub protagonist_y: f32,
    pub protagonist_strength: f32,

    // 3-timescale energy analysis (0.4s / 2.6s / 8.5s)
    short_energy: f32,
    mid_energy: f32,
    long_energy: f32,
    mood_intensity: f32,

    // Smoothed live camera state
    pub pos: Vec3,
    pub target: Vec3,
    pub fov_deg: f32,
    pub roll_rad: f32,
    pub focal_dist: f32,

    rng: u32,
}

impl CameraDirector {
    pub fn new() -> Self {
        Self {
            current_shot: ShotKind::HorizonEstablishing,
            prev_shot: ShotKind::WideHighOverview,
            emotion: SongEmotion::Calm,
            cover_mood: CoverVisualMood::default(),
            emotion_hold_sec: 0.0,
            shot_elapsed: 0.0,
            shot_duration: 11.0,
            shot_flip: 1.0,
            shots_since_long_take: 1,
            pending_cut: false,
            last_base_pose: None,
            transition: None,
            last_lyric_idx: None,
            lyric_lines_in_shot: 0,
            sync_hold: 0.0,
            accent_left: 0.0,
            lyric_sync_active: false,
            motion_time: 0.0,
            silence_sec: 0.0,
            motion_scale: 1.0,
            is_paused_by_silence: false,
            protagonist_x: 0.0,
            protagonist_y: 2.4,
            protagonist_strength: 0.0,
            short_energy: 0.2,
            mid_energy: 0.2,
            long_energy: 0.25,
            mood_intensity: 0.35,
            pos: Vec3::new(0.0, 5.2, 23.0),
            target: Vec3::new(0.0, 2.5, -23.80),
            fov_deg: 58.0,
            roll_rad: 0.0,
            focal_dist: 47.0,
            rng: 0xC1AE_8088,
        }
    }

    #[inline]
    fn rand_01(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        (x as f32) / (u32::MAX as f32)
    }

    pub fn set_cover_mood(&mut self, mood: CoverVisualMood) {
        self.cover_mood = mood;
    }

    /// A seek or new lyric alignment is not a musical event.
    pub fn resync_lyrics(&mut self) {
        self.last_lyric_idx = None;
        self.lyric_lines_in_shot = 0;
        self.sync_hold = 0.4;
        self.accent_left = 0.0;
        self.lyric_sync_active = false;
    }

    pub fn on_track_changed(&mut self) {
        self.resync_lyrics();
        self.emotion = SongEmotion::Calm;
        self.emotion_hold_sec = 0.0;
        self.short_energy = 0.15;
        self.mid_energy = 0.18;
        self.long_energy = 0.24;
    }

    /// Update the live Protagonist anchor `(x, y)` from the current horizon spectrum & vocal prominence.
    pub fn update_protagonist(
        &mut self,
        dt: f32,
        horizon_energy: &[f32],
        vocal_pop: &[f32],
        col_x: &[f32],
        height_scale: f32,
    ) {
        let n = horizon_energy.len().min(vocal_pop.len()).min(col_x.len());
        if n == 0 {
            return;
        }
        let mut w_sum = 0.0_f32;
        let mut x_sum = 0.0_f32;
        let mut y_peak = 0.0_f32;

        for c in 0..n {
            let u = c as f32 / (n - 1).max(1) as f32;
            if !(0.18..=0.82).contains(&u) {
                continue;
            }
            let e = horizon_energy[c];
            if e < 0.04 {
                continue;
            }
            let center_bias = 1.0 - ((u - 0.5) / 0.32).powi(2) * 0.55;
            let v_boost = 1.0 + 2.8 * vocal_pop[c];
            let w = e.powf(1.65) * v_boost * center_bias;
            w_sum += w;
            x_sum += col_x[c] * w;
            let dyn_e = e * (0.78 + 0.58 * e.powf(1.35));
            let h = dyn_e * height_scale * 0.96;
            if h > y_peak {
                y_peak = h;
            }
        }

        let (target_x, target_y, target_strength) = if w_sum > 0.06 {
            let cx = (x_sum / w_sum).clamp(-10.0, 10.0);
            let cy = (y_peak * 0.44 + 1.5).clamp(1.5, 8.8);
            let str_v = (w_sum * 0.22).clamp(0.0, 1.0);
            (cx, cy, str_v)
        } else {
            (0.0, 2.3, 0.0)
        };

        let ax = 1.0 - (-dt / 1.45).exp();
        let ay = 1.0 - (-dt / 0.95).exp();
        let as_ = 1.0 - (-dt / 0.65).exp();
        self.protagonist_x += (target_x - self.protagonist_x) * ax;
        self.protagonist_y += (target_y - self.protagonist_y) * ay;
        self.protagonist_strength += (target_strength - self.protagonist_strength) * as_;
    }

    /// Manually hard-cut to the next non-clashing emotion-appropriate shot (e.g. pressing `N`).
    pub fn cut_next_shot(&mut self, _bpm: f32, pace: CameraSequencePace) {
        let next = self.choose_next_shot(self.emotion, false, None);
        self.begin_shot(next, pace);
        self.pending_cut = true;
    }

    fn pace_scale(pace: CameraSequencePace) -> f32 {
        match pace {
            CameraSequencePace::Short => 0.72,
            CameraSequencePace::Middle => 1.0,
            CameraSequencePace::Long => 1.42,
            CameraSequencePace::Ac8Default => 10.0,
        }
    }

    fn begin_shot(&mut self, shot: ShotKind, pace: CameraSequencePace) {
        self.prev_shot = self.current_shot;
        self.current_shot = shot;
        self.shot_elapsed = 0.0;
        self.lyric_lines_in_shot = 0;
        self.shot_flip = -self.shot_flip;

        let is_long_take = shot.framing() == ShotFraming::LongTake;
        if is_long_take {
            self.shots_since_long_take = 0;
        } else {
            self.shots_since_long_take = self.shots_since_long_take.saturating_add(1);
        }

        // Minimalist/poetic covers naturally hold each shot slightly longer;
        // dense intricate artwork gently enlivens shot pacing!
        let cover_stretch = 1.18 - 0.18 * self.cover_mood.drama - 0.10 * self.cover_mood.density;
        let jitter = 0.90 + self.rand_01() * 0.25;
        let base_sec = if is_long_take {
            18.5 * jitter
        } else {
            match self.emotion {
                SongEmotion::Calm => 13.5 * jitter,
                SongEmotion::Verse => 10.5 * jitter,
                SongEmotion::BuildUp => 9.5 * jitter,
                SongEmotion::Climax => 7.8 * jitter,
            }
        };
        let scaled = base_sec * Self::pace_scale(pace) * cover_stretch;
        self.shot_duration = if is_long_take {
            scaled.clamp(14.0, 26.0)
        } else {
            scaled.clamp(5.8, 20.0)
        };
    }

    fn choose_next_shot(
        &mut self,
        emo: SongEmotion,
        entering_climax: bool,
        track_progress: Option<f32>,
    ) -> ShotKind {
        let cur = self.current_shot;
        let prev = self.prev_shot;
        let cur_framing = cur.framing();
        let cur_side = cur.side();

        let in_intro = track_progress.is_some_and(|p| p < 0.12);
        let in_golden_climax = track_progress.is_some_and(|p| (0.58..=0.86).contains(&p));
        let in_outro = track_progress.is_some_and(|p| p > 0.88);

        let mut best_shot = ShotKind::HorizonEstablishing;
        let mut best_score = f32::NEG_INFINITY;

        for &cand in &ShotKind::ALL {
            if cand == cur {
                continue;
            }
            let mut score = 1.0
                + self.rand_01() * 0.42
                + cand.emotion_affinity(emo)
                + cand.cover_mood_affinity(self.cover_mood);

            // Strict Anti-Clash Continuity Guard: prevents jarring visual disconnects!
            if cur.clashes_with(cand) {
                score -= 10.0;
            }

            if cand == prev {
                score -= 0.95;
            }

            // Song Progress Narrative Arc (Intro / Golden Peak Window / Outro)
            if in_intro {
                match cand {
                    ShotKind::HorizonEstablishing
                    | ShotKind::PoeticHorizonDrift
                    | ShotKind::WidePanoramicDrift => score += 1.6,
                    _ if cand.framing() == ShotFraming::LongTake => score -= 1.8,
                    _ => {}
                }
            } else if in_outro {
                match cand {
                    ShotKind::OutroSlowPullBack
                    | ShotKind::TelephotoHighSymmetric
                    | ShotKind::PoeticHorizonDrift
                    | ShotKind::WideHighOverview => score += 2.1,
                    ShotKind::LowSeaSkim | ShotKind::OneTakeJetFlyover => score -= 2.0,
                    _ => {}
                }
            }

            let cand_f = cand.framing();
            match (cur_framing, cand_f) {
                (ShotFraming::Wide, ShotFraming::Telephoto) => score += 0.72,
                (ShotFraming::Telephoto, ShotFraming::Wide) => score += 0.78,
                (ShotFraming::LongTake, ShotFraming::LongTake) => score -= 3.0,
                (_, ShotFraming::LongTake) => {
                    if (entering_climax || in_golden_climax)
                        && emo == SongEmotion::Climax
                        && self.shots_since_long_take >= 2
                    {
                        score += 1.55; // Save the showstopper for the golden climax window!
                    } else if self.shots_since_long_take >= 4 {
                        score += 0.80;
                    } else if self.shots_since_long_take < 2 {
                        score -= 1.35;
                    }
                }
                _ => {}
            }

            if cand.side() != cur_side {
                score += 0.35;
            }

            if score > best_score {
                best_score = score;
                best_shot = cand;
            }
        }
        best_shot
    }

    /// Step the director each frame with audio, synced lyric phrase `(idx, gap)`, and `track_progress`.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt: f32,
        _time: f32,
        pace: CameraSequencePace,
        bpm: f32,
        loudness_env: f32,
        bass_energy: f32,
        beat_pulse: f32,
        beat_triggered: bool,
        beat_strength: f32,
        lyric_phrase: Option<(usize, f32)>,
        track_progress: Option<f32>,
        z_horizon: f32,
        user_interacting: bool,
        user_yaw_offset: f32,
        user_pitch_offset: f32,
        user_zoom_mul: f32,
    ) -> CameraPose {
        // 1. Detect audio silence / paused playback -> gracefully freeze camera motion & cuts
        let audio_active =
            loudness_env > 0.025 || self.protagonist_strength > 0.03 || beat_triggered;
        if audio_active {
            self.silence_sec = 0.0;
            self.is_paused_by_silence = false;
            let resume_a = 1.0 - (-dt / 0.35).exp();
            self.motion_scale += (1.0 - self.motion_scale) * resume_a;
        } else {
            self.silence_sec += dt;
            if self.silence_sec > 0.45 {
                self.is_paused_by_silence = true;
                let pause_a = 1.0 - (-dt / 0.55).exp();
                self.motion_scale += (0.0 - self.motion_scale) * pause_a;
            }
        }
        // Suppress autonomous camera motion & pacing while the user is actively dragging/zooming!
        let interact_scale = if user_interacting { 0.10 } else { 1.0 };
        let eff_dt = dt * self.motion_scale * interact_scale;
        self.motion_time += eff_dt;
        let t = self.motion_time;

        // The timeline resolves actual vocal spans. Only sequential lines
        // count as edits, even if a stream replaces its lyrics mid-song.
        self.sync_hold = (self.sync_hold - dt).max(0.0);
        let in_active_lyrics = lyric_phrase.is_some();
        self.lyric_sync_active = in_active_lyrics;
        let mut lyric_changed = false;
        let mut lyric_gap = 0.0;
        if let Some((idx, gap)) = lyric_phrase {
            if self.last_lyric_idx.is_some_and(|last| last + 1 == idx) {
                lyric_changed = true;
                lyric_gap = gap;
                self.lyric_lines_in_shot = self.lyric_lines_in_shot.saturating_add(1);
            } else if self.last_lyric_idx != Some(idx) {
                self.lyric_lines_in_shot = 0;
            }
            self.last_lyric_idx = Some(idx);
        }

        // 3. 3-Timescale Song Emotion State Machine
        let mut emotion_shifted_to_climax = false;
        let mut emotion_shifted_to_calm = false;
        if audio_active {
            let a_short = 1.0 - (-dt / 0.40).exp();
            let a_mid = 1.0 - (-dt / 2.60).exp();
            let a_long = 1.0 - (-dt / 8.50).exp();
            self.short_energy += (loudness_env - self.short_energy) * a_short;
            self.mid_energy += (loudness_env - self.mid_energy) * a_mid;
            self.long_energy += (loudness_env - self.long_energy) * a_long;

            let energy_ratio = self.short_energy / self.long_energy.max(0.12);
            let slope = self.mid_energy - self.long_energy;
            let bpm_norm = ((bpm - 80.0) / 80.0).clamp(0.0, 1.0);
            let target_mood = (self.mid_energy * 0.65 + bpm_norm * 0.25 + slope.max(0.0) * 0.4)
                .clamp(0.0, 1.0);
            self.mood_intensity += (target_mood - self.mood_intensity) * (1.0 - (-dt / 2.5).exp());

            self.emotion_hold_sec += dt;
            let desired_emo = if self.mid_energy < 0.26 && self.short_energy < 0.34 {
                SongEmotion::Calm
            } else if self.mid_energy >= 0.54
                || (energy_ratio > 1.48 && self.short_energy > 0.44)
            {
                SongEmotion::Climax
            } else if slope > 0.065 && self.mid_energy >= 0.30 {
                SongEmotion::BuildUp
            } else {
                SongEmotion::Verse
            };

            let min_emo_hold = if desired_emo == SongEmotion::Climax { 1.8 } else { 3.5 };
            if desired_emo != self.emotion && self.emotion_hold_sec >= min_emo_hold {
                let prev_emo = self.emotion;
                self.emotion = desired_emo;
                self.emotion_hold_sec = 0.0;
                if desired_emo == SongEmotion::Climax && prev_emo != SongEmotion::Climax {
                    emotion_shifted_to_climax = true;
                } else if desired_emo == SongEmotion::Calm && prev_emo == SongEmotion::Climax {
                    emotion_shifted_to_calm = true;
                }
            }
        }

        if pace == CameraSequencePace::Ac8Default {
            self.pending_cut = false;
            self.transition = None;
            self.last_base_pose = None;
            let sway_x = (t * 0.14).sin() * 1.8 + self.protagonist_x * 0.14;
            let sway_y = (t * 0.22).cos() * 0.20 + bass_energy * 0.18;
            let pos = Vec3::new(
                sway_x,
                4.6 + sway_y,
                21.5 - bass_energy * 0.50 - beat_pulse * 0.32,
            );
            let target = Vec3::new(
                self.protagonist_x * 0.32 + sway_x * 0.08,
                self.protagonist_y * 0.38 + 1.5,
                z_horizon,
            );
            let fov = 57.0 - loudness_env * 1.0;
            return apply_user_orbit_offset(
                CameraPose {
                    pos,
                    target,
                    fov_deg: fov.clamp(53.0, 61.0),
                    roll_rad: (t * 0.11).sin() * 0.010,
                    focal_dist: pos.distance(target),
                    hard_cut: false,
                },
                user_yaw_offset,
                user_pitch_offset,
                user_zoom_mul,
            );
        }

        self.shot_elapsed += eff_dt;

        let hard_cut = std::mem::take(&mut self.pending_cut);
        let mut auto_cut = None;
        // The lyric clock and audio callback rarely land on the same frame.
        self.accent_left = (self.accent_left - dt).max(0.0);
        if beat_triggered && beat_strength >= 0.55 {
            self.accent_left = 0.12;
        }

        // Suppress automatic shot cuts while user is manually orbiting/zooming!
        if !hard_cut
            && !user_interacting
            && !self.is_paused_by_silence
            && self.motion_scale > 0.25
            && self.sync_hold == 0.0
            && self.transition.is_none()
            && self.can_leave_take()
        {
            let is_long_take = self.current_shot.framing() == ShotFraming::LongTake;
            let p_scale = Self::pace_scale(pace);
            let min_hold = if is_long_take {
                13.5 * p_scale
            } else {
                match self.emotion {
                    SongEmotion::Calm => 10.0 * p_scale,
                    SongEmotion::Verse => 7.8 * p_scale,
                    SongEmotion::BuildUp => 7.2 * p_scale,
                    SongEmotion::Climax => 5.8 * p_scale,
                }
            };

            let climax_cut = !is_long_take
                && emotion_shifted_to_climax
                && self.shot_elapsed >= 4.8 * p_scale;
            let calm_exhale_cut = !is_long_take
                && emotion_shifted_to_calm
                && self.shot_elapsed >= 6.0 * p_scale;
            let stanza_entry_cut = !is_long_take
                && lyric_changed
                && lyric_gap >= 4.5
                && self.shot_elapsed >= 5.5 * p_scale;
            let lyric_couplet_cut = in_active_lyrics
                && lyric_changed
                && self.lyric_lines_in_shot >= 2
                && self.shot_elapsed >= min_hold;
            let instrumental_beat_cut = !in_active_lyrics
                && beat_triggered
                && beat_strength > 0.26
                && self.shot_elapsed >= self.shot_duration;
            let max_cap_cut = self.shot_elapsed >= self.shot_duration * 1.45
                && (lyric_changed || beat_triggered || self.shot_elapsed >= self.shot_duration * 1.75);

            let hold_buildup = self.emotion == SongEmotion::BuildUp
                && !climax_cut
                && !stanza_entry_cut
                && self.shot_elapsed < self.shot_duration * 1.15;

            // Never hard-cut mid-sentence while a vocal lyric line is actively being sung!
            let mid_vocal_phrase = in_active_lyrics && !lyric_changed;

            if !mid_vocal_phrase
                && (climax_cut
                    || calm_exhale_cut
                    || stanza_entry_cut
                    || (!hold_buildup && (lyric_couplet_cut || instrumental_beat_cut || max_cap_cut)))
            {
                let next = self.choose_next_shot(self.emotion, climax_cut, track_progress);
                self.begin_shot(next, pace);
                let energetic = matches!(self.emotion, SongEmotion::BuildUp | SongEmotion::Climax);
                auto_cut = Some(climax_cut || (energetic && self.accent_left > 0.0));
            }
        }

        let p = (self.shot_elapsed / self.shot_duration.max(1.0)).clamp(0.0, 1.0);
        let u = 1.0 - (1.0 - p).powf(1.45);

        let px = self.protagonist_x;
        let py = self.protagonist_y;
        let hero_stage = Vec3::new(px * 0.32, py * 0.42 + 1.55, z_horizon);

        // Combine musical emotion + cover drama to modulate aviation Dutch roll cleanly
        let emo_roll_mult = match self.emotion {
            SongEmotion::Calm => 0.22,
            SongEmotion::Verse => 0.48,
            SongEmotion::BuildUp => 0.78,
            SongEmotion::Climax => 1.05,
        };
        let cover_roll_mult = 0.55 + 0.55 * self.cover_mood.drama;
        let roll_scale = (emo_roll_mult * cover_roll_mult).clamp(0.15, 1.15) * self.motion_scale;
        let breath_y = (bass_energy * 0.22 + (t * 0.55).sin() * 0.08) * self.motion_scale;
        // Musical optical lens breathing: bass/loudness swells & beat hits gently pump FOV!
        let breath_fov =
            (-loudness_env * 2.2 - beat_pulse * 1.35 + bass_energy * 0.85) * self.motion_scale;
        let flip = self.shot_flip;

        let (pos, target, base_fov, base_roll_deg) = match self.current_shot {
            // ==================== 7 WIDE SHOTS ====================
            ShotKind::HorizonEstablishing => {
                let p0 = Vec3::new(-1.8 * flip + px * 0.16, 5.2, 24.0);
                let p1 = Vec3::new(1.8 * flip + px * 0.20, 4.4, 17.0);
                let pos = p0.lerp(p1, u) + Vec3::new(0.0, breath_y, -bass_energy * 0.40);
                let target = hero_stage + Vec3::new(0.0, 0.25, 0.0);
                (pos, target, 60.0 - 6.0 * u, 0.6 * flip)
            }
            ShotKind::WidePanoramicDrift => {
                let p0 = Vec3::new(-11.0 * flip + px * 0.15, 6.8, 25.0);
                let p1 = Vec3::new(11.0 * flip + px * 0.15, 6.2, 23.0);
                let pos = p0.lerp(p1, u) + Vec3::new(0.0, breath_y * 0.7, 0.0);
                let target = Vec3::new(px * 0.28, py * 0.36 + 1.6, z_horizon);
                (pos, target, 63.0 - 5.0 * u, -1.0 * flip)
            }
            ShotKind::PoeticHorizonDrift => {
                // Ultra-serene level horizontal glide tailored for poetic/pastel covers & Calm intros
                let s = smootherstep(p);
                let p0 = Vec3::new(-5.5 * flip + px * 0.12, 6.4, 26.5);
                let p1 = Vec3::new(5.5 * flip + px * 0.12, 6.6, 25.5);
                let pos = p0.lerp(p1, s) + Vec3::new(0.0, breath_y * 0.4, 0.0);
                let target = Vec3::new(px * 0.25, py * 0.34 + 1.6, z_horizon);
                (pos, target, 56.0 - 4.0 * s, 0.0)
            }
            ShotKind::WideHighOverview => {
                let ang = (0.34 * flip) + (-0.24 * flip) * u;
                let radius = 33.0;
                let pivot_z = -7.0;
                let pos = Vec3::new(
                    ang.sin() * radius + px * 0.15,
                    15.2 - 2.2 * u + breath_y * 0.5,
                    pivot_z + ang.cos() * radius,
                );
                let target = Vec3::new(px * 0.26, py * 0.30 + 1.2, z_horizon + 4.5);
                (pos, target, 58.0 - 7.0 * u, 1.2 * flip)
            }
            ShotKind::LowSeaSkim => {
                let p0 = Vec3::new(px * 0.22 - 1.5 * flip, 3.8, 25.0);
                let p1 = Vec3::new(px * 0.25 + 1.5 * flip, 3.2, 13.0);
                let pos = p0.lerp(p1, u) + Vec3::new(0.0, breath_y * 0.7, -beat_pulse * 0.35);
                let target = hero_stage + Vec3::new(0.0, 0.60, 0.0);
                (pos, target, 59.5 + 6.0 * u, 1.8 * flip)
            }
            ShotKind::WideWingSweep => {
                let ang0 = 0.50 * flip;
                let ang1 = 0.18 * flip;
                let ang = ang0 + (ang1 - ang0) * u;
                let radius = 29.0 - 4.5 * u;
                let pivot_z = -6.0;
                let pos = Vec3::new(
                    ang.sin() * radius + px * 0.18,
                    7.8 - 1.6 * u + breath_y * 0.6,
                    pivot_z + ang.cos() * radius,
                );
                let target = Vec3::new(px * 0.30, py * 0.38 + 1.5, z_horizon + 2.0);
                (pos, target, 60.0 - 8.0 * u, 2.5 * flip)
            }
            ShotKind::OutroSlowPullBack => {
                // Cinematic movie-ending slow ascent & pull-back for 88%..100% Outro
                let s = smootherstep(p);
                let p0 = Vec3::new(px * 0.16, 6.2, 18.0);
                let p1 = Vec3::new(px * 0.08, 12.8, 30.5);
                let pos = p0.lerp(p1, s) + Vec3::new(0.0, breath_y * 0.4, 0.0);
                let target = Vec3::new(px * 0.22, py * 0.34 + 1.4, z_horizon + 1.5);
                (pos, target, 50.0 + 11.0 * s, 0.0)
            }

            // ==================== 6 TELEPHOTO SHOTS ====================
            ShotKind::WingmanDiagRight => {
                let p0 = Vec3::new(19.0 + px * 0.20, 10.6, 9.5);
                let p1 = Vec3::new(13.5 + px * 0.22, 9.2, 4.5);
                let pos = p0.lerp(p1, u) + Vec3::new(0.0, breath_y * 0.8, 0.0);
                let target = Vec3::new(px * 0.30 - 1.0, py * 0.38 + 1.4, z_horizon + 2.5);
                (pos, target, 41.0 - 6.0 * u, 3.6)
            }
            ShotKind::WingmanDiagLeft => {
                let p0 = Vec3::new(-19.0 + px * 0.20, 10.4, 9.5);
                let p1 = Vec3::new(-13.5 + px * 0.22, 9.0, 4.5);
                let pos = p0.lerp(p1, u) + Vec3::new(0.0, breath_y * 0.8, 0.0);
                let target = Vec3::new(px * 0.30 + 1.0, py * 0.38 + 1.4, z_horizon + 2.5);
                (pos, target, 41.0 - 6.0 * u, -3.6)
            }
            ShotKind::TelephotoCenterPush => {
                let p0 = Vec3::new(px * 0.14 - 0.9 * flip, 6.0, 36.5);
                let p1 = Vec3::new(px * 0.18 + 0.9 * flip, 5.1, 27.0);
                let pos = p0.lerp(p1, u) + Vec3::new(0.0, breath_y * 0.6, 0.0);
                let target = hero_stage + Vec3::new(0.0, 0.45, 0.0);
                (pos, target, 35.0 - 6.0 * u, 0.0)
            }
            ShotKind::WarmIntimateTelephoto => {
                // Warm, intimate compressed 36°->31° telephoto gently breathing toward the vocal protagonist
                let s = smootherstep(p);
                let p0 = Vec3::new(px * 0.26 - 2.2 * flip, 5.4, 29.0);
                let p1 = Vec3::new(px * 0.30 + 1.8 * flip, 5.0, 24.5);
                let pos = p0.lerp(p1, s) + Vec3::new(0.0, breath_y * 0.5, 0.0);
                let target = Vec3::new(px * 0.38, py * 0.46 + 1.75, z_horizon);
                (pos, target, 36.0 - 5.0 * s, 0.0)
            }
            ShotKind::TelephotoLowCrestZoom => {
                let p0 = Vec3::new(px * 0.20 + 1.5 * flip, 4.2, 31.0);
                let p1 = Vec3::new(px * 0.24 - 1.2 * flip, 3.7, 23.0);
                let pos = p0.lerp(p1, u) + Vec3::new(0.0, breath_y * 0.5, 0.0);
                let target = Vec3::new(px * 0.34, py * 0.50 + 1.9, z_horizon);
                (pos, target, 38.0 - 6.0 * u, 1.2 * flip)
            }
            ShotKind::TelephotoHighSymmetric => {
                let p0 = Vec3::new(px * 0.12, 12.6, 34.5);
                let p1 = Vec3::new(px * 0.15, 9.4, 28.0);
                let pos = p0.lerp(p1, u) + Vec3::new(0.0, breath_y * 0.4, 0.0);
                let target = Vec3::new(px * 0.28, py * 0.32 + 1.3, z_horizon + 3.0);
                (pos, target, 39.0 - 6.0 * u, 0.0)
            }

            // ==================== 3 SHOWSTOPPER ONE-TAKE LONG SHOTS ====================
            ShotKind::OneTakeJetFlyover => {
                let pos = if p < 0.38 {
                    let s = smootherstep(p / 0.38);
                    Vec3::new(-10.0 * flip, 13.5, 29.0)
                        .lerp(Vec3::new(-2.0 * flip, 3.6, 20.5), s)
                } else if p < 0.72 {
                    let s = smootherstep((p - 0.38) / 0.34);
                    Vec3::new(-2.0 * flip, 3.6, 20.5)
                        .lerp(Vec3::new(8.5 * flip, 4.0, 10.5), s)
                } else {
                    let s = smootherstep((p - 0.72) / 0.28);
                    Vec3::new(8.5 * flip, 4.0, 10.5)
                        .lerp(Vec3::new(16.0 * flip, 10.4, 7.0), s)
                } + Vec3::new(px * 0.18, breath_y * 0.7, 0.0);

                let fov = if p < 0.65 {
                    62.0 - 4.0 * smootherstep(p / 0.65)
                } else {
                    58.0 - 19.0 * smootherstep((p - 0.65) / 0.35)
                };
                let bank = (p * std::f32::consts::PI * 1.35).sin() * 4.8 * flip;
                let target = Vec3::new(px * 0.32, py * 0.42 + 1.5, z_horizon + 1.5);
                (pos, target, fov, bank)
            }
            ShotKind::OneTakeDollyZoomArc => {
                let ang = (-0.48 * flip) + (0.96 * flip) * smootherstep(p);
                let zoom_wave = (p * std::f32::consts::PI).sin();
                let radius = 25.0 + 13.5 * zoom_wave;
                let pivot_z = -9.0;
                let y = 5.2 + 5.8 * smootherstep(p) - 1.6 * zoom_wave;
                let pos = Vec3::new(
                    ang.sin() * radius + px * 0.16,
                    y + breath_y * 0.5,
                    pivot_z + ang.cos() * radius,
                );
                let fov = 56.0 - 22.5 * zoom_wave;
                let roll = (p * std::f32::consts::PI).sin() * 2.6 * flip;
                let target = Vec3::new(px * 0.32, py * 0.42 + 1.6, z_horizon);
                (pos, target, fov, roll)
            }
            ShotKind::OneTakeHorizonSweep => {
                let s = smootherstep(p);
                let x = (-18.0 + 36.0 * s) * flip + px * 0.16;
                let z = 14.5 + 13.5 * (1.0 - (s * std::f32::consts::PI).sin() * 0.65);
                let y = 3.8 + 8.6 * s.powf(1.25) + breath_y * 0.6;
                let pos = Vec3::new(x, y, z);
                let fov = 61.0 - 7.0 * (s * std::f32::consts::PI).sin();
                let roll = (s * std::f32::consts::PI).sin() * 2.4 * flip;
                let target = Vec3::new(px * 0.30, py * 0.40 + 1.5, z_horizon + 1.0);
                (pos, target, fov, roll)
            }
        };

        let fov_deg = (base_fov + breath_fov).clamp(26.0, 68.0);
        let roll_rad = (base_roll_deg * roll_scale).to_radians();
        let focal_dist = pos.distance(hero_stage).clamp(12.0, 95.0);

        let mut pose = CameraPose {
            pos,
            target,
            fov_deg,
            roll_rad,
            focal_dist,
            hard_cut,
        };
        if hard_cut {
            self.transition = None;
        } else if let (Some(accent), Some(from)) = (auto_cut, self.last_base_pose) {
            self.transition = Transition::plan(from, pose, pace, accent);
            pose.hard_cut = self.transition.is_none();
        }
        if let Some(blend) = &mut self.transition {
            pose = blend.sample(eff_dt, pose);
            if blend.finished() {
                self.transition = None;
            }
        }
        self.last_base_pose = Some(pose);
        apply_user_orbit_offset(pose, user_yaw_offset, user_pitch_offset, user_zoom_mul)
    }

    /// Apply pose to the smoothed live camera state (instant 1-frame snap on Hard Cut!).
    pub fn apply_pose(&mut self, dt: f32, mut desired: CameraPose, min_y_clearance: f32) {
        desired.pos.y = desired.pos.y.max(min_y_clearance);
        if desired.hard_cut {
            self.pos = desired.pos;
            self.target = desired.target;
            self.fov_deg = desired.fov_deg;
            self.roll_rad = desired.roll_rad;
            self.focal_dist = desired.focal_dist;
        } else {
            let k_pos = 1.0 - (-dt * 8.5).exp();
            let k_tgt = 1.0 - (-dt * 6.5).exp();
            self.pos = self.pos.lerp(desired.pos, k_pos);
            self.pos.y = self.pos.y.max(min_y_clearance);
            self.target = self.target.lerp(desired.target, k_tgt);
            self.fov_deg += (desired.fov_deg - self.fov_deg) * k_tgt;
            self.roll_rad += (desired.roll_rad - self.roll_rad) * k_tgt;
            self.focal_dist += (desired.focal_dist - self.focal_dist) * k_tgt;
        }
    }

    /// Build perspective view-projection matrix & rolled camera right/up basis for billboards.
    pub fn basis(&self, aspect: f32) -> (Mat4, Vec3, Vec3, Vec3) {
        let proj = Mat4::perspective_rh(self.fov_deg.to_radians(), aspect.max(0.1), 0.2, 280.0);
        let raw_fwd = self.target - self.pos;
        let forward = if raw_fwd.length_squared() > 1e-6 {
            raw_fwd.normalize()
        } else {
            Vec3::NEG_Z
        };
        let raw_right = forward.cross(Vec3::Y);
        let base_right = if raw_right.length_squared() > 1e-6 {
            raw_right.normalize()
        } else {
            Vec3::X
        };
        let base_up = base_right.cross(forward).normalize_or_zero();

        let (sr, cr) = self.roll_rad.sin_cos();
        let right = (base_right * cr + base_up * sr).normalize_or_zero();
        let up = (base_up * cr - base_right * sr).normalize_or_zero();

        let view = Mat4::look_at_rh(self.pos, self.target, up);
        (proj * view, self.pos, right, up)
    }
}

/// Apply bounded additive spherical orbit + zoom around `pose.target` without altering `camera_pace`.
fn apply_user_orbit_offset(
    mut pose: CameraPose,
    yaw_offset: f32,
    pitch_offset: f32,
    zoom_mul: f32,
) -> CameraPose {
    if yaw_offset.abs() < 1e-4 && pitch_offset.abs() < 1e-4 && (zoom_mul - 1.0).abs() < 1e-4 {
        return pose;
    }
    let rel = pose.pos - pose.target;
    let r = rel.length().max(4.0);
    let base_pitch = (rel.y / r).clamp(-0.98, 0.98).asin();
    let base_yaw = rel.x.atan2(rel.z);

    let new_r = (r * zoom_mul).clamp(9.0, 92.0);
    let new_pitch = (base_pitch + pitch_offset).clamp(0.03, 1.25);
    let new_yaw = base_yaw + yaw_offset;

    pose.pos = pose.target
        + Vec3::new(
            new_r * new_pitch.cos() * new_yaw.sin(),
            new_r * new_pitch.sin(),
            new_r * new_pitch.cos() * new_yaw.cos(),
        );
    pose.focal_dist = pose.pos.distance(pose.target).clamp(10.0, 95.0);
    pose
}
