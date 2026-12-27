pub mod camera;
#[cfg(feature = "kairo")]
pub(crate) mod kairo;
pub mod palette;
#[cfg(feature = "kairo")]
pub(crate) mod sleeping;
pub mod sparks;

use std::f32::consts::TAU;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::dsp::{AudioFrameMetrics, MAX_BANDS, NUM_BANDS};
use crate::streaming::color_extract::{SCAN_GRID_H, SCAN_GRID_W};
use crate::streaming::CoverAtmosphere;
use camera::CameraDirector;
use palette::{shift_rgb_hue, smoothstep_f32, HueRotator};
pub use palette::{ColorPalette, OutputColorMode};
use sparks::SparkSystem;

/// Per-instance GPU data for precision HDR billboard orbs & soft vertical light shafts.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct BillboardDot {
    /// World XYZ center + billboard radius (or half-width for vertical beams) in `w`.
    pub pos_radius: [f32; 4],
    /// sRGB palette color, decoded in the fragment shader. `w` scales intensity.
    pub color_alpha: [f32; 4],
    /// `x` is beam height (> 1.5), `y > 1.5` marks aurora, `z < -0.5` is a reflection,
    /// and `w` carries spectral activity for orb saturation.
    pub shape: [f32; 4],
}

/// 3D dot-matrix geometric layouts (`MusicMapDotsPtr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VisualLayout {
    /// Authentic ACE COMBAT 8 MusicPlayer perspective glowing dot field + horizon mountain ridge.
    Ac8HorizonField,
    /// 12-semitone-per-revolution pitch helix (octaves align radially).
    SemitoneHelix,
    /// Concentric HUD horizon rings.
    HorizonRing,
}

impl VisualLayout {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ac8HorizonField => "AC8 Horizon Dot Field (Official)",
            Self::SemitoneHelix => "Semitone Pitch Helix (12/rev)",
            Self::HorizonRing => "Horizon Ring",
        }
    }
}

/// Height smoothing dynamics (`MusicDotOldHeights`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SmoothingModel {
    /// C1-continuous dual-rate critically-damped spring ODE (silky S-curve inertia at 180+ FPS).
    CriticallyDampedSpring,
    /// First-order asymmetric exponential smoothing (AC8 classic lerp).
    AsymmetricExponential,
}

impl SmoothingModel {
    pub fn label(self) -> &'static str {
        match self {
            Self::CriticallyDampedSpring => "Dual-Rate Spring ODE (C1 Silky)",
            Self::AsymmetricExponential => "Asymmetric Exponential (AC8)",
        }
    }
}

/// 3D wave propagation physics engine across the dot field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WavePhysicsMode {
    /// Damped 2D wave equation. The substep count depends on frame time and wave speed.
    ElasticWavePde,
    /// Catmull-Rom interpolation across rows of the advected field.
    ContinuousCubicAdvection,
}

impl WavePhysicsMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::ElasticWavePde => "2D Elastic Wave PDE (Adaptive Substeps)",
            Self::ContinuousCubicAdvection => "Continuous Cubic Advection (C1)",
        }
    }
}

/// Camera sequencer shot pacing (`ELiveMusicPlayerCameraSequenceSetListType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CameraSequencePace {
    /// Fixed iconic AC8 MusicPlayer horizon angle (with gentle breathing + mouse orbit).
    Ac8Default,
    /// Dynamic fast montage pacing.
    Short,
    /// Emotion-arc & lyric-phrase driven dynamic pacing.
    Middle,
    /// Unhurried contemplative long-shot pacing.
    Long,
}

impl CameraSequencePace {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ac8Default => "固定地平线 (Fixed Horizon)",
            Self::Short => "快切蒙太奇 (偏快)",
            Self::Middle => "动态乐句导演 (Dynamic Auto)",
            Self::Long => "长镜抒情 (偏慢)",
        }
    }
}

/// Floating player capsule dock position (lets desktop Dock users avoid OS Dock collisions!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DockPosition {
    BottomCenter,
    BottomRaised,
    TopCenter,
    BottomLeft,
    BottomRight,
}

impl DockPosition {
    pub fn label(self) -> &'static str {
        match self {
            Self::BottomCenter => "底部居中 (默认)",
            Self::BottomRaised => "底部抬高 (避让系统 Dock)",
            Self::TopCenter => "顶部居中",
            Self::BottomLeft => "左下角",
            Self::BottomRight => "右下角",
        }
    }
}

/// Visual & camera configuration tunable from the Math Inspector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VisualConfig {
    pub layout: VisualLayout,
    pub smoothing: SmoothingModel,
    pub wave_physics: WavePhysicsMode,
    pub palette: ColorPalette,
    pub output_color: OutputColorMode,
    pub brightness_gain: f32,
    pub chroma_compensation: f32,
    pub camera_pace: CameraSequencePace,
    pub attack_tau: f32,
    pub decay_tau: f32,
    pub spatial_decay: f32,
    pub wave_speed: f32,
    pub auto_bpm_wave_speed: bool,
    pub height_scale: f32,
    pub bloom_intensity: f32,
    pub loudness_reactive_bloom: bool,
    pub bloom_reactivity: f32,
    pub show_ridge_filaments: bool,
    pub show_floor_reflections: bool,
    pub verbatim_lyrics: bool,
    pub show_translation: bool,
    pub lyric_offset_sec: f32,
    /// Audio-output path latency compensation in milliseconds (e.g. 180–280 ms for Bluetooth).
    /// Delays both 3D visuals and synced lyrics together so they align with ear arrival!
    pub audio_sync_delay_ms: f32,
    /// Input & tap-habit latency baseline subtracted during Tap-to-Sync calibration (ms).
    /// Default: ~30 ms on Android touchscreens, ~12 ms on desktop mouse/keyboard.
    pub input_latency_comp_ms: f32,
    // Tunable frosted-glass & sky-canopy appearance parameters
    pub glass_blur_radius: f32,
    pub glass_opacity: f32,
    pub glass_frost_gain: f32,
    pub glass_border_alpha: f32,
    pub sky_wash_gain: f32,
    pub ui_hdr_gain: f32,
    pub ui_scale: f32,
    pub dock_position: DockPosition,
}

impl Default for VisualConfig {
    fn default() -> Self {
        Self {
            layout: VisualLayout::Ac8HorizonField,
            smoothing: SmoothingModel::CriticallyDampedSpring,
            wave_physics: WavePhysicsMode::ContinuousCubicAdvection,
            palette: ColorPalette::SolSquadronGold,
            output_color: OutputColorMode::SdrRec709,
            brightness_gain: 1.45,
            chroma_compensation: 1.18,
            camera_pace: CameraSequencePace::Middle,
            attack_tau: 0.014,
            decay_tau: 0.026,
            spatial_decay: 2.05,
            wave_speed: 2.0,
            auto_bpm_wave_speed: true,
            height_scale: 15.5,
            bloom_intensity: 0.45,
            loudness_reactive_bloom: true,
            bloom_reactivity: 1.0,
            show_ridge_filaments: true,
            show_floor_reflections: true,
            verbatim_lyrics: true,
            show_translation: true,
            lyric_offset_sec: 0.0,
            audio_sync_delay_ms: 0.0,
            input_latency_comp_ms: if cfg!(target_os = "android") {
                30.0
            } else {
                12.0
            },
            glass_blur_radius: 4.0,
            glass_opacity: 0.98,
            glass_frost_gain: 0.29,
            glass_border_alpha: 0.0,
            sky_wash_gain: 0.004,
            ui_hdr_gain: 1.0,
            ui_scale: 1.25,
            dock_position: DockPosition::BottomCenter,
        }
    }
}

const WAVE_HISTORY_ROWS: usize = 128;
pub(crate) const FIELD_COLS: usize = 155;
pub(crate) const HALF_COLS: i32 = 77; // exact center column at x = 0.0
const FIELD_ROWS: usize = 77;
pub(crate) const CELL_X: f32 = 0.70;
pub(crate) const CELL_Z: f32 = 0.70;
pub(crate) const HORIZON_ROW_Z: i32 = -34; // z = -23.80 (exact multiple of CELL_Z!)

/// UI impulses and camera bias are layered onto the visual field only.
struct SeaInteractionState {
    // 1. Calibration 4/4 beat wave & tap confirmation echo
    cal_wave_amp: f32,
    cal_tap_echo: f32,
    // 2. Idle parameter "virtual pluck" wave
    pluck_amp: f32,
    pluck_u: f32,
    // 3. Directional track-switch breeze sweep (`dir = +1` next right->left, `-1` prev left->right)
    sweep_prog: f32,
    sweep_dir: f32,
    // 4. Listening-enabled outward sonar ring pulse
    sonar_prog: f32,
    // 5. Idle deep-sea breathing blend (`0.0` = active music, `1.0` = calm idle tide)
    idle_blend: f32,
    // 6. Continuous UI context targets
    drawer_shift_target: f32, // 0..1 when right-side desktop/landscape drawer is open
    preview_elevate_target: f32, // 0..1 when viewing WavePhysics / DspEngine / AudioSync
    zen_zoom_target: f32,     // 0..1 when in Zen mode
    inspected_band_u: Option<f32>,
    // 7. Critically-damped camera bias springs (zero overshoot!)
    yaw_bias: f32,
    yaw_vel: f32,
    pitch_bias: f32,
    pitch_vel: f32,
    zoom_bias: f32,
    zoom_vel: f32,
    // Short-lived impulse targets that decay cleanly back to 0
    yaw_impulse: f32,
    zoom_impulse: f32,
}

impl Default for SeaInteractionState {
    fn default() -> Self {
        Self {
            cal_wave_amp: 0.0,
            cal_tap_echo: 0.0,
            pluck_amp: 0.0,
            pluck_u: 0.5,
            sweep_prog: 1.0,
            sweep_dir: 1.0,
            sonar_prog: 1.0,
            idle_blend: 1.0,
            drawer_shift_target: 0.0,
            preview_elevate_target: 0.0,
            zen_zoom_target: 0.0,
            inspected_band_u: None,
            yaw_bias: 0.0,
            yaw_vel: 0.0,
            pitch_bias: 0.0,
            pitch_vel: 0.0,
            zoom_bias: 0.0,
            zoom_vel: 0.0,
            yaw_impulse: 0.0,
            zoom_impulse: 0.0,
        }
    }
}

#[inline]
fn step_crit_spring(x: &mut f32, v: &mut f32, target: f32, omega: f32, dt: f32) {
    let x0 = *x - target;
    let v0 = *v;
    let e = (-omega * dt).exp();
    *x = target + (x0 + (v0 + omega * x0) * dt) * e;
    *v = (v0 - omega * (v0 + omega * x0) * dt) * e;
}

pub struct VisualizerScene {
    pub config: VisualConfig,
    pub active_bands: usize,
    pub smoothed: [f32; MAX_BANDS],
    velocities: [f32; MAX_BANDS],

    // Continuous cubic advection history buffer (pre-smoothed to FIELD_COLS for O(1) per-dot lookup!)
    wave_rows: Vec<[f32; FIELD_COLS]>,
    #[cfg(feature = "kairo")]
    pub(crate) chapter: Option<&'static kairo::Chapter>,
    #[cfg(feature = "kairo")]
    pub(crate) sleeping: Option<Box<sleeping::Score>>,
    prev_driver: [f32; FIELD_COLS],
    wave_shift_accum: f32,
    // Ring/helix mode history (native band space)
    band_history: Vec<[f32; MAX_BANDS]>,

    // 2D Elastic Wave Membrane PDE state (85 × 28 continuous height & velocity fields)
    pde_h: Vec<f32>,
    pde_v: Vec<f32>,

    // Transient-driven ballistic & buoyant ember spark system
    sparks: SparkSystem,

    pub time: f32,
    pub director: CameraDirector,
    last_beat_counter: u64,
    beat_pulse: f32,
    beat_vel: f32,
    /// Instantaneous loudness envelope driving dynamic HDR Bloom.
    loudness_env: f32,
    /// Smoothed live BPM driving auto-scaled wave speed.
    smoothed_bpm: f32,

    /// Smoothly cross-faded album-cover color atmosphere & 64×64 scanline grid.
    cover_stops_cur: [[f32; 3]; 3],
    cover_stops_target: [[f32; 3]; 3],
    cover_scan_cur: Vec<[f32; 3]>,
    cover_scan_target: Vec<[f32; 3]>,
    cover_bg_cur: [f64; 4],
    cover_bg_target: [f64; 4],
    /// Per-track subtle hue, chord rotation & saturation tuning (so same-album songs feel distinct!)
    track_hue_cur: f32,
    track_hue_target: f32,
    track_rot_cur: f32,
    track_rot_target: f32,
    track_sat_cur: f32,
    track_sat_target: f32,
    /// Post-long-interlude emotional climax color surge (`0.0..1.0`, bolder & richer sampling!)
    climax_boost: f32,

    // Bounded elastic manual orbit & zoom offsets (never overwrites `camera_pace`!
    // Suppresses autonomous pacing while interacting, then glides smoothly back after 2.8s idle)
    user_interact_timer: f32,
    pub user_yaw_offset: f32,
    pub user_pitch_offset: f32,
    pub user_zoom_mul: f32,
    interaction: SeaInteractionState,

    pub dots: Vec<BillboardDot>,
}

impl VisualizerScene {
    pub fn new() -> Self {
        Self {
            config: VisualConfig::default(),
            active_bands: NUM_BANDS,
            smoothed: [0.0; MAX_BANDS],
            velocities: [0.0; MAX_BANDS],
            wave_rows: vec![[0.0; FIELD_COLS]; WAVE_HISTORY_ROWS],
            #[cfg(feature = "kairo")]
            chapter: None,
            #[cfg(feature = "kairo")]
            sleeping: None,
            prev_driver: [0.0; FIELD_COLS],
            wave_shift_accum: 0.0,
            band_history: vec![[0.0; MAX_BANDS]; 32],
            pde_h: vec![0.0; FIELD_COLS * FIELD_ROWS],
            pde_v: vec![0.0; FIELD_COLS * FIELD_ROWS],
            sparks: SparkSystem::new(),
            time: 0.0,
            director: CameraDirector::new(),
            last_beat_counter: 0,
            beat_pulse: 0.0,
            beat_vel: 0.0,
            loudness_env: 0.0,
            smoothed_bpm: 120.0,
            cover_stops_cur: CoverAtmosphere::default().stops,
            cover_stops_target: CoverAtmosphere::default().stops,
            cover_scan_cur: CoverAtmosphere::default().scan_grid.to_vec(),
            cover_scan_target: CoverAtmosphere::default().scan_grid.to_vec(),
            cover_bg_cur: CoverAtmosphere::default().bg_rgba,
            cover_bg_target: CoverAtmosphere::default().bg_rgba,
            track_hue_cur: 0.0,
            track_hue_target: 0.0,
            track_rot_cur: 0.0,
            track_rot_target: 0.0,
            track_sat_cur: 1.0,
            track_sat_target: 1.0,
            climax_boost: 0.0,
            user_interact_timer: 0.0,
            user_yaw_offset: 0.0,
            user_pitch_offset: 0.0,
            user_zoom_mul: 1.0,
            interaction: SeaInteractionState::default(),
            dots: Vec::with_capacity(36_000),
        }
    }

    /// Bounded additive orbit drag: never overwrites `camera_pace`; suppresses autonomous cuts
    /// while dragging and for 2.8s after release, then smoothly relaxes back into the director!
    pub fn orbit_drag(&mut self, dx: f32, dy: f32) {
        self.user_interact_timer = 2.8;
        self.user_yaw_offset = (self.user_yaw_offset - dx * 0.0045).clamp(-0.90, 0.90);
        self.user_pitch_offset = (self.user_pitch_offset + dy * 0.0040).clamp(-0.30, 0.52);
    }

    /// Bounded additive zoom scroll: never overwrites `camera_pace`; suppresses cuts while zooming.
    pub fn zoom_scroll(&mut self, delta: f32) {
        self.user_interact_timer = 2.8;
        self.user_zoom_mul = (self.user_zoom_mul * (1.0 - delta * 0.075)).clamp(0.58, 1.65);
    }

    pub fn set_cover_atmosphere(&mut self, atmo: &CoverAtmosphere) {
        self.cover_stops_target = atmo.stops;
        if atmo.scan_grid.len() == SCAN_GRID_W * SCAN_GRID_H {
            self.cover_scan_target.copy_from_slice(&atmo.scan_grid);
        }
        self.cover_bg_target = atmo.bg_rgba;
        self.director.set_cover_mood(atmo.mood);
    }

    /// Derive a tasteful per-track hue shift (±30°), cover-rotation quadrant, and saturation
    /// personality whenever the track changes — so tracks sharing the same album cover each have
    /// their own distinct color grading!
    pub fn set_track_variation(&mut self, seed: u64) {
        let u_hue = ((seed & 0xFFFF) as f32) / 65535.0; // 0..1
        let u_rot = (((seed >> 16) & 0xFFFF) as f32) / 65535.0; // 0..1
        let u_sat = (((seed >> 32) & 0xFFFF) as f32) / 65535.0; // 0..1
                                                                // ±0.085 hue shift (±30°): unmistakably fresh mood while staying faithful to the album!
        self.track_hue_target = (u_hue * 2.0 - 1.0) * 0.085;
        // Rotate starting chord to a fresh quadrant of the cover
        self.track_rot_target = u_rot * TAU;
        // Per-track saturation personality (0.90 .. 1.20)
        self.track_sat_target = 0.90 + u_sat * 0.30;
        self.climax_boost = 0.0;
        // Clear previous track's smoothed BPM & director lyric/emotion state
        self.smoothed_bpm = 120.0;
        self.director.on_track_changed();
    }

    /// A newly selected audio source can already have an arbitrary beat count.
    /// Start listening for the next edge without replaying that source's history.
    pub(crate) fn reset_beat_baseline(&mut self, counter: u64) {
        self.last_beat_counter = counter;
        self.beat_pulse = 0.0;
        self.beat_vel = 0.0;
    }

    /// Gently rotate the cover color-chord angle & subtle hue drift during long instrumental interludes.
    pub fn nudge_cover_chord(&mut self) {
        self.track_rot_target = (self.track_rot_target + 1.15) % TAU;
        self.track_hue_target = (self.track_hue_target + 0.032).clamp(-0.095, 0.095);
    }

    /// Trigger an aggressive, emotionally richer color surge right after a long instrumental bridge
    /// as the music enters its final chorus / climax!
    pub fn trigger_climax_color_surge(&mut self) {
        self.climax_boost = 1.0;
        self.track_rot_target = (self.track_rot_target + 1.95) % TAU;
        let dir = if self.track_hue_target >= 0.0 {
            1.0
        } else {
            -1.0
        };
        self.track_hue_target = (self.track_hue_target + dir * 0.045).clamp(-0.11, 0.11);
    }

    /// Bilinearly sample the 64×64 cover scan grid at normalized `(u, v) ∈ [0, 1]^2`.
    #[inline]
    fn sample_cover_scan(&self, u: f32, v: f32) -> [f32; 3] {
        sample_scan_grid(&self.cover_scan_cur, u, v)
    }

    pub fn background_rgba(&self) -> [f64; 4] {
        #[cfg(feature = "kairo")]
        if let Some(page) = self.chapter {
            return page.background();
        }
        if self.config.palette == ColorPalette::CoverAuto {
            self.cover_bg_cur
        } else {
            self.config.palette.background_rgba()
        }
    }

    /// Calm atmosphere-only 3-stop sky canopy palette (derived from cover shadow/atmosphere stops,
    /// deliberately keeping the vivid subject color `stops[1]` exclusive to the 3D wave & lasers!).
    pub fn ambient_sky_stops(&self) -> ([[f32; 3]; 3], f32) {
        #[cfg(feature = "kairo")]
        if let Some(page) = self.chapter {
            return (page.window, self.loudness_env);
        }
        let (s0, s2) = if self.config.palette == ColorPalette::CoverAuto {
            (self.cover_stops_cur[0], self.cover_stops_cur[2])
        } else {
            let p = self.config.palette;
            (
                p.sample_u_with_cover(0.12, 20, 0.55, &self.cover_stops_cur),
                p.sample_u_with_cover(0.88, 104, 0.55, &self.cover_stops_cur),
            )
        };
        // Mid-canopy velvet atmosphere: blend of shadow + rim atmosphere, gently deepened
        let mid = [
            (s0[0] * 0.55 + s2[0] * 0.45) * 0.78,
            (s0[1] * 0.55 + s2[1] * 0.45) * 0.78,
            (s0[2] * 0.55 + s2[2] * 0.45) * 0.84,
        ];
        ([s0, mid, s2], 0.0)
    }

    pub fn reset_camera(&mut self) {
        self.user_interact_timer = 0.0;
        self.user_yaw_offset = 0.0;
        self.user_pitch_offset = 0.0;
        self.user_zoom_mul = 1.0;
    }

    pub fn next_camera_shot(&mut self) {
        self.user_interact_timer = 0.0;
        if self.config.camera_pace == CameraSequencePace::Ac8Default {
            self.config.camera_pace = CameraSequencePace::Middle;
        }
        self.director
            .cut_next_shot(self.smoothed_bpm, self.config.camera_pace);
    }

    /// Update continuous UI context for gentle camera gimbal & sea coupling.
    pub fn set_ui_interaction_context(
        &mut self,
        drawer_right_shift: f32,
        preview_elevate: bool,
        zen_mode: bool,
        inspected_band_u: Option<f32>,
    ) {
        self.interaction.drawer_shift_target = drawer_right_shift.clamp(0.0, 1.0);
        self.interaction.preview_elevate_target = if preview_elevate { 1.0 } else { 0.0 };
        self.interaction.zen_zoom_target = if zen_mode { 1.0 } else { 0.0 };
        self.interaction.inspected_band_u = inspected_band_u.map(|u| u.clamp(0.05, 0.95));
    }

    /// 4/4 calibration beat wave: Beat 1 (strong) gives a full golden crest + subtle camera breath,
    /// Beat 3 gives a medium wave, Beats 2 & 4 give soft ripples.
    pub fn trigger_calibration_beat(&mut self, beat_in_bar: u8) {
        match beat_in_bar {
            0 => {
                self.interaction.cal_wave_amp = 0.72;
                self.interaction.zoom_impulse = -0.022;
            }
            2 => {
                self.interaction.cal_wave_amp = 0.40;
            }
            _ => {
                self.interaction.cal_wave_amp = 0.22;
            }
        }
    }

    /// Tactile confirmation ripple on the sea whenever the user taps during calibration.
    pub fn trigger_calibration_tap(&mut self) {
        self.interaction.cal_tap_echo = 0.34;
    }

    /// Gentle virtual pluck when adjusting wave/DSP sliders while idle so changes are immediately visible.
    pub fn trigger_param_pluck(&mut self, strength: f32) {
        let s = strength.clamp(0.15, 0.65);
        self.interaction.pluck_amp = self.interaction.pluck_amp.max(s);
        self.interaction.pluck_u = 0.5 + (self.time * 2.3).sin() * 0.14;
    }

    /// Directional breeze sweep & subtle camera yaw glide on track switch (`dir > 0`: Next, `< 0`: Prev).
    pub fn trigger_track_sweep(&mut self, dir: f32) {
        self.interaction.sweep_prog = 0.0;
        self.interaction.sweep_dir = if dir >= 0.0 { 1.0 } else { -1.0 };
        self.interaction.yaw_impulse = self.interaction.sweep_dir * 0.044;
    }

    /// Outward sonar ring pulse & gentle camera breath when starting live audio listening.
    pub fn trigger_sonar_pulse(&mut self) {
        self.interaction.sonar_prog = 0.0;
        self.interaction.zoom_impulse = 0.028;
    }

    #[cfg(feature = "kairo")]
    pub(crate) fn sync_score(&mut self, t: f32, dt: f32) {
        if !(-0.12..=0.65).contains(&(t - self.time)) {
            if let Some(score) = self.sleeping.as_mut() {
                score.clear_history();
            }
            self.wave_rows.fill([0.0; FIELD_COLS]);
            self.prev_driver.fill(0.0);
            self.smoothed.fill(0.0);
            self.velocities.fill(0.0);
            self.wave_shift_accum = 0.0;
            self.sparks = SparkSystem::new();
        }
        self.time = t - dt.clamp(1e-4, 0.05);
    }

    pub fn update(
        &mut self,
        dt: f32,
        metrics: &AudioFrameMetrics,
        lyric_phrase: Option<(usize, f32)>,
        track_progress: Option<f32>,
    ) {
        let dt = dt.clamp(1e-4, 0.05);
        self.time += dt;
        self.active_bands = metrics.active_bands.clamp(12, MAX_BANDS);

        // 1. Update `MusicDotOldHeights` with C1 dual-rate critically-damped spring (or asymmetric exp)
        let attack_alpha = 1.0 - (-dt / self.config.attack_tau.max(0.002)).exp();
        let decay_alpha = 1.0 - (-dt / self.config.decay_tau.max(0.004)).exp();
        let omega_attack = 2.8 / self.config.attack_tau.max(0.004);
        let omega_decay = 3.2 / self.config.decay_tau.max(0.008);

        for i in 0..self.active_bands {
            let target = metrics.spectrum[i].clamp(0.0, 1.0);
            match self.config.smoothing {
                SmoothingModel::AsymmetricExponential => {
                    let alpha = if target >= self.smoothed[i] {
                        attack_alpha
                    } else {
                        decay_alpha
                    };
                    self.smoothed[i] += (target - self.smoothed[i]) * alpha;
                }
                SmoothingModel::CriticallyDampedSpring => {
                    // Exact analytical dual-rate critically-damped spring:
                    // C1-continuous velocity with upward-momentum braking on release so peaks snap back briskly!
                    let is_decay = target < self.smoothed[i];
                    let omega_n = if is_decay { omega_decay } else { omega_attack };
                    let x0 = self.smoothed[i] - target;
                    let v0 = if is_decay && self.velocities[i] > 0.0 {
                        self.velocities[i] * 0.25
                    } else {
                        self.velocities[i]
                    };
                    let exp_wt = (-omega_n * dt).exp();
                    let next_x = (x0 + (v0 + omega_n * x0) * dt) * exp_wt;
                    let next_v = (v0 - omega_n * (v0 + omega_n * x0) * dt) * exp_wt;
                    self.smoothed[i] = (target + next_x).clamp(0.0, 1.25);
                    self.velocities[i] = next_v;
                }
            }
        }

        // Taper both edges of the spectrum to zero before driving the horizon.
        let n_bands = self.active_bands.clamp(12, MAX_BANDS);
        let band_min = 4.0_f32;
        let band_max = (n_bands as f32 - 4.0).max(band_min + 12.0);
        let mut driver = [0.0_f32; FIELD_COLS];
        for (c, amplitude) in driver.iter_mut().enumerate() {
            let u = c as f32 / (FIELD_COLS - 1) as f32;
            // Smooth Tukey-like raised-cosine taper on far-left & far-right wings
            let edge_l = smoothstep_f32(0.04, 0.18, u);
            let edge_r = smoothstep_f32(0.04, 0.18, 1.0 - u);
            let edge_win = edge_l * edge_r;

            let band_pos = band_min + u * (band_max - band_min);
            let raw = self.sample_smooth_band(&self.smoothed, band_pos);
            // Suppress noise floor & silent outer bands cleanly
            let gated = if raw < 0.025 { 0.0 } else { raw };
            *amplitude = gated * edge_win;
        }

        // 2b. Step unified optical-sea interactions (idle deep-sea tide, 4/4 calibration waves,
        // virtual parameter plucks, directional track sweep, sonar pulse, DSP band spotlight)
        let is_quiet = metrics.rms < 0.008 && metrics.peak < 0.025;
        let idle_target = if is_quiet { 1.0 } else { 0.0 };
        let idle_rate = if is_quiet { 0.75 } else { 4.2 };
        self.interaction.idle_blend +=
            (idle_target - self.interaction.idle_blend) * (1.0 - (-dt * idle_rate).exp());

        self.interaction.cal_wave_amp *= (-dt * 4.8).exp();
        self.interaction.cal_tap_echo *= (-dt * 6.5).exp();
        self.interaction.pluck_amp *= (-dt * 3.2).exp();
        if self.interaction.sweep_prog < 1.0 {
            self.interaction.sweep_prog = (self.interaction.sweep_prog + dt / 0.72).min(1.0);
        }
        if self.interaction.sonar_prog < 1.0 {
            self.interaction.sonar_prog = (self.interaction.sonar_prog + dt / 0.90).min(1.0);
        }

        let ib = self.interaction.idle_blend;
        let cal_a = self.interaction.cal_wave_amp;
        let tap_a = self.interaction.cal_tap_echo;
        let pluck_a = self.interaction.pluck_amp * ib.max(0.25);
        let pluck_u = self.interaction.pluck_u;
        let sweep_p = self.interaction.sweep_prog;
        let sweep_dir = self.interaction.sweep_dir;
        let sonar_p = self.interaction.sonar_prog;
        let band_u = self.interaction.inspected_band_u;

        for (c, amplitude) in driver.iter_mut().enumerate() {
            let u = c as f32 / (FIELD_COLS - 1) as f32;
            let edge_win = smoothstep_f32(0.04, 0.18, u) * smoothstep_f32(0.04, 0.18, 1.0 - u);
            let mut add = 0.0_f32;

            // Calm deep-sea breathing tide when paused/idle (~8s cycle, ultra-subtle!)
            if ib > 0.02 {
                let tide1 = (u * std::f32::consts::TAU * 1.5 - self.time * 0.78).sin() * 0.5 + 0.5;
                let tide2 = (u * std::f32::consts::TAU * 2.5 + self.time * 0.52).cos() * 0.5 + 0.5;
                let breathe = (self.time * 0.75).sin() * 0.35 + 0.65;
                add += (0.024 + 0.032 * tide1 * tide2) * breathe * ib;
            }
            // 4/4 calibration accented center wave + twin tap echo ripples
            if cal_a > 0.005 {
                let d = (u - 0.5) / 0.14;
                add += cal_a * (-d * d).exp();
            }
            if tap_a > 0.005 {
                let d1 = (u - 0.36) / 0.07;
                let d2 = (u - 0.64) / 0.07;
                add += tap_a * ((-d1 * d1).exp() + (-d2 * d2).exp());
            }
            // Idle parameter "virtual pluck" single-crest test wave
            if pluck_a > 0.005 {
                let d = (u - pluck_u) / 0.095;
                add += pluck_a * (-d * d).exp();
            }
            // Directional track-switch breeze wave
            if sweep_p < 0.995 {
                let head = if sweep_dir > 0.0 {
                    1.0 - sweep_p
                } else {
                    sweep_p
                };
                let d = (u - head) / 0.085;
                let env = (sweep_p * std::f32::consts::PI).sin();
                add += 0.32 * env * (-d * d).exp();
            }
            // Outward sonar ring pulse on listening start
            if sonar_p < 0.995 {
                let r = sonar_p * 0.46;
                let dist = ((u - 0.5).abs() - r) / 0.045;
                let env = (1.0 - sonar_p) * (sonar_p * 6.0).min(1.0);
                add += 0.42 * env * (-dist * dist).exp();
            }
            // DSP inspected-band spatial spotlight ridge
            if let Some(bu) = band_u {
                let d = (u - bu) / 0.022;
                add += 0.24 * (-d * d).exp();
            }

            if add > 0.0 {
                *amplitude = (*amplitude + add * edge_win).min(1.05);
            }
        }

        // Smoothly cross-fade album-cover stops, 32×32 scanline grid, and deep sky tint (~1.4s)
        let cover_alpha = 1.0 - (-dt * 1.4).exp();
        for s in 0..3 {
            for ch in 0..3 {
                self.cover_stops_cur[s][ch] +=
                    (self.cover_stops_target[s][ch] - self.cover_stops_cur[s][ch]) * cover_alpha;
            }
        }
        for i in 0..self.cover_scan_cur.len() {
            for ch in 0..3 {
                self.cover_scan_cur[i][ch] +=
                    (self.cover_scan_target[i][ch] - self.cover_scan_cur[i][ch]) * cover_alpha;
            }
        }
        let cover_alpha64 = cover_alpha as f64;
        for ch in 0..3 {
            self.cover_bg_cur[ch] +=
                (self.cover_bg_target[ch] - self.cover_bg_cur[ch]) * cover_alpha64;
        }
        self.track_hue_cur += (self.track_hue_target - self.track_hue_cur) * cover_alpha;
        self.track_rot_cur += (self.track_rot_target - self.track_rot_cur) * cover_alpha;
        self.track_sat_cur += (self.track_sat_target - self.track_sat_cur) * cover_alpha;
        if self.climax_boost > 0.0 {
            self.climax_boost = (self.climax_boost - dt / 38.0).max(0.0);
        }

        // Smooth BPM & instantaneous loudness envelope for reactive Bloom and BPM-coupled wave speed
        let bpm_alpha = 1.0 - (-dt * 1.6).exp();
        self.smoothed_bpm +=
            (metrics.estimated_bpm.clamp(70.0, 185.0) - self.smoothed_bpm) * bpm_alpha;

        let inst_loudness =
            (metrics.rms * 2.4 + metrics.peak * 0.45 + self.beat_pulse * 0.30).clamp(0.0, 1.6);
        let loud_tau = if inst_loudness >= self.loudness_env {
            0.018
        } else {
            0.105
        };
        let loud_alpha = 1.0 - (-dt / loud_tau).exp();
        self.loudness_env += (inst_loudness - self.loudness_env) * loud_alpha;

        // Continuous high-rate wave history buffer (interpolated smoothly at sub-frame resolution!)
        let eff_speed = self.effective_wave_speed();
        let advect_hz = (55.0 * eff_speed).clamp(12.0, 180.0);
        let step_period = 1.0 / advect_hz;
        self.wave_shift_accum += dt;
        while self.wave_shift_accum >= step_period {
            self.wave_shift_accum -= step_period;
            for r in (1..WAVE_HISTORY_ROWS).rev() {
                self.wave_rows[r] = self.wave_rows[r - 1];
            }
            self.wave_rows[0] = driver;
            #[cfg(feature = "kairo")]
            if let Some(score) = &mut self.sleeping {
                score.push(self.time - self.wave_shift_accum, &driver, n_bands);
            }

            for r in (1..self.band_history.len()).rev() {
                self.band_history[r] = self.band_history[r - 1];
            }
            self.band_history[0] = self.smoothed;
        }

        if self.config.wave_physics == WavePhysicsMode::ElasticWavePde {
            self.step_wave_pde(dt, &driver);
        }

        // 3. Spring-damped beat recoil
        // The detector may restart in place, e.g. when reopening a capture device.
        if metrics.beat_counter < self.last_beat_counter {
            self.reset_beat_baseline(metrics.beat_counter);
        }
        let beat_triggered = metrics.beat_counter > self.last_beat_counter;
        if beat_triggered {
            self.beat_vel += 4.2 + 4.0 * metrics.beat_strength;
            self.last_beat_counter = metrics.beat_counter;
        }
        // Critically-damped beat spring (ω = 9.0)
        {
            let w = 9.0_f32;
            let x0 = self.beat_pulse;
            let v0 = self.beat_vel;
            let e = (-w * dt).exp();
            self.beat_pulse = ((x0 + (v0 + w * x0) * dt) * e).clamp(0.0, 1.0);
            self.beat_vel = (v0 - w * (v0 + w * x0) * dt) * e;
        }

        // 4. Update transient-driven ballistic & buoyant ember sparks
        let scan_cur = &self.cover_scan_cur;
        self.sparks.update(
            dt,
            self.time,
            self.config.layout == VisualLayout::Ac8HorizonField,
            &driver,
            &self.prev_driver,
            metrics.spectral_flux,
            if beat_triggered {
                metrics.beat_strength
            } else {
                0.0
            },
            self.config.height_scale,
            self.config.palette,
            &self.cover_stops_cur,
            self.track_hue_cur,
            self.track_rot_cur,
            #[cfg(feature = "kairo")]
            self.chapter,
            |u, v| sample_scan_grid(scan_cur, u, v),
        );
        self.prev_driver = driver;

        // 5. Update live musical Protagonist anchor & step CameraDirector (with photon clearance!)
        let mut col_x_stage = [0.0_f32; FIELD_COLS];
        let mut col_vocal = [0.0_f32; FIELD_COLS];
        for c in 0..FIELD_COLS {
            col_x_stage[c] = (c as i32 - HALF_COLS) as f32 * CELL_X;
            let u = c as f32 / (FIELD_COLS - 1) as f32;
            let presence_bell = smoothstep_f32(0.22, 0.36, u) * smoothstep_f32(0.82, 0.64, u);
            if presence_bell > 0.01 {
                let lo = c.saturating_sub(8);
                let hi = (c + 8).min(FIELD_COLS - 1);
                let mut sum = 0.0_f32;
                for &v in &driver[lo..=hi] {
                    sum += v;
                }
                let local_avg = sum / ((hi - lo + 1) as f32);
                let prominence = (driver[c] - local_avg * 1.05).max(0.0);
                col_vocal[c] = (prominence * 2.8 * presence_bell).clamp(0.0, 0.72);
            }
        }
        self.director.update_protagonist(
            dt,
            &driver,
            &col_vocal,
            &col_x_stage,
            self.config.height_scale,
        );

        // Count down manual-interaction hold; once idle, smoothly relax user orbit/zoom back to neutral
        // so the autonomous camera director seamlessly resumes without jarring snaps!
        let user_interacting = self.user_interact_timer > 0.0;
        if self.user_interact_timer > 0.0 {
            self.user_interact_timer = (self.user_interact_timer - dt).max(0.0);
        } else {
            let relax_k = 1.0 - (-dt * 1.45).exp();
            self.user_yaw_offset *= 1.0 - relax_k;
            self.user_pitch_offset *= 1.0 - relax_k;
            self.user_zoom_mul += (1.0 - self.user_zoom_mul) * relax_k;
            if self.user_yaw_offset.abs() < 1e-4 {
                self.user_yaw_offset = 0.0;
            }
            if self.user_pitch_offset.abs() < 1e-4 {
                self.user_pitch_offset = 0.0;
            }
            if (self.user_zoom_mul - 1.0).abs() < 1e-4 {
                self.user_zoom_mul = 1.0;
            }
        }

        // Step critically-damped camera gimbal interaction biases (zero overshoot!)
        self.interaction.yaw_impulse *= (-dt * 4.5).exp();
        self.interaction.zoom_impulse *= (-dt * 7.5).exp();
        let band_yaw = self
            .interaction
            .inspected_band_u
            .map(|u| (u - 0.5) * 0.10)
            .unwrap_or(0.0);
        let target_yaw_bias =
            -0.052 * self.interaction.drawer_shift_target + band_yaw + self.interaction.yaw_impulse;
        let target_pitch_bias = 0.070 * self.interaction.preview_elevate_target;
        let target_zoom_bias = 0.060 * self.interaction.preview_elevate_target
            - 0.060 * self.interaction.zen_zoom_target
            + self.interaction.zoom_impulse;

        step_crit_spring(
            &mut self.interaction.yaw_bias,
            &mut self.interaction.yaw_vel,
            target_yaw_bias,
            5.8,
            dt,
        );
        step_crit_spring(
            &mut self.interaction.pitch_bias,
            &mut self.interaction.pitch_vel,
            target_pitch_bias,
            5.2,
            dt,
        );
        step_crit_spring(
            &mut self.interaction.zoom_bias,
            &mut self.interaction.zoom_vel,
            target_zoom_bias,
            6.5,
            dt,
        );

        // Slow camera drift gracefully to 28% speed during quiet deep-sea idle breathing
        let cam_dt = dt * (1.0 - 0.72 * self.interaction.idle_blend);
        let eff_yaw = self.user_yaw_offset + self.interaction.yaw_bias;
        let eff_pitch = self.user_pitch_offset + self.interaction.pitch_bias;
        let eff_zoom = (self.user_zoom_mul * (1.0 + self.interaction.zoom_bias)).clamp(0.72, 1.45);

        let z_horizon = HORIZON_ROW_Z as f32 * CELL_Z;
        let desired_pose = self.director.step(
            cam_dt,
            self.time,
            self.config.camera_pace,
            self.smoothed_bpm,
            self.loudness_env,
            metrics.bass_energy,
            self.beat_pulse,
            beat_triggered,
            metrics.beat_strength,
            lyric_phrase,
            track_progress,
            z_horizon,
            user_interacting,
            eff_yaw,
            eff_pitch,
            eff_zoom,
        );
        let min_y_clearance = if self.config.layout == VisualLayout::Ac8HorizonField {
            self.sample_field_height_at(desired_pose.pos.x, desired_pose.pos.z) + 1.85
        } else {
            1.5
        };
        self.director.apply_pose(dt, desired_pose, min_y_clearance);

        // 6. Generate precision HDR billboard dots & reflections
        self.rebuild_geometry();
    }

    /// Effective wave propagation speed combining user `wave_speed` (default 2.0)
    /// and live BPM ratio (`estimated_bpm / 120.0`).
    #[inline]
    pub fn effective_wave_speed(&self) -> f32 {
        let bpm_factor = if self.config.auto_bpm_wave_speed {
            (self.smoothed_bpm / 120.0).clamp(0.60, 1.85)
        } else {
            1.0
        };
        (self.config.wave_speed * bpm_factor).clamp(0.3, 4.5)
    }

    /// Instantaneous loudness-reactive HDR Bloom intensity.
    #[inline]
    pub fn effective_bloom(&self) -> f32 {
        if self.config.loudness_reactive_bloom {
            let mod_gain = 0.58 + 0.85 * self.loudness_env * self.config.bloom_reactivity;
            (self.config.bloom_intensity * mod_gain).clamp(0.0, 3.8)
        } else {
            self.config.bloom_intensity
        }
    }

    fn step_wave_pde(&mut self, dt: f32, driver: &[f32; FIELD_COLS]) {
        let speed = self.effective_wave_speed();
        // Scaled for the 155 × 77 grid (CELL = 0.70) with matched physical wave speed & dissipation
        let cz2 = 1355.0 * speed * speed;
        let cx2 = 164.0 * speed * speed;
        let s_decay = self.config.spatial_decay.clamp(0.4, 8.0);
        let damping = (3.4 + 1.45 * s_decay) * speed.sqrt();
        let restore = 4.5 + 2.2 * s_decay;

        // Exact CFL stability guarantee: h_dt * sqrt(cz2 + cx2) <= 0.35
        let max_c = (cz2 + cx2).sqrt();
        let substeps = ((dt * max_c / 0.35).ceil() as usize).clamp(1, 36);
        let h_dt = dt / substeps as f32;
        let cz = cz2.sqrt();

        for _ in 0..substeps {
            // Drive horizon boundary row r = 0 directly from spring-smoothed spectrum
            self.pde_h[..FIELD_COLS].copy_from_slice(driver);
            self.pde_v[..FIELD_COLS].fill(0.0);

            for r in 1..(FIELD_ROWS - 1) {
                let row_off = r * FIELD_COLS;
                for c in 0..FIELD_COLS {
                    let idx = row_off + c;
                    let hc = self.pde_h[idx];
                    let h_up = self.pde_h[idx - FIELD_COLS];
                    let h_dn = self.pde_h[idx + FIELD_COLS];
                    let h_lt = if c > 0 { self.pde_h[idx - 1] } else { hc };
                    let h_rt = if c + 1 < FIELD_COLS {
                        self.pde_h[idx + 1]
                    } else {
                        hc
                    };

                    let lap_z = h_up - 2.0 * hc + h_dn;
                    let lap_x = h_lt - 2.0 * hc + h_rt;
                    let acc = cz2 * lap_z + cx2 * lap_x - damping * self.pde_v[idx] - restore * hc;
                    self.pde_v[idx] += acc * h_dt;
                }
            }

            for r in 1..(FIELD_ROWS - 1) {
                let row_off = r * FIELD_COLS;
                for c in 0..FIELD_COLS {
                    let idx = row_off + c;
                    self.pde_h[idx] = (self.pde_h[idx] + self.pde_v[idx] * h_dt).clamp(-0.25, 1.45);
                }
            }

            // Absorbing Sommerfeld radiation boundary on foreground row
            let last_off = (FIELD_ROWS - 1) * FIELD_COLS;
            let prev_off = (FIELD_ROWS - 2) * FIELD_COLS;
            let absorb = (cz * h_dt).clamp(0.0, 0.95);
            for c in 0..FIELD_COLS {
                let h_last = self.pde_h[last_off + c];
                let h_prev = self.pde_h[prev_off + c];
                self.pde_h[last_off + c] = h_last + absorb * (h_prev - h_last);
            }
        }
    }

    /// O(1) continuous sub-frame Catmull-Rom cubic Hermite lookup across `wave_rows`!
    #[inline]
    fn sample_advected_col(&self, row: usize, col: usize, frac: f32) -> f32 {
        let s = (row as f32 - frac).max(0.0);
        let r1 = (s.floor() as usize).min(WAVE_HISTORY_ROWS - 1);
        let t = s - r1 as f32;
        let r0 = r1.saturating_sub(1);
        let r2 = (r1 + 1).min(WAVE_HISTORY_ROWS - 1);
        let r3 = (r1 + 2).min(WAVE_HISTORY_ROWS - 1);

        let y0 = self.wave_rows[r0][col];
        let y1 = self.wave_rows[r1][col];
        let y2 = self.wave_rows[r2][col];
        let y3 = self.wave_rows[r3][col];

        let c0 = y1;
        let c1 = 0.5 * (y2 - y0);
        let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
        (((c3 * t + c2) * t + c1) * t + c0).clamp(0.0, 1.35)
    }

    /// Attenuate from the horizon (depth 0) to the foreground (depth 1).
    #[inline]
    fn spatial_atten_at(&self, depth_t: f32) -> f32 {
        let is_pde = self.config.wave_physics == WavePhysicsMode::ElasticWavePde;
        let alpha_z = if is_pde {
            self.config.spatial_decay * 0.38
        } else {
            self.config.spatial_decay
        };
        (0.12 + 0.88 * (-alpha_z * depth_t).exp()) * (1.0 - 0.22 * depth_t)
    }

    /// Estimates the maximum local photon height near `(world_x, world_z)` so the camera
    /// always rides cleanly above the undulating sea of light.
    fn sample_field_height_at(&self, world_x: f32, world_z: f32) -> f32 {
        let z_min = HORIZON_ROW_Z as f32 * CELL_Z;
        let z_max = (HORIZON_ROW_Z + FIELD_ROWS as i32 - 1) as f32 * CELL_Z;
        let x_half = HALF_COLS as f32 * CELL_X;
        if world_z < z_min - 2.0 || world_z > z_max + 2.0 || world_x.abs() > x_half + 2.0 {
            return 0.0;
        }
        let r_center = ((world_z - z_min) / CELL_Z)
            .round()
            .clamp(0.0, (FIELD_ROWS - 1) as f32) as usize;
        let c_center = ((world_x / CELL_X) + HALF_COLS as f32)
            .round()
            .clamp(0.0, (FIELD_COLS - 1) as f32) as usize;

        let is_pde = self.config.wave_physics == WavePhysicsMode::ElasticWavePde;
        let advect_hz = (55.0 * self.effective_wave_speed()).clamp(12.0, 180.0);
        let frac = (self.wave_shift_accum * advect_hz).clamp(0.0, 0.9999);

        let r0 = r_center.saturating_sub(3);
        let r1 = (r_center + 3).min(FIELD_ROWS - 1);
        let c0 = c_center.saturating_sub(5);
        let c1 = (c_center + 5).min(FIELD_COLS - 1);

        let mut max_y = 0.0_f32;
        for r in r0..=r1 {
            let depth_t = r as f32 / (FIELD_ROWS - 1) as f32;
            let atten = self.spatial_atten_at(depth_t);
            let row_off = r * FIELD_COLS;
            for c in c0..=c1 {
                let e_raw = if is_pde {
                    self.pde_h[row_off + c].max(0.0)
                } else {
                    self.sample_advected_col(r, c, frac)
                };
                let e_eff = (e_raw * atten).clamp(0.0, 1.35);
                let dyn_e = e_eff * (0.78 + 0.58 * e_eff.powf(1.35));
                let y = 0.04 + dyn_e * self.config.height_scale * 0.96;
                if y > max_y {
                    max_y = y;
                }
            }
        }
        max_y
    }

    pub fn camera_basis(&self, aspect: f32) -> (Mat4, Vec3, Vec3, Vec3) {
        self.director.basis(aspect)
    }

    pub fn beat_pulse(&self) -> f32 {
        self.beat_pulse
    }

    /// Gaussian spatial sampling of `row[0..n_bands]` at continuous band position `center_band`
    /// so the horizon ridge forms smooth, flowing mountain silhouettes like the in-game engine.
    fn sample_smooth_band(&self, row: &[f32; MAX_BANDS], center_band: f32) -> f32 {
        let n = self.active_bands;
        let c = center_band.round() as i32;
        let mut sum = 0.0_f32;
        let mut wsum = 0.0_f32;
        for d in -3..=3 {
            let idx = (c + d).clamp(0, (n - 1) as i32) as usize;
            let dist = idx as f32 - center_band;
            let w = (-dist * dist * 0.22).exp();
            sum += row[idx] * w;
            wsum += w;
        }
        if wsum > 0.0 {
            sum / wsum
        } else {
            0.0
        }
    }

    fn rebuild_geometry(&mut self) {
        self.dots.clear();

        let h_scale = self.config.height_scale;
        let palette = self.config.palette;
        let n_bands = self.active_bands.clamp(12, MAX_BANDS);

        match self.config.layout {
            VisualLayout::Ac8HorizonField => {
                let advect_hz = (55.0 * self.effective_wave_speed()).clamp(12.0, 180.0);
                let frac = (self.wave_shift_accum * advect_hz).clamp(0.0, 0.9999);
                let is_pde = self.config.wave_physics == WavePhysicsMode::ElasticWavePde;

                // Precompute per-column X coordinate & Rotational Cover Sampling angle!
                // Rotating chord passes smoothly through cover center (0.5, 0.5) every 48s
                // so left/right wings sweep seamlessly across all 4 quadrants of the artwork!
                let mut col_x = [0.0_f32; FIELD_COLS];
                let mut col_u = [0.0_f32; FIELD_COLS];
                let mut col_edge_win = [0.0_f32; FIELD_COLS];
                let mut col_base_rgb = [[0.0_f32; 3]; FIELD_COLS];
                let track_rotator = HueRotator::new(self.track_hue_cur);
                let pop_rotator = HueRotator::new(0.14);
                let base_foundation = track_rotator.apply(self.cover_stops_cur[1]);
                let focal_accent_base = track_rotator.apply(self.cover_stops_cur[2]);
                // Contrasting "Vocal & Lead Instrument Pop" color: harmonious +48° hue shift from primary!
                let vocal_pop_col =
                    shift_rgb_hue(self.cover_stops_cur[1], self.track_hue_cur + 0.135);
                const ROTATE_PERIOD_SEC: f32 = 48.0;
                let theta_horizon = self.time * (TAU / ROTATE_PERIOD_SEC) + self.track_rot_cur;
                let cover_reach = 0.44 + 0.04 * self.climax_boost;
                let cover_saturation = self.track_sat_cur * (1.0 + 0.34 * self.climax_boost);

                // Precompute Vocal / Lead Instrument Spectral Prominence per column:
                // Detects sharp harmonic melodies (300 Hz - 4 kHz, u ∈ [0.28..0.74]) standing out
                // above neighboring accompaniment so vocals & lead instruments pop with a vivid contrasting hue!
                let mut col_vocal_pop = [0.0_f32; FIELD_COLS];
                for (c, pop) in col_vocal_pop.iter_mut().enumerate() {
                    let u = c as f32 / (FIELD_COLS - 1) as f32;
                    // Presence bell peaking in vocal & lead-instrument register (~300Hz..4kHz)
                    let presence_bell =
                        smoothstep_f32(0.22, 0.36, u) * smoothstep_f32(0.82, 0.64, u);
                    if presence_bell > 0.01 {
                        let e_cur = self.wave_rows[0][c];
                        let lo = c.saturating_sub(8);
                        let hi = (c + 8).min(FIELD_COLS - 1);
                        let mut sum = 0.0_f32;
                        for k in lo..=hi {
                            sum += self.wave_rows[0][k];
                        }
                        let local_avg = sum / ((hi - lo + 1) as f32);
                        let prominence = (e_cur - local_avg * 1.05).max(0.0);
                        *pop = (prominence * 2.8 * presence_bell).clamp(0.0, 0.72);
                    }
                }

                for c in 0..FIELD_COLS {
                    col_x[c] = (c as i32 - HALF_COLS) as f32 * CELL_X;
                    let u = c as f32 / (FIELD_COLS - 1) as f32;
                    col_u[c] = u;
                    col_edge_win[c] =
                        smoothstep_f32(0.04, 0.18, u) * smoothstep_f32(0.04, 0.18, 1.0 - u);
                    if palette != ColorPalette::CoverAuto {
                        let u_color = ((u - 0.16) / 0.68).clamp(0.0, 1.0);
                        col_base_rgb[c] =
                            palette.sample_u_with_cover(u_color, c, 0.35, &self.cover_stops_cur);
                    }
                }

                // Pillars and reflections use the same height and color as the ridge.
                let mut horizon_y = [0.0_f32; FIELD_COLS];
                let mut horizon_e = [0.0_f32; FIELD_COLS];
                let mut horizon_col = [[0.0_f32; 3]; FIELD_COLS];

                for r in 0..FIELD_ROWS {
                    let depth_t = r as f32 / (FIELD_ROWS - 1) as f32; // 0 = horizon crest, 1 = close foreground
                    let z = (HORIZON_ROW_Z + r as i32) as f32 * CELL_Z;
                    let spatial_atten = self.spatial_atten_at(depth_t);
                    let row_off = r * FIELD_COLS;
                    let do_refl = self.config.show_floor_reflections && r > 12 && (r & 3) == 0;
                    // Gentle rotational phase lag from horizon -> foreground creates a silky spiraling color current!
                    let (row_sin, row_cos) = if palette == ColorPalette::CoverAuto {
                        (theta_horizon - depth_t * 0.32).sin_cos()
                    } else {
                        (0.0, 1.0)
                    };

                    for c in 0..FIELD_COLS {
                        let x = col_x[c];
                        let u = col_u[c];
                        let e_raw = if is_pde {
                            self.pde_h[row_off + c].max(0.0)
                        } else {
                            self.sample_advected_col(r, c, frac)
                        };
                        let e_wave = (e_raw * spatial_atten).clamp(0.0, 1.35);

                        // Suppress silent left/right edges smoothly down to flat horizon plane
                        let edge_win = col_edge_win[c];
                        let active_swell = (0.18 + 0.82 * (e_wave * 4.0).min(1.0)) * edge_win;
                        let swell = 0.14 * (u * 10.0 - self.time * 1.55 + depth_t * 6.5).sin()
                            + 0.08 * (u * 18.0 + self.time * 0.95 - depth_t * 4.5).cos();
                        // Dynamic peak-expansion height curve: keeps quiet passages sleek & low
                        // while making chorus peaks soar dramatically into the sky!
                        let dyn_e = e_wave * (0.78 + 0.58 * e_wave.powf(1.35));
                        let y = (0.04
                            + dyn_e * h_scale * 0.96
                            + swell * 0.36 * active_swell * (1.0 - depth_t * 0.45))
                            .max(0.02);

                        // Rotational Cover Sampling + Same-Album Track Hue Shift + Vocal/Lead Pop Highlight!
                        #[cfg(feature = "kairo")]
                        let chapter_col = self.chapter.map(|page| page.color(e_wave));
                        #[cfg(not(feature = "kairo"))]
                        let chapter_col: Option<[f32; 3]> = None;
                        let col = if let Some(c_col) = chapter_col {
                            c_col
                        } else if palette == ColorPalette::CoverAuto {
                            let u_color = ((u - 0.16) / 0.68).clamp(0.0, 1.0);
                            let s = cover_reach * (u_color * 2.0 - 1.0);
                            let cu = 0.5 + s * row_cos;
                            let cv = 0.5 + s * row_sin;
                            let scan = track_rotator.apply(self.sample_cover_scan(cu, cv));
                            let accent_mix = (e_wave - 0.45).max(0.0) * 0.55;
                            let mut r_mix = base_foundation[0] * 0.20 + scan[0] * 0.80;
                            let mut g_mix = base_foundation[1] * 0.20 + scan[1] * 0.80;
                            let mut b_mix = base_foundation[2] * 0.20 + scan[2] * 0.80;
                            r_mix += (focal_accent_base[0] - r_mix) * accent_mix;
                            g_mix += (focal_accent_base[1] - g_mix) * accent_mix;
                            b_mix += (focal_accent_base[2] - b_mix) * accent_mix;

                            // Vocal & lead instrument harmonic pop: contrasting hue blooms on prominent lead melodies!
                            let v_pop = col_vocal_pop[c] * (0.35 + 0.65 * (1.0 - depth_t));
                            let rgb = [
                                r_mix + (vocal_pop_col[0] - r_mix) * v_pop,
                                g_mix + (vocal_pop_col[1] - g_mix) * v_pop,
                                b_mix + (vocal_pop_col[2] - b_mix) * v_pop,
                            ];
                            let luma = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
                            rgb.map(|v| (luma + (v - luma) * cover_saturation).clamp(0.0, 1.35))
                        } else {
                            let b_col = col_base_rgb[c];
                            let v_pop = col_vocal_pop[c] * 0.45 * (1.0 - depth_t * 0.6);
                            let pop_c = pop_rotator.apply(b_col);
                            [
                                b_col[0] + (pop_c[0] - b_col[0]) * v_pop,
                                b_col[1] + (pop_c[1] - b_col[1]) * v_pop,
                                b_col[2] + (pop_c[2] - b_col[2]) * v_pop,
                            ]
                        };
                        #[cfg(feature = "kairo")]
                        let (x, y) = if let Some(score) = &self.sleeping {
                            score.displace(r, frac, x, y, e_wave)
                        } else {
                            (x, y)
                        };

                        let radius = 0.044 + 0.046 * e_wave + 0.020 * depth_t;
                        let intensity =
                            (0.28 + 1.05 * e_wave) * (0.76 + 0.24 * (1.0 - depth_t * 0.30));

                        self.dots.push(BillboardDot {
                            pos_radius: [x, y, z, radius],
                            color_alpha: [col[0], col[1], col[2], intensity],
                            shape: [1.0, 1.0, 0.0, e_wave],
                        });

                        // Subtle wet-obsidian floor mirror reflections
                        if do_refl && (c & 1) == 0 {
                            let refl_fade = (-y * 0.52).exp() * 0.24;
                            if refl_fade > 0.025 {
                                self.dots.push(BillboardDot {
                                    pos_radius: [x, -y * 0.35, z, radius * 1.2],
                                    color_alpha: [col[0], col[1], col[2], intensity * refl_fade],
                                    shape: [1.0, 1.0, 0.0, e_wave],
                                });
                            }
                        }

                        // Dense pinpoint vertical curtains + sparse organic aurora on horizon ridge
                        if r == 0 {
                            horizon_y[c] = y;
                            horizon_e[c] = e_wave;
                            horizon_col[c] = col;

                            let step_y = 0.30;
                            let mut vy = 0.14;
                            while vy < y - 0.14 {
                                let frac_y = (vy / y).clamp(0.0, 1.0);
                                self.dots.push(BillboardDot {
                                    pos_radius: [x, vy, z, 0.034 + 0.030 * frac_y],
                                    color_alpha: [
                                        col[0],
                                        col[1],
                                        col[2],
                                        0.16 + 0.62 * frac_y * frac_y,
                                    ],
                                    shape: [1.0, 1.0, 0.0, e_wave],
                                });
                                vy += step_y;
                            }

                            self.dots.push(BillboardDot {
                                pos_radius: [x, y, z, 0.092 + 0.038 * e_wave],
                                color_alpha: [col[0], col[1], col[2], 1.25 + 0.55 * e_wave],
                                shape: [1.0, 1.0, 0.0, e_wave],
                            });

                            // Organic, ridge-hugging volumetric aurora curtain:
                            // Smoothly tapers to EXACT 0 at left & right wings (zero rectangular hard edges!)
                            // and rises organically from the undulating 3D mountain ridge!
                            let aurora_edge =
                                smoothstep_f32(0.05, 0.24, u) * smoothstep_f32(0.05, 0.24, 1.0 - u);
                            if aurora_edge > 0.005 {
                                // Multi-octave warped waves with zero floor -> genuine sparse drifting aurora plumes!
                                let warp = (x * 0.07 + self.time * 0.12).sin() * 1.6;
                                let flow_a = (x * 0.14 - self.time * 0.34 + warp).sin();
                                let flow_b = (x * 0.31 + self.time * 0.19 - warp * 0.5).cos();
                                let flow_c = (x * 0.055 + self.time * 0.11).sin();
                                let raw_flow = (0.5
                                    + 0.5 * (flow_a * 0.48 + flow_b * 0.32 + flow_c * 0.20))
                                    .clamp(0.0, 1.0);
                                // Sharp sparse gating: dark calm gaps (~0.02) + organic luminous plumes!
                                let sparse_plume = raw_flow.powf(3.2);
                                let flow_wave = 0.02 + 1.35 * sparse_plume;
                                let peak_gate = e_wave.powf(1.15);
                                let base_y = (y * 0.28).max(0.0);
                                // Height calibrated to 0.66
                                let vol_height = ((y * 1.45 + 4.4 + self.loudness_env * 2.0)
                                    * 0.66
                                    + flow_a * 0.65
                                    + flow_b * 0.32)
                                    * (0.25 + 0.75 * aurora_edge)
                                    * (0.55 + 0.65 * sparse_plume);
                                let vol_intensity = (0.14 + 0.28 * peak_gate)
                                    * flow_wave
                                    * aurora_edge.powf(1.35)
                                    * (0.90 + 0.45 * self.loudness_env);
                                self.dots.push(BillboardDot {
                                    pos_radius: [x, base_y, z - 1.5, 0.82],
                                    color_alpha: [col[0], col[1], col[2], vol_intensity],
                                    shape: [vol_height.max(0.75), 2.0, 0.0, 0.0],
                                });
                            }
                        }
                    }
                }

                // Place a pillar on every second column, symmetric about the center.
                if self.config.show_ridge_filaments {
                    let z_h = HORIZON_ROW_Z as f32 * CELL_Z;
                    for c in 0..FIELD_COLS {
                        if ((c as i32 - HALF_COLS) & 1) != 0 {
                            continue;
                        }
                        let x = col_x[c];
                        let y = horizon_y[c];
                        let e = horizon_e[c];
                        if y > 0.35 {
                            let col = horizon_col[c];
                            let rod_h = y;
                            let rod_intensity = 0.52 + 0.88 * e;
                            self.dots.push(BillboardDot {
                                pos_radius: [x, 0.0, z_h, 0.105],
                                color_alpha: [col[0], col[1], col[2], rod_intensity],
                                shape: [rod_h, 1.0, 0.0, 0.0],
                            });
                            if self.config.show_floor_reflections {
                                self.dots.push(BillboardDot {
                                    pos_radius: [x, 0.0, z_h, 0.13],
                                    color_alpha: [col[0], col[1], col[2], rod_intensity * 0.44],
                                    shape: [rod_h * 0.72, 1.0, -1.0, 0.0],
                                });
                            }
                        }
                    }
                }

                // Transient-ejected incandescent embers
                self.sparks.emit_billboards(&mut self.dots);
            }
            VisualLayout::SemitoneHelix => {
                let oct_step = 15.0 / (n_bands as f32 / 12.0).max(8.0);
                for i in 0..n_bands {
                    let u = i as f32 / (n_bands - 1).max(1) as f32;
                    let e = self.smoothed[i];
                    let theta = (i as f32 / 12.0) * TAU + self.time * 0.12;
                    let radius_r = 2.8 + (i as f32 / 12.0) * oct_step;
                    let x = theta.cos() * radius_r;
                    let z = theta.sin() * radius_r - 4.0;
                    let h = 0.25 + e * h_scale * 1.1;
                    let col = palette.sample_u_with_cover(u, i, e, &self.cover_stops_cur);

                    let mut y = 0.2;
                    while y < h {
                        let f = (y / h).clamp(0.0, 1.0);
                        self.dots.push(BillboardDot {
                            pos_radius: [x, y, z, 0.08 + 0.06 * f],
                            color_alpha: [col[0], col[1], col[2], 0.35 + 0.75 * f],
                            shape: [1.0, 1.0, 0.0, 0.0],
                        });
                        y += 0.32;
                    }
                    self.dots.push(BillboardDot {
                        pos_radius: [x, h, z, 0.16],
                        color_alpha: [col[0], col[1], col[2], 1.35],
                        shape: [1.0, 1.0, 0.0, 0.0],
                    });
                }
            }
            VisualLayout::HorizonRing => {
                for ring in 0..4 {
                    let ring_r = 15.0 - ring as f32 * 2.6;
                    let fade = 1.0 - ring as f32 * 0.2;
                    let row_idx = (ring * 5).min(self.band_history.len() - 1);
                    for i in 0..n_bands {
                        let u = i as f32 / (n_bands - 1).max(1) as f32;
                        let e = self.band_history[row_idx][i];
                        let theta = (i as f32 / n_bands as f32) * TAU - std::f32::consts::FRAC_PI_2;
                        let x = theta.cos() * ring_r;
                        let z = theta.sin() * ring_r - 4.0;
                        let h = 0.25 + e * h_scale * fade;
                        let col =
                            palette.sample_u_with_cover(u, i, e * fade, &self.cover_stops_cur);

                        self.dots.push(BillboardDot {
                            pos_radius: [x, h, z, 0.11 + 0.07 * e],
                            color_alpha: [col[0], col[1], col[2], (0.55 + 0.8 * e) * fade],
                            shape: [1.0, 1.0, 0.0, 0.0],
                        });
                        if self.config.show_ridge_filaments && ring == 0 && h > 0.6 {
                            self.dots.push(BillboardDot {
                                pos_radius: [x, 0.0, z, 0.18],
                                color_alpha: [col[0], col[1], col[2], 0.25 + 0.45 * e],
                                shape: [h, 1.0, 0.0, 0.0],
                            });
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn sample_scan_grid(grid: &[[f32; 3]], u: f32, v: f32) -> [f32; 3] {
    if grid.len() < SCAN_GRID_W * SCAN_GRID_H {
        return [1.0, 0.72, 0.18];
    }
    let fx = u.clamp(0.0, 1.0) * (SCAN_GRID_W - 1) as f32;
    let fy = v.clamp(0.0, 1.0) * (SCAN_GRID_H - 1) as f32;
    let x0 = (fx.floor() as usize).min(SCAN_GRID_W - 1);
    let y0 = (fy.floor() as usize).min(SCAN_GRID_H - 1);
    let x1 = (x0 + 1).min(SCAN_GRID_W - 1);
    let y1 = (y0 + 1).min(SCAN_GRID_H - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let c00 = grid[y0 * SCAN_GRID_W + x0];
    let c10 = grid[y0 * SCAN_GRID_W + x1];
    let c01 = grid[y1 * SCAN_GRID_W + x0];
    let c11 = grid[y1 * SCAN_GRID_W + x1];

    let mut out = [0.0_f32; 3];
    for ch in 0..3 {
        let top = c00[ch] + (c10[ch] - c00[ch]) * tx;
        let bot = c01[ch] + (c11[ch] - c01[ch]) * tx;
        out[ch] = top + (bot - top) * ty;
    }
    out
}

/// Uniform buffer passed to WGSL shaders each frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub camera_right: [f32; 4],
    pub camera_up: [f32; 4],
    pub params: [f32; 4],
    pub floor_glow: [f32; 4],
    pub floor_glow_left: [f32; 4],
    pub floor_glow_right: [f32; 4],
}

impl CameraUniform {
    pub fn from_scene(scene: &VisualizerScene, aspect: f32) -> Self {
        let (vp, cam_pos, right, up) = scene.camera_basis(aspect);
        let rot = HueRotator::new(scene.track_hue_cur);
        let sample_wing = |u: f32, band: usize| -> [f32; 3] {
            #[cfg(feature = "kairo")]
            if let Some(page) = scene.chapter {
                return page.color(u);
            }
            let raw =
                scene
                    .config
                    .palette
                    .sample_u_with_cover(u, band, 0.45, &scene.cover_stops_cur);
            if scene.config.palette == ColorPalette::CoverAuto {
                rot.apply(raw)
            } else {
                raw
            }
        };
        let glow_left = sample_wing(0.12, 24);
        let glow_mid = sample_wing(0.50, 64);
        let glow_right = sample_wing(0.88, 104);
        let z_horizon = HORIZON_ROW_Z as f32 * CELL_Z;
        let camera = Self {
            view_proj: vp.to_cols_array_2d(),
            camera_pos: Vec4::new(cam_pos.x, cam_pos.y, cam_pos.z, scene.director.focal_dist)
                .to_array(),
            camera_right: Vec4::new(right.x, right.y, right.z, 0.0).to_array(),
            camera_up: Vec4::new(up.x, up.y, up.z, 0.0).to_array(),
            params: [scene.time, scene.beat_pulse(), CELL_X, CELL_Z],
            floor_glow: [glow_mid[0], glow_mid[1], glow_mid[2], scene.loudness_env],
            floor_glow_left: [glow_left[0], glow_left[1], glow_left[2], z_horizon],
            floor_glow_right: [glow_right[0], glow_right[1], glow_right[2], 0.0],
        };
        #[cfg(feature = "kairo")]
        if let Some(score) = scene.sleeping.as_ref().filter(|s| s.camera) {
            let mut camera = camera;
            score.frame(
                &mut camera,
                scene.time,
                aspect,
                [
                    scene.user_yaw_offset,
                    scene.user_pitch_offset,
                    scene.user_zoom_mul,
                ],
            );
            return camera;
        }
        camera
    }
}

#[test]
fn beat_pulse_recovers_after_detector_restart() {
    let mut scene = VisualizerScene::new();
    let mut metrics = AudioFrameMetrics {
        beat_counter: 100,
        ..Default::default()
    };
    scene.update(1.0 / 180.0, &metrics, None, None);
    scene.set_track_variation(1);
    for count in [0, 1, 2, 3] {
        metrics.beat_counter = count;
        scene.update(1.0 / 180.0, &metrics, None, None);
        assert_eq!(scene.beat_pulse() > 0.0, count > 0);
    }
    assert_eq!(scene.last_beat_counter, 3);
}

#[test]
fn changing_source_does_not_replay_its_previous_beats() {
    let mut scene = VisualizerScene::new();
    scene.reset_beat_baseline(100);
    let mut metrics = AudioFrameMetrics {
        beat_counter: 100,
        ..Default::default()
    };
    scene.update(1.0 / 180.0, &metrics, None, None);
    assert_eq!(scene.beat_pulse(), 0.0);
    metrics.beat_counter += 1;
    scene.update(1.0 / 180.0, &metrics, None, None);
    assert!(scene.beat_pulse() > 0.0);
}

#[test]
fn cover_saturation_changes_billboards() {
    let mut a = VisualizerScene::new();
    let mut b = VisualizerScene::new();
    let mut m = AudioFrameMetrics::default();
    m.spectrum.fill(0.4);
    for scene in [&mut a, &mut b] {
        scene.config.palette = ColorPalette::CoverAuto;
        scene.cover_scan_cur.fill([0.9, 0.2, 0.1]);
    }
    a.track_sat_cur = 0.90;
    b.track_sat_cur = 1.20;
    a.update(1.0 / 180.0, &m, None, None);
    b.update(1.0 / 180.0, &m, None, None);
    let changes = a
        .dots
        .iter()
        .zip(&b.dots)
        .filter(|(x, y)| x.color_alpha != y.color_alpha)
        .count();
    assert!(
        changes > 0,
        "saturation changed but 0 / {} instance colors changed",
        a.dots.len()
    );
}
