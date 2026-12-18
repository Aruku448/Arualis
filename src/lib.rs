#[cfg(target_os = "android")]
pub mod android_bridge;
mod audio;
mod config;
mod dsp;
#[cfg(not(any(target_os = "windows", target_os = "android")))]
mod export;
mod render;
mod streaming;
mod ui;
mod visual;

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use audio::AudioEngine;
use config::AppConfig;
use dsp::MetricsDelayLine;
use render::Renderer;
use streaming::{MprisCommand, StreamingHub};
use ui::{draw_hud, install_system_fonts, DrawerTab, HudState};
use visual::{ColorPalette, VisualizerScene};

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,

    audio: AudioEngine,
    streaming: StreamingHub,
    metrics_delay_line: MetricsDelayLine,
    device_latency_profiles: BTreeMap<String, f32>,
    last_audio_device: String,
    scene: VisualizerScene,
    hud: HudState,
    applied_atmo_version: u64,
    applied_track_version: u64,
    last_local_track_ptr: usize,
    camera_lyrics: std::sync::Weak<streaming::SyncedLyrics>,
    last_lyric_pos: Option<f64>,
    last_was_loopback: bool,
    last_saved_config: AppConfig,
    last_save_check: Instant,

    last_frame: Instant,
    next_frame_at: Instant,
    fps_smooth: f32,
    dragging_orbit: bool,
    last_cursor: Option<(f64, f64)>,
    active_touches: HashMap<u64, (f64, f64)>,
    last_pinch_dist: Option<f64>,
    pending_pointer_reset: bool,
}

impl App {
    fn new() -> Self {
        let had_saved_file = AppConfig::config_path().is_some_and(|p| p.is_file());
        let loaded_cfg = AppConfig::load();

        let audio = AudioEngine::new();
        audio.lock_control().dsp_config = loaded_cfg.dsp;
        #[cfg_attr(target_os = "android", allow(unused_mut))]
        let mut streaming = StreamingHub::new(loaded_cfg.dsp);
        let mut scene = VisualizerScene::new();
        scene.config = loaded_cfg.visual;
        #[cfg_attr(target_os = "android", allow(unused_mut))]
        let mut hud = HudState::default();

        #[cfg_attr(target_os = "android", allow(unused_mut))]
        let mut loaded_cli = false;
        #[cfg(not(target_os = "android"))]
        for arg in std::env::args().skip(1) {
            let p = std::path::PathBuf::from(arg);
            if p.is_file() {
                match audio.load_file(&p) {
                    Ok((title, sr)) => {
                        loaded_cli = true;
                        hud.status_toast =
                            Some(format!("已加载: {title} ({:.1} kHz)", sr as f32 / 1000.0));
                    }
                    Err(e) => hud.status_toast = Some(format!("加载失败: {e}")),
                }
            }
        }

        // On desktop, default to live PipeWire/WASAPI Streaming Loopback if no CLI file was given.
        // On Android, wait for the user to tap "系统监听" (so we don't pop a MediaProjection dialog on cold launch).
        #[cfg(not(target_os = "android"))]
        if !loaded_cli {
            if let Ok(msg) = streaming.enable_loopback() {
                if !had_saved_file {
                    scene.config.palette = ColorPalette::CoverAuto;
                }
                hud.status_toast = Some(msg);
            }
        }
        #[cfg(target_os = "android")]
        {
            if !had_saved_file {
                scene.config.palette = ColorPalette::CoverAuto;
            }
            let _ = loaded_cli;
        }

        let initial_device = current_output_device_key();
        let mut device_latency_profiles = loaded_cfg.device_latency_profiles;
        if let Some(&saved_ms) = device_latency_profiles.get(&initial_device) {
            scene.config.audio_sync_delay_ms = saved_ms.clamp(0.0, 500.0);
        } else {
            device_latency_profiles.insert(
                initial_device.clone(),
                scene.config.audio_sync_delay_ms.clamp(0.0, 500.0),
            );
        }

        let initial_saved = AppConfig {
            visual: scene.config,
            dsp: loaded_cfg.dsp,
            device_latency_profiles: device_latency_profiles.clone(),
        };
        let last_was_loopback = streaming.loopback_active;

        Self {
            window: None,
            renderer: None,
            egui_ctx: egui::Context::default(),
            egui_state: None,
            audio,
            streaming,
            metrics_delay_line: MetricsDelayLine::new(500),
            device_latency_profiles,
            last_audio_device: initial_device,
            scene,
            hud,
            applied_atmo_version: 0,
            applied_track_version: 0,
            last_local_track_ptr: 0,
            camera_lyrics: std::sync::Weak::new(),
            last_lyric_pos: None,
            last_was_loopback,
            last_saved_config: initial_saved,
            last_save_check: Instant::now(),
            last_frame: Instant::now(),
            next_frame_at: Instant::now(),
            fps_smooth: 60.0,
            dragging_orbit: false,
            last_cursor: None,
            active_touches: HashMap::new(),
            last_pinch_dist: None,
            pending_pointer_reset: false,
        }
    }

    fn save_config_if_dirty(&mut self, force: bool) {
        if !force && self.last_save_check.elapsed().as_secs_f32() < 2.0 {
            return;
        }
        self.last_save_check = Instant::now();
        let current = AppConfig {
            visual: self.scene.config,
            dsp: self.audio.lock_control().dsp_config,
            device_latency_profiles: self.device_latency_profiles.clone(),
        };
        if force || current != self.last_saved_config {
            current.save();
            self.last_saved_config = current;
        }
    }

    fn current_pinch_distance(&self) -> Option<f64> {
        if self.active_touches.len() != 2 {
            return None;
        }
        let mut it = self.active_touches.values();
        let (x0, y0) = *it.next()?;
        let (x1, y1) = *it.next()?;
        Some(((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Arualis")
            .with_inner_size(LogicalSize::new(1440.0, 860.0));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create window"),
        );

        #[cfg(target_os = "android")]
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.recreate_surface(Arc::clone(&window));
            self.egui_state = Some(egui_winit::State::new(
                self.egui_ctx.clone(),
                egui::ViewportId::ROOT,
                &window,
                Some(window.scale_factor() as f32),
                None,
                None,
            ));
            self.hud.reset_on_resume();
            self.egui_ctx.set_zoom_factor(self.scene.config.ui_scale);
            self.egui_ctx.stop_dragging();
            self.pending_pointer_reset = true;
            self.active_touches.clear();
            self.last_pinch_dist = None;
            self.last_frame = Instant::now();
            self.next_frame_at = Instant::now();
            window.request_redraw();
            self.window = Some(window);
            return;
        }

        install_system_fonts(&self.egui_ctx);
        let renderer = pollster::block_on(Renderer::new(Arc::clone(&window)));
        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        if let Some(err) = &self.audio.error_message {
            self.hud.status_toast = Some(format!("Audio warning: {err}"));
        }

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.egui_state = Some(egui_state);
        self.last_frame = Instant::now();
        self.next_frame_at = Instant::now();
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        self.save_config_if_dirty(true);
        #[cfg(target_os = "android")]
        {
            self.active_touches.clear();
            self.last_pinch_dist = None;
            self.window = None;
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = self.window.as_ref() else {
            return;
        };
        let Some(egui_state) = self.egui_state.as_mut() else {
            return;
        };

        // Unconditionally wake the HUD on any touch/click/focus BEFORE egui can consume the event,
        // so auto-faded mobile controls always respond immediately even during retreat animations!
        if matches!(event, WindowEvent::Focused(true)) {
            self.hud.reset_on_resume();
            self.egui_ctx.stop_dragging();
            self.pending_pointer_reset = true;
            self.active_touches.clear();
            self.last_pinch_dist = None;
            #[cfg(target_os = "android")]
            window.request_redraw();
        } else if matches!(event, WindowEvent::Touch(_) | WindowEvent::MouseInput { .. }) {
            self.hud.last_interaction = Instant::now();
            #[cfg(target_os = "android")]
            window.request_redraw();
        }

        let egui_resp = egui_state.on_window_event(window, &event);
        // Window shortcuts also work while a settings widget has keyboard focus.
        #[cfg(not(target_os = "android"))]
        if let WindowEvent::KeyboardInput { event: key, is_synthetic: false, .. } = &event {
            if key.state == ElementState::Pressed && !key.repeat {
                let fullscreen = match key.physical_key {
                    PhysicalKey::Code(KeyCode::F11) => Some(window.fullscreen().is_none()),
                    PhysicalKey::Code(KeyCode::Escape) if window.fullscreen().is_some() => Some(false),
                    _ => None,
                };
                if let Some(enter) = fullscreen {
                    window.set_fullscreen(enter.then(|| {
                        winit::window::Fullscreen::Borderless(window.current_monitor())
                    }));
                    window.request_redraw();
                    return;
                }
            }
        }
        if egui_resp.consumed {
            return;
        }

        match event {
            WindowEvent::CloseRequested => {
                self.save_config_if_dirty(true);
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.resize(new_size);
                }
            }
            WindowEvent::DroppedFile(path) => {
                self.streaming.disable_loopback();
                match self.audio.load_file(&path) {
                    Ok((title, sr)) => {
                        self.hud.status_toast =
                            Some(format!("已加载: {title} ({:.1} kHz)", sr as f32 / 1000.0))
                    }
                    Err(e) => self.hud.status_toast = Some(format!("拖入失败: {e}")),
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Space => {
                            if self.streaming.loopback_active {
                                self.streaming.send_command(MprisCommand::PlayPause);
                            } else {
                                let mut ctrl = self.audio.lock_control();
                                ctrl.playing = !ctrl.playing;
                            }
                        }
                        KeyCode::KeyM => {
                            self.hud.toggle_drawer(DrawerTab::Studio);
                        }
                        KeyCode::KeyP => {
                            self.hud.toggle_drawer(DrawerTab::Queue);
                        }
                        KeyCode::KeyH => {
                            self.hud.zen_mode = !self.hud.zen_mode;
                        }
                        KeyCode::KeyR => {
                            let mut ctrl = self.audio.lock_control();
                            ctrl.loop_mode = ctrl.loop_mode.next();
                        }
                        KeyCode::KeyA => {
                            self.scene.trigger_track_sweep(-1.0);
                            if self.streaming.loopback_active {
                                self.streaming.send_command(MprisCommand::Previous);
                            } else {
                                self.audio.switch_track(-1);
                            }
                        }
                        KeyCode::KeyD => {
                            self.scene.trigger_track_sweep(1.0);
                            if self.streaming.loopback_active {
                                self.streaming.send_command(MprisCommand::Next);
                            } else {
                                self.audio.switch_track(1);
                            }
                        }
                        KeyCode::KeyC => {
                            self.scene.reset_camera();
                        }
                        KeyCode::KeyN => {
                            self.scene.next_camera_shot();
                        }
                        KeyCode::KeyL => {
                            #[cfg(not(target_os = "android"))]
                            if let Some(paths) = rfd::FileDialog::new()
                                .add_filter("Audio", &["mp3", "flac", "wav", "ogg", "m4a", "aac"])
                                .pick_files()
                            {
                                for p in paths {
                                    self.streaming.disable_loopback();
                                    match self.audio.load_file(&p) {
                                        Ok((title, sr)) => {
                                            self.hud.status_toast = Some(format!(
                                                "已加载: {title} ({:.1} kHz)",
                                                sr as f32 / 1000.0
                                            ))
                                        }
                                        Err(e) => {
                                            self.hud.status_toast = Some(format!("加载失败: {e}"))
                                        }
                                    }
                                }
                            }
                            #[cfg(target_os = "android")]
                            {
                                android_bridge::request_open_audio_files();
                            }
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                self.dragging_orbit = state == ElementState::Pressed;
                if !self.dragging_orbit {
                    self.last_cursor = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.dragging_orbit {
                    if let Some((lx, ly)) = self.last_cursor {
                        self.scene
                            .orbit_drag((position.x - lx) as f32, (position.y - ly) as f32);
                    }
                    self.last_cursor = Some((position.x, position.y));
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.02,
                };
                self.scene.zoom_scroll(scroll);
            }
            WindowEvent::Touch(touch) => {
                self.hud.last_interaction = Instant::now();
                match touch.phase {
                TouchPhase::Started => {
                    self.active_touches
                        .insert(touch.id, (touch.location.x, touch.location.y));
                    self.last_pinch_dist = self.current_pinch_distance();
                }
                TouchPhase::Moved => {
                    let prev = self
                        .active_touches
                        .insert(touch.id, (touch.location.x, touch.location.y));
                    if self.active_touches.len() == 1 {
                        if let Some((lx, ly)) = prev {
                            let inv_scale = 1.0 / (window.scale_factor().max(1.0) as f32);
                            self.scene.orbit_drag(
                                (touch.location.x - lx) as f32 * inv_scale,
                                (touch.location.y - ly) as f32 * inv_scale,
                            );
                        }
                        self.last_pinch_dist = None;
                    } else if self.active_touches.len() == 2 {
                        if let Some(dist) = self.current_pinch_distance() {
                            if let Some(prev_dist) = self.last_pinch_dist {
                                let inv_scale = 1.0 / window.scale_factor().max(1.0);
                                let delta = ((dist - prev_dist) * inv_scale * 0.025) as f32;
                                if delta.abs() > 1e-4 {
                                    self.scene.zoom_scroll(delta);
                                }
                            }
                            self.last_pinch_dist = Some(dist);
                        }
                    }
                }
                TouchPhase::Ended | TouchPhase::Cancelled => {
                    self.active_touches.remove(&touch.id);
                    self.last_pinch_dist = self.current_pinch_distance();
                }
            }
            }
            WindowEvent::RedrawRequested => {
                if let Some(err) = self.audio.poll_auto_advance() {
                    self.hud.status_toast = Some(format!("解码失败: {err}"));
                }

                #[cfg(target_os = "android")]
                {
                    let picked = android_bridge::drain_picked_files();
                    if !picked.is_empty() {
                        self.streaming.disable_loopback();
                        let (added, err) = self.audio.enqueue_files(&picked);
                        if added > 0 {
                            self.hud.status_toast = Some(format!("已加入 {added} 首本地曲目，正在解码播放"));
                        } else if let Some(e) = err {
                            self.hud.status_toast = Some(format!("导入失败: {e}"));
                        }
                    }
                    for act in android_bridge::drain_local_media_actions() {
                        match act.as_str() {
                            "play" => {
                                self.audio.ensure_output_stream();
                                self.audio.lock_control().playing = true;
                            }
                            "pause" | "stop" => {
                                self.audio.lock_control().playing = false;
                            }
                            "toggle" => {
                                let mut ctrl = self.audio.lock_control();
                                ctrl.playing = !ctrl.playing;
                            }
                            "next" => self.audio.switch_track(1),
                            "prev" => self.audio.switch_track(-1),
                            _ => {}
                        }
                    }
                }

                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().clamp(1e-4, 0.1);
                self.last_frame = now;
                self.fps_smooth = self.fps_smooth * 0.92 + (1.0 / dt) * 0.08;

                // Sync DSP config to streaming loopback capture & detect active local track changes
                let (cur_dsp, local_track_opt, local_pos_smooth) = {
                    let ctrl = self.audio.lock_control();
                    let tr = ctrl.active_track.clone();
                    let pos = tr.as_ref().map(|t| {
                        let base = ctrl.playhead_sample as f64 / t.sample_rate.max(1) as f64;
                        if ctrl.playing {
                            (base + ctrl.playhead_updated_at.elapsed().as_secs_f64().min(0.08))
                                .min(t.duration_sec())
                        } else {
                            base
                        }
                    });
                    (ctrl.dsp_config, tr, pos)
                };
                self.streaming.set_dsp_config(cur_dsp);

                if !self.streaming.loopback_active {
                    if let Some(ref tr) = local_track_opt {
                        let ptr = Arc::as_ptr(tr) as usize;
                        if ptr != self.last_local_track_ptr {
                            self.last_local_track_ptr = ptr;
                            self.streaming.resolve_local_track(tr);
                        }
                    }
                }

                #[cfg(target_os = "android")]
                {
                    let local_playing = !self.streaming.loopback_active
                        && self.audio.lock_control().playing;
                    if let Some(ref tr) = local_track_opt {
                        android_bridge::sync_local_playback_notification(
                            !self.streaming.loopback_active,
                            local_playing,
                            &tr.title,
                            &tr.artist,
                        );
                    } else {
                        android_bridge::sync_local_playback_notification(false, false, "", "");
                    }
                }

                // Force scene atmosphere & track-variation refresh when switching Streaming <-> Local
                if self.streaming.loopback_active != self.last_was_loopback {
                    self.last_was_loopback = self.streaming.loopback_active;
                    self.applied_atmo_version = u64::MAX;
                    self.applied_track_version = u64::MAX;
                }

                // Sync extracted album-cover atmosphere & per-track mood variation into 3D scene
                let active_snap = if self.streaming.loopback_active {
                    self.streaming.snapshot()
                } else {
                    self.streaming.local_snapshot()
                };
                if active_snap.atmosphere_version != self.applied_atmo_version {
                    self.applied_atmo_version = active_snap.atmosphere_version;
                    self.scene.set_cover_atmosphere(&active_snap.atmosphere);
                }
                if active_snap.track_version != self.applied_track_version {
                    self.applied_track_version = active_snap.track_version;
                    self.scene.set_track_variation(active_snap.track_seed);
                    if self.streaming.loopback_active {
                        self.streaming.notify_track_changed();
                    }
                }

                // Sync per-device audio output latency profile (auto-switches when Bluetooth connects/disconnects)
                let cur_device = current_output_device_key();
                if cur_device != self.last_audio_device {
                    self.device_latency_profiles.insert(
                        self.last_audio_device.clone(),
                        self.scene.config.audio_sync_delay_ms.clamp(0.0, 500.0),
                    );
                    self.last_audio_device = cur_device.clone();
                    if let Some(&saved_ms) = self.device_latency_profiles.get(&cur_device) {
                        self.scene.config.audio_sync_delay_ms = saved_ms.clamp(0.0, 500.0);
                    } else {
                        self.scene.config.audio_sync_delay_ms = 0.0;
                    }
                    self.metrics_delay_line.clear();
                } else {
                    self.device_latency_profiles.insert(
                        cur_device.clone(),
                        self.scene.config.audio_sync_delay_ms.clamp(0.0, 500.0),
                    );
                }
                self.hud.active_audio_device = cur_device;

                // Lock-free seqlock read from active audio source, then pass through the visual delay line
                let raw_metrics = if self.streaming.loopback_active {
                    self.streaming.bridge.read()
                } else {
                    self.audio.bridge.read()
                };
                let delay_ms = self.scene.config.audio_sync_delay_ms.clamp(0.0, 500.0);
                let metrics = self
                    .metrics_delay_line
                    .push_and_sample(now, raw_metrics, delay_ms);
                let (active_pos_opt, active_len_opt) = if self.streaming.loopback_active {
                    (
                        active_snap.track.as_ref().map(|t| t.interpolated_position()),
                        active_snap.track.as_ref().map(|t| t.length_sec),
                    )
                } else if let Some(ref tr) = local_track_opt {
                    (local_pos_smooth, Some(tr.duration_sec()))
                } else {
                    (None, None)
                };
                let delay_sec = delay_ms as f64 / 1000.0;
                let waiting_for_clock = self.streaming.loopback_active
                    && active_snap.track.as_ref()
                        .is_some_and(|t| t.is_playing && t.playback_rate <= 0.0);
                let lyric_pos = active_pos_opt.filter(|_| !waiting_for_clock).map(|pos| {
                    (pos - delay_sec + self.scene.config.lyric_offset_sec as f64).max(0.0)
                });
                // A late response, alignment swap or clock correction must not
                // look like a new stanza to the director.
                let jumped = match (self.last_lyric_pos, lyric_pos) {
                    (Some(prev), Some(now)) => !(-0.12..=0.65).contains(&(now - prev)),
                    (None, None) => false,
                    _ => true,
                };
                if jumped || self.camera_lyrics.as_ptr() != Arc::as_ptr(&active_snap.lyrics) {
                    self.camera_lyrics = Arc::downgrade(&active_snap.lyrics);
                    self.scene.director.resync_lyrics();
                }
                self.last_lyric_pos = lyric_pos;
                let lyric_phrase = lyric_pos.and_then(|pos| active_snap.lyrics.active_phrase_at(pos));
                let track_progress = match (active_pos_opt, active_len_opt) {
                    (Some(pos), Some(len)) if len > 5.0 => Some((pos / len).clamp(0.0, 1.0) as f32),
                    _ => None,
                };
                self.scene.update(dt, &metrics, lyric_phrase, track_progress);

                let mut raw_input = egui_state.take_egui_input(window);
                if self.pending_pointer_reset {
                    self.pending_pointer_reset = false;
                    raw_input.events.push(egui::Event::PointerGone);
                }
                #[cfg(not(target_os = "android"))]
                {
                    // Follow the compositor, including externally initiated changes.
                    self.hud.fullscreen = window.fullscreen().is_some();
                }
                let full_output = self.egui_ctx.run(raw_input, |ctx| {
                    draw_hud(
                        ctx,
                        &mut self.hud,
                        &self.audio,
                        &mut self.streaming,
                        &active_snap,
                        &mut self.scene,
                        &metrics,
                        dt,
                        self.fps_smooth,
                    );
                });
                egui_state.handle_platform_output(window, full_output.platform_output.clone());

                if let Some(renderer) = self.renderer.as_mut() {
                    let screen_desc = egui_wgpu::ScreenDescriptor {
                        size_in_pixels: [renderer.config.width, renderer.config.height],
                        pixels_per_point: window.scale_factor() as f32,
                    };
                    match renderer.render_frame(
                        &self.scene,
                        &self.egui_ctx,
                        full_output,
                        screen_desc,
                        self.hud.glass_specs,
                    ) {
                        Ok(()) => {}
                        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                            let size = window.inner_size();
                            renderer.force_reconfigure(size);
                        }
                        Err(wgpu::SurfaceError::OutOfMemory) => event_loop.exit(),
                        Err(e) => log::warn!("Surface error: {e:?}"),
                    }
                }
                // Pace rendering cleanly to the monitor's native refresh rate.
                let refresh_hz = window
                    .current_monitor()
                    .and_then(|m| m.refresh_rate_millihertz())
                    .map(|mhz| (mhz as f64 / 1000.0).clamp(30.0, 360.0))
                    .unwrap_or(120.0);
                let frame_dur = std::time::Duration::from_secs_f64(1.0 / refresh_hz);
                let after_render = Instant::now();
                self.next_frame_at = (self.next_frame_at + frame_dur).max(after_render);
                self.save_config_if_dirty(false);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        }
        // On Android, Swapchain uses `PresentMode::Fifo` (SurfaceFlinger hardware VSync), so
        // driving `request_redraw()` with `ControlFlow::Poll` delivers full native 60/90/120 Hz
        // animations without `ALooper_pollOnce` WaitUntil jitter or missed-frame stalls!
        #[cfg(target_os = "android")]
        {
            if let Some(window) = self.window.as_ref() {
                window.request_redraw();
            }
            event_loop.set_control_flow(ControlFlow::Poll);
            return;
        }
        #[cfg(not(target_os = "android"))]
        {
            let now = Instant::now();
            if now >= self.next_frame_at {
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
                event_loop.set_control_flow(ControlFlow::Wait);
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame_at));
            }
        }
    }
}

fn current_output_device_key() -> String {
    #[cfg(target_os = "android")]
    {
        android_bridge::current_audio_device()
    }
    #[cfg(not(target_os = "android"))]
    {
        "default".to_string()
    }
}

#[cfg(not(target_os = "android"))]
pub fn run_desktop() {
    env_logger::init();
    #[cfg(not(target_os = "windows"))]
    if let Some(export_args) = export::ExportArgs::parse_from_env() {
        export::run_export(export_args);
        return;
    }
    let event_loop = EventLoop::new().expect("Failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = App::new();
    event_loop.run_app(&mut app).expect("Event loop error");
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: winit::platform::android::activity::AndroidApp) {
    use winit::platform::android::EventLoopBuilderExtAndroid;

    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("Arualis"),
    );

    let crash_dir = app.internal_data_path();
    std::panic::set_hook(Box::new(move |info| {
        let msg = format!("RUST PANIC: {info}");
        log::error!("{msg}");
        if let Some(ref dir) = crash_dir {
            let _ = std::fs::create_dir_all(dir);
            let _ = std::fs::write(dir.join("last_crash.txt"), &msg);
        }
    }));

    android_bridge::set_android_env(app.vm_as_ptr(), app.activity_as_ptr());

    if let Some(data_dir) = app.internal_data_path() {
        android_bridge::set_internal_data_dir(data_dir);
    }

    let event_loop = EventLoop::builder()
        .with_android_app(app)
        .build()
        .expect("Failed to build Android event loop");
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app_state = App::new();
    if let Err(e) = event_loop.run_app(&mut app_state) {
        log::error!("Android event loop exited with error: {e}");
    }
}
