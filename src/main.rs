mod audio;
mod config;
mod dsp;
mod render;
mod streaming;
mod ui;
mod visual;

use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use audio::AudioEngine;
use config::AppConfig;
use render::Renderer;
use streaming::{MprisCommand, StreamingHub};
use ui::{draw_hud, install_system_fonts, switch_track, HudState};
use visual::{ColorPalette, VisualizerScene};

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,

    audio: AudioEngine,
    streaming: StreamingHub,
    scene: VisualizerScene,
    hud: HudState,
    applied_atmo_version: u64,
    applied_track_version: u64,
    last_saved_config: AppConfig,
    last_save_check: Instant,

    last_frame: Instant,
    fps_smooth: f32,
    dragging_orbit: bool,
    last_cursor: Option<(f64, f64)>,
}

impl App {
    fn new() -> Self {
        let had_saved_file = AppConfig::config_path().is_some_and(|p| p.is_file());
        let loaded_cfg = AppConfig::load();

        let audio = AudioEngine::new();
        audio.lock_control().dsp_config = loaded_cfg.dsp;
        let mut streaming = StreamingHub::new(loaded_cfg.dsp);
        let mut scene = VisualizerScene::new();
        scene.config = loaded_cfg.visual;
        let mut hud = HudState::default();

        let mut loaded_cli = false;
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

        // Default to live PipeWire/PulseAudio Streaming Loopback if no CLI file was given
        if !loaded_cli {
            if let Ok(msg) = streaming.enable_loopback() {
                if !had_saved_file {
                    scene.config.palette = ColorPalette::CoverAuto;
                }
                hud.status_toast = Some(msg);
            }
        }

        let initial_saved = AppConfig {
            visual: scene.config,
            dsp: loaded_cfg.dsp,
        };

        Self {
            window: None,
            renderer: None,
            egui_ctx: egui::Context::default(),
            egui_state: None,
            audio,
            streaming,
            scene,
            hud,
            applied_atmo_version: 0,
            applied_track_version: 0,
            last_saved_config: initial_saved,
            last_save_check: Instant::now(),
            last_frame: Instant::now(),
            fps_smooth: 60.0,
            dragging_orbit: false,
            last_cursor: None,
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
        };
        if force || current != self.last_saved_config {
            current.save();
            self.last_saved_config = current;
        }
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

        let egui_resp = egui_state.on_window_event(window, &event);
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
                            self.hud.show_inspector = !self.hud.show_inspector;
                        }
                        KeyCode::KeyP => {
                            self.hud.show_playlist = !self.hud.show_playlist;
                        }
                        KeyCode::KeyH => {
                            self.hud.zen_mode = !self.hud.zen_mode;
                        }
                        KeyCode::KeyR => {
                            let mut ctrl = self.audio.lock_control();
                            ctrl.loop_mode = ctrl.loop_mode.next();
                        }
                        KeyCode::KeyA => {
                            if self.streaming.loopback_active {
                                self.streaming.send_command(MprisCommand::Previous);
                            } else {
                                switch_track(&self.audio, -1);
                            }
                        }
                        KeyCode::KeyD => {
                            if self.streaming.loopback_active {
                                self.streaming.send_command(MprisCommand::Next);
                            } else {
                                switch_track(&self.audio, 1);
                            }
                        }
                        KeyCode::KeyC => {
                            self.scene.reset_camera();
                        }
                        KeyCode::KeyN => {
                            self.scene.next_camera_shot();
                        }
                        KeyCode::KeyL => {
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
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().clamp(1e-4, 0.1);
                self.last_frame = now;
                self.fps_smooth = self.fps_smooth * 0.92 + (1.0 / dt) * 0.08;

                // Sync DSP config to streaming loopback capture
                let cur_dsp = self.audio.lock_control().dsp_config;
                self.streaming.set_dsp_config(cur_dsp);

                // Sync extracted album-cover atmosphere & per-track mood variation into 3D scene
                let stream_snap = self.streaming.snapshot();
                if stream_snap.atmosphere_version != self.applied_atmo_version {
                    self.applied_atmo_version = stream_snap.atmosphere_version;
                    self.scene.set_cover_atmosphere(&stream_snap.atmosphere);
                }
                if stream_snap.track_version != self.applied_track_version {
                    self.applied_track_version = stream_snap.track_version;
                    self.scene.set_track_variation(stream_snap.track_seed);
                    self.streaming.notify_track_changed();
                }

                // Lock-free seqlock read from active audio source (PipeWire loopback or local file)
                let metrics = if self.streaming.loopback_active {
                    self.streaming.bridge.read()
                } else {
                    self.audio.bridge.read()
                };
                let lyric_phrase = stream_snap
                    .track
                    .as_ref()
                    .and_then(|t| stream_snap.lyrics.active_phrase_at(t.interpolated_position()));
                let track_progress = stream_snap.track.as_ref().and_then(|t| {
                    if t.length_sec > 5.0 {
                        Some((t.interpolated_position() / t.length_sec).clamp(0.0, 1.0) as f32)
                    } else {
                        None
                    }
                });
                self.scene.update(dt, &metrics, lyric_phrase, track_progress);

                let raw_input = egui_state.take_egui_input(window);
                let full_output = self.egui_ctx.run(raw_input, |ctx| {
                    draw_hud(
                        ctx,
                        &mut self.hud,
                        &self.audio,
                        &mut self.streaming,
                        &stream_snap,
                        &mut self.scene,
                        &metrics,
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
                    ) {
                        Ok(()) => {}
                        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                            let size = window.inner_size();
                            renderer.resize(size);
                        }
                        Err(wgpu::SurfaceError::OutOfMemory) => event_loop.exit(),
                        Err(e) => log::warn!("Surface error: {e:?}"),
                    }
                }
                self.save_config_if_dirty(false);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().expect("Failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new();
    event_loop.run_app(&mut app).expect("Event loop error");
}
