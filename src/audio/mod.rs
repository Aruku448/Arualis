pub mod decoder;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream};

use crate::dsp::{
    AudioFrameMetrics, BeatDetector, CenterVocalDetector, PrismatonConfig, PrismatonDsp,
    SpectrumBridge, CANONICAL_SAMPLE_RATE,
};
pub use decoder::{load_audio_file, probe_track_meta, DecodedTrack, TrackEntry};

/// Loop modes mirroring `ELiveMusicPlayerLoopType` (§5.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopMode {
    NoneLoop,
    SingleLoop,
    AllLoop,
}

impl LoopMode {
    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            Self::NoneLoop => "No Loop",
            Self::SingleLoop => "Single Loop",
            Self::AllLoop => "All Loop",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::NoneLoop => Self::SingleLoop,
            Self::SingleLoop => Self::AllLoop,
            Self::AllLoop => Self::NoneLoop,
        }
    }
}

/// Shared control state between UI thread and audio thread.
pub struct SharedAudioControl {
    pub playing: bool,
    pub volume: f32,
    pub loop_mode: LoopMode,
    pub dsp_config: PrismatonConfig,
    pub playlist: Vec<TrackEntry>,
    pub active_track: Option<Arc<DecodedTrack>>,
    pub loading_track: bool,
    pub last_decode_error: Option<String>,
    pub pending_auto_advance: Option<usize>,
    pub current_track: usize,
    pub playhead_sample: usize,
    pub playhead_updated_at: Instant,
    pub pending_seek: Option<usize>,
    pub track_changed: bool,
    /// Tap-to-Sync audio latency calibration metronome (120 BPM / 500 ms, 4/4 accented bar).
    pub calibration_active: bool,
    pub calibration_last_tick: Option<Instant>,
    pub calibration_tick_count: u64,
    pub calibration_beat_in_bar: u8,
}

impl Default for SharedAudioControl {
    fn default() -> Self {
        Self {
            playing: false,
            volume: 0.80,
            loop_mode: LoopMode::AllLoop,
            dsp_config: PrismatonConfig::default(),
            playlist: Vec::new(),
            active_track: None,
            loading_track: false,
            last_decode_error: None,
            pending_auto_advance: None,
            current_track: 0,
            playhead_sample: 0,
            playhead_updated_at: Instant::now(),
            pending_seek: None,
            track_changed: false,
            calibration_active: false,
            calibration_last_tick: None,
            calibration_tick_count: 0,
            calibration_beat_in_bar: 0,
        }
    }
}

/// Main audio engine owning the `cpal` output stream, lock-free `SpectrumBridge`,
/// and shared playback state.
pub struct AudioEngine {
    pub bridge: Arc<SpectrumBridge>,
    pub control: Arc<Mutex<SharedAudioControl>>,
    stream: Mutex<Option<Stream>>,
    decode_gen: Arc<AtomicU64>,
    pub error_message: Option<String>,
}

impl AudioEngine {
    /// Creates the audio engine WITHOUT eagerly opening a `cpal` playback stream,
    /// so Streaming Loopback mode never forces PipeWire/USB DAC sample-rate re-clocking
    /// or wastes idle CPU playing silence!
    pub fn new() -> Self {
        let bridge = Arc::new(SpectrumBridge::new());
        let control = Arc::new(Mutex::new(SharedAudioControl::default()));
        Self {
            bridge,
            control,
            stream: Mutex::new(None),
            decode_gen: Arc::new(AtomicU64::new(0)),
            error_message: None,
        }
    }

    /// Lazily open the `cpal` output stream only when playing local audio files.
    pub fn ensure_output_stream(&self) {
        let mut guard = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            match Self::start_cpal_stream(Arc::clone(&self.bridge), Arc::clone(&self.control)) {
                Ok(stream) => *guard = Some(stream),
                Err(err) => log::warn!("Audio output unavailable ({err}); running in silent fallback."),
            }
        }
    }

    /// Release the `cpal` output stream when switching to Streaming Loopback mode.
    pub fn release_output_stream(&self) {
        let mut guard = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }

    /// Start the 120 BPM (500 ms period) 4/4 accented click metronome for Tap-to-Sync
    /// Bluetooth/audio-path latency calibration.
    pub fn start_calibration_metronome(&self) {
        self.ensure_output_stream();
        let mut ctrl = self.lock_control();
        ctrl.calibration_active = true;
        ctrl.calibration_last_tick = None;
        ctrl.calibration_tick_count = 0;
        ctrl.calibration_beat_in_bar = 0;
    }

    /// Stop the calibration metronome and release the output stream if no local track is playing.
    pub fn stop_calibration_metronome(&self) {
        let should_release = {
            let mut ctrl = self.lock_control();
            ctrl.calibration_active = false;
            !ctrl.playing && ctrl.playlist.is_empty()
        };
        if should_release {
            self.release_output_stream();
        }
    }

    /// Query calibration metronome state: `(active, last_tick_instant, tick_count, beat_in_bar_0_to_3)`.
    pub fn calibration_tick_info(&self) -> (bool, Option<Instant>, u64, u8) {
        let ctrl = self.lock_control();
        (
            ctrl.calibration_active,
            ctrl.calibration_last_tick,
            ctrl.calibration_tick_count,
            ctrl.calibration_beat_in_bar,
        )
    }

    /// Poison-safe lock helper for shared audio playback & DSP configuration.
    #[inline]
    pub fn lock_control(&self) -> std::sync::MutexGuard<'_, SharedAudioControl> {
        self.control.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn load_file(&self, path: &Path) -> Result<(String, u32), String> {
        self.ensure_output_stream();
        self.decode_gen.fetch_add(1, Ordering::AcqRel);
        let track = Arc::new(load_audio_file(path)?);
        let title = track.title.clone();
        let sr = track.sample_rate;
        let entry = TrackEntry {
            path: path.to_path_buf(),
            title: title.clone(),
            artist: track.artist.clone(),
            sample_rate: sr,
        };
        let mut ctrl = self.lock_control();
        let idx = if let Some(existing) = ctrl.playlist.iter().position(|e| e.path == path) {
            ctrl.playlist[existing] = entry;
            existing
        } else {
            ctrl.playlist.push(entry);
            ctrl.playlist.len() - 1
        };
        ctrl.current_track = idx;
        ctrl.active_track = Some(track);
        ctrl.loading_track = false;
        ctrl.pending_auto_advance = None;
        ctrl.playhead_sample = 0;
        ctrl.playhead_updated_at = Instant::now();
        ctrl.pending_seek = Some(0);
        ctrl.playing = true;
        ctrl.track_changed = true;
        Ok((title, sr))
    }

    /// Fast metadata-only batch import (zero PCM memory for queued tracks).
    /// Automatically starts decoding & playing the first newly added track in the background.
    pub fn enqueue_files(&self, paths: &[PathBuf]) -> (usize, Option<String>) {
        let mut added = 0usize;
        let mut first_target: Option<usize> = None;
        let mut first_err: Option<String> = None;

        for p in paths {
            match probe_track_meta(p) {
                Ok(entry) => {
                    let mut ctrl = self.lock_control();
                    let idx = if let Some(existing) =
                        ctrl.playlist.iter().position(|e| e.path == entry.path)
                    {
                        existing
                    } else {
                        ctrl.playlist.push(entry);
                        added += 1;
                        ctrl.playlist.len() - 1
                    };
                    if first_target.is_none() {
                        first_target = Some(idx);
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }

        if let Some(idx) = first_target {
            self.select_track(idx);
        }
        (added, first_err)
    }

    /// Lazily decode only the selected track on a background thread, freeing previous PCM memory.
    pub fn select_track(&self, idx: usize) {
        self.ensure_output_stream();
        let gen = self.decode_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let path = {
            let mut ctrl = self.lock_control();
            let Some(entry) = ctrl.playlist.get(idx).cloned() else {
                return;
            };
            ctrl.current_track = idx;
            ctrl.pending_auto_advance = None;
            if ctrl
                .active_track
                .as_ref()
                .and_then(|t| t.source_path.as_ref())
                == Some(&entry.path)
            {
                ctrl.playhead_sample = 0;
                ctrl.playhead_updated_at = Instant::now();
                ctrl.pending_seek = Some(0);
                ctrl.playing = true;
                ctrl.loading_track = false;
                ctrl.track_changed = true;
                return;
            }
            ctrl.active_track = None;
            ctrl.playhead_sample = 0;
            ctrl.pending_seek = Some(0);
            ctrl.playing = false;
            ctrl.loading_track = true;
            ctrl.track_changed = true;
            entry.path
        };

        let control = Arc::clone(&self.control);
        let decode_gen = Arc::clone(&self.decode_gen);
        let _ = std::thread::Builder::new()
            .name("arualis-decode".into())
            .spawn(move || match load_audio_file(&path) {
                Ok(decoded) => {
                    if decode_gen.load(Ordering::Acquire) != gen {
                        return;
                    }
                    let track = Arc::new(decoded);
                    let mut ctrl = control.lock().unwrap_or_else(|e| e.into_inner());
                    if decode_gen.load(Ordering::Acquire) != gen {
                        return;
                    }
                    ctrl.active_track = Some(track);
                    ctrl.loading_track = false;
                    ctrl.playhead_sample = 0;
                    ctrl.playhead_updated_at = Instant::now();
                    ctrl.pending_seek = Some(0);
                    ctrl.playing = true;
                    ctrl.track_changed = true;
                }
                Err(err) => {
                    if decode_gen.load(Ordering::Acquire) != gen {
                        return;
                    }
                    let mut ctrl = control.lock().unwrap_or_else(|e| e.into_inner());
                    ctrl.loading_track = false;
                    ctrl.last_decode_error = Some(err);
                }
            });
    }

    /// Poll auto-advance requests raised by the audio callback thread and surface decode errors.
    pub fn poll_auto_advance(&self) -> Option<String> {
        let (next_idx, err) = {
            let mut ctrl = self.lock_control();
            (ctrl.pending_auto_advance.take(), ctrl.last_decode_error.take())
        };
        if let Some(idx) = next_idx {
            self.select_track(idx);
        }
        err
    }

    /// Clear all queued local tracks and free active PCM memory.
    pub fn clear_playlist(&self) {
        self.decode_gen.fetch_add(1, Ordering::AcqRel);
        let mut ctrl = self.lock_control();
        ctrl.playlist.clear();
        ctrl.active_track = None;
        ctrl.current_track = 0;
        ctrl.playhead_sample = 0;
        ctrl.pending_seek = Some(0);
        ctrl.pending_auto_advance = None;
        ctrl.loading_track = false;
        ctrl.playing = false;
        ctrl.track_changed = true;
    }

    fn start_cpal_stream(
        bridge: Arc<SpectrumBridge>,
        control: Arc<Mutex<SharedAudioControl>>,
    ) -> Result<Stream, String> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| "No default audio output device".to_string())?;

        let supported = device
            .default_output_config()
            .map_err(|e| format!("Failed to query output config: {e}"))?;
        let sample_format = supported.sample_format();
        let config: cpal::StreamConfig = supported.into();
        let out_rate = config.sample_rate.0;
        let out_channels = config.channels as usize;

        let mut processor = AudioCallbackProcessor::new(out_rate, bridge, control);

        let err_fn = |err| log::error!("cpal stream error: {err}");
        let stream = match sample_format {
            SampleFormat::F32 => device
                .build_output_stream(
                    &config,
                    move |data: &mut [f32], _| {
                        processor.fill_f32(data, out_channels);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("build_output_stream(f32): {e}"))?,
            SampleFormat::I16 => device
                .build_output_stream(
                    &config,
                    move |data: &mut [i16], _| {
                        processor.fill_i16(data, out_channels);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("build_output_stream(i16): {e}"))?,
            SampleFormat::U16 => device
                .build_output_stream(
                    &config,
                    move |data: &mut [u16], _| {
                        processor.fill_u16(data, out_channels);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("build_output_stream(u16): {e}"))?,
            other => return Err(format!("Unsupported sample format: {other:?}")),
        };

        stream
            .play()
            .map_err(|e| format!("Failed to start audio stream: {e}"))?;
        Ok(stream)
    }
}

/// Real-time audio callback state running exclusively on the OS audio thread.
/// Runs `PrismatonDsp` at the **source's native sample rate** (e.g., 44.1 / 48 / 96 / 192 / 384 kHz+)
/// and adapts cleanly to the hardware DAC sample rate.
struct AudioCallbackProcessor {
    out_rate: f64,
    src_rate: f64,
    dsp_block_size: usize,
    bridge: Arc<SpectrumBridge>,
    control: Arc<Mutex<SharedAudioControl>>,
    dsp: PrismatonDsp,
    beat: BeatDetector,
    vocal_det: CenterVocalDetector,
    resample_phase: f64,
    prev_src: [f32; 2],
    curr_src: [f32; 2],
    playing: bool,
    volume: f32,
    loop_mode: LoopMode,
    current_track: Option<Arc<DecodedTrack>>,
    playhead: usize,
    mono_block: Vec<f32>,
    calibration_active: bool,
    cal_period_samples: usize,
    cal_sample_pos: usize,
    cal_beat_idx: u8,
}

impl AudioCallbackProcessor {
    fn new(
        out_rate: u32,
        bridge: Arc<SpectrumBridge>,
        control: Arc<Mutex<SharedAudioControl>>,
    ) -> Self {
        let cal_period_samples = ((out_rate as f64) * 0.5).round().max(4000.0) as usize;
        Self {
            out_rate: out_rate as f64,
            src_rate: CANONICAL_SAMPLE_RATE as f64,
            dsp_block_size: 512,
            bridge,
            control,
            dsp: PrismatonDsp::new(CANONICAL_SAMPLE_RATE, PrismatonConfig::default()),
            beat: BeatDetector::new(),
            vocal_det: CenterVocalDetector::new(CANONICAL_SAMPLE_RATE),
            resample_phase: 0.0,
            prev_src: [0.0, 0.0],
            curr_src: [0.0, 0.0],
            playing: false,
            volume: 0.80,
            loop_mode: LoopMode::AllLoop,
            current_track: None,
            playhead: 0,
            mono_block: Vec::with_capacity(4096),
            calibration_active: false,
            cal_period_samples,
            cal_sample_pos: 0,
            cal_beat_idx: 0,
        }
    }

    fn update_source_rate(&mut self, new_rate: u32) {
        let new_rate_f = (new_rate as f64).max(8_000.0);
        if (self.src_rate - new_rate_f).abs() >= 1.0 {
            self.src_rate = new_rate_f;
            self.dsp_block_size = ((new_rate_f / 48_000.0) * 512.0).round().max(128.0) as usize;
            self.dsp.set_sample_rate(new_rate_f as f32);
            self.vocal_det.set_sample_rate(new_rate_f as f32);
            self.mono_block.clear();
        }
    }

    fn sync_control(&mut self) {
        if let Ok(mut ctrl) = self.control.try_lock() {
            self.playing = ctrl.playing;
            self.volume = ctrl.volume;
            self.loop_mode = ctrl.loop_mode;
            self.dsp.set_config(ctrl.dsp_config);
            if ctrl.calibration_active && !self.calibration_active {
                self.cal_sample_pos = 0;
                self.cal_beat_idx = 0;
            }
            self.calibration_active = ctrl.calibration_active;

            if ctrl.track_changed {
                ctrl.track_changed = false;
                self.current_track = ctrl.active_track.clone();
                self.playhead = ctrl.playhead_sample;
                self.dsp.reset();
                self.beat.reset();
                self.vocal_det.reset();
            }
            if let Some(seek) = ctrl.pending_seek.take() {
                self.playhead = seek;
            }
            ctrl.playhead_sample = self.playhead;
            ctrl.playhead_updated_at = Instant::now();
        }

        if let Some(track) = &self.current_track {
            self.update_source_rate(track.sample_rate);
        }
    }

    fn handle_track_end(&mut self) {
        if let Ok(mut ctrl) = self.control.try_lock() {
            if ctrl.playlist.is_empty() {
                self.playing = false;
                ctrl.playing = false;
                return;
            }
            match ctrl.loop_mode {
                LoopMode::SingleLoop => {
                    self.playhead = 0;
                    ctrl.playhead_sample = 0;
                }
                LoopMode::AllLoop => {
                    if ctrl.playlist.len() <= 1 {
                        self.playhead = 0;
                        ctrl.playhead_sample = 0;
                    } else {
                        let next = (ctrl.current_track + 1) % ctrl.playlist.len();
                        ctrl.pending_auto_advance = Some(next);
                        self.playing = false;
                        ctrl.playing = false;
                    }
                }
                LoopMode::NoneLoop => {
                    if ctrl.current_track + 1 < ctrl.playlist.len() {
                        let next = ctrl.current_track + 1;
                        ctrl.pending_auto_advance = Some(next);
                        self.playing = false;
                        ctrl.playing = false;
                    } else {
                        self.playing = false;
                        ctrl.playing = false;
                    }
                }
            }
        }
    }

    #[inline]
    fn next_native_stereo(&mut self) -> [f32; 2] {
        let stereo = if self.playing {
            if let Some(track) = &self.current_track {
                if self.playhead < track.samples.len() {
                    let s = track.samples[self.playhead];
                    self.playhead += 1;
                    s
                } else {
                    self.handle_track_end();
                    [0.0, 0.0]
                }
            } else {
                [0.0, 0.0]
            }
        } else {
            [0.0, 0.0]
        };

        self.vocal_det.feed_stereo(stereo[0], stereo[1]);
        let mono = 0.5 * (stereo[0] + stereo[1]);
        self.mono_block.push(mono);
        if self.mono_block.len() >= self.dsp_block_size {
            self.process_dsp_block();
        }

        [stereo[0] * self.volume, stereo[1] * self.volume]
    }

    fn process_dsp_block(&mut self) {
        let mut sum_sq = 0.0_f32;
        let mut peak = 0.0_f32;
        for &m in &self.mono_block {
            sum_sq += m * m;
            let a = m.abs();
            if a > peak {
                peak = a;
            }
        }
        let rms = (sum_sq / self.mono_block.len() as f32).sqrt();
        let block_dt = self.mono_block.len() as f64 / self.src_rate;

        self.dsp.process_mono(&self.mono_block);
        let spectrum = *self.dsp.spectrum();
        let spectrum_db = *self.dsp.spectrum_db();
        let (spectral_flux, bass_energy, beat_counter, beat_strength, estimated_bpm) =
            self.beat.update(&spectrum, block_dt);
        let (vocal_presence, vocal_onset) = self.vocal_det.finish_block(block_dt as f32);

        let metrics = AudioFrameMetrics {
            spectrum,
            spectrum_db,
            active_bands: self.dsp.active_bands(),
            rms,
            peak,
            bass_energy,
            spectral_flux,
            beat_counter,
            beat_strength,
            estimated_bpm,
            vocal_presence,
            vocal_onset,
            sample_rate: self.src_rate as f32,
        };
        self.bridge.publish(&metrics);
        self.mono_block.clear();
    }

    #[inline]
    fn next_calibration_click(&mut self) -> f32 {
        if !self.calibration_active {
            return 0.0;
        }
        let pos = self.cal_sample_pos;
        if pos == 0 {
            let beat = self.cal_beat_idx;
            if let Ok(mut ctrl) = self.control.try_lock() {
                ctrl.calibration_last_tick = Some(Instant::now());
                ctrl.calibration_tick_count = ctrl.calibration_tick_count.wrapping_add(1);
                ctrl.calibration_beat_in_bar = beat;
            }
        }
        let beat = self.cal_beat_idx;
        let next_pos = pos + 1;
        if next_pos >= self.cal_period_samples {
            self.cal_sample_pos = 0;
            self.cal_beat_idx = (self.cal_beat_idx + 1) % 4;
        } else {
            self.cal_sample_pos = next_pos;
        }
        // 4/4 accented woodblock clicks for natural rhythmic prediction (eliminates reaction lag):
        // Beat 1 (strong): 1318.5 Hz (E6) + warm 329.6 Hz body; Beat 3 (medium): 1046.5 Hz (C6);
        // Beats 2 & 4 (weak): 880.0 Hz (A5).
        let t = pos as f64 / self.out_rate;
        let dur = if beat == 0 { 0.024 } else { 0.016 };
        if t < dur {
            let env = (-t * if beat == 0 { 165.0 } else { 230.0 }).exp()
                * (1.0 - (-t * 2800.0).exp());
            let sig = match beat {
                0 => {
                    let hi = (std::f64::consts::TAU * 1318.5 * t).sin();
                    let body = (std::f64::consts::TAU * 329.6 * t).sin() * 0.45;
                    (hi + body) * 0.46
                }
                2 => (std::f64::consts::TAU * 1046.5 * t).sin() * 0.42,
                _ => (std::f64::consts::TAU * 880.0 * t).sin() * 0.30,
            };
            (sig * env) as f32
        } else {
            0.0
        }
    }

    #[inline]
    fn next_device_stereo(&mut self) -> [f32; 2] {
        let click = self.next_calibration_click();
        if self.calibration_active {
            return [click, click];
        }
        let step = self.src_rate / self.out_rate;
        if (step - 1.0).abs() < 1e-6 {
            return self.next_native_stereo();
        }

        self.resample_phase += step;
        if step > 1.0 {
            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            let mut count = 0u32;
            while self.resample_phase >= 1.0 {
                self.resample_phase -= 1.0;
                self.prev_src = self.curr_src;
                self.curr_src = self.next_native_stereo();
                sum_l += self.curr_src[0];
                sum_r += self.curr_src[1];
                count += 1;
            }
            if count > 0 {
                [sum_l / count as f32, sum_r / count as f32]
            } else {
                self.curr_src
            }
        } else {
            while self.resample_phase >= 1.0 {
                self.resample_phase -= 1.0;
                self.prev_src = self.curr_src;
                self.curr_src = self.next_native_stereo();
            }
            let t = self.resample_phase as f32;
            [
                self.prev_src[0] + (self.curr_src[0] - self.prev_src[0]) * t,
                self.prev_src[1] + (self.curr_src[1] - self.prev_src[1]) * t,
            ]
        }
    }

    fn fill_f32(&mut self, data: &mut [f32], channels: usize) {
        self.sync_control();
        for frame in data.chunks_exact_mut(channels) {
            let [l, r] = self.next_device_stereo();
            if channels == 1 {
                frame[0] = 0.5 * (l + r);
            } else {
                frame[0] = l;
                frame[1] = r;
                for ch in &mut frame[2..] {
                    *ch = 0.0;
                }
            }
        }
    }

    fn fill_i16(&mut self, data: &mut [i16], channels: usize) {
        self.sync_control();
        for frame in data.chunks_exact_mut(channels) {
            let [l, r] = self.next_device_stereo();
            let li = (l.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            let ri = (r.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            if channels == 1 {
                frame[0] = ((li as i32 + ri as i32) / 2) as i16;
            } else {
                frame[0] = li;
                frame[1] = ri;
                for ch in &mut frame[2..] {
                    *ch = 0;
                }
            }
        }
    }

    fn fill_u16(&mut self, data: &mut [u16], channels: usize) {
        self.sync_control();
        for frame in data.chunks_exact_mut(channels) {
            let [l, r] = self.next_device_stereo();
            let lu = ((l.clamp(-1.0, 1.0) * 0.5 + 0.5) * u16::MAX as f32) as u16;
            let ru = ((r.clamp(-1.0, 1.0) * 0.5 + 0.5) * u16::MAX as f32) as u16;
            if channels == 1 {
                frame[0] = ((lu as u32 + ru as u32) / 2) as u16;
            } else {
                frame[0] = lu;
                frame[1] = ru;
                for ch in &mut frame[2..] {
                    *ch = 32768;
                }
            }
        }
    }
}
