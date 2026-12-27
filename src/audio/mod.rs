mod buffer;
pub mod decoder;
mod import;
mod playlist;
mod snapshot;
#[cfg(test)]
pub(crate) mod test_pcm;
pub use snapshot::PlaybackSnapshot;
pub(crate) mod device;
#[cfg(not(target_os = "android"))]
mod recovery;
mod resample;
pub mod route;

use resample::Resampler;
use std::sync::atomic::{AtomicBool, Ordering};

use std::sync::{Arc, Mutex};
use std::time::Instant;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream};

use crate::dsp::{
    AudioFrameMetrics, BeatDetector, CenterVocalDetector, PrismatonConfig, PrismatonDsp,
    SpectrumBridge, CANONICAL_SAMPLE_RATE,
};
use buffer::{Block, BufferedTrack, Read};
pub use decoder::{DecodedTrack, TrackEntry};

/// Queue behavior when playback reaches the end of a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopMode {
    Off,
    One,
    All,
}

impl LoopMode {
    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "No Loop",
            Self::One => "Single Loop",
            Self::All => "All Loop",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::One,
            Self::One => Self::All,
            Self::All => Self::Off,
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
    titles: Arc<Vec<String>>,
    path_index: std::collections::HashMap<std::path::PathBuf, usize>,
    active_track: Option<Arc<BufferedTrack>>,
    reading: bool,
    buffering: bool,
    pub loading_track: bool,
    decode_generation: u64,
    last_decode_error: Option<String>,
    pending_auto_advance: Option<usize>,
    pub current_track: usize,
    pub playhead_sample: usize,
    pub playhead_updated_at: Instant,
    pending_seek: Option<usize>,
    track_changed: bool,
    play_after_load: bool,
    #[cfg(not(target_os = "android"))]
    recovery: Option<recovery::Recovery>,
    prepared: Option<Resampler>,
    suspended_filter: Option<SuspendedFilter>,
    retired_track: Option<Arc<BufferedTrack>>,
    retired_converter: Option<Resampler>,
    /// Tap-to-Sync audio latency calibration metronome (120 BPM / 500 ms, 4/4 accented bar).
    pub calibration_active: bool,
    pub calibration_last_tick: Option<Instant>,
    pub calibration_tick_count: u64,
    pub calibration_beat_in_bar: u8,
}

impl SharedAudioControl {
    fn play_requested(&self) -> bool {
        self.playing || self.pending_advance() || (self.awaiting_output() && self.play_after_load)
    }

    fn awaiting_output(&self) -> bool {
        #[cfg(not(target_os = "android"))]
        if self.recovery.is_some() {
            return true;
        }
        self.loading_track
    }

    fn cancel_recovery(&mut self) {
        #[cfg(not(target_os = "android"))]
        {
            self.recovery = None;
        }
    }

    pub fn track(&self) -> Option<&Arc<DecodedTrack>> {
        self.active_track.as_ref().map(|t| &t.info)
    }
}

impl Default for SharedAudioControl {
    fn default() -> Self {
        Self {
            playing: false,
            volume: 0.80,
            loop_mode: LoopMode::All,
            dsp_config: PrismatonConfig::default(),
            playlist: Vec::new(),
            titles: Arc::default(),
            path_index: Default::default(),
            active_track: None,
            reading: false,
            buffering: false,
            loading_track: false,
            decode_generation: 0,
            last_decode_error: None,
            pending_auto_advance: None,
            current_track: 0,
            playhead_sample: 0,
            playhead_updated_at: Instant::now(),
            pending_seek: None,
            track_changed: false,
            play_after_load: false,
            #[cfg(not(target_os = "android"))]
            recovery: None,
            prepared: None,
            suspended_filter: None,
            retired_track: None,
            retired_converter: None,
            calibration_active: false,
            calibration_last_tick: None,
            calibration_tick_count: 0,
            calibration_beat_in_bar: 0,
        }
    }
}

struct OutputStream {
    _stream: Stream,
    rate: u32,
    #[cfg(not(target_os = "android"))]
    route: route::OutputRoute,
}

/// Main audio engine owning the `cpal` output stream, `SpectrumBridge`,
/// and shared playback state.
pub struct AudioEngine {
    pub bridge: Arc<SpectrumBridge>,
    control: Arc<Mutex<SharedAudioControl>>,
    stream: Mutex<Option<OutputStream>>,
    stream_failed: Arc<AtomicBool>,
    decode_tx: std::sync::mpsc::Sender<playlist::DecodeJob>,
    imports: import::Imports,
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        // Invalidate an in-flight selection before waking a parked reader.
        self.suspend_output();
        if let Some(track) = &self.lock_control().active_track {
            track.stop();
        }
    }
}

impl AudioEngine {
    /// Open the output stream only for local playback or metronome calibration.
    /// Capturing the system mix alone should not change the DAC clock.
    pub fn new() -> Self {
        let bridge = Arc::new(SpectrumBridge::new());
        let control = Arc::new(Mutex::new(SharedAudioControl::default()));
        Self {
            bridge,
            decode_tx: playlist::decoder_thread(&control),
            imports: import::Imports::new(),
            control,
            stream: Mutex::new(None),
            stream_failed: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Open on demand. Never report playback until the backend accepts the stream.
    fn ensure_output_stream(&self) -> Result<u32, String> {
        let mut guard = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(output) = guard.as_ref() {
            return Ok(output.rate);
        }
        let device = cpal::default_host()
            .default_output_device()
            .ok_or("No default audio output device")?;
        #[cfg(not(target_os = "android"))]
        let route = route::OutputRoute::detect();
        let preferred = device::output_config(
            &device,
            #[cfg(target_os = "linux")]
            route.rate,
        )?;
        let opened = self
            .open_config(&device, preferred.clone())
            .or_else(|err| {
                let fallback = device.default_output_config().map_err(|e| e.to_string())?;
                if preferred == fallback {
                    return Err(err);
                }
                log::warn!("Requested output unavailable ({err}), retrying default format");
                self.open_config(&device, fallback)
            })?;
        let rate = opened.1;
        *guard = Some(OutputStream {
            _stream: opened.0,
            rate,
            #[cfg(not(target_os = "android"))]
            route,
        });
        Ok(rate)
    }

    pub fn output_rate(&self) -> Option<u32> {
        self.stream
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|s| s.rate)
    }

    fn open_config(
        &self,
        device: &cpal::Device,
        supported: cpal::SupportedStreamConfig,
    ) -> Result<(Stream, u32), String> {
        let format = supported.sample_format();
        let config = supported.config();
        let stream = match format {
            SampleFormat::F32 => self.build_stream::<f32>(device, &config),
            SampleFormat::I32 => self.build_stream::<i32>(device, &config),
            SampleFormat::I16 => self.build_stream::<i16>(device, &config),
            SampleFormat::U16 => self.build_stream::<u16>(device, &config),
            _ => return Err(format!("Unsupported output format: {format:?}")),
        }?;
        stream.play().map_err(|e| e.to_string())?;
        log::info!("Audio output: {supported:?}");
        Ok((stream, config.sample_rate.0))
    }

    fn build_stream<T: cpal::SizedSample + cpal::FromSample<f32>>(
        &self,
        device: &cpal::Device,
        config: &cpal::StreamConfig,
    ) -> Result<Stream, String> {
        let channels = config.channels as usize;
        let mut callback = AudioCallbackProcessor::new(
            config.sample_rate.0,
            self.bridge.clone(),
            self.control.clone(),
        );
        let failed = self.stream_failed.clone();
        #[cfg(target_os = "linux")]
        let mut on_start = Some(device::prioritize_output_thread);
        device
            .build_output_stream(
                config,
                move |data: &mut [T], _| {
                    #[cfg(target_os = "linux")]
                    if let Some(setup) = on_start.take() {
                        setup();
                    }
                    callback.fill(data, channels);
                },
                move |err| {
                    failed.store(true, Ordering::Release);
                    log::error!("Audio stream failed: {err}");
                },
                None,
            )
            .map_err(|e| e.to_string())
    }

    pub fn toggle_playback(&self) {
        let playing = self.lock_control().play_requested();
        self.set_playing(!playing);
    }

    pub fn set_playing(&self, playing: bool) {
        if !playing {
            self.imports.cancel_autoplay();
        }
        {
            let mut ctrl = self.lock_control();
            if !ctrl.loading_track {
                ctrl.cancel_recovery();
            }
            ctrl.play_after_load = playing;
            if !playing || ctrl.loading_track {
                ctrl.playing = false;
                ctrl.pending_auto_advance = None;
                return;
            }
            if ctrl.active_track.is_none() {
                let index = ctrl.current_track;
                drop(ctrl);
                self.select_track(index);
                return;
            }
        }
        match self.ensure_output_stream() {
            Ok(_) => {
                let mut ctrl = self.lock_control();
                if ctrl
                    .active_track
                    .as_ref()
                    .and_then(|track| track.end())
                    .is_some_and(|end| ctrl.playhead_sample >= end)
                {
                    ctrl.seek(0);
                }
                ctrl.playhead_updated_at = Instant::now();
                ctrl.pending_auto_advance = None;
                ctrl.last_decode_error = None;
                ctrl.playing = true;
            }
            Err(err) => self.output_error(err),
        }
    }

    fn output_error(&self, error: String) {
        self.suspend_output();
        self.lock_control().last_decode_error = Some(format!("音频输出失败 · {error}"));
    }

    /// The callback may take the control lock while the backend is shutting down.
    /// Never hold it while dropping a stream.
    pub fn suspend_output(&self) {
        self.imports.cancel_autoplay();
        {
            let mut ctrl = self.lock_control();
            ctrl.cancel_recovery();
            ctrl.playing = false;
            ctrl.play_after_load = false;
            ctrl.reading = false;
            ctrl.prepared = None;
            ctrl.calibration_active = false;
            ctrl.pending_auto_advance = None;
            if ctrl.loading_track {
                ctrl.decode_generation = ctrl.decode_generation.wrapping_add(1);
                ctrl.loading_track = false;
            }
        }
        self.close_stream();
    }

    fn close_stream(&self) {
        let old = self.stream.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(old);
        self.stream_failed.store(false, Ordering::Release);
    }

    /// Start the 120 BPM (500 ms period) 4/4 accented click metronome for Tap-to-Sync
    /// Bluetooth/audio-path latency calibration.
    pub fn start_calibration_metronome(&self) {
        #[cfg(not(target_os = "android"))]
        if let Some(plan) = self.lock_control().recovery.as_mut() {
            plan.calibrating = true;
            return;
        }
        if let Err(e) = self.ensure_output_stream() {
            self.output_error(e);
            return;
        }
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
            #[cfg(not(target_os = "android"))]
            if let Some(plan) = ctrl.recovery.as_mut() {
                plan.calibrating = false;
                return;
            }
            ctrl.calibration_active = false;
            !ctrl.playing && !ctrl.loading_track
        };
        if should_release {
            self.suspend_output();
        }
    }

    /// Query calibration metronome state: `(active, last_tick_instant, tick_count, beat_in_bar_0_to_3)`.
    pub fn calibration_tick_info(&self) -> (bool, Option<Instant>, u64, u8) {
        let ctrl = self.lock_control();
        #[cfg(not(target_os = "android"))]
        if let Some(plan) = ctrl.recovery {
            return (plan.calibrating, None, 0, 0);
        }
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
}

// For a same-rate restart the delay line and fractional phase must move
// together with the input cursor. A different rate needs fresh coefficients.
struct SuspendedFilter {
    output_rate: u32,
    converter: Resampler,
    next_input: usize,
    tail_remaining: usize,
    origin: Option<usize>,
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
    resampler: Option<Resampler>,
    initial_sync: bool,
    tail_remaining: usize,
    // Last seek position, or None once the source has wrapped.
    origin: Option<usize>,
    repeating: bool,
    last_beat: u64,
    silent: bool,
    playing: bool,
    volume: f32,
    current_track: Option<Arc<BufferedTrack>>,
    block: Block,
    stalled: bool,
    playhead: usize,
    mono_block: Vec<f32>,
    filtered_frames: usize,
    calibration_active: bool,
    cal_period_samples: usize,
    cal_sample_pos: usize,
    cal_beat_idx: u8,
}

impl Drop for AudioCallbackProcessor {
    fn drop(&mut self) {
        if self.initial_sync {
            return;
        }
        // The live lyric clock starts at the beginning of the current buffer.
        // Only hand off its end when the backend releases this callback.
        let mut ctrl = self.control.lock().unwrap_or_else(|e| e.into_inner());
        ctrl.reading = false;
        if !ctrl.track_changed && ctrl.pending_seek.is_none() {
            ctrl.playhead_sample = self.resume_position();
            ctrl.playhead_updated_at = Instant::now();
            // At zero remaining input delay the last convolution can still
            // be due on the very next output frame.
            if self.current_track.is_some()
                && self
                    .resampler
                    .as_ref()
                    .is_some_and(|r| r.delay_input_frames() > 0)
            {
                ctrl.suspended_filter = self.resampler.take().map(|converter| SuspendedFilter {
                    output_rate: self.out_rate as u32,
                    converter,
                    next_input: self.playhead,
                    tail_remaining: self.tail_remaining,
                    origin: self.origin,
                });
            }
        }
    }
}

impl AudioCallbackProcessor {
    // The FIR has consumed more input than it has emitted. Resume from the
    // unheard part without crossing a seek or dropping a loop's last samples.
    fn resume_position(&self) -> usize {
        let lag = self.tail_remaining;
        if let Some(start) = self.origin {
            return self
                .playhead
                .saturating_sub(lag)
                .max(start.min(self.playhead));
        }
        if lag > self.playhead {
            if let Some(len) = self
                .current_track
                .as_ref()
                .and_then(|t| t.end())
                .filter(|n| *n > 0)
            {
                return (len - (lag - self.playhead) % len) % len;
            }
        }
        self.playhead.saturating_sub(lag)
    }

    fn new(
        out_rate: u32,
        bridge: Arc<SpectrumBridge>,
        control: Arc<Mutex<SharedAudioControl>>,
    ) -> Self {
        let source = {
            let mut ctrl = control.lock().unwrap_or_else(|e| e.into_inner());
            // A decoder may have prepared a converter for the previous device.
            // The new stream builds its own from the negotiated rate below.
            ctrl.prepared = None;
            if ctrl
                .suspended_filter
                .as_ref()
                .is_some_and(|f| f.output_rate != out_rate)
            {
                ctrl.suspended_filter = None;
            }
            ctrl.active_track
                .as_ref()
                .map_or(out_rate, |track| track.info.sample_rate)
        };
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
            resampler: Some(Resampler::new(source, out_rate)),
            initial_sync: true,
            tail_remaining: 0,
            origin: Some(0),
            repeating: false,
            last_beat: 0,
            silent: false,
            playing: false,
            volume: 0.80,
            current_track: None,
            block: Block::new(),
            stalled: false,
            playhead: 0,
            mono_block: Vec::with_capacity(8192),
            filtered_frames: 0,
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
            self.dsp_block_size = ((new_rate_f / 48_000.0) * 512.0)
                .round()
                .clamp(128.0, self.mono_block.capacity() as f64)
                as usize;
            self.dsp.set_sample_rate(new_rate_f as f32);
            self.vocal_det.set_sample_rate(new_rate_f as f32);
            self.mono_block.clear();
            self.filtered_frames = 0;
        }
    }

    fn sync_control(&mut self) {
        let mut reset = false;
        let config = {
            let Ok(mut ctrl) = self.control.try_lock() else {
                return;
            };
            self.playing = ctrl.playing;
            self.volume = ctrl.volume;
            self.repeating = ctrl.repeats_current();
            if ctrl.calibration_active && !self.calibration_active {
                self.cal_sample_pos = 0;
                self.cal_beat_idx = 0;
            }
            self.calibration_active = ctrl.calibration_active;

            if ctrl.track_changed || self.initial_sync {
                self.initial_sync = false;
                ctrl.track_changed = false;
                if let Some(old) = self.current_track.take() {
                    ctrl.retired_track = Some(old);
                }
                if let Some(ready) = ctrl.prepared.take() {
                    ctrl.retired_converter = self.resampler.replace(ready);
                }
                self.current_track = ctrl.active_track.clone();
                if let Some(saved) = ctrl.suspended_filter.take() {
                    ctrl.retired_converter = self.resampler.replace(saved.converter);
                    self.playhead = saved.next_input;
                    self.tail_remaining = saved.tail_remaining;
                    self.origin = saved.origin;
                } else {
                    self.playhead = ctrl.playhead_sample;
                    reset = true;
                }
            }
            if let Some(seek) = ctrl.pending_seek.take() {
                self.playhead = seek;
                reset = true;
            }
            ctrl.playhead_sample = self.playhead;
            ctrl.reading = self.playing && !self.calibration_active;
            ctrl.buffering = self.stalled && !reset;
            ctrl.playhead_updated_at = Instant::now();
            ctrl.dsp_config
        };

        self.dsp.set_config(config);
        if let Some(track) = &self.current_track {
            self.update_source_rate(track.info.sample_rate);
        }
        if reset {
            self.stalled = false;
            self.block.clear();
            if let Some(track) = &self.current_track {
                track.request(self.playhead);
            }
            self.dsp.reset();
            self.beat.reset();
            self.vocal_det.reset();
            self.mono_block.clear();
            self.filtered_frames = 0;
            self.silent = false;
            let converter = self.resampler.as_mut().unwrap();
            converter.reset();
            self.tail_remaining = converter.delay_input_frames();
            self.origin = Some(self.playhead);
        }
    }

    /// A seek arriving mid-buffer must not recycle blocks still needed by
    /// this callback. Hand off the newest target as soon as the read ends.
    fn finish_read(&self) {
        let Ok(mut ctrl) = self.control.try_lock() else {
            // sync_control will also pick up any pending seek on the next buffer.
            return;
        };
        ctrl.reading = false;
        if let (Some(track), Some(target)) = (&ctrl.active_track, ctrl.pending_seek) {
            track.request(target);
        } else if self.stalled && !ctrl.track_changed {
            ctrl.playhead_sample = self.playhead;
            ctrl.buffering = true;
        }
    }

    fn handle_track_end(&mut self) {
        // If the owner is busy, output silence and retry at the next buffer.
        self.playing = false;
        if let Ok(mut ctrl) = self.control.try_lock() {
            // A command may have arrived since the last callback buffer began.
            if !ctrl.playing || ctrl.track_changed || ctrl.pending_seek.is_some() {
                return;
            }
            ctrl.playhead_sample = self.playhead;
            ctrl.finish_track();
            self.playing = ctrl.playing;
            if self.playing {
                self.playhead = 0;
            }
        }
    }

    #[inline]
    fn next_native_stereo(&mut self) -> Option<[f32; 2]> {
        if !self.playing {
            return Some([0.; 2]);
        }
        if let Some(sample) = self.block.get(self.playhead) {
            self.playhead += 1;
            return Some(self.feed_source(sample));
        }
        self.refill_source()
    }

    fn refill_source(&mut self) -> Option<[f32; 2]> {
        let track = self.current_track.as_ref()?;
        match track.fetch(self.playhead, &mut self.block) {
            Read::Ready => {}
            Read::Pending => return None,
            Read::End(_) if self.repeating && self.playhead > 0 => {
                self.playhead = 0;
                self.origin = None;
                track.request(0);
                if self.block.get(0).is_none() && track.fetch(0, &mut self.block) != Read::Ready {
                    return None;
                }
            }
            Read::End(end) => {
                // Only genuine EOF drains the filter and advances the queue.
                self.playhead = end;
                if self.tail_remaining > 0 {
                    self.tail_remaining -= 1;
                } else {
                    self.handle_track_end();
                }
                return Some([0.; 2]);
            }
        }
        let sample = self.block.get(self.playhead)?;
        self.playhead += 1;
        Some(self.feed_source(sample))
    }

    fn feed_source(&mut self, stereo: [f32; 2]) -> [f32; 2] {
        self.vocal_det.feed_stereo(stereo[0], stereo[1]);
        let mono = 0.5 * (stereo[0] + stereo[1]);
        self.mono_block.push(mono);
        if self.mono_block.len() >= self.dsp_block_size {
            self.process_dsp_block();
        }

        [stereo[0] * self.volume, stereo[1] * self.volume]
    }

    // Spread filtering over the device callbacks that make up a ~10.7 ms
    // analysis block. Only its last slice updates the beat and motion clocks.
    fn filter_pending(&mut self) {
        if self.filtered_frames < self.mono_block.len() {
            self.dsp
                .accumulate_mono(&self.mono_block[self.filtered_frames..]);
            self.filtered_frames = self.mono_block.len();
        }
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

        self.filter_pending();
        self.dsp.finish_block(self.mono_block.len());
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
            spectral_motion: Some(self.dsp.spectral_motion()),
            sample_rate: self.src_rate as f32,
        };
        self.last_beat = beat_counter;
        self.bridge.publish(&metrics);
        self.mono_block.clear();
        self.filtered_frames = 0;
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
            let env =
                (-t * if beat == 0 { 165.0 } else { 230.0 }).exp() * (1.0 - (-t * 2800.0).exp());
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

    fn fill<T: cpal::Sample + cpal::FromSample<f32>>(&mut self, data: &mut [T], channels: usize) {
        self.sync_control();
        if !self.playing && !self.calibration_active {
            data.fill(T::EQUILIBRIUM);
            if !self.silent {
                // Publish once, retrying if a reader was busy. The scene's springs
                // decay on the render clock without running filters on zeros.
                self.silent = self.bridge.publish(&AudioFrameMetrics {
                    active_bands: self.dsp.active_bands(),
                    beat_counter: self.last_beat,
                    sample_rate: self.src_rate as f32,
                    spectral_motion: Some(self.dsp.spectral_motion()),
                    ..Default::default()
                });
            }
            return;
        }
        self.silent = false;
        // Temporarily split ownership so the input closure can advance the
        // source clock and its DSP without borrowing the converter.
        let mut converter = self.resampler.take().expect("callback owns the converter");
        self.stalled = false;
        let mut frames = data.chunks_exact_mut(channels);
        while let Some(frame) = frames.next() {
            let [l, r] = if self.calibration_active {
                [self.next_calibration_click(); 2]
            } else if self.playing {
                let Some(sample) = converter.try_next(|| self.next_native_stereo()) else {
                    frame.fill(T::EQUILIBRIUM);
                    for rest in frames {
                        rest.fill(T::EQUILIBRIUM);
                    }
                    self.stalled = true;
                    break;
                };
                sample
            } else {
                [0.0; 2]
            };
            let convert = |x: f32| T::from_sample(x.clamp(-1.0, 1.0));
            if channels == 1 {
                frame[0] = convert((l + r) * 0.5);
            } else {
                frame[0] = convert(l);
                frame[1] = convert(r);
                frame[2..].fill(T::EQUILIBRIUM);
            }
        }
        self.finish_read();
        self.filter_pending();
        self.resampler = Some(converter);
    }
}

#[cfg(test)]
mod callback_tests {
    use super::*;

    fn signal(sr: u32, hz: f64) -> Arc<Mutex<SharedAudioControl>> {
        let samples: Vec<_> = (0..sr)
            .map(|i| {
                let t = i as f64 / sr as f64;
                [(std::f64::consts::TAU * hz * t).sin() as f32; 2]
            })
            .collect();
        fixture(sr, &samples)
    }

    fn fixture(sr: u32, samples: &[[f32; 2]]) -> Arc<Mutex<SharedAudioControl>> {
        let track = BufferedTrack::fixture(
            DecodedTrack {
                sample_rate: sr,
                ..Default::default()
            },
            samples,
        );
        Arc::new(Mutex::new(SharedAudioControl {
            active_track: Some(track),
            volume: 1.0,
            playing: true,
            track_changed: true,
            ..SharedAudioControl::default()
        }))
    }

    #[test]
    fn new_callback_resumes_existing_selection() {
        let ctrl = signal(44_100, 997.0);
        let bridge = Arc::new(SpectrumBridge::new());
        let mut data = [0.0f32; 512];
        {
            let mut old = AudioCallbackProcessor::new(44_100, bridge.clone(), ctrl.clone());
            old.fill(&mut data, 2);
            // The backend may release a stream before there is a next callback.
            ctrl.lock().unwrap().playing = false;
        }
        ctrl.lock().unwrap().playing = true;
        let mut fresh = AudioCallbackProcessor::new(44_100, bridge, ctrl);
        data.fill(0.0);
        fresh.fill(&mut data, 2);
        assert!(
            data.iter().any(|x| x.abs() > 0.1),
            "new callback returned silence"
        );
        assert_eq!(fresh.playhead, 512);
    }

    #[test]
    fn releasing_stream_preserves_a_later_seek() {
        let ctrl = signal(48_000, 440.);
        let bridge = Arc::new(SpectrumBridge::new());
        let mut old = AudioCallbackProcessor::new(48_000, bridge.clone(), ctrl.clone());
        old.fill(&mut [0f32; 123], 1);
        ctrl.lock().unwrap().seek(830);
        drop(old);
        let mut new = AudioCallbackProcessor::new(48_000, bridge, ctrl);
        new.fill(&mut [0f32; 31], 1);
        assert_eq!(new.playhead, 861);
    }

    #[test]
    fn new_device_does_not_use_a_converter_prepared_for_the_old_rate() {
        let ctrl = signal(48_000, 440.);
        ctrl.lock().unwrap().prepared = Some(Resampler::new(48_000, 96_000));
        let mut cb = AudioCallbackProcessor::new(48_000, Arc::new(SpectrumBridge::new()), ctrl);
        cb.fill(&mut [0f32; 256], 1);
        assert_eq!(cb.playhead, 256);
    }

    #[test]
    fn replacing_device_keeps_audio_still_inside_the_fir() {
        let mut pcm = vec![[0.; 2]; 1024];
        pcm[480] = [1.; 2];
        for rate in [48_000, 44_100, 96_000] {
            let ctrl = fixture(96_000, &pcm);
            let bridge = Arc::new(SpectrumBridge::new());
            let mut old = AudioCallbackProcessor::new(48_000, bridge.clone(), ctrl.clone());
            old.fill(&mut [0f32; 256], 1);
            drop(old);
            let mut next = AudioCallbackProcessor::new(rate, bridge, ctrl);
            let mut out = [0f32; 256];
            next.fill(&mut out, 1);
            assert!(out.iter().any(|x| x.abs() > 0.2), "rate {rate}");
        }
    }

    #[test]
    fn same_rate_restart_keeps_the_final_convolution() {
        let mut samples = [[0.; 2]; 512];
        samples[511] = [1.; 2];
        let ctrl = fixture(96_000, &samples);
        let bridge = Arc::new(SpectrumBridge::new());
        let mut old = AudioCallbackProcessor::new(48_000, bridge.clone(), ctrl.clone());
        old.fill(&mut [0f32; 336], 1);
        assert_eq!(old.tail_remaining, 0);
        drop(old);
        let mut new = AudioCallbackProcessor::new(48_000, bridge, ctrl.clone());
        let mut last = [0f32];
        new.fill(&mut last, 1);
        assert!(last[0] > 0.3);
        assert!(!ctrl.lock().unwrap().playing);
    }

    #[test]
    fn pause_preserves_cursor_and_returns_silence_in_every_format() {
        let ctrl = signal(48_000, 440.);
        let bridge = Arc::new(SpectrumBridge::new());
        let mut callback = AudioCallbackProcessor::new(48_000, bridge.clone(), ctrl.clone());
        callback.fill(&mut [0f32; 1100], 2);
        assert!(bridge.read().rms > 0.);
        ctrl.lock().unwrap().playing = false;
        let mut unsigned = [0u16; 64];
        let mut signed = [1i16; 64];
        let mut wide = [1i32; 64];
        callback.fill(&mut unsigned, 2);
        callback.fill(&mut signed, 1);
        callback.fill(&mut wide, 4);
        assert_eq!(unsigned, [32768; 64]);
        assert_eq!(signed, [0; 64]);
        assert_eq!(wide, [0; 64]);
        assert_eq!(callback.playhead, 550);
        assert_eq!(bridge.read().rms, 0.);
        ctrl.lock().unwrap().playing = true;
        callback.fill(&mut wide, 4);
        assert_eq!(callback.playhead, 566);
        assert!(wide[0] != 0 && wide[0] == wide[1]);
        assert!(wide
            .as_chunks::<4>()
            .0
            .iter()
            .all(|frame| frame[2..] == [0, 0]));
    }

    #[test]
    fn seek_discards_partial_block_and_filter_history() {
        let ctrl = signal(96_000, 880.);
        let mut callback =
            AudioCallbackProcessor::new(48_000, Arc::new(SpectrumBridge::new()), ctrl.clone());
        let mut first = [0f32; 256];
        callback.fill(&mut first, 1);
        let mut next = [0f32; 256];
        callback.fill(&mut next, 1);
        assert_ne!(first, next);
        ctrl.lock().unwrap().seek(0);
        callback.fill(&mut next, 1);
        assert_eq!(first, next);
        assert_eq!(callback.filtered_frames, 512);
        assert_eq!(callback.mono_block.len(), 512);
    }

    #[test]
    fn last_impulse_plays_before_end_of_resampled_track() {
        let mut samples = [[0.; 2]; 512];
        samples[511] = [1.; 2];
        let ctrl = fixture(96_000, &samples);
        let mut callback =
            AudioCallbackProcessor::new(48_000, Arc::new(SpectrumBridge::new()), ctrl.clone());
        callback.fill(&mut [0f32; 256], 1);
        assert!(ctrl.lock().unwrap().playing);
        let mut tail = [0f32; 128];
        callback.fill(&mut tail, 1);
        assert!(tail.iter().any(|x| x.abs() > 0.2));
        assert!(!ctrl.lock().unwrap().playing);
    }

    #[test]
    fn rejects_30khz_when_downsampling_to_44100() {
        let mut processor = AudioCallbackProcessor::new(
            44_100,
            Arc::new(SpectrumBridge::new()),
            signal(192_000, 30_000.0),
        );
        let mut out = vec![0.0f32; 44_100 * 2];
        processor.fill(&mut out, 2);
        let mut re = 0.0;
        let mut im = 0.0;
        for (i, frame) in out.as_chunks::<2>().0.iter().enumerate() {
            let (s, c) = (std::f64::consts::TAU * 14_100.0 * i as f64 / 44_100.0).sin_cos();
            re += c * f64::from(frame[0]);
            im += s * f64::from(frame[0]);
        }
        let db = 20.0 * (2.0 * re.hypot(im) / 44_100.0).log10();
        assert!(db < -75.0, "14.1 kHz alias measured {db:.2} dBFS");
    }
}
