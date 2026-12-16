use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crate::dsp::{
    AudioFrameMetrics, BeatDetector, CenterVocalDetector, PrismatonConfig, PrismatonDsp,
    SpectrumBridge,
};
#[cfg(feature = "onnx-align")]
use super::onnx_align::StreamAudioRecorder;

/// Captures live system audio output at the DAC's **native sample rate**
/// (PipeWire/PulseAudio `parec` on Linux; native WASAPI Loopback on Windows)
/// and feeds it directly into `PrismatonDsp` + `BeatDetector` -> lock-free `SpectrumBridge`.
pub struct SystemLoopbackCapture {
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    pub capture_rate: u32,
}

impl SystemLoopbackCapture {
    pub fn start(
        bridge: Arc<SpectrumBridge>,
        dsp_config: Arc<Mutex<PrismatonConfig>>,
        track_epoch: Arc<AtomicU64>,
        #[cfg(feature = "onnx-align")] stream_recorder: Arc<Mutex<StreamAudioRecorder>>,
    ) -> Result<Self, String> {
        #[cfg(target_os = "linux")]
        {
            linux_impl::start(
                bridge,
                dsp_config,
                track_epoch,
                #[cfg(feature = "onnx-align")]
                stream_recorder,
            )
        }
        #[cfg(target_os = "windows")]
        {
            windows_impl::start(
                bridge,
                dsp_config,
                track_epoch,
                #[cfg(feature = "onnx-align")]
                stream_recorder,
            )
        }
        #[cfg(target_os = "android")]
        {
            android_impl::start(
                bridge,
                dsp_config,
                track_epoch,
                #[cfg(feature = "onnx-align")]
                stream_recorder,
            )
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "android")))]
        {
            let _ = (bridge, dsp_config, track_epoch);
            #[cfg(feature = "onnx-align")]
            let _ = stream_recorder;
            Err("System audio loopback is not supported on this platform yet".to_string())
        }
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        #[cfg(target_os = "android")]
        {
            crate::android_bridge::stop_audio_capture();
            crate::android_bridge::notify_loopback_waiters();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for SystemLoopbackCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Shared real-time DSP, Broadcast-Grade AGC, Beat/Vocal detection, and optional 16 kHz
/// ONNX self-learning recorder used by both Linux PipeWire and Windows WASAPI backends.
struct LoopbackDspPipeline {
    sample_rate: u32,
    sr_f: f32,
    block_frames: usize,
    block_dt: f64,
    dt_f: f32,
    dsp: PrismatonDsp,
    beat: BeatDetector,
    vocal_det: CenterVocalDetector,
    bridge: Arc<SpectrumBridge>,
    dsp_config: Arc<Mutex<PrismatonConfig>>,
    track_epoch: Arc<AtomicU64>,
    seen_epoch: u64,
    mono: Vec<f32>,
    filled: usize,
    raw_sum_sq: f32,
    agc_env: f32,
    agc_gain: f32,
    #[cfg(feature = "onnx-align")]
    stream_recorder: Arc<Mutex<StreamAudioRecorder>>,
    #[cfg(feature = "onnx-align")]
    rec_step: f64,
    #[cfg(feature = "onnx-align")]
    rec_phase: f64,
    #[cfg(feature = "onnx-align")]
    rec_chunk_16k: Vec<f32>,
}

/// Advance a fractional phase accumulator and emit one decimated sample for every
/// 1.0 of accumulated phase. `step = 16000.0 / native_sample_rate`, so the average
/// output rate is exactly 16 kHz for any native rate (44.1 / 88.2 / 96 / 192 kHz).
#[cfg(feature = "onnx-align")]
#[inline]
fn push_decimated_sample(phase: &mut f64, step: f64, sample: f32, out: &mut Vec<f32>) {
    *phase += step;
    while *phase >= 1.0 {
        *phase -= 1.0;
        out.push(sample);
    }
}

impl LoopbackDspPipeline {
    fn new(
        sample_rate: u32,
        bridge: Arc<SpectrumBridge>,
        dsp_config: Arc<Mutex<PrismatonConfig>>,
        track_epoch: Arc<AtomicU64>,
        #[cfg(feature = "onnx-align")] stream_recorder: Arc<Mutex<StreamAudioRecorder>>,
    ) -> Self {
        let sr_f = sample_rate as f32;
        let init_cfg = *dsp_config.lock().unwrap_or_else(|e| e.into_inner());
        // Maintain ~10.67 ms DSP publish cadence regardless of 44.1 / 48 / 96 / 192 kHz!
        let block_frames = ((sample_rate as f64 / 48_000.0) * 512.0)
            .round()
            .max(256.0) as usize;
        let block_dt = block_frames as f64 / sample_rate as f64;
        let seen_epoch = track_epoch.load(Ordering::Relaxed);
        #[cfg(feature = "onnx-align")]
        let rec_step = 16_000.0 / sample_rate as f64;
        Self {
            sample_rate,
            sr_f,
            block_frames,
            block_dt,
            dt_f: block_dt as f32,
            dsp: PrismatonDsp::new(sr_f, init_cfg),
            beat: BeatDetector::new(),
            vocal_det: CenterVocalDetector::new(sr_f),
            bridge,
            dsp_config,
            track_epoch,
            seen_epoch,
            mono: vec![0.0_f32; block_frames],
            filled: 0,
            raw_sum_sq: 0.0,
            agc_env: 0.14,
            agc_gain: 1.0,
            #[cfg(feature = "onnx-align")]
            stream_recorder,
            #[cfg(feature = "onnx-align")]
            rec_step,
            #[cfg(feature = "onnx-align")]
            rec_phase: 0.0,
            #[cfg(feature = "onnx-align")]
            rec_chunk_16k: Vec::with_capacity((block_frames as f64 * rec_step) as usize + 2),
        }
    }

    #[inline]
    fn push_stereo(&mut self, l: f32, r: f32) {
        if self.filled == 0 {
            let cur_epoch = self.track_epoch.load(Ordering::Relaxed);
            if cur_epoch != self.seen_epoch {
                self.seen_epoch = cur_epoch;
                self.beat.reset();
                self.vocal_det.reset();
                self.agc_env = 0.14;
                #[cfg(feature = "onnx-align")]
                {
                    self.rec_phase = 0.0;
                }
            }
            if let Ok(cfg) = self.dsp_config.try_lock() {
                self.dsp.set_config(*cfg);
            }
            self.raw_sum_sq = 0.0;
            #[cfg(feature = "onnx-align")]
            self.rec_chunk_16k.clear();
        }

        let safe_l = if l.is_finite() { l } else { 0.0 };
        let safe_r = if r.is_finite() { r } else { 0.0 };
        self.vocal_det.feed_stereo(safe_l, safe_r);
        let safe_m = 0.5 * (safe_l + safe_r);
        self.mono[self.filled] = safe_m;
        self.raw_sum_sq += safe_m * safe_m;

        #[cfg(feature = "onnx-align")]
        {
            let s = 0.5 * (safe_l - safe_r);
            let boosted = safe_m * (safe_m.abs() / (safe_m.abs() + 0.6 * s.abs() + 1e-5));
            // Fractional decimation so 44.1 / 88.2 kHz devices still produce a true
            // 16 kHz timeline for the ONNX self-learning recorder (an integer stride
            // turned 44.1 kHz into 22.05 kHz and skewed the learned word timings).
            push_decimated_sample(
                &mut self.rec_phase,
                self.rec_step,
                boosted,
                &mut self.rec_chunk_16k,
            );
        }

        self.filled += 1;
        if self.filled >= self.block_frames {
            self.flush_block();
        }
    }

    #[cfg(target_os = "windows")]
    fn push_silence(&mut self, frames: usize) {
        for _ in 0..frames {
            self.push_stereo(0.0, 0.0);
        }
    }

    fn flush_block(&mut self) {
        self.filled = 0;
        let _ = self.sample_rate;

        #[cfg(feature = "onnx-align")]
        if let Ok(mut rec) = self.stream_recorder.try_lock() {
            rec.write_16k_chunk(&self.rec_chunk_16k);
        }

        let (vocal_presence, vocal_onset) = self.vocal_det.finish_block(self.dt_f);
        let raw_rms = (self.raw_sum_sq / self.block_frames as f32).sqrt();

        // Slow Broadcast-Grade AGC for system loopback:
        // Compensates for OS/player volume sliders (-20dB..0dB) with a slow 5.5s release
        // so intra-phrase dynamics (quiet verses vs chorus drops) remain 100% intact!
        if raw_rms > 0.0012 {
            let tau = if raw_rms > self.agc_env { 0.65 } else { 5.5 };
            let alpha = 1.0 - (-self.dt_f / tau).exp();
            self.agc_env += (raw_rms - self.agc_env) * alpha;
            let desired_gain = (0.16 / self.agc_env.max(0.005)).clamp(0.45, 10.0);
            let g_alpha = 1.0 - (-self.dt_f / 0.40).exp();
            self.agc_gain += (desired_gain - self.agc_gain) * g_alpha;
        } else if raw_rms < 0.0005 {
            let relax = 1.0 - (-self.dt_f / 3.0).exp();
            self.agc_gain += (1.0 - self.agc_gain) * relax;
        }

        let mut sum_sq = 0.0_f32;
        let mut peak = 0.0_f32;
        for s in &mut self.mono {
            let scaled = (*s * self.agc_gain).clamp(-1.4, 1.4);
            *s = scaled;
            sum_sq += scaled * scaled;
            let a = scaled.abs();
            if a > peak {
                peak = a;
            }
        }
        let rms = (sum_sq / self.block_frames as f32).sqrt();

        self.dsp.process_mono(&self.mono);
        let spectrum = *self.dsp.spectrum();
        let spectrum_db = *self.dsp.spectrum_db();
        let (spectral_flux, bass_energy, beat_counter, beat_strength, estimated_bpm) =
            self.beat.update(&spectrum, self.block_dt);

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
            sample_rate: self.sr_f,
        };
        self.bridge.publish(&metrics);
    }
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use std::io::Read;
    use std::process::{Child, Command, Stdio};

    pub fn start(
        bridge: Arc<SpectrumBridge>,
        dsp_config: Arc<Mutex<PrismatonConfig>>,
        track_epoch: Arc<AtomicU64>,
        #[cfg(feature = "onnx-align")] stream_recorder: Arc<Mutex<StreamAudioRecorder>>,
    ) -> Result<SystemLoopbackCapture, String> {
        let (sink_name, native_rate) = detect_pipewire_default_sink();
        let monitor_dev = format!("{sink_name}.monitor");
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);

        let mut child = Command::new("parec")
            .args([
                &format!("--device={monitor_dev}"),
                "--format=float32le",
                "--channels=2",
                &format!("--rate={native_rate}"),
                "--latency-msec=12",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to spawn parec on {monitor_dev}: {e}"))?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "parec stdout unavailable".to_string())?;

        let handle = thread::Builder::new()
            .name("pipewire-loopback-dsp".to_string())
            .spawn(move || {
                run_capture_loop(
                    child,
                    stdout,
                    native_rate,
                    bridge,
                    dsp_config,
                    track_epoch,
                    stop_clone,
                    #[cfg(feature = "onnx-align")]
                    stream_recorder,
                );
            })
            .map_err(|e| format!("Failed to spawn loopback thread: {e}"))?;

        log::info!("PipeWire loopback attached to {monitor_dev} @ {native_rate} Hz");
        Ok(SystemLoopbackCapture {
            stop_flag,
            handle: Some(handle),
            capture_rate: native_rate,
        })
    }

    fn run_capture_loop(
        mut child: Child,
        mut stdout: std::process::ChildStdout,
        sample_rate: u32,
        bridge: Arc<SpectrumBridge>,
        dsp_config: Arc<Mutex<PrismatonConfig>>,
        track_epoch: Arc<AtomicU64>,
        stop_flag: Arc<AtomicBool>,
        #[cfg(feature = "onnx-align")] stream_recorder: Arc<Mutex<StreamAudioRecorder>>,
    ) {
        let mut pipe = LoopbackDspPipeline::new(
            sample_rate,
            bridge,
            dsp_config,
            track_epoch,
            #[cfg(feature = "onnx-align")]
            stream_recorder,
        );
        let block_bytes = pipe.block_frames * 2 * 4; // stereo f32le
        let mut raw_buf = vec![0u8; block_bytes];

        while !stop_flag.load(Ordering::Relaxed) {
            if stdout.read_exact(&mut raw_buf).is_err() {
                break;
            }
            for frame in raw_buf.chunks_exact(8) {
                let l = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
                let r = f32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
                pipe.push_stereo(l, r);
            }
        }

        let _ = child.kill();
        let _ = child.wait();
    }

    /// Detect PipeWire/PulseAudio default sink name & its ACTUAL current running sample rate
    /// (e.g. 44100/48000/192000 Hz) so attaching/detaching `parec` NEVER forces PipeWire to
    /// re-clock the USB DAC hardware PLL and cause brief system audio silence on exit!
    fn detect_pipewire_default_sink() -> (String, u32) {
        let sink = Command::new("pactl")
            .arg("get-default-sink")
            .output()
            .ok()
            .and_then(|o| {
                if o.status.success() {
                    let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
                    if !s.is_empty() { Some(s) } else { None }
                } else {
                    None
                }
            })
            .unwrap_or_else(|| "@DEFAULT_SINK@".to_string());

        // First prefer the default sink's ACTUAL running rate from `pactl list sinks short`
        let live_sink_rate = Command::new("pactl")
            .args(["list", "sinks", "short"])
            .output()
            .ok()
            .and_then(|o| {
                let txt = String::from_utf8_lossy(&o.stdout);
                for line in txt.lines() {
                    if line.contains(&sink) {
                        for tok in line.split_whitespace() {
                            if let Some(hz_s) = tok.strip_suffix("Hz") {
                                if let Ok(hz) = hz_s.parse::<u32>() {
                                    return Some(hz.clamp(44_100, 384_000));
                                }
                            }
                        }
                    }
                }
                None
            });

        let rate = live_sink_rate.unwrap_or_else(|| {
            Command::new("pactl")
                .arg("info")
                .output()
                .ok()
                .and_then(|o| {
                    let txt = String::from_utf8_lossy(&o.stdout);
                    for line in txt.lines() {
                        if line.contains("Default Sample Specification:") {
                            for tok in line.split_whitespace() {
                                if let Some(hz_s) = tok.strip_suffix("Hz") {
                                    if let Ok(hz) = hz_s.parse::<u32>() {
                                        return Some(hz.clamp(44_100, 384_000));
                                    }
                                }
                            }
                        }
                    }
                    None
                })
                .unwrap_or(48_000)
        });

        (sink, rate)
    }
}

#[cfg(target_os = "windows")]
mod windows_impl {
    use super::*;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use windows::Win32::Media::Audio::{
        AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK,
        IAudioCaptureClient, IAudioClient, IMMDeviceEnumerator, MMDeviceEnumerator,
        WAVE_FORMAT_PCM, WAVEFORMATEX, WAVEFORMATEXTENSIBLE, eConsole, eRender,
    };
    use windows::Win32::Media::KernelStreaming::{
        KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_EXTENSIBLE,
    };
    use windows::Win32::Media::Multimedia::KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
    use windows::Win32::System::Com::{
        CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
        CoUninitialize,
    };

    const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;

    #[derive(Clone, Copy)]
    enum SampleEncoding {
        Float32,
        Pcm16,
        Pcm32,
    }

    struct ComGuard;
    impl Drop for ComGuard {
        fn drop(&mut self) {
            unsafe { CoUninitialize() };
        }
    }

    struct CoTaskMemGuard(*mut WAVEFORMATEX);
    impl Drop for CoTaskMemGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CoTaskMemFree(Some(self.0 as *const _)) };
            }
        }
    }

    pub fn start(
        bridge: Arc<SpectrumBridge>,
        dsp_config: Arc<Mutex<PrismatonConfig>>,
        track_epoch: Arc<AtomicU64>,
        #[cfg(feature = "onnx-align")] stream_recorder: Arc<Mutex<StreamAudioRecorder>>,
    ) -> Result<SystemLoopbackCapture, String> {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<u32, String>>(1);

        let handle = thread::Builder::new()
            .name("wasapi-loopback-dsp".to_string())
            .spawn(move || {
                run_wasapi_loopback(
                    init_tx,
                    bridge,
                    dsp_config,
                    track_epoch,
                    stop_clone,
                    #[cfg(feature = "onnx-align")]
                    stream_recorder,
                );
            })
            .map_err(|e| format!("Failed to spawn WASAPI loopback thread: {e}"))?;

        match init_rx.recv() {
            Ok(Ok(sample_rate)) => {
                log::info!("WASAPI loopback attached @ {sample_rate} Hz");
                Ok(SystemLoopbackCapture {
                    stop_flag,
                    handle: Some(handle),
                    capture_rate: sample_rate,
                })
            }
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err("WASAPI loopback thread exited unexpectedly".to_string())
            }
        }
    }

    fn run_wasapi_loopback(
        init_tx: mpsc::SyncSender<Result<u32, String>>,
        bridge: Arc<SpectrumBridge>,
        dsp_config: Arc<Mutex<PrismatonConfig>>,
        track_epoch: Arc<AtomicU64>,
        stop_flag: Arc<AtomicBool>,
        #[cfg(feature = "onnx-align")] stream_recorder: Arc<Mutex<StreamAudioRecorder>>,
    ) {
        let com_hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        if com_hr.is_err() {
            let _ = init_tx.send(Err(format!("COM init failed: {com_hr:?}")));
            return;
        }
        let _com_guard = ComGuard;

        let setup = unsafe { setup_wasapi_client() };
        let (audio_client, capture_client, sample_rate, channels, encoding) = match setup {
            Ok(v) => v,
            Err(e) => {
                let _ = init_tx.send(Err(e));
                return;
            }
        };

        let _ = init_tx.send(Ok(sample_rate));

        let mut pipe = LoopbackDspPipeline::new(
            sample_rate,
            bridge,
            dsp_config,
            track_epoch,
            #[cfg(feature = "onnx-align")]
            stream_recorder,
        );

        let mut last_packet_at = Instant::now();
        let silence_chunk = ((sample_rate as f64 * 0.010).round() as usize).max(128);

        while !stop_flag.load(Ordering::Relaxed) {
            let mut got_any = false;
            loop {
                let packet_len = match unsafe { capture_client.GetNextPacketSize() } {
                    Ok(n) => n,
                    Err(e) => {
                        log::warn!("WASAPI GetNextPacketSize ended: {e}");
                        stop_flag.store(true, Ordering::Relaxed);
                        break;
                    }
                };
                if packet_len == 0 {
                    break;
                }
                got_any = true;

                let mut data_ptr = std::ptr::null_mut::<u8>();
                let mut num_frames = 0u32;
                let mut flags = 0u32;
                if let Err(e) = unsafe {
                    capture_client.GetBuffer(
                        &mut data_ptr,
                        &mut num_frames,
                        &mut flags,
                        None,
                        None,
                    )
                } {
                    log::warn!("WASAPI GetBuffer failed: {e}");
                    stop_flag.store(true, Ordering::Relaxed);
                    break;
                }

                let is_silent = (flags & (AUDCLNT_BUFFERFLAGS_SILENT.0 as u32)) != 0
                    || data_ptr.is_null();
                let frames = num_frames as usize;

                if is_silent {
                    pipe.push_silence(frames);
                } else {
                    match encoding {
                        SampleEncoding::Float32 => {
                            let bytes = unsafe {
                                std::slice::from_raw_parts(data_ptr, frames * channels * 4)
                            };
                            let frame_stride = channels * 4;
                            for frame in bytes.chunks_exact(frame_stride) {
                                let l = f32::from_le_bytes([
                                    frame[0], frame[1], frame[2], frame[3],
                                ]);
                                let r = if channels >= 2 {
                                    f32::from_le_bytes([
                                        frame[4], frame[5], frame[6], frame[7],
                                    ])
                                } else {
                                    l
                                };
                                pipe.push_stereo(l, r);
                            }
                        }
                        SampleEncoding::Pcm16 => {
                            let bytes = unsafe {
                                std::slice::from_raw_parts(data_ptr, frames * channels * 2)
                            };
                            let frame_stride = channels * 2;
                            for frame in bytes.chunks_exact(frame_stride) {
                                let l = i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0;
                                let r = if channels >= 2 {
                                    i16::from_le_bytes([frame[2], frame[3]]) as f32 / 32768.0
                                } else {
                                    l
                                };
                                pipe.push_stereo(l, r);
                            }
                        }
                        SampleEncoding::Pcm32 => {
                            let bytes = unsafe {
                                std::slice::from_raw_parts(data_ptr, frames * channels * 4)
                            };
                            let frame_stride = channels * 4;
                            for frame in bytes.chunks_exact(frame_stride) {
                                let l = i32::from_le_bytes([
                                    frame[0], frame[1], frame[2], frame[3],
                                ]) as f32
                                    / 2_147_483_648.0;
                                let r = if channels >= 2 {
                                    i32::from_le_bytes([
                                        frame[4], frame[5], frame[6], frame[7],
                                    ]) as f32
                                        / 2_147_483_648.0
                                } else {
                                    l
                                };
                                pipe.push_stereo(l, r);
                            }
                        }
                    }
                }

                let _ = unsafe { capture_client.ReleaseBuffer(num_frames) };
            }

            if got_any {
                last_packet_at = Instant::now();
            } else if last_packet_at.elapsed() >= Duration::from_millis(16) {
                // When Windows plays silence (no active audio streams), WASAPI loopback emits
                // no packets; feed quiet frames periodically so the spectrum decays smoothly.
                pipe.push_silence(silence_chunk);
                last_packet_at = Instant::now();
            }
            // Always yield briefly after draining. WASAPI delivers packets every engine
            // period (~10 ms); sleeping only on "no packet" iterations made the thread
            // busy-spin at 100% CPU for the rest of each period while audio was playing.
            thread::sleep(Duration::from_millis(4));
        }

        let _ = unsafe { audio_client.Stop() };
    }

    unsafe fn setup_wasapi_client(
    ) -> Result<(IAudioClient, IAudioCaptureClient, u32, usize, SampleEncoding), String> {
        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                .map_err(|e| format!("MMDeviceEnumerator failed: {e}"))?;
        let device = enumerator
            .GetDefaultAudioEndpoint(eRender, eConsole)
            .map_err(|e| format!("Default render endpoint unavailable: {e}"))?;
        let audio_client: IAudioClient = device
            .Activate(CLSCTX_ALL, None)
            .map_err(|e| format!("IAudioClient activate failed: {e}"))?;

        let mix_ptr = audio_client
            .GetMixFormat()
            .map_err(|e| format!("GetMixFormat failed: {e}"))?;
        let _mix_guard = CoTaskMemGuard(mix_ptr);

        let wf = &*mix_ptr;
        let sample_rate = wf.nSamplesPerSec;
        if !(8_000..=768_000).contains(&sample_rate) {
            return Err(format!(
                "Unsupported WASAPI mix sample rate: {sample_rate} Hz"
            ));
        }
        let channels = (wf.nChannels as usize).max(1);
        let bits = wf.wBitsPerSample;

        let encoding = detect_encoding(mix_ptr, wf.wFormatTag, bits)?;

        // 100 ms shared-mode loopback buffer (1,000,000 * 100ns = 100 ms): packets are
        // still delivered every engine period (~10 ms); the larger window only adds
        // slack against capture-thread scheduling hiccups (20 ms was too tight).
        audio_client
            .Initialize(
                AUDCLNT_SHAREMODE_SHARED,
                AUDCLNT_STREAMFLAGS_LOOPBACK,
                1_000_000,
                0,
                mix_ptr,
                None,
            )
            .map_err(|e| format!("IAudioClient::Initialize(LOOPBACK) failed: {e}"))?;

        let capture_client: IAudioCaptureClient = audio_client
            .GetService()
            .map_err(|e| format!("GetService<IAudioCaptureClient> failed: {e}"))?;

        audio_client
            .Start()
            .map_err(|e| format!("IAudioClient::Start failed: {e}"))?;

        Ok((audio_client, capture_client, sample_rate, channels, encoding))
    }

    unsafe fn detect_encoding(
        mix_ptr: *const WAVEFORMATEX,
        format_tag: u16,
        bits: u16,
    ) -> Result<SampleEncoding, String> {
        if format_tag == WAVE_FORMAT_IEEE_FLOAT && bits == 32 {
            return Ok(SampleEncoding::Float32);
        }
        if format_tag == WAVE_FORMAT_PCM as u16 {
            return match bits {
                16 => Ok(SampleEncoding::Pcm16),
                32 => Ok(SampleEncoding::Pcm32),
                _ => Err(format!("Unsupported WASAPI PCM bit depth: {bits}")),
            };
        }
        if format_tag == WAVE_FORMAT_EXTENSIBLE as u16 {
            let ext = &*(mix_ptr as *const WAVEFORMATEXTENSIBLE);
            let sub = ext.SubFormat;
            if sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT && bits == 32 {
                return Ok(SampleEncoding::Float32);
            }
            if sub == KSDATAFORMAT_SUBTYPE_PCM {
                return match bits {
                    16 => Ok(SampleEncoding::Pcm16),
                    32 => Ok(SampleEncoding::Pcm32),
                    _ => Err(format!("Unsupported WASAPI extensible PCM bit depth: {bits}")),
                };
            }
            return Err(format!("Unsupported WASAPI SubFormat: {sub:?} ({bits} bits)"));
        }
        Err(format!(
            "Unsupported WASAPI mix format tag={format_tag:#x}, bits={bits}"
        ))
    }
}

#[cfg(target_os = "android")]
mod android_impl {
    use super::*;
    use std::time::Duration;

    pub fn start(
        bridge: Arc<SpectrumBridge>,
        dsp_config: Arc<Mutex<PrismatonConfig>>,
        track_epoch: Arc<AtomicU64>,
        #[cfg(feature = "onnx-align")] stream_recorder: Arc<Mutex<StreamAudioRecorder>>,
    ) -> Result<SystemLoopbackCapture, String> {
        crate::android_bridge::clear_loopback_pcm();
        crate::android_bridge::start_audio_capture();

        let initial_rate = crate::android_bridge::capture_sample_rate();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop_flag);

        let handle = thread::Builder::new()
            .name("android-loopback-dsp".to_string())
            .spawn(move || {
                let mut active_rate = initial_rate;
                let mut pipeline = LoopbackDspPipeline::new(
                    active_rate,
                    Arc::clone(&bridge),
                    Arc::clone(&dsp_config),
                    Arc::clone(&track_epoch),
                    #[cfg(feature = "onnx-align")]
                    Arc::clone(&stream_recorder),
                );
                let mut pcm = Vec::with_capacity(2048);

                while !stop_bg.load(Ordering::Relaxed) {
                    let cur_rate = crate::android_bridge::capture_sample_rate();
                    if cur_rate != active_rate {
                        active_rate = cur_rate;
                        pipeline = LoopbackDspPipeline::new(
                            active_rate,
                            Arc::clone(&bridge),
                            Arc::clone(&dsp_config),
                            Arc::clone(&track_epoch),
                            #[cfg(feature = "onnx-align")]
                            Arc::clone(&stream_recorder),
                        );
                    }

                    let got = crate::android_bridge::pop_loopback_pcm(
                        &mut pcm,
                        2048,
                        Duration::from_millis(50),
                    );
                    if got >= 2 {
                        for pair in pcm.chunks_exact(2) {
                            pipeline.push_stereo(pair[0], pair[1]);
                        }
                    }
                }
            })
            .map_err(|e| format!("Failed to spawn Android loopback DSP thread: {e}"))?;

        Ok(SystemLoopbackCapture {
            stop_flag,
            handle: Some(handle),
            capture_rate: initial_rate,
        })
    }
}

#[cfg(all(test, feature = "onnx-align"))]
mod tests {
    use super::push_decimated_sample;

    #[test]
    fn onnx_recorder_decimates_to_16k_for_common_native_rates() {
        for &sample_rate in &[44_100u32, 48_000, 88_200, 96_000, 192_000] {
            let step = 16_000.0 / sample_rate as f64;
            let mut phase = 0.0_f64;
            let mut out = Vec::new();
            // Feed exactly one second of native frames.
            for _ in 0..sample_rate {
                push_decimated_sample(&mut phase, step, 0.5, &mut out);
            }
            let got = out.len() as i64;
            assert!(
                (got - 16_000).abs() <= 1,
                "sample_rate={sample_rate} Hz produced {got} samples in 1 second"
            );
        }
    }
}
