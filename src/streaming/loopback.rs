use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crate::dsp::{
    AudioFrameMetrics, BeatDetector, CenterVocalDetector, PrismatonConfig, PrismatonDsp,
    SpectrumBridge,
};
#[cfg(feature = "onnx-align")]
use super::onnx_align::StreamAudioRecorder;

/// Captures live system audio output via PipeWire / PulseAudio (`parec` monitor sink)
/// at the DAC's **native sample rate** (e.g., 192 kHz on Steinberg UR12, or 48/96 kHz!)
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
        Ok(Self {
            stop_flag,
            handle: Some(handle),
            capture_rate: native_rate,
        })
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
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
    let sr_f = sample_rate as f32;
    let init_cfg = *dsp_config.lock().unwrap_or_else(|e| e.into_inner());
    let mut dsp = PrismatonDsp::new(sr_f, init_cfg);
    let mut beat = BeatDetector::new();
    let mut vocal_det = CenterVocalDetector::new(sr_f);
    let mut seen_epoch = track_epoch.load(Ordering::Relaxed);

    // Maintain ~10.67 ms DSP publish cadence regardless of 48 / 96 / 192 kHz!
    let block_frames = ((sample_rate as f64 / 48_000.0) * 512.0).round().max(256.0) as usize;
    let block_bytes = block_frames * 2 * 4; // stereo f32le
    let mut raw_buf = vec![0u8; block_bytes];
    let mut mono = vec![0.0_f32; block_frames];
    #[cfg(feature = "onnx-align")]
    let dec_stride = (sample_rate / 16_000).max(1) as usize;
    #[cfg(feature = "onnx-align")]
    let mut rec_chunk_16k = Vec::with_capacity(block_frames / dec_stride + 2);
    let block_dt = block_frames as f64 / sample_rate as f64;
    let dt_f = block_dt as f32;

    // Slow Broadcast-Grade AGC for PipeWire `.monitor` loopback:
    // Compensates for OS/player volume sliders (-20dB..0dB) with a slow 5.5s release
    // so intra-phrase dynamics (quiet verses vs chorus drops) remain 100% intact!
    let mut agc_env = 0.14_f32;
    let mut agc_gain = 1.0_f32;

    while !stop_flag.load(Ordering::Relaxed) {
        if stdout.read_exact(&mut raw_buf).is_err() {
            break;
        }
        // Instant clean-slate reset whenever MPRIS reports a song change (zero BPM/AGC carryover!)
        let cur_epoch = track_epoch.load(Ordering::Relaxed);
        if cur_epoch != seen_epoch {
            seen_epoch = cur_epoch;
            beat.reset();
            vocal_det.reset();
            agc_env = 0.14;
        }
        if let Ok(cfg) = dsp_config.try_lock() {
            dsp.set_config(*cfg);
        }

        let mut raw_sum_sq = 0.0_f32;
        #[cfg(feature = "onnx-align")]
        rec_chunk_16k.clear();
        for (i, frame) in raw_buf.chunks_exact(8).enumerate() {
            let l = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
            let r = f32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
            vocal_det.feed_stereo(l, r);
            let m = 0.5 * (l + r);
            let safe_m = if m.is_finite() { m } else { 0.0 };
            mono[i] = safe_m;
            raw_sum_sq += safe_m * safe_m;
            #[cfg(feature = "onnx-align")]
            if i % dec_stride == 0 {
                let s = if l.is_finite() && r.is_finite() {
                    0.5 * (l - r)
                } else {
                    0.0
                };
                let boosted = safe_m * (safe_m.abs() / (safe_m.abs() + 0.6 * s.abs() + 1e-5));
                rec_chunk_16k.push(boosted);
            }
        }
        #[cfg(feature = "onnx-align")]
        if let Ok(mut rec) = stream_recorder.try_lock() {
            rec.write_16k_chunk(&rec_chunk_16k);
        }
        let (vocal_presence, vocal_onset) = vocal_det.finish_block(dt_f);
        let raw_rms = (raw_sum_sq / block_frames as f32).sqrt();

        // Update slow AGC envelope only above -58 dBFS noise gate
        if raw_rms > 0.0012 {
            let tau = if raw_rms > agc_env { 0.65 } else { 5.5 };
            let alpha = 1.0 - (-dt_f / tau).exp();
            agc_env += (raw_rms - agc_env) * alpha;
            let desired_gain = (0.16 / agc_env.max(0.005)).clamp(0.45, 10.0);
            let g_alpha = 1.0 - (-dt_f / 0.40).exp();
            agc_gain += (desired_gain - agc_gain) * g_alpha;
        } else if raw_rms < 0.0005 {
            // Relax gain gently back to unity during silence/pause so noise floor isn't boosted
            let relax = 1.0 - (-dt_f / 3.0).exp();
            agc_gain += (1.0 - agc_gain) * relax;
        }

        let mut sum_sq = 0.0_f32;
        let mut peak = 0.0_f32;
        for s in &mut mono {
            let scaled = (*s * agc_gain).clamp(-1.4, 1.4);
            *s = scaled;
            sum_sq += scaled * scaled;
            let a = scaled.abs();
            if a > peak {
                peak = a;
            }
        }
        let rms = (sum_sq / block_frames as f32).sqrt();

        dsp.process_mono(&mono);
        let spectrum = *dsp.spectrum();
        let spectrum_db = *dsp.spectrum_db();
        let (spectral_flux, bass_energy, beat_counter, beat_strength, estimated_bpm) =
            beat.update(&spectrum, block_dt);

        let metrics = AudioFrameMetrics {
            spectrum,
            spectrum_db,
            active_bands: dsp.active_bands(),
            rms,
            peak,
            bass_energy,
            spectral_flux,
            beat_counter,
            beat_strength,
            estimated_bpm,
            vocal_presence,
            vocal_onset,
            sample_rate: sr_f,
        };
        bridge.publish(&metrics);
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
