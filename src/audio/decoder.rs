use std::fs::File;
use std::path::Path;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Offline precomputed waveform thumbnail (mirrors `LiveSoundWaveThumbnailRecord` in §5.1).
#[derive(Debug, Clone)]
pub struct WaveThumbnail {
    /// `(rms, peak)` per bin in `[0, 1]`.
    pub bins: Vec<(f32, f32)>,
}

impl WaveThumbnail {
    pub fn from_stereo(samples: &[[f32; 2]], num_bins: usize) -> Self {
        if samples.is_empty() || num_bins == 0 {
            return Self {
                bins: vec![(0.0, 0.0); num_bins],
            };
        }
        let mut bins = Vec::with_capacity(num_bins);
        let len = samples.len();
        for b in 0..num_bins {
            let start = (b * len) / num_bins;
            let end = (((b + 1) * len) / num_bins).max(start + 1).min(len);
            let mut sum_sq = 0.0_f64;
            let mut peak = 0.0_f32;
            for &[l, r] in &samples[start..end] {
                let m = 0.5 * (l + r);
                let a = m.abs();
                if a > peak {
                    peak = a;
                }
                sum_sq += (m as f64) * (m as f64);
            }
            let rms = (sum_sq / (end - start) as f64).sqrt() as f32;
            bins.push((rms.clamp(0.0, 1.0), peak.clamp(0.0, 1.0)));
        }
        Self { bins }
    }
}

/// Decoded audio track preserved at its **native sample rate**
/// (supports 44.1 kHz, 48 kHz, 88.2 kHz, 96 kHz, 176.4 kHz, 192 kHz, 384 kHz, 768 kHz+).
#[derive(Debug, Clone)]
pub struct DecodedTrack {
    pub title: String,
    pub sample_rate: u32,
    pub samples: Vec<[f32; 2]>,
    pub thumbnail: WaveThumbnail,
}

/// Decode an audio file via `symphonia` while preserving its native sample rate
/// so high-resolution / ultrasonic content (96 kHz, 192 kHz, 384 kHz+) is never lost.
pub fn load_audio_file(path: &Path) -> Result<DecodedTrack, String> {
    let file = File::open(path).map_err(|e| format!("Failed to open {:?}: {}", path, e))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("Unsupported format: {}", e))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| "No decodable audio track found".to_string())?;

    let track_id = track.id;
    let src_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| "Unknown sample rate".to_string())?;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("Failed to create decoder: {}", e))?;

    let mut samples: Vec<[f32; 2]> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(_) => break,
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(_) => break,
        };

        let spec = *decoded.spec();
        let channels = spec.channels.count();
        if channels == 0 {
            continue;
        }

        let duration = decoded.capacity() as u64;
        if sample_buf.as_ref().map(|b| b.capacity() as u64) != Some(duration) {
            sample_buf = Some(SampleBuffer::<f32>::new(duration, spec));
        }

        if let Some(buf) = sample_buf.as_mut() {
            buf.copy_interleaved_ref(decoded);
            let data = buf.samples();
            if channels == 1 {
                for &s in data {
                    samples.push([s, s]);
                }
            } else {
                for frame in data.chunks_exact(channels) {
                    samples.push([frame[0], frame[1]]);
                }
            }
        }
    }

    if samples.is_empty() {
        return Err("Decoded 0 audio samples".to_string());
    }

    let thumbnail = WaveThumbnail::from_stereo(&samples, 256);
    let title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Unknown Track")
        .to_string();

    Ok(DecodedTrack {
        title,
        sample_rate: src_rate,
        samples,
        thumbnail,
    })
}
