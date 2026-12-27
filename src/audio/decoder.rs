use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

mod reader;
pub(crate) use reader::PcmReader;

use symphonia::core::audio::{AudioBufferRef, SampleBuffer};
use symphonia::core::codecs::CODEC_TYPE_NULL;
use symphonia::core::formats::{FormatOptions, FormatReader};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::{MetadataOptions, MetadataRevision, StandardTagKey, StandardVisualKey};
use symphonia::core::probe::Hint;

/// Precomputed levels used for the waveform preview and cover timing.
#[derive(Debug, Clone)]
pub struct WaveThumbnail {
    /// `(rms, peak)` per bin in `[0, 1]`.
    pub bins: Vec<(f32, f32)>,
}

impl WaveThumbnail {
    #[cfg(test)]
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

    /// Returns a quiet middle window and the start of a gradual ending, in seconds.
    pub fn cover_cues(&self, duration_sec: f64) -> (Option<(f64, f64)>, Option<f64>) {
        if !duration_sec.is_finite() || duration_sec <= 0.0 || self.bins.len() < 4 {
            return (None, None);
        }
        let bin_sec = duration_sec / self.bins.len() as f64;
        let mut levels: Vec<_> = self.bins.iter().map(|&(rms, _)| rms).collect();
        levels.sort_unstable_by(f32::total_cmp);
        // An upper quartile sets a relative level without depending on isolated peaks.
        let reference = levels[levels.len() * 3 / 4];
        if !reference.is_finite() || reference < 0.02 {
            return (None, None);
        }

        let edge = (duration_sec * 0.15).max(10.0);
        let quiet = (reference * 0.04).max(0.003)..=reference * 0.45;
        let mut middle = None;
        let mut longest = 8.0;
        let mut run_start = None;
        for i in 0..=self.bins.len() {
            if self
                .bins
                .get(i)
                .is_some_and(|&(rms, _)| quiet.contains(&rms))
            {
                run_start.get_or_insert(i);
            } else if let Some(start) = run_start.take() {
                let start = start as f64 * bin_sec;
                let end = i as f64 * bin_sec;
                let window = (start + 1.0, end - 1.5);
                let length = window.1 - window.0;
                if start >= edge && end <= duration_sec - edge && length >= longest {
                    middle = Some(window);
                    longest = length;
                }
            }
        }

        let tail_start = self.bins.len().saturating_sub((10.0 / bin_sec) as usize);
        let tail = &self.bins[tail_start..];
        // Keep one silent bin at the end of the fade, ignoring further padding.
        let end = tail
            .iter()
            .rposition(|&(rms, _)| rms > (reference * 0.015).max(0.001))
            .filter(|&i| tail[i].0 <= reference * 0.28)
            .map_or(0, |i| (i + 2).min(tail.len()));
        let outro = (0..end).find_map(|start| {
            let fade = &tail[start..end];
            if fade.len() < 4 || fade.len() as f64 * bin_sec < 4.0 {
                return None;
            }
            // Sustained decline across four bands distinguishes a fade from a cut.
            let level = |band| {
                let bins = &fade[fade.len() * band / 4..fade.len() * (band + 1) / 4];
                bins.iter().map(|&(rms, _)| rms).sum::<f32>() / bins.len() as f32
            };
            let [a, b, c, d] = [level(0), level(1), level(2), level(3)];
            (a >= reference * 0.45
                && b < a * 0.85
                && c < b * 0.85
                && d < c * 0.85
                && d <= reference * 0.28)
                .then_some((tail_start + start) as f64 * bin_sec)
        });
        (middle, outro)
    }
}

/// Queue entries keep the path and display metadata without decoded audio.
#[derive(Debug, Clone)]
pub struct TrackEntry {
    pub path: PathBuf,
    pub title: String,
    pub artist: String,
    pub sample_rate: u32,
}

/// Shared source metadata. Each playback or analysis reader owns its own packet cursor.
#[derive(Debug, Default)]
pub struct DecodedTrack {
    pub title: String,
    pub artist: String,
    pub album: String,
    pub source_path: Option<PathBuf>,
    pub embedded_cover: Option<Vec<u8>>,
    pub embedded_lyrics: Option<String>,
    pub sample_rate: u32,
    pub(crate) frames: AtomicUsize,
}

impl DecodedTrack {
    /// Estimated source frames until EOF establishes the exact count. Zero if unknown.
    pub fn len(&self) -> usize {
        self.frames.load(Ordering::Relaxed)
    }

    pub fn set_len(&self, frames: usize) {
        self.frames.store(frames, Ordering::Relaxed);
    }

    pub fn duration_sec(&self) -> f64 {
        if self.sample_rate > 0 {
            self.len() as f64 / self.sample_rate as f64
        } else {
            0.0
        }
    }
}

#[derive(Default)]
struct TrackTags {
    title: String,
    artist: String,
    album: String,
    lyrics: String,
    cover: Option<Vec<u8>>,
}

#[derive(Clone, Copy, PartialEq)]
enum TagScope {
    Playlist,
    Playback,
}

impl TrackTags {
    fn absorb(&mut self, rev: &MetadataRevision, scope: TagScope) {
        for tag in rev.tags() {
            let field = match tag.std_key {
                Some(StandardTagKey::TrackTitle) => &mut self.title,
                Some(StandardTagKey::Artist | StandardTagKey::AlbumArtist) => &mut self.artist,
                Some(StandardTagKey::Album) if scope == TagScope::Playback => &mut self.album,
                Some(StandardTagKey::Lyrics) if scope == TagScope::Playback => &mut self.lyrics,
                _ => continue,
            };
            if field.is_empty() {
                field.push_str(tag.value.to_string().trim());
            }
        }
        if scope == TagScope::Playback && self.cover.is_none() {
            self.cover = rev
                .visuals()
                .iter()
                .find(|v| v.usage == Some(StandardVisualKey::FrontCover))
                .or_else(|| rev.visuals().first())
                .filter(|v| !v.data.is_empty())
                .map(|v| v.data.to_vec());
        }
    }
}

fn apply_filename_fallback(path: &Path, tag_title: &mut String, tag_artist: &mut String) {
    if !tag_title.is_empty() {
        return;
    }
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Unknown Track")
        .trim();
    if let Some((left, right)) = stem.split_once(" - ") {
        let clean_left =
            left.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ' ');
        if tag_artist.is_empty() && !clean_left.is_empty() {
            *tag_artist = clean_left.trim().to_string();
        }
        *tag_title = right.trim().to_string();
    } else {
        *tag_title = stem.to_string();
    }
}

struct ProbedTrack {
    format: Box<dyn FormatReader>,
    track_index: usize,
    tags: TrackTags,
}

/// Use the same container, track selection and tag precedence for listing and playback.
fn probe(path: &Path, scope: TagScope) -> Result<ProbedTrack, String> {
    let file = File::open(path).map_err(|e| format!("Failed to open {:?}: {}", path, e))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("Unsupported format: {}", e))?;

    let mut tags = TrackTags::default();
    if let Some(mut metadata) = probed.metadata.get() {
        if let Some(rev) = metadata.skip_to_latest() {
            tags.absorb(rev, scope);
        }
    }
    let mut format = probed.format;
    if let Some(rev) = format.metadata().skip_to_latest() {
        tags.absorb(rev, scope);
    }
    apply_filename_fallback(path, &mut tags.title, &mut tags.artist);
    let track_index = format
        .tracks()
        .iter()
        .position(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| "No decodable audio track found".to_string())?;
    Ok(ProbedTrack {
        format,
        track_index,
        tags,
    })
}

/// Skip packet decoding and avoid copying embedded artwork or lyrics into the queue.
pub fn probe_track_meta(path: &Path) -> Result<TrackEntry, String> {
    let source = probe(path, TagScope::Playlist)?;
    let track = &source.format.tracks()[source.track_index];
    Ok(TrackEntry {
        path: path.to_path_buf(),
        title: source.tags.title,
        artist: source.tags.artist,
        sample_rate: track.codec_params.sample_rate.unwrap_or(48_000),
    })
}

fn interleaved<'a>(
    scratch: &'a mut Option<SampleBuffer<f32>>,
    decoded: AudioBufferRef<'_>,
) -> &'a [f32] {
    // Symphonia reports decoded audio in frames, SampleBuffer capacity in samples.
    let frames = decoded.frames();
    let needed = frames * decoded.spec().channels.count();
    let allocate = || SampleBuffer::new(frames as u64, *decoded.spec());
    let buf = scratch.get_or_insert_with(allocate);
    if buf.capacity() < needed {
        *buf = allocate();
    }
    buf.copy_interleaved_ref(decoded);
    buf.samples()
}

#[cfg(test)]
pub(super) mod tests {
    use super::reader::estimated_frames;
    use super::*;
    use std::cell::Cell;
    use symphonia::core::audio::{AsAudioBufferRef, AudioBuffer, Channels, Signal, SignalSpec};

    pub(crate) fn pcm_wav(channels: u16, frames: u32) -> Vec<u8> {
        let rate = 96_000u32;
        let stride = channels * 2;
        let size = frames * u32::from(stride);
        let mut wav = Vec::with_capacity(44 + size as usize);
        wav.extend(b"RIFF");
        wav.extend((36 + size).to_le_bytes());
        wav.extend(b"WAVEfmt ");
        wav.extend(16u32.to_le_bytes());
        wav.extend(1u16.to_le_bytes());
        wav.extend(channels.to_le_bytes());
        wav.extend(rate.to_le_bytes());
        wav.extend((rate * u32::from(stride)).to_le_bytes());
        wav.extend(stride.to_le_bytes());
        wav.extend(16u16.to_le_bytes());
        wav.extend(b"data");
        wav.extend(size.to_le_bytes());
        for _ in 0..frames {
            wav.extend(16384i16.to_le_bytes());
            if channels == 2 {
                wav.extend((-8192i16).to_le_bytes());
            }
        }
        wav
    }

    #[test]
    fn background_import_ignores_cleared_batches_and_reuses_titles() {
        use crate::audio::AudioEngine;
        use std::time::{Duration, Instant};
        let path = std::env::temp_dir().join(format!("arualis-queue-{}.wav", std::process::id()));
        std::fs::write(&path, pcm_wav(2, 2048)).unwrap();
        let audio = AudioEngine::new();
        audio.enqueue_files(vec![path.clone(); 256]);
        audio.clear_playlist();
        audio.enqueue_files(vec![path.clone(), path.clone()]);
        audio.suspend_output();
        let start = Instant::now();
        while audio.importing() {
            audio.poll_imports();
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        std::fs::remove_file(path).unwrap();
        let snap = audio.snapshot(Instant::now());
        assert_eq!(snap.titles.len(), 1);
        assert!(snap.titles[0].contains("96.0 kHz"));
        assert!(!snap.playing && snap.track.is_none());
        assert!(std::sync::Arc::ptr_eq(
            &snap.titles,
            &audio.snapshot(Instant::now()).titles
        ));
        audio.clear_playlist();
        assert!(audio.snapshot(Instant::now()).titles.is_empty());
        assert_eq!(snap.titles.len(), 1);
    }

    #[test]
    fn probe_and_chunked_decode_agree_on_mono_and_stereo_wav() {
        let frames = 12_345;
        for channels in [1, 2] {
            let title = format!("arualis-{}-{channels}", std::process::id());
            let path = std::env::temp_dir().join(format!("01. Artist - {title}.wav"));
            std::fs::write(&path, pcm_wav(channels, frames)).unwrap();
            let probe = probe_track_meta(&path).unwrap();
            let mut reader = PcmReader::open(&path).unwrap();
            let track = reader.track.clone();
            assert_eq!(probe.title, title);
            assert_eq!(probe.title, track.title);
            assert_eq!(probe.artist, "Artist");
            assert_eq!(probe.artist, track.artist);
            assert_eq!(probe.sample_rate, 96_000);
            assert_eq!(probe.sample_rate, track.sample_rate);
            assert_eq!(track.len(), frames as usize);
            track.set_len(0);
            let right = if channels == 1 { 0.5 } else { -0.25 };
            let mut chunk = [[0.0; 2]; 787];
            let mut count = 0;
            loop {
                let n = reader.read(&mut chunk, || false).unwrap();
                assert!(chunk[..n].iter().all(|&s| s == [0.5, right]));
                count += n;
                if n < chunk.len() {
                    break;
                }
            }
            assert_eq!(count, frames as usize);
            assert_eq!(track.len(), count);
            assert_eq!(track.duration_sec(), count as f64 / 96_000.0);
            assert_eq!(reader.read(&mut chunk, || false).unwrap(), 0);
            drop(reader);
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn seek_is_sample_accurate_across_packet_boundaries_and_eof() {
        let path = std::env::temp_dir().join(format!("arualis-seek-{}.wav", std::process::id()));
        let frames = 100_123usize;
        let mut wav = pcm_wav(2, frames as u32);
        for (i, bytes) in wav[44..].as_chunks_mut::<4>().0.iter_mut().enumerate() {
            bytes[..2].copy_from_slice(&(i as i16).to_le_bytes());
            bytes[2..].copy_from_slice(&(!(i as i16)).to_le_bytes());
        }
        std::fs::write(&path, wav).unwrap();
        let mut reader = PcmReader::open(&path).unwrap();
        let track = reader.track.clone();
        let mut chunk = [[0.0; 2]; 2_413];
        // Interrupt the first packet refill after the native seek. The old
        // logical position no longer identifies the next packet on disk.
        let checks = Cell::new(0);
        let result = reader.seek(70_000, || {
            checks.set(checks.get() + 1);
            checks.get() == 2
        });
        assert_eq!(result.unwrap_err(), "Audio decode cancelled");
        for frame in [1, 52_223, 14, frames - 17, frames, frames + 21, 8_443, 0] {
            track.set_len(frames + 1024);
            reader.seek(frame, || false).unwrap();
            let n = reader.read(&mut chunk, || false).unwrap();
            assert_eq!(n, frames.saturating_sub(frame).min(chunk.len()));
            for (i, &pair) in chunk[..n].iter().enumerate() {
                let value = (i + frame) as i16;
                assert_eq!(pair, [value as f32 / 32768.0, (!value) as f32 / 32768.0]);
            }
            if n < chunk.len() {
                assert_eq!(track.len(), frames);
            }
        }
        // Without a length hint the native seek goes beyond RIFF's data
        // chunk. Recovery must preserve the shared metadata and measure EOF.
        track.set_len(0);
        reader.seek(frames * 3, || false).unwrap();
        assert!(std::sync::Arc::ptr_eq(&track, &reader.track));
        assert_eq!(reader.read(&mut chunk, || false).unwrap(), 0);
        assert_eq!(track.len(), frames);
        drop(reader);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn cancellation_interrupts_packet_reads_and_seeks_without_marking_eof() {
        let path = std::env::temp_dir().join(format!("arualis-cancel-{}.wav", std::process::id()));
        std::fs::write(&path, pcm_wav(2, 96_000)).unwrap();
        let mut reader = PcmReader::open(&path).unwrap();
        let mut chunk = vec![[0.0; 2]; 24_000];
        let checks = Cell::new(0);
        let result = reader.read(&mut chunk, || {
            checks.set(checks.get() + 1);
            checks.get() >= 8
        });
        assert_eq!(result.unwrap_err(), "Audio decode cancelled");
        assert_eq!(checks.get(), 8);
        assert!(reader.seek(90_000, || true).is_err());
        assert_eq!(reader.track.len(), 96_000);
        reader.seek(0, || false).unwrap();
        assert_eq!(reader.read(&mut chunk, || false).unwrap(), chunk.len());
        drop(reader);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn smaller_packets_reuse_stereo_scratch_storage() {
        let spec = SignalSpec::new(48_000, Channels::FRONT_LEFT | Channels::FRONT_RIGHT);
        let mut scratch = None;
        for frames in [512, 512, 128] {
            let mut packet = AudioBuffer::<f32>::new(frames, spec);
            packet.render_silence(None);
            let data = interleaved(&mut scratch, packet.as_audio_buffer_ref());
            assert_eq!(data.len(), frames as usize * 2);
            assert_eq!(scratch.as_ref().unwrap().capacity(), 1024);
        }
    }

    #[test]
    fn duration_estimates_respect_the_container_clock() {
        use symphonia::core::units::TimeBase;
        let ms = Some(TimeBase::new(1, 1_000));
        assert_eq!(estimated_frames(None, ms, 48_000), 0);
        assert_eq!(estimated_frames(Some(1_250), ms, 48_000), 60_000);
        assert_eq!(estimated_frames(Some(1_250), None, 48_000), 1_250);
        assert_eq!(estimated_frames(Some(u64::MAX), ms, 384_000), 0);
    }

    fn thumbnail(rms: f32) -> WaveThumbnail {
        WaveThumbnail {
            bins: vec![(rms, rms); 256],
        }
    }

    #[test]
    fn finds_a_padded_middle_window_and_a_fading_outro() {
        let mut wave = thumbnail(0.2);
        wave.bins[96..120].fill((0.05, 0.08));
        for (i, bin) in wave.bins[240..].iter_mut().enumerate() {
            let rms = (15 - i) as f32 * 0.01;
            *bin = (rms, rms);
        }

        let (middle, outro) = wave.cover_cues(128.0);
        assert_eq!(middle, Some((49.0, 58.5)));
        assert!((118.0..=120.5).contains(&outro.unwrap()));
    }

    #[test]
    fn rejects_edges_short_pauses_silence_and_flat_tracks() {
        for rms in [0.0, 0.008, 0.2] {
            assert_eq!(thumbnail(rms).cover_cues(128.0), (None, None));
        }

        let mut wave = thumbnail(0.2);
        wave.bins[..30].fill((0.05, 0.08));
        wave.bins[90..122].fill((0.0, 0.0));
        wave.bins[140..150].fill((0.05, 0.08));
        wave.bins[226..].fill((0.05, 0.08));
        assert_eq!(wave.cover_cues(128.0), (None, None));
    }

    #[test]
    fn rejects_a_hard_cut_even_with_a_short_silent_tail() {
        let mut wave = thumbnail(0.2);
        wave.bins[249] = (0.09, 0.2);
        wave.bins[250..].fill((0.0, 0.0));
        assert_eq!(wave.cover_cues(128.0).1, None);

        wave.bins[244..246].fill((0.14, 0.2));
        wave.bins[246..249].fill((0.10, 0.2));
        assert_eq!(wave.cover_cues(128.0).1, None);
    }
}
