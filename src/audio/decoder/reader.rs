use std::path::Path;
use std::sync::Arc;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{Decoder, DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::{FormatReader, SeekMode, SeekTo, Track};
use symphonia::core::units::TimeBase;

use super::{interleaved, probe, DecodedTrack, ProbedTrack, TagScope};

/// Some containers (e.g. MP4) report duration in ticks of a separate media clock.
pub(super) fn estimated_frames(ticks: Option<u64>, clock: Option<TimeBase>, rate: u32) -> usize {
    let ticks = u128::from(ticks.filter(|&n| n != u64::MAX).unwrap_or_default());
    let frames = match clock {
        Some(tb) if tb.denom != 0 => {
            let denominator = u128::from(tb.denom);
            (ticks * u128::from(tb.numer) * u128::from(rate) + denominator / 2) / denominator
        }
        _ => ticks,
    };
    usize::try_from(frames).unwrap_or(0)
}

fn decoder_for(track: &Track) -> Result<Box<dyn Decoder>, String> {
    symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("Failed to create decoder: {e}"))
}

fn check_cancelled(cancelled: &impl Fn() -> bool) -> Result<(), String> {
    if cancelled() {
        Err("Audio decode cancelled".to_owned())
    } else {
        Ok(())
    }
}

/// Sequential stereo PCM with a single reusable interleaved packet buffer.
/// All offsets exposed to callers are source frames, independent of channel count.
pub(crate) struct PcmReader {
    pub track: Arc<DecodedTrack>,
    format: Box<dyn FormatReader>,
    decoder: Box<dyn Decoder>,
    track_id: u32,
    start_ts: u64,
    ticks_per_frame: Option<u64>,
    packet: Option<SampleBuffer<f32>>,
    channels: usize,
    offset: usize,
    position: usize,
    eof: bool,
}

impl PcmReader {
    pub fn open(path: &Path) -> Result<Self, String> {
        Self::open_with_tags(path, TagScope::Playback)
    }

    /// Independent cursor for analysis and seek fallback. The original track
    /// already owns the cover and lyrics, so do not copy them again.
    pub fn reopen(track: &DecodedTrack) -> Result<Self, String> {
        let path = track
            .source_path
            .as_deref()
            .ok_or("Missing local track path")?;
        let reader = Self::open_with_tags(path, TagScope::Playlist)?;
        if reader.track.sample_rate != track.sample_rate {
            return Err("Source sample rate changed while reopening".to_string());
        }
        Ok(reader)
    }

    fn open_with_tags(path: &Path, scope: TagScope) -> Result<Self, String> {
        let ProbedTrack {
            format,
            track_index,
            tags,
        } = probe(path, scope)?;
        let stream = &format.tracks()[track_index];
        let params = &stream.codec_params;
        let rate = params
            .sample_rate
            .filter(|&rate| rate > 0)
            .ok_or_else(|| "Unknown sample rate".to_string())?;
        let frames = estimated_frames(params.n_frames, params.time_base, rate);
        // A coarser clock cannot distinguish consecutive source frames. Use
        // sequential decoding in that case to preserve sample-accurate seeks.
        let tb = params.time_base.unwrap_or_else(|| TimeBase::new(1, rate));
        let scale = u64::from(tb.numer) * u64::from(rate);
        let ticks_per_frame = (scale != 0 && tb.denom != 0 && u64::from(tb.denom) % scale == 0)
            .then(|| u64::from(tb.denom) / scale);
        Ok(Self {
            track: Arc::new(DecodedTrack {
                title: tags.title,
                artist: tags.artist,
                album: tags.album,
                source_path: Some(path.to_path_buf()),
                embedded_cover: tags.cover,
                embedded_lyrics: (!tags.lyrics.is_empty()).then_some(tags.lyrics),
                sample_rate: rate,
                frames: frames.into(),
            }),
            decoder: decoder_for(stream)?,
            track_id: stream.id,
            start_ts: params.start_ts,
            ticks_per_frame,
            format,
            packet: None,
            channels: 1,
            offset: 0,
            position: 0,
            eof: false,
        })
    }

    /// Fill the destination across packet boundaries. A short read indicates EOF.
    /// On cancellation callers discard any prefix already written.
    pub fn read(
        &mut self,
        dst: &mut [[f32; 2]],
        cancelled: impl Fn() -> bool,
    ) -> Result<usize, String> {
        check_cancelled(&cancelled)?;
        let mut filled = 0;
        while filled < dst.len() && self.ensure_packet(&cancelled)? {
            let data = &self.packet.as_ref().unwrap().samples()[self.offset..];
            let n = (data.len() / self.channels).min(dst.len() - filled);
            let out = &mut dst[filled..filled + n];
            if self.channels == 2 {
                out.copy_from_slice(data[..n * 2].as_chunks::<2>().0);
            } else if self.channels == 1 {
                for (frame, &sample) in out.iter_mut().zip(data) {
                    *frame = [sample; 2];
                }
            } else {
                for (frame, samples) in out.iter_mut().zip(data.chunks_exact(self.channels)) {
                    *frame = [samples[0], samples[1]];
                }
            }
            self.offset += n * self.channels;
            self.position += n;
            filled += n;
        }
        Ok(filled)
    }

    fn ensure_packet(&mut self, cancelled: &impl Fn() -> bool) -> Result<bool, String> {
        if self.packet.as_ref().is_some_and(|p| self.offset < p.len()) {
            return Ok(true);
        }
        if !self.eof && self.refill(cancelled)?.is_some() {
            return Ok(true);
        }
        self.eof = true;
        self.track.set_len(self.position);
        Ok(false)
    }

    /// Return the timestamp of the first packet that actually produced PCM.
    /// In particular, Vorbis needs a preceding overlap block after a reset.
    fn refill(&mut self, cancelled: &impl Fn() -> bool) -> Result<Option<u64>, String> {
        loop {
            check_cancelled(cancelled)?;
            let packet = match self.format.next_packet() {
                Ok(packet) => packet,
                Err(SymphoniaError::IoError(e))
                    if e.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    return Ok(None)
                }
                Err(SymphoniaError::ResetRequired) => {
                    let stream = self
                        .format
                        .tracks()
                        .iter()
                        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
                        .ok_or_else(|| "No audio after stream reset".to_string())?;
                    if stream.codec_params.sample_rate != Some(self.track.sample_rate) {
                        return Err("Sample rate changed inside the track".to_string());
                    }
                    self.track_id = stream.id;
                    self.decoder = decoder_for(stream)?;
                    // A chained stream can restart its timestamps at zero.
                    self.ticks_per_frame = None;
                    continue;
                }
                Err(e) => return Err(format!("Failed to read packet: {e}")),
            };
            if packet.track_id() != self.track_id {
                continue;
            }
            let decoded = match self.decoder.decode(&packet) {
                Ok(decoded) => decoded,
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(e) => return Err(format!("Failed to decode packet: {e}")),
            };
            self.channels = decoded.spec().channels.count();
            if self.channels == 0 || decoded.frames() == 0 {
                continue;
            }
            interleaved(&mut self.packet, decoded);
            self.offset = 0;
            return Ok(Some(packet.ts()));
        }
    }

    /// Seek in decoded frames. Beyond EOF the cursor stays at the true end.
    pub fn seek(&mut self, frame: usize, cancelled: impl Fn() -> bool) -> Result<(), String> {
        check_cancelled(&cancelled)?;
        // Always re-establish the cursor. A previous seek may have been
        // cancelled between moving the demuxer and decoding its first packet.
        if !self.seek_packet(frame, &cancelled)? {
            check_cancelled(&cancelled)?;
            let mut reopened = Self::reopen(&self.track)?;
            reopened.track = Arc::clone(&self.track);
            *self = reopened;
        }
        while self.ensure_packet(&cancelled)? && self.position < frame {
            let remaining = self.packet.as_ref().unwrap().len() - self.offset;
            let n = (frame - self.position).min(remaining / self.channels);
            self.offset += n * self.channels;
            self.position += n;
        }
        Ok(())
    }

    fn seek_packet(&mut self, frame: usize, cancelled: &impl Fn() -> bool) -> Result<bool, String> {
        let Some(ticks) = self.ticks_per_frame else {
            return Ok(false);
        };
        // Leave enough decoder history for the MP3 bit reservoir and lapped
        // transforms. The duration hint limits only the initial seek request.
        const PREROLL: usize = 8192;
        let hint = self.track.len();
        let anchor = if hint > 0 { frame.min(hint) } else { frame }.saturating_sub(PREROLL);
        let Some(ts) = (anchor as u64)
            .checked_mul(ticks)
            .and_then(|delta| self.start_ts.checked_add(delta))
        else {
            return Ok(false);
        };
        let target = SeekTo::TimeStamp {
            ts,
            track_id: self.track_id,
        };
        let Ok(seek) = self.format.seek(SeekMode::Accurate, target) else {
            return Ok(false);
        };
        self.decoder.reset();
        if let Some(packet) = self.packet.as_mut() {
            packet.clear();
        }
        self.offset = 0;
        self.eof = false;
        if seek.track_id != self.track_id || seek.actual_ts > ts {
            return Ok(false);
        }
        let Some(first) = self.refill(cancelled)? else {
            return Ok(false);
        };
        let Some(delta) = first.checked_sub(self.start_ts) else {
            return Ok(false);
        };
        // The first non-empty block can follow the seek timestamp after
        // an overlap packet. Its first sample must still precede our target.
        if delta / ticks > frame as u64 || delta % ticks != 0 {
            return Ok(false);
        }
        self.position = (delta / ticks) as usize;
        Ok(true)
    }
}
