//! One local PCM worker per hub. A track change invalidates both active and queued work.
use super::{offline_align, StreamingSnapshot, SyncedLyrics};
use crate::audio::decoder::{DecodedTrack, PcmReader, WaveThumbnail};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    mpsc::{self, SyncSender},
    Arc, Mutex, Weak,
};

pub(super) struct Job {
    pub epoch: u64,
    pub track: Weak<DecodedTrack>,
    pub lyrics: SyncedLyrics,
    // Online requests have already queued the waveform while waiting for the network.
    pub online: bool,
    #[cfg(feature = "onnx-align")]
    pub cache_key: Option<String>,
}

pub(super) fn worker(
    epoch: Arc<AtomicU64>,
    snapshot: Arc<Mutex<StreamingSnapshot>>,
) -> SyncSender<Job> {
    // Only background resolvers send here. One track can request a waveform
    // first and a separate alignment when online lyrics arrive.
    let (tx, rx) = mpsc::sync_channel::<Job>(2);
    std::thread::Builder::new()
        .name("arualis-local-analysis".into())
        .spawn(move || {
            for mut job in rx {
                let cancel = || job.epoch != epoch.load(Ordering::Relaxed);
                if cancel() {
                    continue;
                }
                let Some(track) = job.track.upgrade() else {
                    continue;
                };
                let publish = |wave: WaveThumbnail| {
                    let (quiet_window, fade_start) = wave.cover_cues(track.duration_sec());
                    let mut snap = snapshot.lock().unwrap_or_else(|e| e.into_inner());
                    if !cancel() {
                        if let Some(cues) = &mut snap.local_cues {
                            cues.quiet_window = quiet_window;
                            cues.fade_start = fade_start;
                        }
                    }
                };
                let result = offline_align::analyze_track(
                    &mut job.lyrics,
                    &track,
                    job.online,
                    &cancel,
                    (!job.online).then_some(&publish as &dyn Fn(WaveThumbnail)),
                );
                if cancel() {
                    continue;
                }
                let alignment = match result {
                    Ok(alignment) => alignment,
                    Err(err) => {
                        log::warn!("Local analysis for '{}' failed: {err}", track.title);
                        continue;
                    }
                };
                if job.lyrics.lines.is_empty() {
                    continue;
                }
                log::info!(
                    "Aligned '{}' (ONNX {}, offset {:+.2}s)",
                    track.title,
                    alignment.used_onnx,
                    alignment.shift
                );
                #[cfg(feature = "onnx-align")]
                if let Some(cache_key) = &job.cache_key {
                    if alignment.used_onnx {
                        super::onnx_align::save_cached_alignment(cache_key, &job.lyrics);
                    }
                }
                // Retain the scroll state when replacing the preliminary line timings.
                let mut snap = snapshot.lock().unwrap_or_else(|e| e.into_inner());
                if !cancel() {
                    snap.lyrics = Arc::new(job.lyrics);
                }
            }
        })
        .expect("spawn local audio analysis");
    tx
}

const BINS: usize = 256;

struct WaveBins {
    len: usize,
    bins: Vec<(f32, f32)>,
    sum_sq: f64,
    peak: f32,
}

impl WaveBins {
    fn new(len: usize) -> Self {
        Self {
            len,
            bins: Vec::with_capacity(BINS),
            sum_sq: 0.,
            peak: 0.,
        }
    }

    fn boundary(&self, i: usize) -> usize {
        // The container length may be an estimate. Avoid overflowing i * len.
        (self.len / BINS) * i + (self.len % BINS) * i / BINS
    }

    fn push(&mut self, offset: usize, chunk: &[[f32; 2]]) {
        while self.bins.len() < BINS {
            let start = self.boundary(self.bins.len());
            let end = self.boundary(self.bins.len() + 1).max(start + 1);
            if start >= offset + chunk.len() {
                break;
            }
            let part = &chunk[start.saturating_sub(offset)..(end - offset).min(chunk.len())];
            for &[l, r] in part {
                let m = 0.5 * (l + r);
                self.peak = self.peak.max(m.abs());
                self.sum_sq += f64::from(m) * f64::from(m);
            }
            if end > offset + chunk.len() {
                break;
            }
            let rms = (self.sum_sq / (end - start) as f64).sqrt() as f32;
            self.bins.push((rms.clamp(0., 1.), self.peak.clamp(0., 1.)));
            self.sum_sq = 0.;
            self.peak = 0.;
        }
    }
}

/// Decode once for all requested consumers. For missing or inaccurate container
/// lengths the first pass also measures duration, then only the waveform is rebuilt.
pub(super) fn scan(
    track: &DecodedTrack,
    cancel: &dyn Fn() -> bool,
    publish: Option<&dyn Fn(WaveThumbnail)>,
    mut consume: impl FnMut(usize, &[[f32; 2]]),
) -> Result<usize, String> {
    let mut reader = PcmReader::reopen(track)?;
    let mut pcm = vec![[0.; 2]; 8192];
    let mut expected = track.len();
    for pass in 0..2 {
        let mut wave = publish
            .filter(|_| expected != 0)
            .map(|_| WaveBins::new(expected));
        let mut total = 0;
        loop {
            if cancel() {
                return Err("Local analysis cancelled".into());
            }
            let count = reader.read(&mut pcm, cancel)?;
            let chunk = &pcm[..count];
            if pass == 0 {
                consume(total, chunk);
            }
            if let Some(w) = &mut wave {
                w.push(total, chunk);
            }
            total += count;
            if count < pcm.len() {
                break;
            }
        }
        if cancel() {
            return Err("Local analysis cancelled".into());
        }
        track.set_len(total);
        let Some(publish) = publish else {
            return Ok(total);
        };
        if total == 0 {
            return Err("No audio frames".into());
        }
        if let Some(wave) = wave.filter(|_| expected == total) {
            publish(WaveThumbnail { bins: wave.bins });
            return Ok(total);
        }
        if pass == 0 {
            expected = total;
            reader.seek(0, cancel)?;
        }
    }
    Err("Track length changed during analysis".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::test_pcm::Wav;
    use std::cell::{Cell, RefCell};

    #[test]
    fn every_wave_bin_matches_the_original_including_short_tracks() {
        for len in [1, 13, 255, 256, 257, 65_537] {
            let pcm: Vec<_> = (0..len)
                .map(|i| [(i % 71) as f32 / 37., (i % 13) as f32 / 53.])
                .collect();
            let expected = WaveThumbnail::from_stereo(&pcm, BINS);
            for size in [1, 83, 8192] {
                let mut wave = WaveBins::new(len);
                for (i, chunk) in pcm.chunks(size).enumerate() {
                    wave.push(i * size, chunk);
                }
                assert_eq!(wave.bins, expected.bins);
            }
        }
    }

    #[test]
    fn inaccurate_durations_rebuild_only_the_waveform() {
        let n = 24_719;
        let wav = Wav::new(44_100, n as u32);
        let track = PcmReader::open(&wav.path).unwrap().track;
        let expected: Vec<_> = (0..n).map(Wav::sample).collect();
        for estimate in [n, 0, n - 977, usize::MAX] {
            track.set_len(estimate);
            let mut consumed = 0;
            let wave = RefCell::new(None);
            let total = scan(
                &track,
                &|| false,
                Some(&|bins| *wave.borrow_mut() = Some(bins)),
                |offset, chunk| {
                    assert_eq!(offset, consumed);
                    consumed += chunk.len();
                    assert_eq!(chunk, &expected[offset..consumed]);
                },
            )
            .unwrap();
            assert_eq!(total, n);
            assert_eq!(track.len(), n);
            assert_eq!(consumed, n);
            assert_eq!(
                wave.into_inner().unwrap().bins,
                WaveThumbnail::from_stereo(&expected, BINS).bins
            );
        }
    }

    #[test]
    fn file_alignment_preserves_supplied_word_times_and_publishes_one_waveform() {
        let wav = Wav::new(44_100, 95_551);
        let track = PcmReader::open(&wav.path).unwrap().track;
        let mut lyrics = crate::streaming::lyrics::parse_ttml(
            r#"<p begin="0s" end="1s">你好</p><p begin="1s" end="2s"><span begin="1.3s" end="1.7s">青</span></p>"#,
        );
        assert!(lyrics.lines[0].words.is_empty());
        let published = Cell::new(0);
        let alignment = offline_align::analyze_track(
            &mut lyrics,
            &track,
            false,
            &|| false,
            Some(&|wave| {
                assert_eq!(wave.bins.len(), BINS);
                published.set(published.get() + 1);
            }),
        )
        .unwrap();
        assert_eq!(alignment.shift, 0.);
        assert_eq!(published.get(), 1);
        assert!(!lyrics.lines[0].words.is_empty());
        assert_eq!(lyrics.lines[1].words[0].start_sec, 1.3);
        assert_eq!(lyrics.lines[1].words[0].end_sec, 1.7);
    }

    #[test]
    fn cancelled_scan_does_not_publish_or_update_length() {
        let wav = Wav::new(48_000, 30_001);
        let track = PcmReader::open(&wav.path).unwrap().track;
        track.set_len(0);
        let stale = Cell::new(false);
        let result = scan(
            &track,
            &|| stale.get(),
            Some(&|_| panic!("published a stale waveform")),
            |_, _| stale.set(true),
        );
        assert!(stale.get());
        assert!(result.is_err());
        assert_eq!(track.len(), 0);
    }
}
