//! One decoder writes complete source-rate blocks. The callback copies one
//! block at a time to private storage and never waits for a file or a lock.
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use super::decoder::{DecodedTrack, PcmReader};

const FRAMES: usize = 8192;
type Frame = [f32; 2];

pub(super) struct Block {
    frames: Box<[Frame]>,
    start: usize,
    len: usize,
}

impl Block {
    pub fn new() -> Self {
        Self {
            frames: vec![[0.; 2]; FRAMES].into_boxed_slice(),
            start: 0,
            len: 0,
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn get(&self, position: usize) -> Option<Frame> {
        let offset = position.wrapping_sub(self.start);
        if offset < self.len {
            Some(self.frames[offset])
        } else {
            None
        }
    }
}

#[derive(Debug, PartialEq)]
pub(super) enum Read {
    Ready,
    Pending,
    End(usize),
}

pub(super) struct BufferedTrack {
    pub info: Arc<DecodedTrack>,
    prefix: usize,
    slots: Vec<Mutex<Block>>,
    requested: AtomicUsize,
    end: AtomicUsize,
    stopped: AtomicBool,
    worker: thread::Thread,
}

impl BufferedTrack {
    fn new(info: Arc<DecodedTrack>) -> Self {
        // Pin the first ~125 ms for repeat. Target a second of read-ahead,
        // capped at 40 × 64 KiB in total even for high-rate sources.
        let rate = info.sample_rate as usize;
        let prefix = rate.div_ceil(8 * FRAMES).clamp(1, 8);
        let ahead = rate.div_ceil(FRAMES).clamp(4, 32);
        Self {
            info,
            prefix,
            slots: (0..prefix + ahead)
                .map(|_| Mutex::new(Block::new()))
                .collect(),
            requested: AtomicUsize::new(0),
            end: AtomicUsize::new(usize::MAX),
            stopped: AtomicBool::new(false),
            worker: thread::current(),
        }
    }

    fn slot(&self, page: usize) -> &Mutex<Block> {
        let index = if page < self.prefix {
            page
        } else {
            self.prefix + (page - self.prefix) % (self.slots.len() - self.prefix)
        };
        &self.slots[index]
    }

    pub fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        self.worker.unpark();
    }

    pub fn request(&self, position: usize) {
        let page = position / FRAMES;
        if self.requested.swap(page, Ordering::AcqRel) != page {
            self.worker.unpark();
        }
    }

    /// Container duration is only a hint. Only a short read establishes EOF.
    pub fn end(&self) -> Option<usize> {
        let end = self.end.load(Ordering::Acquire);
        (end != usize::MAX).then_some(end)
    }

    pub fn fetch(&self, position: usize, dst: &mut Block) -> Read {
        if let Some(end) = self.end().filter(|&end| position >= end) {
            return Read::End(end);
        }
        self.request(position);
        let page = position / FRAMES;
        let Ok(src) = self.slot(page).try_lock() else {
            return Read::Pending;
        };
        if position.wrapping_sub(src.start) >= src.len {
            return Read::Pending;
        }
        dst.frames[..src.len].copy_from_slice(&src.frames[..src.len]);
        dst.start = src.start;
        dst.len = src.len;
        Read::Ready
    }

    fn publish(&self, page: usize, block: &mut Block, len: usize) {
        let start = page * FRAMES;
        if len < FRAMES {
            // Seeking beyond EOF can return zero frames at a position greater
            // than the actual length discovered by the reader.
            let end = if len == 0 {
                self.info.len().min(start)
            } else {
                start + len
            };
            self.end.store(end, Ordering::Release);
        }
        if len > 0 {
            block.start = start;
            block.len = len;
            let mut slot = self.slot(page).lock().unwrap_or_else(|e| e.into_inner());
            std::mem::swap(&mut *slot, block);
        }
    }

    #[cfg(test)]
    pub(super) fn fixture(info: DecodedTrack, samples: &[Frame]) -> Arc<Self> {
        info.set_len(samples.len());
        let stream = Arc::new(Self::new(Arc::new(info)));
        assert!(samples.len() <= stream.slots.len() * FRAMES);
        let mut block = Block::new();
        for (page, chunk) in samples.chunks(FRAMES).enumerate() {
            block.frames[..chunk.len()].copy_from_slice(chunk);
            stream.publish(page, &mut block, chunk.len());
        }
        stream.end.store(samples.len(), Ordering::Release);
        stream
    }
}

/// All file access and storage allocation belongs to the producer.
pub(super) struct Prefetch {
    pub track: Arc<BufferedTrack>,
    reader: PcmReader,
    scratch: Block,
    next_page: Option<usize>,
}

impl Prefetch {
    pub fn prime(mut reader: PcmReader, cancelled: impl Fn() -> bool) -> Result<Self, String> {
        let track = Arc::new(BufferedTrack::new(reader.track.clone()));
        let mut scratch = Block::new();
        for page in 0..track.prefix {
            let n = reader.read(&mut scratch.frames, &cancelled)?;
            if page == 0 && n == 0 {
                return Err("Decoded 0 audio samples".to_owned());
            }
            track.publish(page, &mut scratch, n);
            if n < FRAMES {
                break;
            }
        }
        Ok(Self {
            next_page: Some(track.prefix),
            reader,
            track,
            scratch,
        })
    }

    pub fn run(mut self) -> Result<(), String> {
        let track = &self.track;
        let ahead = track.slots.len() - track.prefix;
        // Track residency privately so scanning the window never contends
        // with a callback fetching an already published block.
        let mut resident = vec![None; ahead];
        let ring_index = |page: usize| (page - track.prefix) % ahead;
        while !track.stopped.load(Ordering::Acquire) {
            let anchor = track.requested.load(Ordering::Acquire).max(track.prefix);
            let limit = track.end.load(Ordering::Acquire).div_ceil(FRAMES);
            let missing = (anchor..limit.min(anchor + ahead))
                .find(|&page| resident[ring_index(page)] != Some(page));
            let Some(page) = missing else {
                // A short file can remain fully resident, even after we close it.
                if limit <= track.slots.len()
                    && (track.prefix..limit).all(|p| resident[ring_index(p)] == Some(p))
                {
                    return Ok(());
                }
                // An unpark racing this call leaves a token for the next park.
                thread::park();
                continue;
            };
            // Latch cancellation. A scrub can move away and back to the
            // same page between two packet reads.
            let interrupted = Cell::new(false);
            let obsolete = || {
                let current = track.requested.load(Ordering::Acquire).max(track.prefix);
                if track.stopped.load(Ordering::Acquire)
                    || !(current..current + ahead).contains(&page)
                {
                    interrupted.set(true);
                }
                interrupted.get()
            };
            let result = (|| {
                if self.next_page != Some(page) {
                    self.reader.seek(page * FRAMES, obsolete)?;
                }
                self.reader.read(&mut self.scratch.frames, obsolete)
            })();
            match result {
                Ok(n) => {
                    track.publish(page, &mut self.scratch, n);
                    if n > 0 {
                        resident[ring_index(page)] = Some(page);
                    }
                    self.next_page = Some(page + 1);
                }
                Err(_) if interrupted.get() => self.next_page = None,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seek_during_a_callback_cannot_evict_its_remaining_source() {
        use crate::audio::{AudioCallbackProcessor, AudioEngine};
        let audio = AudioEngine::new();
        let track = Arc::new(BufferedTrack::new(Arc::new(DecodedTrack {
            sample_rate: 48_000,
            ..Default::default()
        })));
        {
            let mut ctrl = audio.lock_control();
            ctrl.active_track = Some(track.clone());
            ctrl.playing = true;
        }
        let mut cb =
            AudioCallbackProcessor::new(48_000, audio.bridge.clone(), audio.control.clone());
        cb.sync_control();
        audio.seek_to_sample(80 * FRAMES);
        audio.seek_to_sample(30 * FRAMES);
        assert_eq!(track.requested.load(Ordering::Acquire), 0);
        cb.finish_read();
        assert_eq!(track.requested.load(Ordering::Acquire), 30);
        audio.seek_to_sample(12 * FRAMES);
        assert_eq!(track.requested.load(Ordering::Acquire), 12);
    }

    #[test]
    fn cache_capacity_is_independent_of_duration() {
        for (rate, slots) in [(48_000, 7), (384_000, 38), (768_000, 40)] {
            for len in [0, 1, 1_800 * rate as usize, usize::MAX] {
                let info = Arc::new(DecodedTrack {
                    sample_rate: rate,
                    ..Default::default()
                });
                info.set_len(len);
                let stream = BufferedTrack::new(info);
                assert_eq!(stream.slots.len(), slots);
                assert_eq!(stream.end(), None);
                assert_eq!(
                    std::mem::size_of_val(&*stream.slots[0].lock().unwrap().frames),
                    65_536
                );
            }
        }
    }

    #[test]
    fn stalled_reader_holds_source_time_until_pcm_is_ready() {
        use crate::audio::{test_pcm::Wav, AudioCallbackProcessor, AudioEngine};
        let file = Wav::new(48_000, 100_000);
        let reader = PcmReader::open(&file.path).unwrap();
        let prefetch = Prefetch::prime(reader, || false).unwrap();
        // An underestimated duration must not truncate the source clock.
        prefetch.track.info.set_len(FRAMES / 2);
        let audio = AudioEngine::new();
        let mut cb =
            AudioCallbackProcessor::new(48_000, audio.bridge.clone(), audio.control.clone());
        {
            let mut ctrl = audio.lock_control();
            ctrl.active_track = Some(prefetch.track.clone());
            ctrl.playing = true;
            ctrl.volume = 1.;
        }
        // Do not run the producer yet. Once the primed prefix ends, a lack
        // of input must not look like EOF, or shift the lyric clock.
        let mut output = vec![1f32; 2 * (FRAMES + 27)];
        cb.fill(&mut output, 2);
        assert_eq!(
            &output[2 * FRAMES - 2..2 * FRAMES],
            &Wav::sample(FRAMES - 1)
        );
        assert!(output[2 * FRAMES..].iter().all(|x| *x == 0.));
        assert!(audio.lock_control().playing);
        let future = std::time::Instant::now() + std::time::Duration::from_secs(1);
        assert_eq!(
            audio.snapshot(future).position,
            Some(FRAMES as f64 / 48_000.)
        );
        audio.seek_to_sample(1);
        cb.fill(&mut output[..2], 2);
        assert_eq!(&output[..2], &Wav::sample(1));
    }

    #[test]
    fn a_distant_seek_cannot_replay_a_recycled_slot() {
        let info = Arc::new(DecodedTrack {
            sample_rate: 384_000,
            ..Default::default()
        });
        let stream = BufferedTrack::new(info);
        let mut block = Block::new();
        let page = stream.prefix;
        let distant = page + stream.slots.len() - stream.prefix;
        block.frames[0] = [0.75, -0.75];
        stream.publish(page, &mut block, FRAMES);
        let mut dst = Block::new();
        assert_eq!(stream.fetch(page * FRAMES, &mut dst), Read::Ready);
        assert_eq!(dst.get(page * FRAMES), Some([0.75, -0.75]));
        assert_eq!(stream.fetch(distant * FRAMES, &mut dst), Read::Pending);
        block.frames[0] = [-0.5; 2];
        stream.publish(distant, &mut block, 11);
        assert_eq!(stream.fetch(distant * FRAMES, &mut dst), Read::Ready);
        assert_eq!(dst.get(distant * FRAMES), Some([-0.5; 2]));
        assert_eq!(
            stream.fetch(distant * FRAMES + 11, &mut dst),
            Read::End(distant * FRAMES + 11)
        );
        assert_eq!(stream.fetch(page * FRAMES, &mut dst), Read::Pending);
    }
}
