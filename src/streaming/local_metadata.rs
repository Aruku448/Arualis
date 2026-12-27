//! File lookups never queue behind HTTP. Each worker has a single pending
//! request, so skipping tracks replaces work instead of spawning more threads.
use std::sync::{
    atomic::{AtomicU64, Ordering},
    mpsc::{self, SyncSender},
    Arc, Mutex, Weak,
};

use super::{
    color_extract, detective, find_sidecar_cover, lite, load_sidecar_lyrics, local_analysis,
    lyrics, CoverAtmosphere, DecodedTrack, StreamingSnapshot, SyncedLyrics,
};

struct Latest<T> {
    pending: Arc<Mutex<Option<T>>>,
    wake: SyncSender<()>,
}

impl<T: Send + 'static> Latest<T> {
    fn new(name: &str, run: impl Fn(T) + Send + 'static) -> Self {
        let pending = Arc::new(Mutex::new(None));
        let slot = pending.clone();
        let (wake, rx) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                while rx.recv().is_ok() {
                    // Release the slot before doing any file or network IO.
                    let next = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
                    if let Some(request) = next {
                        run(request);
                    }
                }
            })
            .expect("spawn metadata worker");
        Self { pending, wake }
    }

    fn submit(&self, request: T) {
        *self.pending.lock().unwrap_or_else(|e| e.into_inner()) = Some(request);
        // A full channel already contains a wakeup for the latest value.
        let _ = self.wake.try_send(());
    }
}

// One side of a provider race may still be busy when the next track arrives.
// Check the generation again when the pending request actually starts.
fn provider(name: &str, epoch: Arc<AtomicU64>) -> Latest<(u64, lyrics::ProviderTask)> {
    Latest::new(name, move |(id, task): (u64, lyrics::ProviderTask)| {
        if id == epoch.load(Ordering::Relaxed) {
            task();
        }
    })
}

struct Shared {
    epoch: Arc<AtomicU64>,
    snapshot: Arc<Mutex<StreamingSnapshot>>,
    analysis: SyncSender<local_analysis::Job>,
}

#[derive(Clone)]
struct Request {
    shared: Arc<Shared>,
    epoch: u64,
    track: Weak<DecodedTrack>,
    clues: Arc<detective::TrackClues>,
    duration: f64,
}

pub(super) struct Workers {
    shared: Arc<Shared>,
    covers: Latest<Request>,
    lyrics: Latest<Request>,
}

impl Workers {
    pub fn new(epoch: Arc<AtomicU64>, snapshot: Arc<Mutex<StreamingSnapshot>>) -> Self {
        let analysis = local_analysis::worker(epoch.clone(), snapshot.clone());
        let shared = Arc::new(Shared {
            epoch,
            snapshot,
            analysis,
        });
        let online_covers = Latest::new("online-cover", |r: Request| {
            if r.current() {
                if let Ok(cover) =
                    color_extract::fetch_online_cover_with_clues(&r.clues, r.duration)
                {
                    r.publish_cover(cover);
                }
            }
        });
        let global = provider("lyrics-global", shared.epoch.clone());
        let verbatim = provider("lyrics-verbatim", shared.epoch.clone());
        let online_lyrics = Latest::new("online-lyrics", move |r: Request| {
            if r.current() {
                let lyrics = lyrics::fetch_with_providers(
                    &r.clues,
                    r.duration,
                    "",
                    |task| global.submit((r.epoch, task)),
                    |task| verbatim.submit((r.epoch, task)),
                );
                if !lyrics.lines.is_empty() {
                    r.publish_lyrics(lyrics, true);
                }
            }
        });
        let covers = Latest::new("local-cover", move |r: Request| {
            r.read_cover(&online_covers)
        });
        let lyrics = Latest::new("local-lyrics", move |r: Request| {
            r.read_lyrics(&online_lyrics)
        });
        Self {
            shared,
            covers,
            lyrics,
        }
    }

    pub fn resolve(&self, epoch: u64, track: &Arc<DecodedTrack>, clues: detective::TrackClues) {
        let request = Request {
            shared: self.shared.clone(),
            epoch,
            track: Arc::downgrade(track),
            clues: Arc::new(clues),
            duration: track.duration_sec(),
        };
        self.covers.submit(request.clone());
        self.lyrics.submit(request);
    }
}

impl Request {
    fn current(&self) -> bool {
        self.shared.epoch.load(Ordering::Relaxed) == self.epoch
    }

    fn update(&self, apply: impl FnOnce(&mut StreamingSnapshot)) {
        let mut snapshot = self
            .shared
            .snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.current() {
            apply(&mut snapshot);
        }
    }

    fn read_cover(self, online: &Latest<Self>) {
        if !self.current() {
            return;
        }
        let Some(track) = self.track.upgrade() else {
            return;
        };
        let cover = track
            .embedded_cover
            .as_deref()
            .and_then(|b| color_extract::extract_atmosphere_from_bytes(b).ok())
            .or_else(|| {
                let path = find_sidecar_cover(track.source_path.as_deref()?)?;
                let bytes = std::fs::read(path).ok()?;
                color_extract::extract_atmosphere_from_bytes(&bytes).ok()
            });
        if !self.current() {
            return;
        }
        if let Some(cover) = cover {
            detective::store_cached_cover(&self.clues, &cover);
            self.publish_cover(cover);
        } else if let Some(cover) = detective::lookup_cached_cover(&self.clues) {
            self.publish_cover(cover);
        } else {
            online.submit(self);
        }
    }

    fn publish_cover(&self, cover: CoverAtmosphere) {
        self.update(|s| {
            s.atmosphere = cover;
            s.atmosphere_version += 1;
        });
    }

    fn read_lyrics(self, online: &Latest<Self>) {
        if !self.current() {
            return;
        }
        let Some(track) = self.track.upgrade() else {
            return;
        };
        let mut lyrics = track
            .source_path
            .as_deref()
            .and_then(load_sidecar_lyrics)
            .unwrap_or_default();
        if lyrics.lines.is_empty() {
            if let Some(raw) = &track.embedded_lyrics {
                lyrics = lyrics::parse_lrc(raw);
            }
        }
        drop(track);
        if lyrics.lines.is_empty() {
            self.waveform();
            online.submit(self);
        } else {
            self.publish_lyrics(lyrics, false);
        }
    }

    fn waveform(&self) {
        if self.current() {
            let _ = self.shared.analysis.send(local_analysis::Job {
                epoch: self.epoch,
                track: self.track.clone(),
                lyrics: SyncedLyrics::default(),
                online: false,
                #[cfg(feature = "onnx-align")]
                cache_key: None,
            });
        }
    }

    fn publish_lyrics(&self, mut lyrics: SyncedLyrics, online: bool) {
        if !self.current() {
            return;
        }
        let Some(track) = self.track.upgrade() else {
            return;
        };
        lyrics.lite.artist = lite::artist(&track.artist);
        // Publish line timings before looking up cached or inferred word times.
        let lyrics = Arc::new(lyrics);
        let instrumental = lyrics.is_instrumental_notice();
        self.update(|s| {
            if let Some(cues) = &mut s.local_cues {
                cues.instrumental |= instrumental;
            }
            s.lyrics = lyrics.clone();
        });

        let live_only = std::env::var_os("ARUALIS_LIVE_LYRICS").is_some_and(|v| v == "1");
        let needs_words = lyrics.lines.iter().any(|l| l.words.is_empty());
        if live_only || (!online && !needs_words && lyrics.lite.shifts.is_empty()) {
            if !online {
                self.waveform();
            }
            return;
        }

        #[cfg(feature = "onnx-align")]
        let cache_key = super::local_alignment_key(&track, &lyrics, online);
        #[cfg(feature = "onnx-align")]
        if let Some(cached) = super::onnx_align::load_cached_alignment(&cache_key) {
            self.update(|s| s.lyrics = Arc::new(cached));
            if !online {
                self.waveform();
            }
            return;
        }
        if self.current() {
            let _ = self.shared.analysis.send(local_analysis::Job {
                epoch: self.epoch,
                track: self.track.clone(),
                lyrics: Arc::unwrap_or_clone(lyrics),
                online,
                #[cfg(feature = "onnx-align")]
                cache_key: Some(cache_key),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn queued_provider_is_invalidated_when_a_local_track_replaces_it() {
        let epoch = Arc::new(AtomicU64::new(1));
        let worker = provider("test-provider", epoch.clone());
        let (send, events) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let first = send.clone();
        worker.submit((
            1,
            Box::new(move || {
                first.send(1).unwrap();
                blocked.recv().unwrap();
            }),
        ));
        assert_eq!(events.recv_timeout(Duration::from_secs(2)), Ok(1));

        worker.submit((1, Box::new(move || send.send(2).unwrap())));
        epoch.store(2, Ordering::Relaxed);
        release.send(()).unwrap();
        assert_eq!(
            events.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
    }

    #[test]
    fn slow_worker_runs_only_the_current_and_latest_requests() {
        let (start, started) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let worker = Latest::new("test-coalescing", move |i| {
            start.send(i).unwrap();
            if i == 0 {
                blocked.recv().unwrap();
            }
        });
        worker.submit(0);
        assert_eq!(started.recv_timeout(Duration::from_secs(2)), Ok(0));
        for i in 1..=10_000 {
            worker.submit(i);
        }
        release.send(()).unwrap();
        assert_eq!(started.recv_timeout(Duration::from_secs(2)), Ok(10_000));
        drop(worker);
        assert_eq!(
            started.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
    }
}
