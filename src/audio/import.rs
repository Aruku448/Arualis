//! One metadata reader per player. A blocked filesystem never holds the audio lock.
use std::cell::Cell;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    mpsc, Arc,
};

use super::{decoder::probe_track_meta, AudioEngine, TrackEntry};

struct Request {
    id: u64,
    epoch: u64,
    paths: Vec<PathBuf>,
}

#[derive(Default)]
struct Batch {
    id: u64,
    epoch: u64,
    entries: Vec<(TrackEntry, String)>,
    first_error: Option<String>,
    done: bool,
}

pub(super) struct Imports {
    requests: mpsc::Sender<Request>,
    batches: mpsc::Receiver<Batch>,
    epoch: Arc<AtomicU64>,
    last_id: Cell<u64>,
    autoplay: Cell<Option<u64>>,
    pending: Cell<usize>,
}

impl Imports {
    pub(super) fn new() -> Self {
        let (requests, rx) = mpsc::channel::<Request>();
        let (tx, batches) = mpsc::sync_channel(4);
        let epoch = Arc::new(AtomicU64::new(0));
        let cancel = epoch.clone();
        std::thread::Builder::new()
            .name("arualis-import".into())
            .spawn(move || {
                for request in rx {
                    let mut batch = Batch::default();
                    let mut first = true;
                    for path in request.paths {
                        if cancel.load(Ordering::Relaxed) != request.epoch {
                            break;
                        }
                        match probe_track_meta(&path) {
                            Ok(entry) => {
                                let label = format!(
                                    "{}  ({:.1} kHz)",
                                    entry.title,
                                    entry.sample_rate as f32 / 1000.
                                );
                                batch.entries.push((entry, label));
                            }
                            Err(e) => {
                                batch.first_error.get_or_insert(e);
                            }
                        }
                        // Start the first song promptly, then expose the rest in small batches.
                        if (first && !batch.entries.is_empty()) || batch.entries.len() >= 128 {
                            first = false;
                            let entries = std::mem::take(&mut batch.entries);
                            if tx
                                .send(Batch {
                                    id: request.id,
                                    epoch: request.epoch,
                                    entries,
                                    ..Default::default()
                                })
                                .is_err()
                            {
                                return;
                            }
                        }
                    }
                    batch.id = request.id;
                    batch.epoch = request.epoch;
                    batch.done = true;
                    if tx.send(batch).is_err() {
                        break;
                    }
                }
            })
            .expect("spawn metadata reader");
        Self {
            requests,
            batches,
            epoch,
            last_id: Cell::new(0),
            autoplay: Cell::new(None),
            pending: Cell::new(0),
        }
    }

    pub(super) fn cancel_autoplay(&self) {
        self.autoplay.set(None);
    }

    pub(super) fn clear(&self) {
        self.epoch.fetch_add(1, Ordering::Relaxed);
        self.cancel_autoplay();
        self.pending.set(0);
    }
}

impl Drop for Imports {
    fn drop(&mut self) {
        self.clear();
    }
}

impl AudioEngine {
    pub fn enqueue_files(&self, paths: Vec<PathBuf>) {
        if paths.is_empty() {
            return;
        }
        let queue = &self.imports;
        let id = queue.last_id.get().wrapping_add(1);
        queue.last_id.set(id);
        let request = Request {
            id,
            epoch: queue.epoch.load(Ordering::Relaxed),
            paths,
        };
        if queue.requests.send(request).is_ok() {
            queue.autoplay.set(Some(id));
            queue.pending.set(queue.pending.get() + 1);
        } else {
            self.lock_control().last_decode_error = Some("导入线程已退出".into());
        }
    }

    pub fn importing(&self) -> bool {
        self.imports.pending.get() > 0
    }

    pub fn poll_imports(&self) -> Option<String> {
        let queue = &self.imports;
        let batch = queue.batches.try_recv().ok()?;
        if batch.epoch != queue.epoch.load(Ordering::Relaxed) {
            return None;
        }
        let mut ctrl = self.lock_control();
        let mut first = None;
        for (entry, label) in batch.entries {
            let index = if let Some(&index) = ctrl.path_index.get(&entry.path) {
                index
            } else {
                let index = ctrl.playlist.len();
                ctrl.path_index.insert(entry.path.clone(), index);
                Arc::make_mut(&mut ctrl.titles).push(label);
                ctrl.playlist.push(entry);
                index
            };
            first.get_or_insert(index);
        }
        let count = ctrl.playlist.len();
        drop(ctrl);
        if queue.autoplay.get() == Some(batch.id) {
            if let Some(index) = first {
                self.select_track(index);
            }
        }
        if !batch.done {
            return None;
        }
        queue.pending.set(queue.pending.get().saturating_sub(1));
        Some(match batch.first_error {
            Some(e) => format!("队列共 {count} 首，部分文件无法导入 · {e}"),
            None => format!("本地队列共 {count} 首"),
        })
    }
}

#[cfg(all(test, not(target_os = "android")))]
mod tests {
    use super::*;
    #[test]
    fn losing_device_does_not_discard_a_new_import() {
        let audio = AudioEngine::new();
        let file = super::super::test_pcm::Wav::new(48_000, 2000);
        audio.enqueue_files(vec![file.path.clone()]);
        audio
            .stream_failed
            .store(true, std::sync::atomic::Ordering::Release);
        assert!(audio.poll_auto_advance().is_none());
        assert!(audio.imports.autoplay.get().is_some());
    }
}
