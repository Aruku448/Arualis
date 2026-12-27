use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use super::buffer::{BufferedTrack, Prefetch};
use super::{decoder::PcmReader, AudioEngine, LoopMode, Resampler, SharedAudioControl};

pub(super) struct DecodeJob {
    generation: u64,
    path: PathBuf,
    rate: u32,
}

pub(super) fn decoder_thread(control: &Arc<Mutex<SharedAudioControl>>) -> mpsc::Sender<DecodeJob> {
    let (tx, rx) = mpsc::channel::<DecodeJob>();
    let owner = Arc::downgrade(control);
    std::thread::Builder::new()
        .name("arualis-decode".into())
        .spawn(move || {
            while let Ok(first) = rx.recv() {
                // Only the latest selection should open a file.
                let job = rx.try_iter().last().unwrap_or(first);
                let cancelled = || {
                    owner.upgrade().is_none_or(|owner| {
                        owner
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .decode_generation
                            != job.generation
                    })
                };
                if cancelled() {
                    continue;
                }
                let result = PcmReader::open(&job.path)
                    .and_then(|reader| Prefetch::prime(reader, cancelled));
                let converter = result
                    .as_ref()
                    .ok()
                    .map(|worker| Resampler::new(worker.track.info.sample_rate, job.rate));
                let worker = {
                    let Some(owner) = owner.upgrade() else { break };
                    let mut ctrl = owner.lock().unwrap_or_else(|e| e.into_inner());
                    if ctrl.decode_generation != job.generation || !ctrl.loading_track {
                        continue;
                    }
                    let worker = match result {
                        Ok(worker) => worker,
                        Err(err) => {
                            ctrl.complete_decode(job.generation, Err(err));
                            continue;
                        }
                    };
                    ctrl.complete_decode(job.generation, Ok(worker.track.clone()));
                    ctrl.prepared = converter;
                    worker
                };
                // Never hold the control lock during file reads or while parked.
                if let Err(err) = worker.run() {
                    let Some(owner) = owner.upgrade() else { break };
                    let mut ctrl = owner.lock().unwrap_or_else(|e| e.into_inner());
                    if ctrl.decode_generation == job.generation {
                        ctrl.replace_track(None);
                        ctrl.pending_auto_advance = None;
                        ctrl.last_decode_error = Some(err);
                    }
                }
            }
        })
        .expect("spawn audio decoder");
    tx
}

impl AudioEngine {
    /// Start the file reader on the worker after negotiating the output rate.
    pub fn select_track(&self, idx: usize) {
        self.imports.cancel_autoplay();
        let (generation, path) = {
            let mut ctrl = self.lock_control();
            let Some(entry) = ctrl.playlist.get(idx) else {
                return;
            };
            let path = entry.path.clone();
            ctrl.start_selection(idx);
            // While disconnected, coalesce clicks into the same slot used by
            // EOF. Only open the winning file once we know the output rate.
            #[cfg(not(target_os = "android"))]
            if ctrl.recovery.is_some() {
                ctrl.loading_track = false;
                ctrl.pending_auto_advance = Some(idx);
                return;
            }
            (ctrl.decode_generation, path)
        };
        let rate = match self.ensure_output_stream() {
            Ok(rate) => rate,
            Err(e) => return self.output_error(e),
        };
        let job = DecodeJob {
            generation,
            path,
            rate,
        };
        if self.decode_tx.send(job).is_err() {
            self.output_error("后台解码线程已退出".into());
        }
    }

    pub fn switch_track(&self, delta: i32) {
        let next = self.lock_control().relative_index(delta);
        if let Some(index) = next {
            self.select_track(index);
        }
    }

    pub fn seek_to_sample(&self, sample: usize) {
        let mut ctrl = self.lock_control();
        if let Some(track) = &ctrl.active_track {
            let target = match track.info.len() {
                0 => sample,
                n => sample.min(n),
            };
            ctrl.pending_auto_advance = None;
            ctrl.seek(target);
        }
    }

    /// Poll auto-advance requests raised by the audio callback thread and surface decode errors.
    pub fn poll_auto_advance(&self) -> Option<String> {
        if self
            .stream_failed
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            #[cfg(target_os = "android")]
            self.output_error("设备断开，请重新播放".into());
            #[cfg(not(target_os = "android"))]
            self.disconnect_output();
        }
        let (waiting, next_idx, err, retired) = {
            let mut ctrl = self.lock_control();
            // Do not consume a transition at EOF until the replacement stream
            // is ready. A pause or a manual selection can still supersede it.
            let waiting = ctrl.awaiting_output();
            let next = if waiting {
                None
            } else {
                ctrl.pending_auto_advance.take()
            };
            (
                waiting,
                next,
                ctrl.last_decode_error.take(),
                (ctrl.retired_track.take(), ctrl.retired_converter.take()),
            )
        };
        drop(retired);
        if err.is_some() {
            self.suspend_output();
        } else if let Some(idx) = next_idx {
            self.select_track(idx);
        } else if waiting {
            #[cfg(not(target_os = "android"))]
            return self.retry_output(Instant::now());
        }
        err
    }

    /// Clear all queued local tracks and free active PCM memory.
    pub fn clear_playlist(&self) {
        let mut ctrl = self.lock_control();
        self.imports.clear();
        ctrl.playlist.clear();
        ctrl.titles = Arc::default();
        ctrl.path_index.clear();
        ctrl.start_selection(0);
        drop(ctrl);
        self.suspend_output();
    }
}

impl SharedAudioControl {
    pub fn pending_advance(&self) -> bool {
        self.pending_auto_advance.is_some()
    }

    fn relative_index(&self, delta: i32) -> Option<usize> {
        let len = self.playlist.len() as i64;
        (len > 0).then(|| (self.current_track as i64 + i64::from(delta)).rem_euclid(len) as usize)
    }

    pub(super) fn seek(&mut self, sample: usize) {
        self.suspended_filter = None;
        self.playhead_sample = sample;
        self.playhead_updated_at = Instant::now();
        self.pending_seek = Some(sample);
        self.buffering = self.active_track.is_some();
        if !self.reading {
            if let Some(track) = &self.active_track {
                track.request(sample);
            }
        }
    }

    // Selection and completion both hold the same control lock. Even errors from a
    // superseded worker must never clear the current selection's loading flag.
    fn start_selection(&mut self, idx: usize) {
        if let Some(track) = &self.active_track {
            track.stop();
        }
        self.decode_generation = self.decode_generation.wrapping_add(1);
        self.last_decode_error = None;
        self.play_after_load = true;
        self.prepared = None;
        self.retired_track = None;
        self.retired_converter = None;
        self.pending_auto_advance = None;
        self.current_track = idx;
        self.loading_track = !self.playlist.is_empty();
        self.replace_track(None);
    }

    fn replace_track(&mut self, track: Option<Arc<BufferedTrack>>) {
        self.playing = track.is_some() && self.play_after_load && !self.awaiting_output();
        self.active_track = track;
        self.seek(0);
        self.track_changed = true;
    }

    fn complete_decode(&mut self, generation: u64, result: Result<Arc<BufferedTrack>, String>) {
        if self.decode_generation != generation || !self.loading_track {
            return;
        }
        self.loading_track = false;
        match result {
            Ok(track) => self.replace_track(Some(track)),
            Err(error) => {
                self.playing = false;
                self.last_decode_error = Some(error);
            }
        }
    }

    pub(super) fn repeats_current(&self) -> bool {
        let len = self.playlist.len();
        len > 0
            && (self.loop_mode == LoopMode::One || (len == 1 && self.loop_mode == LoopMode::All))
    }

    pub(super) fn finish_track(&mut self) {
        let len = self.playlist.len();
        if self.repeats_current() {
            self.playhead_sample = 0;
        } else {
            self.playing = false;
            self.pending_auto_advance = match self.loop_mode {
                LoopMode::All => self.relative_index(1),
                LoopMode::Off if self.current_track + 1 < len => Some(self.current_track + 1),
                _ => None,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::decoder::{DecodedTrack, TrackEntry};

    fn queue(len: usize) -> SharedAudioControl {
        let playlist = (0..len)
            .map(|i| TrackEntry {
                path: format!("{i}.wav").into(),
                title: i.to_string(),
                artist: String::new(),
                sample_rate: 48000,
            })
            .collect();
        SharedAudioControl {
            playlist,
            ..Default::default()
        }
    }

    fn track() -> Arc<BufferedTrack> {
        BufferedTrack::fixture(
            DecodedTrack {
                title: "0".to_owned(),
                sample_rate: 48_000,
                source_path: Some("0.wav".into()),
                ..Default::default()
            },
            &[[0.; 2]; 8],
        )
    }

    #[test]
    fn worker_handles_eviction_rewind_repeat_and_reselection() {
        use crate::audio::{test_pcm::Wav, AudioCallbackProcessor};
        use std::time::Duration;
        let total = 170_003;
        let wav = Wav::new(48_000, total);
        let audio = AudioEngine::new();
        let mut cb =
            AudioCallbackProcessor::new(48_000, audio.bridge.clone(), audio.control.clone());
        let deadline = Instant::now() + Duration::from_secs(10);
        for round in 0..2 {
            let generation = {
                let mut ctrl = audio.lock_control();
                if round == 0 {
                    *ctrl = queue(1);
                    ctrl.volume = 1.;
                }
                ctrl.start_selection(0);
                ctrl.decode_generation
            };
            audio
                .decode_tx
                .send(DecodeJob {
                    generation,
                    path: wav.path.clone(),
                    rate: 48_000,
                })
                .unwrap();
            while audio.lock_control().loading_track {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(1));
            }
            for start in [0, 140_002, 84_001, total as usize - 21] {
                audio.seek_to_sample(start);
                let mut pos = start;
                // Deliberately cross non-packet-aligned boundaries and the
                // whole read-ahead window, then wrap to the pinned start.
                let target = if start == 0 { 74_509 } else { 9017 };
                let mut read = 0;
                let mut out = [0f32; 2 * 703];
                while read < target {
                    assert!(Instant::now() < deadline);
                    let n = (target - read).min(703);
                    cb.fill(&mut out[..2 * n], 2);
                    let frames = out[..2 * n].as_chunks::<2>().0;
                    let got = frames.iter().take_while(|s| **s != [0., 0.]).count();
                    for &frame in &frames[..got] {
                        assert_eq!(frame, Wav::sample(pos), "position {pos}");
                        pos = (pos + 1) % total as usize;
                    }
                    read += got;
                    if got < n {
                        assert!(frames[got..].iter().all(|s| *s == [0.; 2]));
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    assert!(audio.poll_auto_advance().is_none());
                }
                assert_eq!(cb.playhead, pos);
                assert!(audio.lock_control().playing);
            }
        }
        audio.clear_playlist();
    }

    #[test]
    fn manual_navigation_wraps_in_both_directions() {
        assert_eq!(queue(0).relative_index(1), None);
        let mut ctrl = queue(3);
        assert_eq!(ctrl.relative_index(-1), Some(2));
        ctrl.current_track = 2;
        assert_eq!(ctrl.relative_index(1), Some(0));
    }

    #[test]
    fn auto_advance_obeys_loop_mode() {
        use LoopMode::*;
        for (len, index, mode, repeat, next) in [
            (0, 0, All, false, None),
            (1, 0, All, true, None),
            (3, 1, One, true, None),
            (3, 2, All, false, Some(0)),
            (3, 1, Off, false, Some(2)),
            (3, 2, Off, false, None),
        ] {
            let mut ctrl = queue(len);
            ctrl.current_track = index;
            ctrl.playing = true;
            ctrl.playhead_sample = 8;
            ctrl.loop_mode = mode;
            ctrl.finish_track();
            assert_eq!(ctrl.playing, repeat);
            assert_eq!(ctrl.pending_auto_advance, next);
            assert_eq!(ctrl.playhead_sample, if repeat { 0 } else { 8 });
        }
    }

    #[test]
    fn stale_success_and_error_cannot_replace_new_selection() {
        let mut ctrl = queue(2);
        ctrl.start_selection(0);
        let old = ctrl.decode_generation;
        ctrl.start_selection(1);
        ctrl.complete_decode(old, Err("stale".into()));
        ctrl.complete_decode(old, Ok(track()));
        assert!(ctrl.loading_track);
        assert!(ctrl.active_track.is_none());
        assert!(ctrl.last_decode_error.is_none());
        ctrl.complete_decode(ctrl.decode_generation, Err("current".into()));
        assert!(!ctrl.loading_track);
        assert_eq!(ctrl.last_decode_error.as_deref(), Some("current"));
    }

    #[test]
    fn clearing_queue_invalidates_pending_decode() {
        let audio = AudioEngine::new();
        let generation = {
            let mut ctrl = audio.lock_control();
            *ctrl = queue(1);
            ctrl.start_selection(0);
            ctrl.decode_generation
        };
        audio.clear_playlist();
        let mut ctrl = audio.lock_control();
        ctrl.complete_decode(generation, Ok(track()));
        assert!(ctrl.playlist.is_empty() && ctrl.active_track.is_none());
        assert!(!ctrl.playing && !ctrl.loading_track);
    }

    #[test]
    fn seeking_cancels_pending_advance_and_clamps_to_duration() {
        let audio = AudioEngine::new();
        {
            let mut ctrl = audio.lock_control();
            *ctrl = queue(2);
            ctrl.start_selection(0);
            let generation = ctrl.decode_generation;
            ctrl.complete_decode(generation, Ok(track()));
            assert!(ctrl.playing);
            ctrl.finish_track();
            assert_eq!(ctrl.pending_auto_advance, Some(1));
        }
        audio.seek_to_sample(99);
        let ctrl = audio.lock_control();
        assert_eq!(ctrl.pending_auto_advance, None);
        assert_eq!(ctrl.pending_seek, Some(8));
        assert_eq!(ctrl.playhead_sample, 8);
    }

    #[test]
    fn repeat_wraps_inside_the_buffer_and_pause_beats_a_late_end() {
        let audio = AudioEngine::new();
        {
            let mut ctrl = audio.lock_control();
            *ctrl = queue(1);
            ctrl.start_selection(0);
            let generation = ctrl.decode_generation;
            ctrl.complete_decode(generation, Ok(track()));
        }
        let mut callback = crate::audio::AudioCallbackProcessor::new(
            48_000,
            audio.bridge.clone(),
            audio.control.clone(),
        );
        callback.fill(&mut [0f32; 19], 1);
        assert_eq!(callback.playhead, 3);
        audio.suspend_output();
        callback.handle_track_end();
        let ctrl = audio.lock_control();
        assert!(!ctrl.playing && !ctrl.pending_advance());
    }

    #[test]
    fn pause_during_decode_keeps_the_prepared_track_paused() {
        use std::time::Duration;
        let audio = AudioEngine::new();
        let generation = {
            let mut ctrl = audio.lock_control();
            *ctrl = queue(1);
            ctrl.start_selection(0);
            ctrl.decode_generation
        };
        audio.toggle_playback();
        let file = super::super::test_pcm::Wav::new(48_000, 2000);
        audio
            .decode_tx
            .send(DecodeJob {
                generation,
                path: file.path.clone(),
                rate: 96_000,
            })
            .unwrap();
        let start = Instant::now();
        while audio.lock_control().loading_track {
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        let ctrl = audio.lock_control();
        assert!(ctrl.active_track.is_some() && ctrl.prepared.is_some());
        assert!(!ctrl.playing);
    }

    #[test]
    fn old_buffer_end_cannot_override_new_seek_or_selection() {
        let audio = AudioEngine::new();
        let mut callback = crate::audio::AudioCallbackProcessor::new(
            48000,
            audio.bridge.clone(),
            audio.control.clone(),
        );
        {
            let mut ctrl = audio.lock_control();
            *ctrl = queue(2);
            ctrl.start_selection(0);
            let generation = ctrl.decode_generation;
            ctrl.complete_decode(generation, Ok(track()));
        }
        callback.sync_control();
        audio.seek_to_sample(3);
        callback.handle_track_end();
        callback.sync_control();
        assert_eq!(callback.playhead, 3);
        assert!(callback.playing);
        assert_eq!(audio.lock_control().pending_auto_advance, None);

        audio.lock_control().start_selection(1);
        callback.handle_track_end();
        let ctrl = audio.lock_control();
        assert_eq!(ctrl.current_track, 1);
        assert!(ctrl.loading_track);
        assert_eq!(ctrl.pending_auto_advance, None);
    }

    #[test]
    #[cfg(not(target_os = "android"))]
    fn selecting_while_disconnected_replaces_a_queued_advance() {
        let audio = AudioEngine::new();
        {
            let mut ctrl = audio.lock_control();
            *ctrl = queue(3);
            ctrl.finish_track();
        }
        audio.disconnect_output();
        audio.select_track(0);
        audio.switch_track(-1);
        let ctrl = audio.lock_control();
        assert_eq!(ctrl.current_track, 2);
        assert_eq!(ctrl.pending_auto_advance, Some(2));
        assert!(!ctrl.playing && !ctrl.loading_track);
    }

    #[test]
    #[cfg(not(target_os = "android"))]
    fn stream_loss_at_eof_keeps_the_queued_transition_until_cancelled() {
        let audio = AudioEngine::new();
        {
            let mut ctrl = audio.lock_control();
            *ctrl = queue(2);
            ctrl.finish_track();
        }
        audio.disconnect_output();
        assert!(audio.lock_control().awaiting_output());
        assert!(audio.poll_auto_advance().is_none());
        assert_eq!(audio.lock_control().pending_auto_advance, Some(1));
        audio.set_playing(false);
        assert!(!audio.lock_control().pending_advance());
        assert!(audio.poll_auto_advance().is_none());
    }

    #[test]
    #[cfg(not(target_os = "android"))]
    fn stream_loss_during_load_keeps_the_selection_and_accepts_pause() {
        let audio = AudioEngine::new();
        {
            let mut ctrl = audio.lock_control();
            *ctrl = queue(2);
            ctrl.start_selection(1);
        }
        audio
            .stream_failed
            .store(true, std::sync::atomic::Ordering::Release);
        audio.poll_auto_advance();
        assert!(audio.lock_control().loading_track);
        assert!(audio.snapshot(Instant::now()).play_requested);
        audio.start_calibration_metronome();
        assert!(audio.calibration_tick_info().0);
        assert!(audio.output_rate().is_none());
        audio.stop_calibration_metronome();
        assert!(!audio.calibration_tick_info().0);
        audio.toggle_playback();
        assert!(!audio.snapshot(Instant::now()).play_requested);
        {
            let mut ctrl = audio.lock_control();
            let generation = ctrl.decode_generation;
            ctrl.complete_decode(generation, Ok(track()));
        }
        assert!(audio.poll_auto_advance().is_none());
        let ctrl = audio.lock_control();
        assert!(ctrl.track().is_some() && !ctrl.playing);
        assert_eq!(ctrl.current_track, 1);
        assert!(audio.output_rate().is_none());
    }
}
