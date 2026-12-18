use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use super::{
    load_audio_file, probe_track_meta, AudioEngine, DecodedTrack, LoopMode, SharedAudioControl,
    TrackEntry,
};

impl AudioEngine {
    pub fn load_file(&self, path: &Path) -> Result<(String, u32), String> {
        self.ensure_output_stream();
        let track = Arc::new(load_audio_file(path)?);
        let title = track.title.clone();
        let sr = track.sample_rate;
        let entry = TrackEntry {
            path: path.to_path_buf(),
            title: title.clone(),
            artist: track.artist.clone(),
            sample_rate: sr,
        };
        let mut ctrl = self.lock_control();
        let idx = if let Some(existing) = ctrl.playlist.iter().position(|e| e.path == path) {
            ctrl.playlist[existing] = entry;
            existing
        } else {
            ctrl.playlist.push(entry);
            ctrl.playlist.len() - 1
        };
        ctrl.start_selection(idx, Some(track));
        Ok((title, sr))
    }

    /// Fast metadata-only batch import (zero PCM memory for queued tracks).
    /// Automatically starts decoding & playing the first newly added track in the background.
    pub fn enqueue_files(&self, paths: &[PathBuf]) -> (usize, Option<String>) {
        let mut added = 0usize;
        let mut first_target: Option<usize> = None;
        let mut first_err: Option<String> = None;

        for p in paths {
            match probe_track_meta(p) {
                Ok(entry) => {
                    let mut ctrl = self.lock_control();
                    let idx = if let Some(existing) =
                        ctrl.playlist.iter().position(|e| e.path == entry.path)
                    {
                        existing
                    } else {
                        ctrl.playlist.push(entry);
                        added += 1;
                        ctrl.playlist.len() - 1
                    };
                    if first_target.is_none() {
                        first_target = Some(idx);
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }

        if let Some(idx) = first_target {
            self.select_track(idx);
        }
        (added, first_err)
    }

    /// Lazily decode only the selected track on a background thread, freeing previous PCM memory.
    pub fn select_track(&self, idx: usize) {
        let request = {
            let mut ctrl = self.lock_control();
            let Some(entry) = ctrl.playlist.get(idx) else {
                return;
            };
            let path = entry.path.clone();
            let cached = ctrl
                .active_track
                .clone()
                .filter(|t| t.source_path.as_ref() == Some(&path));
            ctrl.start_selection(idx, cached);
            ctrl.loading_track.then_some((ctrl.decode_generation, path))
        };
        self.ensure_output_stream();
        let Some((generation, path)) = request else {
            return;
        };
        let control = Arc::clone(&self.control);
        let worker = std::thread::Builder::new()
            .name("arualis-decode".into())
            .spawn(move || {
                let result = load_audio_file(&path).map(Arc::new);
                let mut ctrl = control.lock().unwrap_or_else(|e| e.into_inner());
                ctrl.complete_decode(generation, result);
            });
        if let Err(error) = worker {
            self.lock_control()
                .complete_decode(generation, Err(error.to_string()));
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
            let target = sample.min(track.samples.len());
            ctrl.pending_auto_advance = None;
            ctrl.seek(target);
        }
    }

    /// Poll auto-advance requests raised by the audio callback thread and surface decode errors.
    pub fn poll_auto_advance(&self) -> Option<String> {
        let (next_idx, err) = {
            let mut ctrl = self.lock_control();
            (
                ctrl.pending_auto_advance.take(),
                ctrl.last_decode_error.take(),
            )
        };
        if let Some(idx) = next_idx {
            self.select_track(idx);
        }
        err
    }

    /// Clear all queued local tracks and free active PCM memory.
    pub fn clear_playlist(&self) {
        let mut ctrl = self.lock_control();
        ctrl.playlist.clear();
        ctrl.start_selection(0, None);
    }
}

impl SharedAudioControl {
    fn relative_index(&self, delta: i32) -> Option<usize> {
        let len = self.playlist.len() as i64;
        (len > 0).then(|| (self.current_track as i64 + i64::from(delta)).rem_euclid(len) as usize)
    }

    fn seek(&mut self, sample: usize) {
        self.playhead_sample = sample;
        self.playhead_updated_at = Instant::now();
        self.pending_seek = Some(sample);
    }

    // Selection and completion both hold the same control lock. Even errors from a
    // superseded worker must never clear the current selection's loading flag.
    fn start_selection(&mut self, idx: usize, cached: Option<Arc<DecodedTrack>>) {
        self.decode_generation = self.decode_generation.wrapping_add(1);
        self.last_decode_error = None;
        self.pending_auto_advance = None;
        self.current_track = idx;
        self.loading_track = cached.is_none() && !self.playlist.is_empty();
        self.replace_track(cached);
    }

    fn replace_track(&mut self, track: Option<Arc<DecodedTrack>>) {
        self.playing = track.is_some();
        self.active_track = track;
        self.seek(0);
        self.track_changed = true;
    }

    fn complete_decode(&mut self, generation: u64, result: Result<Arc<DecodedTrack>, String>) {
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

    pub(super) fn finish_track(&mut self) {
        let len = self.playlist.len();
        let repeat = len > 0
            && (self.loop_mode == LoopMode::SingleLoop
                || (len == 1 && self.loop_mode == LoopMode::AllLoop));
        if repeat {
            self.playhead_sample = 0;
        } else {
            self.playing = false;
            self.pending_auto_advance = match self.loop_mode {
                LoopMode::AllLoop => self.relative_index(1),
                LoopMode::NoneLoop if self.current_track + 1 < len => Some(self.current_track + 1),
                _ => None,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::decoder::WaveThumbnail;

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

    fn track() -> Arc<DecodedTrack> {
        Arc::new(DecodedTrack {
            title: "0".into(),
            artist: String::new(),
            album: String::new(),
            source_path: Some("0.wav".into()),
            embedded_cover: None,
            embedded_lyrics: None,
            sample_rate: 48000,
            samples: vec![[0.0; 2]; 8],
            thumbnail: WaveThumbnail { bins: vec![] },
        })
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
            (0, 0, AllLoop, false, None),
            (1, 0, AllLoop, true, None),
            (3, 1, SingleLoop, true, None),
            (3, 2, AllLoop, false, Some(0)),
            (3, 1, NoneLoop, false, Some(2)),
            (3, 2, NoneLoop, false, None),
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
        ctrl.start_selection(0, None);
        let old = ctrl.decode_generation;
        ctrl.start_selection(1, None);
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
            ctrl.start_selection(0, None);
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
            ctrl.start_selection(0, None);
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
            ctrl.start_selection(0, Some(track()));
        }
        callback.sync_control();
        audio.seek_to_sample(3);
        callback.handle_track_end();
        callback.sync_control();
        assert_eq!(callback.playhead, 3);
        assert!(callback.playing);
        assert_eq!(audio.lock_control().pending_auto_advance, None);

        audio.lock_control().start_selection(1, None);
        callback.handle_track_end();
        let ctrl = audio.lock_control();
        assert_eq!(ctrl.current_track, 1);
        assert!(ctrl.loading_track);
        assert_eq!(ctrl.pending_auto_advance, None);
    }
}
