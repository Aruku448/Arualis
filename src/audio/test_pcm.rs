//! Deterministic PCM16 input for tests that exercise the real file worker.
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) struct Wav {
    pub path: PathBuf,
}

impl Wav {
    pub fn new(rate: u32, frames: u32) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "arualis-stream-{}-{}.wav",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut data = super::decoder::tests::pcm_wav(2, frames);
        data[24..28].copy_from_slice(&rate.to_le_bytes());
        data[28..32].copy_from_slice(&(rate * 4).to_le_bytes());
        for (i, frame) in data[44..].as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let value = Self::code(i);
            frame[0..2].copy_from_slice(&value.to_le_bytes());
            frame[2..4].copy_from_slice(&(!value).to_le_bytes());
        }
        std::fs::write(&path, data).unwrap();
        Self { path }
    }

    fn code(i: usize) -> i16 {
        ((i * 13 + i / 127) % 65536) as i16
    }

    pub fn sample(i: usize) -> [f32; 2] {
        let code = Self::code(i);
        [code as f32 / 32768., (!code) as f32 / 32768.]
    }
}

impl Drop for Wav {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}
