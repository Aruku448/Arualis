# Arualis

A native, high-resolution 3D HDR audio visualizer, autonomous cinematic camera director, and 180 Hz verbatim lyrics player built in **Rust** and **`wgpu`**.

## Highlights

- **High-Resolution Constant-Q Semitone DSP** (`src/dsp/`)
  - 127 to 175 logarithmic semitone bands with `f64` filter states supporting native **44.1 / 48 / 96 / 192 / 384 kHz+** audio without forced downsampling.
  - Selectable resonator topologies (Biquad 0 dB-Peak, Symplectic 2-Pole, Complex Analytic Phasor), piecewise / $C^1$-smooth transfer curves, and stereo M/S center-vocal detection.
  - Lock-free Seqlock `SpectrumBridge` + persistent fractional-lag Comb-Autocorrelation Tempogram BPM estimator.

- **BT.2020 Linear Light & Native HDR Rendering** (`src/render/`, `src/visual/`)
  - `155 × 77` 3D horizon photon sea with activity-driven saturation, aligned horizon laser pillars, mirror floor reflections, sparse volumetric aurora, and transient-driven ballistic embers.
  - 4-mip Jimenez/Tent dual-filter pyramid Bloom, exact **AgX** tone mapping for both SDR (`Rec.709`) and Native **HDR (`Rgba16Float` scRGB)**, calm album-atmosphere sky wash, and GPU radial album color-infusion wavefronts.
  - Per-track 3-axis color grading (distinct hue, cover-chord quadrant, and saturation even within the same album) + post-interlude climax color surge.

- **Autonomous Cinematic Camera Director** (`src/visual/camera.rs`)
  - 16 curated shots (Wide, Compressed Telephoto `32°–41°`, and 3-act Showstopper One-Takes) driven by musical emotion, album cover mood, lyric phrasing, and continuity rules.
  - Bounded elastic manual orbit & zoom that suppresses automatic cuts while interacting and smoothly resumes the director after 2.8s of stillness (never overwriting your chosen pacing mode).

- **180 Hz Verbatim Lyrics & Dual-Edition Alignment** (`src/ui/lyrics.rs`, `src/streaming/`)
  - 6-tier verbatim-first lyric waterfall: AMLL TTML DB → NetEase YRC + `tlyric` → Kugou KRC (XOR + zlib) → NetEase LRC → LRCLIB, plus local sidecar & embedded tag support.
  - **Lite Edition (default)**: HPSS + 5-harmonic singing pitch salience + Viterbi DP offline alignment + real-time M/S vocal elastic time-warp with Kanji+Furigana unification.
  - **Model Edition (`--features onnx-align`)**: GPU-accelerated (`ROCm` / `CUDA` / `DirectML` → `CPU` fallback) **SenseVoice-Small INT8** CTC forced alignment with two-stage instant takeover and self-learning streaming alignment cache.
  - True 180 Hz GPU sub-pixel vertex-scaled animations, auto-fit ultra-long lines, robust median-offset bilingual translation matching, and translation toggle.

- **Adaptive Desktop & Mobile Frosted-Glass UI** (`src/ui/`)
  - Borderless album-tinted wide-diffusion GPU frosted glass (`mip3` 1/16-res watercolor blur) with two-phase droplet morphing into screen borders.
  - 5 selectable desktop dock positions (including OS-Dock-safe raised & top modes) + automatic **Mobile / Portrait** layout (vertical album gallery, 3-tier thumb dock, and iOS-style bottom sheet).
  - Click album cover to raise the active MPRIS media player (or open local queue); right-click to copy `Title - Artist`; drag progress bar to seek both local and streaming MPRIS2 players.
  - Monitor-native refresh-rate frame pacing (`PresentMode::Mailbox` + `ControlFlow::WaitUntil`), zero-copy `Arc` frame snapshots, and lazy `cpal` output stream.

## Quick Start

### Lite Edition (zero external model dependencies)

```bash
cargo run --release
```

### Model Edition (with SenseVoice-Small INT8 ONNX CTC alignment)

Place `model.int8.onnx` and `tokens.txt` under `~/.local/share/arualis/models/sensevoice-small-int8/`, then build and run:

```bash
cargo run --release --features onnx-align
```

Or pass local audio files directly (FLAC / WAV / MP3 / OGG / M4A / AAC):

```bash
cargo run --release --features onnx-align -- /path/to/track.flac
```

## Shortcuts

- `Space` — Play / Pause
- `A` / `D` — Previous / Next track
- `N` — Cut to next camera shot
- `C` — Reset manual camera offset
- `P` — Toggle Control Center (Queue tab)
- `M` — Toggle Control Center (Studio / Settings tab)
- `L` — Open local audio files
- `H` — Toggle Zen / HUD-free mode
- Mouse drag / scroll — Bounded orbit & zoom (auto-resumes director after 2.8s)
- Left-click / Right-click album cover — Raise media player / Copy track info

## License

MIT
