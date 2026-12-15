# Arualis

A real-time, high-resolution 3D audio visualizer and autonomous cinematic music director built in **Rust** and **`wgpu`**.

## Highlights

- **High-Resolution Constant-Q Semitone DSP** (`src/dsp/`)
  - 127 to 175 logarithmic semitone bands with `f64` filter states supporting native **44.1 / 48 / 96 / 192 / 384 kHz+** audio without forced downsampling.
  - Selectable resonator topologies (Biquad 0dB-Peak, Symplectic 2-Pole, Complex Analytic Phasor) and piecewise / $C^1$-smooth transfer curves.
  - Lock-free Seqlock `SpectrumBridge` + persistent fractional-lag Comb-Autocorrelation Tempogram BPM estimator with hysteresis lock-in.

- **BT.2020 Linear Light & Native HDR Rendering** (`src/render/`, `src/visual/`)
  - `155 × 77` high-density 3D horizon photon sea with activity-driven saturation, exact 2:1 aligned neon laser pillars, wet-obsidian mirror reflections, sparse volumetric aurora, and transient-driven ballistic/buoyant embers with floor bounce.
  - 4-mip Jimenez/Tent dual-filter pyramid Bloom driven by instantaneous loudness, exact **AgX** tone mapping for both SDR (`Rec.709`) and Native **HDR (`Rgba16Float` scRGB)**, plus offscreen `Rgba8UnormSrgb` UI linear compositing.

- **Autonomous Cinematic Camera Director** (`src/visual/camera.rs`)
  - 16 curated shots (Wide, Compressed Telephoto `32°–41°`, and 3-act Showstopper One-Takes) with per-shot optical zoom arcs and dynamic protagonist-locked Depth of Field.
  - Driven by 4-state musical emotion detection (`Calm` / `Verse` / `BuildUp` / `Climax`), album cover visual psychology, song progress arc, synced LRC lyric phrasing, and anti-clash continuity rules.

- **Streaming & Local Playback** (`src/streaming/`, `src/audio/`)
  - PipeWire / PulseAudio native-rate `.monitor` loopback with slow broadcast-grade AGC.
  - MPRIS2 D-Bus metadata & transport control, album cover focal-accent & 64×64 rotational color extraction, and synced LRC lyrics.
  - Local FLAC / WAV / MP3 / OGG / AAC playback via `symphonia` + `cpal`, with automatic persistent settings (`~/.config/arualis/config.json`).

## Quick Start

```bash
cargo run --release
```

Or pass local audio files directly:

```bash
cargo run --release -- /path/to/track.flac
```

## Shortcuts

- `Space` — Play / Pause
- `N` — Cut to next camera shot
- `C` — Reset camera & return control to director
- `M` — Toggle control & DSP inspector panel
- `P` — Toggle playlist drawer
- `H` — Toggle Zen / HUD-free mode
- Mouse drag / scroll — Manual orbit & zoom

## License

MIT
