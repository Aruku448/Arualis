# Arualis

基于 **Rust + wgpu** 开发的原生实时 3D 音频视觉播放器，面向高刷新率与 HDR 显示器，支持 **Linux / Windows / Android (arm64-v8a)** 本地无损音频播放与系统媒体源联动。

---

## 核心特性

### 声学驱动的 3D 光海与原生 HDR
Arualis 内置自研的常数 Q 半音谐振滤波器组，支持原生 **44.1 kHz – 384 kHz+** 采样率输入，无需强制重采样。搭配双速率临界阻尼弹簧和弹性波模型，音频的频段能量、瞬态起音与衰减余韵会被实时映射为三维空间中的光点与光柱。

整个渲染管线运行在 **Linear BT.2020 16-bit HDR** 色彩空间中，经过四级双滤波辉光金字塔与 AgX 色调映射输出。在 Linux Wayland/KWin 环境下可直接输出原生高刷线性 HDR，暗部纯净，高亮辉光过渡平滑。

### 封面取色与自主运镜导演
切歌时，程序会自动从专辑封面提取主体色、氛围色以及冷暖与对比度特征，统一驱动天幕背景、3D 光海与界面色调。同一张专辑内的不同曲目会自动施加轻微的色相与饱和度偏移，长间奏后的副歌段也会相应抬升色彩张力。

内置的运镜导演会根据实时估算的 BPM、乐段能量与歌词节奏自动切换机位，提供长镜抒情、动态乐句等节奏模式，并尽量避开正在演唱的唱句切镜。播放时可随时用鼠标在限定范围内自由拖拽、缩放视角，操作期间自动暂停自动运镜，松手后平滑恢复。

### 高刷双语逐字歌词与双版本对齐
歌词层采用原生 GPU 绘制，完整匹配显示器原生刷新率（实测可稳定跑满 **180 Hz**），支持逐行错峰弹簧滚动、左至右扫光、非当前行景深模糊、超长行字号自适应以及双语译文的时间轴校准。

针对本地曲库和仅有逐行 LRC 的歌曲，提供两个编译版本：
- **Lite 轻量版（默认）**：无外部模型依赖，结合实时中置人声弹性时间规整与离线 Stereo M/S HPSS + Viterbi 音节对齐，边播边算，算完平滑接管滚动。
- **ONNX 模型版（`--features onnx-align`）**：集成本地 SenseVoice-Small INT8 CTC 强制对齐模型，支持 GPU 加速与 CPU 自动回退，并附带本地对齐结果缓存。

### 克制的自适应界面与 Hi-Fi 音频兼容
控制栏与设置面板采用无边框大半径毛玻璃与两段式水滴形收放动效，提供桌面端多种停靠位置（可避开系统 Dock）以及超窄竖屏移动端布局。前奏、间奏封面展示与歌词进场共用一套节拍状态机，入唱前自动退场，互不遮挡。

外部媒体源支持方面，可通过 MPRIS2 直接控制播放器与拖拽进度条，点击封面可拉起对应媒体源，右键可复制曲目信息。音频输出采用惰性管理策略，仅在播放本地文件时占用输出流，避免触发外部 **192 kHz Hi-Fi DAC** 的采样率重置或退出断音。

---

## 快速开始

### Lite 轻量版（零外部模型依赖）

```bash
cargo run --release
```

### ONNX 模型版（带本地 CTC 逐字强制对齐）

将 `model.int8.onnx` 与 `tokens.txt` 放入 `~/.local/share/arualis/models/sensevoice-small-int8/` 目录后编译运行：

```bash
cargo run --release --features onnx-align
```

也可以直接传入本地音频文件（支持 FLAC / WAV / MP3 / OGG / M4A / AAC）：

```bash
cargo run --release --features onnx-align -- /path/to/track.flac
```

### Android 版构建（arm64-v8a，Android 10+ / API 29+）

支持原生 Vulkan 3D 渲染、单指旋转 / 双指缩放触控、竖屏与横屏分栏自适应 UI、本机曲库一键扫描（`MediaStore`）、系统媒体联动（`NotificationListenerService`）以及独立的「权限与音频采集策略」设置页（全局混音 `Visualizer(0)` / 麦克风环境拾音 / 高精度 `AudioPlaybackCapture` 内录）。

配置好 Android SDK / NDK、`rustup target add aarch64-linux-android` 与 `cargo-ndk` 后一键构建 APK：

```bash
./android/build-apk.sh          # 构建 Debug APK
./android/build-apk.sh release  # 构建 Release APK
```

---

## 常用快捷键

| 按键 / 操作 | 功能 |
| :--- | :--- |
| `Space` | 播放 / 暂停 |
| `A` / `D` | 上一曲 / 下一曲 |
| `N` | 切换至下一个导演机位 |
| `C` | 重置手动相机偏移 |
| `P` / `M` | 打开控制中心（播放队列 / 声学与视觉设置） |
| `L` | 打开本地音频文件 |
| `F11` / `Esc` | 桌面端切换全屏 / 退出全屏。静置 2 秒后隐藏光标并淡出控制栏，移动鼠标唤回 |
| `H` | 切换禅模式，窗口和全屏下均可用 |
| 鼠标拖拽 / 滚轮 | 限定范围内自由旋转与缩放（松手 2.8 秒后自动恢复导演运镜） |
| 左键 / 右键专辑封面 | 拉起当前媒体源 / 复制曲目信息 |

---

## 本地测试

运行 `cargo test --locked`，或加上 `--features onnx-align` 测试模型版。安装 SenseVoice 模型后，测试会自动包含真实推理。

切歌和队列逻辑在 [playlist.rs](src/audio/playlist.rs)，封面与歌词的切换时机在 [stage.rs](src/ui/stage.rs)。两处都可以脱离窗口和声卡单独测试。

---

## License

MIT
