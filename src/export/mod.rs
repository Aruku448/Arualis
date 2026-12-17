use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use egui::{Align2, Color32, CornerRadius, FontFamily, FontId, Pos2, Rect, Vec2};
use wgpu::util::DeviceExt;

use crate::audio::load_audio_file;
use crate::dsp::{
    AudioFrameMetrics, BeatDetector, CenterVocalDetector, PrismatonConfig, PrismatonDsp,
};
use crate::streaming::color_extract::extract_atmosphere_from_bytes;
use crate::streaming::lyrics::{attach_translations, parse_lrc, SyncedLyrics};
use crate::streaming::offline_align;
#[cfg(feature = "onnx-align")]
use crate::streaming::onnx_align;
use crate::ui::install_system_fonts;
use crate::ui::lyrics::AmllLyricsRenderer;
use crate::visual::{BillboardDot, CameraSequencePace, CameraUniform, VisualConfig, VisualizerScene};

const MAX_DOTS: usize = 65_536;
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const UI_OVERLAY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct MipParams {
    texel_size: [f32; 2],
    threshold: f32,
    radius: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct HifuuUniforms {
    u0: [f32; 4],
    u1: [f32; 4],
    u2: [f32; 4],
    u3: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PackParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
}

#[derive(serde::Deserialize)]
struct NetEaseLyricFile {
    #[serde(default)]
    lrc: String,
    #[serde(default)]
    tlyric: String,
}

pub struct ExportArgs {
    pub audio: PathBuf,
    pub lyrics: Option<PathBuf>,
    pub output: PathBuf,
    pub assets_dir: PathBuf,
    pub cover: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub start_sec: f64,
    pub duration_sec: f64,
    pub title: String,
    pub circle: String,
    pub original_music: String,
    pub credits_line: String,
    pub sun_start_deg: f32,
    pub sun_end_deg: f32,
    pub train_opacity: f32,
    pub empty_start: f32,
    pub empty_end: f32,
    pub skyline_mix: f32,
    pub bitrate_mbps: u32,
    pub full_finale: bool,
}

impl ExportArgs {
    pub fn parse_from_env() -> Option<Self> {
        let args: Vec<String> = std::env::args().collect();
        if !args.iter().any(|a| a == "--export-remake") {
            return None;
        }
        let get_val = |flag: &str| -> Option<String> {
            args.iter()
                .position(|a| a == flag)
                .and_then(|i| args.get(i + 1))
                .cloned()
        };
        let audio = PathBuf::from(get_val("--audio").expect("--audio <path> is required"));
        let output = PathBuf::from(get_val("--output").expect("--output <path> is required"));
        let assets_dir = PathBuf::from(
            get_val("--assets-dir").unwrap_or_else(|| "assets/kairo_remake".to_string()),
        );
        Some(Self {
            audio,
            lyrics: get_val("--lyrics").map(PathBuf::from),
            output,
            assets_dir,
            cover: get_val("--cover").map(PathBuf::from),
            width: get_val("--width").and_then(|s| s.parse().ok()).unwrap_or(3840),
            height: get_val("--height").and_then(|s| s.parse().ok()).unwrap_or(2160),
            fps: get_val("--fps").and_then(|s| s.parse().ok()).unwrap_or(60),
            start_sec: get_val("--start").and_then(|s| s.parse().ok()).unwrap_or(0.0),
            duration_sec: get_val("--duration").and_then(|s| s.parse().ok()).unwrap_or(30.0),
            title: get_val("--title").unwrap_or_else(|| "君と私と穏やかな旅".to_string()),
            circle: get_val("--circle").unwrap_or_else(|| "回路-kairo-".to_string()),
            original_music: get_val("--original")
                .unwrap_or_else(|| "原曲：ヒロシゲ36号 ～ Neo Super-Express (ZUN)".to_string()),
            credits_line: get_val("--credits")
                .unwrap_or_else(|| "Lyric / Arrange: ke · 2014/11/24 博麗神社秋季例大祭1".to_string()),
            sun_start_deg: get_val("--sun-start").and_then(|s| s.parse().ok()).unwrap_or(-1.5),
            sun_end_deg: get_val("--sun-end").and_then(|s| s.parse().ok()).unwrap_or(-22.0),
            train_opacity: get_val("--train").and_then(|s| s.parse().ok()).unwrap_or(1.0),
            empty_start: get_val("--empty-start").and_then(|s| s.parse().ok()).unwrap_or(0.0),
            empty_end: get_val("--empty-end").and_then(|s| s.parse().ok()).unwrap_or(0.0),
            skyline_mix: get_val("--skyline").and_then(|s| s.parse().ok()).unwrap_or(0.35),
            bitrate_mbps: get_val("--bitrate").and_then(|s| s.parse().ok()).unwrap_or(24),
            full_finale: args.iter().any(|a| a == "--full-finale"),
        })
    }
}

fn load_rgba_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: &Path,
    label: &str,
) -> wgpu::TextureView {
    let img = image::open(path)
        .unwrap_or_else(|e| panic!("Failed to load texture {}: {e}", path.display()))
        .to_rgba8();
    let (w, h) = img.dimensions();
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        img.as_raw(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * w),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_tex(
    device: &wgpu::Device,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    label: &str,
) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

pub fn run_export(args: ExportArgs) {
    let t_wall_start = Instant::now();
    let w = args.width & !1;
    let h = args.height & !1;
    let fps = args.fps.max(24);
    let total_frames = (args.duration_sec * fps as f64).round().max(1.0) as u64;
    let dt = 1.0 / fps as f32;

    println!(
        "[Arualis HDR10 Export] {}x{} @ {}fps | {:.1}s -> {:.1}s ({} frames) | {} Mbps HEVC Main10 BT.2020 PQ",
        w,
        h,
        fps,
        args.start_sec,
        args.start_sec + args.duration_sec,
        total_frames,
        args.bitrate_mbps
    );

    // 1. Decode lossless FLAC audio
    let track = load_audio_file(&args.audio)
        .unwrap_or_else(|e| panic!("Failed to decode {}: {e}", args.audio.display()));
    let sr = track.sample_rate as usize;
    let total_audio_frames = track.samples.len();
    let duration_secs = total_audio_frames as f64 / sr.max(1) as f64;
    println!(
        "[Audio] Loaded {} ({} Hz, stereo, {:.2}s)",
        track.title, sr, duration_secs
    );

    // 2. Load synced bilingual lyrics & run HIGH-PRECISION OFFLINE ONNX FORCED ALIGNMENT!
    let mut lyrics: SyncedLyrics = if let Some(ref lp) = args.lyrics {
        let raw = std::fs::read_to_string(lp)
            .unwrap_or_else(|e| panic!("Failed to read lyrics {}: {e}", lp.display()));
        if let Ok(nf) = serde_json::from_str::<NetEaseLyricFile>(&raw) {
            let mut parsed = parse_lrc(&nf.lrc);
            if !nf.tlyric.trim().is_empty() {
                attach_translations(&mut parsed.lines, &nf.tlyric);
            }
            parsed
        } else {
            parse_lrc(&raw)
        }
    } else {
        SyncedLyrics::default()
    };
    if !lyrics.lines.is_empty() {
        #[cfg_attr(not(feature = "onnx-align"), allow(unused_mut))]
        let mut used_onnx = false;
        #[cfg(feature = "onnx-align")]
        {
            let shift = offline_align::calibrate_global_offset_only(
                &mut lyrics,
                &track.samples,
                track.sample_rate,
            );
            println!("[Lyrics] Global acoustic offset calibrated: {:+.3}s", shift);
            match onnx_align::try_align_local_lyrics_onnx(
                &mut lyrics,
                &track.samples,
                track.sample_rate,
            ) {
                Ok(true) => {
                    used_onnx = true;
                    let word_lines = lyrics.lines.iter().filter(|l| !l.words.is_empty()).count();
                    let total_words: usize = lyrics.lines.iter().map(|l| l.words.len()).sum();
                    println!(
                        "[Lyrics] ONNX CTC Forced Alignment SUCCESS: {}/{} lines, {} word timestamps!",
                        word_lines,
                        lyrics.lines.len(),
                        total_words
                    );
                }
                Ok(false) => println!("[Lyrics] ONNX model not available; falling back to HPSS+Viterbi."),
                Err(e) => println!("[Lyrics] ONNX alignment error ({e}); falling back to HPSS+Viterbi."),
            }
        }
        if !used_onnx {
            let shift = offline_align::align_local_lyrics_offline(
                &mut lyrics,
                &track.samples,
                track.sample_rate,
                true,
            );
            let total_words: usize = lyrics.lines.iter().map(|l| l.words.len()).sum();
            println!(
                "[Lyrics] HPSS+Viterbi offline alignment done (shift {:+.3}s, {} words)",
                shift, total_words
            );
        }
    }
    println!("[Lyrics] Ready with {} synced lines", lyrics.lines.len());

    // 3. Init headless wgpu Vulkan GPU device
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("No GPU adapter found for headless export");
    println!("[GPU] Using adapter: {}", adapter.get_info().name);

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("Arualis Offline HDR10 Export Device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .expect("Failed to create GPU device");

    // 4. Compile Arualis 3D Light-Sea + Bloom shaders & Hifuu HDR10 shader
    let core_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Arualis Core Shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../render/shader.wgsl").into()),
    });
    let hifuu_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Hifuu HDR10 Shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("hifuu_hdr.wgsl").into()),
    });

    // Camera uniform & bind group
    let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Camera Uniform"),
        size: std::mem::size_of::<CameraUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Camera BGL"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Camera BG"),
        layout: &camera_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: camera_buffer.as_entire_binding(),
        }],
    });
    let scene_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Scene PL"),
        bind_group_layouts: &[&camera_bgl],
        push_constant_ranges: &[],
    });

    let additive_blend = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent::OVER,
    };

    let grid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Grid Pipeline"),
        layout: Some(&scene_pl),
        vertex: wgpu::VertexState {
            module: &core_shader,
            entry_point: Some("vs_grid"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &core_shader,
            entry_point: Some("fs_grid"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(additive_blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    let billboard_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Billboard Pipeline"),
        layout: Some(&scene_pl),
        vertex: wgpu::VertexState {
            module: &core_shader,
            entry_point: Some("vs_billboard"),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<BillboardDot>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &[
                    wgpu::VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: wgpu::VertexFormat::Float32x4,
                    },
                    wgpu::VertexAttribute {
                        offset: 16,
                        shader_location: 1,
                        format: wgpu::VertexFormat::Float32x4,
                    },
                    wgpu::VertexAttribute {
                        offset: 32,
                        shader_location: 2,
                        format: wgpu::VertexFormat::Float32x4,
                    },
                ],
            }],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &core_shader,
            entry_point: Some("fs_billboard"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(additive_blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    // Samplers
    let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("Linear Clamp Sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        ..Default::default()
    });
    let repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("Linear Repeat U Sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        ..Default::default()
    });

    // Bloom pipelines (exact 4-mip Jimenez dual-filter pyramid)
    let mip_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Mip BGL"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let mip_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Mip PL"),
        bind_group_layouts: &[&mip_bgl],
        push_constant_ranges: &[],
    });
    let downsample_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Bloom Downsample"),
        layout: Some(&mip_pl),
        vertex: wgpu::VertexState {
            module: &core_shader,
            entry_point: Some("vs_fullscreen"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &core_shader,
            entry_point: Some("fs_bloom_downsample"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });
    let upsample_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Bloom Upsample"),
        layout: Some(&mip_pl),
        vertex: wgpu::VertexState {
            module: &core_shader,
            entry_point: Some("vs_fullscreen"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &core_shader,
            entry_point: Some("fs_bloom_upsample"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(additive_blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    // Allocate 4K HDR scene, 4K UI overlay, 4-mip bloom pyramid, and 4K PQ output texture
    let rt_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    let hdr_view = create_tex(&device, w, h, HDR_FORMAT, rt_usage, "4K HDR Scene");
    let ui_overlay_view =
        create_tex(&device, w, h, UI_OVERLAY_FORMAT, rt_usage, "4K UI Overlay");
    let pq_view = create_tex(&device, w, h, HDR_FORMAT, rt_usage, "4K BT2020 PQ");

    let mut mw = (w / 2).max(1);
    let mut mh = (h / 2).max(1);
    let mut mip_sizes = [(0u32, 0u32); 4];
    let mut mips_vec = Vec::with_capacity(4);
    for (i, sz) in mip_sizes.iter_mut().enumerate() {
        *sz = (mw, mh);
        mips_vec.push(create_tex(
            &device,
            mw,
            mh,
            HDR_FORMAT,
            rt_usage,
            &format!("Bloom Mip {i}"),
        ));
        mw = (mw / 2).max(1);
        mh = (mh / 2).max(1);
    }
    let mips: [wgpu::TextureView; 4] = mips_vec.try_into().unwrap();

    let make_mip_bg = |src: &wgpu::TextureView, sw: u32, sh: u32, thresh: f32, rad: f32| {
        let p = MipParams {
            texel_size: [1.0 / sw.max(1) as f32, 1.0 / sh.max(1) as f32],
            threshold: thresh,
            radius: rad,
        };
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("MipParams"),
            contents: bytemuck::bytes_of(&p),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Mip BG"),
            layout: &mip_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buf.as_entire_binding(),
                },
            ],
        })
    };

    // Exact live-Arualis 4-mip Jimenez Bloom parameters (`threshold = 0.45`, `radii = 1.45 / 1.35 / 1.25`)
    let down_bgs = [
        make_mip_bg(&hdr_view, w, h, 0.45, 1.0),
        make_mip_bg(&mips[0], mip_sizes[0].0, mip_sizes[0].1, 0.0, 1.0),
        make_mip_bg(&mips[1], mip_sizes[1].0, mip_sizes[1].1, 0.0, 1.0),
        make_mip_bg(&mips[2], mip_sizes[2].0, mip_sizes[2].1, 0.0, 1.0),
    ];
    let up_bgs = [
        make_mip_bg(&mips[3], mip_sizes[3].0, mip_sizes[3].1, 0.0, 1.45),
        make_mip_bg(&mips[2], mip_sizes[2].0, mip_sizes[2].1, 0.0, 1.35),
        make_mip_bg(&mips[1], mip_sizes[1].0, mip_sizes[1].1, 0.0, 1.25),
    ];

    // Load Hifuu extracted textures (Obsidian+Gold Carriage & Restrained Spot-Colored Ivory Characters!)
    let train_both_view = load_rgba_texture(
        &device,
        &queue,
        &args.assets_dir.join("train/train_carriage_obsidian_gold_alpha.png"),
        "Obsidian Gold Carriage",
    );
    let train_empty_view = load_rgba_texture(
        &device,
        &queue,
        &args.assets_dir.join("train/train_hifuu_chars_colored_alpha.png"),
        "Hifuu Ivory Spot-Colored Characters",
    );
    let city_skyline_view = load_rgba_texture(
        &device,
        &queue,
        &args.assets_dir.join("skylines/city_skyline_alpha.png"),
        "City Skyline",
    );
    let forest_skyline_view = load_rgba_texture(
        &device,
        &queue,
        &args.assets_dir.join("skylines/forest_skyline_alpha.png"),
        "Forest Skyline",
    );

    // Hifuu HDR10 composite pipeline
    let hifuu_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Hifuu Uniforms"),
        size: std::mem::size_of::<HifuuUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let hifuu_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Hifuu BGL"),
        entries: &[
            tex_entry(0),
            tex_entry(1),
            tex_entry(2),
            tex_entry(3),
            tex_entry(4),
            tex_entry(5),
            tex_entry(6),
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let hifuu_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Hifuu BG"),
        layout: &hifuu_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr_view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&mips[0]) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&ui_overlay_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&train_both_view) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&train_empty_view) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&city_skyline_view) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&forest_skyline_view) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&linear_sampler) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&repeat_sampler) },
            wgpu::BindGroupEntry { binding: 9, resource: hifuu_uniform_buf.as_entire_binding() },
        ],
    });
    let hifuu_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Hifuu PL"),
        bind_group_layouts: &[&hifuu_bgl],
        push_constant_ranges: &[],
    });
    let hifuu_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Hifuu HDR10 Composite"),
        layout: Some(&hifuu_pl),
        vertex: wgpu::VertexState {
            module: &hifuu_shader,
            entry_point: Some("vs_fullscreen"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &hifuu_shader,
            entry_point: Some("fs_hifuu_composite"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    // GPU Compute shader: PQ RGB -> p010le YUV 4:2:0 10-bit
    let p010_bytes = (w as u64) * (h as u64) * 3; // Y (2 bytes/px) + UV (1 byte/px)
    let p010_gpu_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("P010 GPU Output"),
        size: p010_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let p010_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("P010 Staging"),
        size: p010_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let pack_params = PackParams {
        width: w,
        height: h,
        _pad0: 0,
        _pad1: 0,
    };
    let pack_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("PackParams"),
        contents: bytemuck::bytes_of(&pack_params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let pack_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Pack P010 BGL"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pack_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Pack P010 BG"),
        layout: &pack_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&pq_view) },
            wgpu::BindGroupEntry { binding: 1, resource: p010_gpu_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: pack_params_buf.as_entire_binding() },
        ],
    });
    let pack_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Pack P010 PL"),
        bind_group_layouts: &[&pack_bgl],
        push_constant_ranges: &[],
    });
    let pack_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Pack P010 Compute"),
        layout: Some(&pack_pl),
        module: &hifuu_shader,
        entry_point: Some("cs_pack_p010"),
        compilation_options: Default::default(),
        cache: None,
    });

    let dot_instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Billboard Instance Buffer"),
        size: (MAX_DOTS * std::mem::size_of::<BillboardDot>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // 5. Headless egui + CJK fonts + Cover texture + AMLL Lyrics Renderer
    let egui_ctx = egui::Context::default();
    install_system_fonts(&egui_ctx);
    let mut egui_renderer = egui_wgpu::Renderer::new(&device, UI_OVERLAY_FORMAT, None, 1, false);
    let mut lyrics_renderer = AmllLyricsRenderer::default();

    let cover_path = args
        .cover
        .clone()
        .unwrap_or_else(|| args.assets_dir.join("covers/hifuu_gold_cover_restored.png"));
    let cover_bytes = std::fs::read(&cover_path).ok();
    let load_egui_tex = |p: &Path, name: &str| -> Option<egui::TextureHandle> {
        let bytes = std::fs::read(p).ok()?;
        let img = image::load_from_memory(&bytes).ok()?.to_rgba8();
        let size = [img.width() as usize, img.height() as usize];
        let color_img = egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw());
        Some(egui_ctx.load_texture(name, color_img, egui::TextureOptions::LINEAR))
    };
    let cover_tex = load_egui_tex(&cover_path, "export_cover");
    let emblem_tex = load_egui_tex(
        &args.assets_dir.join("transparent/kairo_emblem_gold_alpha.png"),
        "kairo_emblem",
    );
    let rail_arcs_tex = load_egui_tex(
        &args.assets_dir.join("transparent/golden_rail_arcs_alpha.png"),
        "golden_rail_arcs",
    );
    let yukari_tex = load_egui_tex(
        &args.assets_dir.join("transparent/yukari_tracks_alpha.png"),
        "yukari_tracks",
    );

    // 6. Initialize DSP + VisualizerScene (seeded with album palette!)
    let dsp_cfg = PrismatonConfig::default();
    let mut dsp = PrismatonDsp::new(sr as f32, dsp_cfg);
    let mut beat_det = BeatDetector::new();
    let mut vocal_det = CenterVocalDetector::new(sr as f32);

    let mut scene = VisualizerScene::new();
    scene.config = VisualConfig::default();
    scene.config.bloom_intensity = 0.78;
    scene.config.brightness_gain = 1.08;
    // Unhurried, contemplative long-shot cinematography for the poetic Hiroshige 36 ballad!
    scene.config.camera_pace = CameraSequencePace::Long;

    let mut accent_rgb = [0.88_f32, 0.74, 0.48];
    if let Some(ref bytes) = cover_bytes {
        if let Ok(atmo) = extract_atmosphere_from_bytes(bytes) {
            accent_rgb = [atmo.stops[1][0], atmo.stops[1][1], atmo.stops[1][2]];
            scene.set_cover_atmosphere(&atmo);
        }
    }

    // Warm up DSP for 1.5s before `start_sec` so spectrum/beat envelopes start naturally!
    let warmup_start = (args.start_sec - 1.5).max(0.0);
    let warmup_frames = ((args.start_sec - warmup_start) * fps as f64).round() as u64;
    let mut mono_buf = Vec::with_capacity(4096);

    let step_audio_frame = |frame_idx_sec: f64,
                            dsp: &mut PrismatonDsp,
                            beat_det: &mut BeatDetector,
                            vocal_det: &mut CenterVocalDetector,
                            mono_buf: &mut Vec<f32>|
     -> AudioFrameMetrics {
        let s0 = (frame_idx_sec * sr as f64) as usize;
        let s1 = (((frame_idx_sec + 1.0 / fps as f64) * sr as f64) as usize).min(total_audio_frames);
        mono_buf.clear();
        let mut sum_sq = 0.0_f32;
        let mut peak = 0.0_f32;
        if s0 < s1 {
            for f in s0..s1 {
                let [l, r] = track.samples[f];
                vocal_det.feed_stereo(l, r);
                let m = 0.5 * (l + r);
                mono_buf.push(m);
                sum_sq += m * m;
                peak = peak.max(l.abs().max(r.abs()));
            }
        }
        let n = mono_buf.len().max(1);
        let rms = (sum_sq / n as f32).sqrt();
        let block_dt = n as f64 / sr.max(1) as f64;

        dsp.process_mono(mono_buf);
        let spectrum = *dsp.spectrum();
        let spectrum_db = *dsp.spectrum_db();
        let (spectral_flux, bass_energy, beat_counter, beat_strength, estimated_bpm) =
            beat_det.update(&spectrum, block_dt);
        let (vocal_presence, vocal_onset) = vocal_det.finish_block(block_dt as f32);

        AudioFrameMetrics {
            spectrum,
            spectrum_db,
            active_bands: dsp.active_bands(),
            rms,
            peak,
            bass_energy,
            spectral_flux,
            beat_counter,
            beat_strength,
            estimated_bpm,
            vocal_presence,
            vocal_onset,
            sample_rate: sr as f32,
        }
    };

    for wf in 0..warmup_frames {
        let t_sec = warmup_start + wf as f64 / fps as f64;
        let m = step_audio_frame(
            t_sec,
            &mut dsp,
            &mut beat_det,
            &mut vocal_det,
            &mut mono_buf,
        );
        scene.update(dt, &m, None, Some((t_sec / duration_secs.max(1.0)) as f32));
    }

    // 7. Spawn FFmpeg VAAPI 10-bit HDR10 HEVC + Lossless FLAC MKV encoder
    if let Some(parent) = args.output.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let size_arg = format!("{w}x{h}");
    let fps_arg = fps.to_string();
    let start_arg = format!("{:.3}", args.start_sec);
    let dur_arg = format!("{:.3}", args.duration_sec);
    let bv_arg = format!("{}M", args.bitrate_mbps);
    let maxrate_arg = format!("{}M", args.bitrate_mbps + 6);

    let mut ffmpeg = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "warning",
            "-y",
            "-vaapi_device",
            "/dev/dri/renderD128",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "p010le",
            "-s",
            &size_arg,
            "-r",
            &fps_arg,
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-colorspace",
            "bt2020nc",
            "-color_range",
            "tv",
            "-i",
            "pipe:0",
            "-ss",
            &start_arg,
            "-t",
            &dur_arg,
            "-i",
            args.audio.to_str().unwrap(),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            "format=p010le,hwupload",
            "-c:v",
            "hevc_vaapi",
            "-profile:v",
            "main10",
            "-rc_mode",
            "VBR",
            "-b:v",
            &bv_arg,
            "-maxrate",
            &maxrate_arg,
            "-bsf:v",
            "hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9",
            "-c:a",
            "flac",
            "-af",
            &format!("apad=whole_dur={:.3}", args.duration_sec),
            "-compression_level",
            "8",
            "-f",
            "matroska",
            args.output.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .spawn()
        .expect("Failed to spawn ffmpeg");
    let mut ff_stdin = ffmpeg.stdin.take().expect("ffmpeg stdin missing");

    // 8. Main Deterministic 60fps 4K/1080p HDR10 Frame Loop
    let ppp = (w as f32 / 1920.0).max(1.0);
    let logical_w = w as f32 / ppp;
    let logical_h = h as f32 / ppp;
    let aspect = w as f32 / h as f32;
    let mut scroll_phase: f32 = 0.0;

    for frame_i in 0..total_frames {
        let local_t = frame_i as f64 / fps as f64;
        let t_sec = args.start_sec + local_t;
        let frac = (frame_i as f32 / total_frames.max(1) as f32).clamp(0.0, 1.0);

        let metrics = step_audio_frame(
            t_sec,
            &mut dsp,
            &mut beat_det,
            &mut vocal_det,
            &mut mono_buf,
        );
        let lyric_phrase = lyrics.active_index_at(t_sec).map(|idx| {
            let line = &lyrics.lines[idx];
            let p = ((t_sec - line.time_sec) / (line.end_sec - line.time_sec).max(0.25))
                .clamp(0.0, 1.0) as f32;
            (idx, p)
        });
        scene.update(
            dt,
            &metrics,
            lyric_phrase,
            Some((t_sec / duration_secs.max(1.0)) as f32),
        );

        // Update Camera & Billboard instances
        let cam_u = CameraUniform::from_scene(&scene, aspect);
        queue.write_buffer(&camera_buffer, 0, bytemuck::bytes_of(&cam_u));
        let dot_count = scene.dots.len().min(MAX_DOTS);
        if dot_count > 0 {
            queue.write_buffer(
                &dot_instance_buffer,
                0,
                bytemuck::cast_slice(&scene.dots[..dot_count]),
            );
        }

        // Update Hifuu HDR10 Composite Uniforms (Full 5-min Hiroshige 36 narrative arc when `--full-finale`!)
        let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
            let t = ((x - e0) / (e1 - e0).max(1e-5)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let (sun_deg, empty_mix, train_op, sky_mix, sea_gain, sky_reveal, train_speed, moon_vis) = if args.full_finale {
            let t = local_t as f32;
            // 0.0..1.8s: Pure Obsidian Black intro (ONLY UI Hero Card + emerging 3D Light-Sea!)
            // 1.8..5.5s: Opening rail sound kicks in -> train carriage, Renko/Maribel & twilight vista reveal!
            let intro_reveal = smoothstep(1.8, 5.6, t);
            // Physical train velocity synced to FLAC rail sound:
            //   accelerates smoothly 1.5s..7.0s, cruises 7.0s..280.0s, brakes to station stop 280.0s..300.5s!
            let accel = smoothstep(1.5, 7.0, t);
            let decel = 1.0 - smoothstep(280.0, 300.5, t);
            let speed = accel * decel;

            let sun = if t < 45.0 {
                -1.5 + (-8.0 - (-1.5)) * (t / 45.0)
            } else if t < 150.0 {
                -8.0 + (-21.0 - (-8.0)) * ((t - 45.0) / 105.0)
            } else {
                -21.0 - 4.0 * ((t - 150.0) / 160.0).clamp(0.0, 1.0)
            };
            let sk_mix = smoothstep(65.0, 150.0, t);
            let emp_smooth = smoothstep(262.0, 292.0, t);
            let epilogue_fade = 1.0 - smoothstep(299.0, 306.5, t);
            let tr_op = args.train_opacity * intro_reveal * epilogue_fade;
            // 3D Light-Sea emerges softly from t=0.4s even during pure black intro, then dims for Epilogue
            let sea_intro = smoothstep(0.4, 3.2, t);
            let sg = 1.12 * sea_intro * (0.18 + 0.82 * epilogue_fade);
            // Fade moon cleanly before Yukari Staff Epilogue so it never overlaps credits text!
            let m_vis = intro_reveal * (1.0 - smoothstep(298.0, 303.5, t));
            (sun, emp_smooth, tr_op, sk_mix, sg, intro_reveal * (0.25 + 0.75 * epilogue_fade), speed, m_vis)
        } else {
            let sun = args.sun_start_deg + (args.sun_end_deg - args.sun_start_deg) * frac;
            let emp = args.empty_start + (args.empty_end - args.empty_start) * frac;
            (sun, emp, args.train_opacity, args.skyline_mix, 1.10, 1.0, 1.0, 1.0)
        };
        scroll_phase += train_speed * 0.022 * dt;

        let hifuu_u = HifuuUniforms {
            u0: [
                local_t as f32,
                sun_deg.to_radians(),
                train_op,
                empty_mix,
            ],
            u1: [
                scene.effective_bloom(),
                scene.config.brightness_gain,
                scene.config.chroma_compensation,
                sky_mix,
            ],
            u2: [scroll_phase, 0.65, sea_gain, 1.08],
            u3: [sky_reveal, train_speed, moon_vis, 950.0],
        };
        queue.write_buffer(&hifuu_uniform_buf, 0, bytemuck::bytes_of(&hifuu_u));

        // Build 4K egui overlay (Opening Booklet Track Card + Bilingual AMLL Lyrics)
        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(logical_w, logical_h))),
            time: Some(local_t),
            ..Default::default()
        };
        let full_output = egui_ctx.run(raw_input, |ctx| {
            // Smooth intro showcase card (0.3s -> 4.6s) then compact corner info badge
            let first_lyric_t = lyrics
                .lines
                .first()
                .map(|l| l.time_sec)
                .unwrap_or(999.0);
            let show_hero = t_sec < (first_lyric_t - 0.8).max(args.start_sec + 3.2);
            let hero_alpha = if show_hero {
                ((local_t as f32 - 0.25) / 0.85).clamp(0.0, 1.0)
            } else {
                (1.0 - ((t_sec - (first_lyric_t - 0.8)) as f32 / 0.9).clamp(0.0, 1.0)).max(0.0)
            };

            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("kairo_remake_hud"),
            ));

            // 1) Center-upper Hero Booklet Card during intro before lyrics start
            if hero_alpha > 0.01 {
                let a = hero_alpha * hero_alpha * (3.0 - 2.0 * hero_alpha);
                let cx = logical_w * 0.5;
                let cy = logical_h * 0.34;
                let cover_sz = 164.0;
                let card_w = 720.0;
                let x_left = cx - card_w * 0.5;

                // Sweeping Golden 5-line Musical Staff Arc behind the opening track card!
                if let Some(ref arc_t) = rail_arcs_tex {
                    let arc_w = 1040.0;
                    let arc_h = arc_w * (302.0 / 2400.0);
                    let arect = Rect::from_center_size(
                        Pos2::new(cx, cy + 124.0),
                        Vec2::new(arc_w, arc_h),
                    );
                    painter.image(
                        arc_t.id(),
                        arect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::from_rgba_unmultiplied(255, 240, 210, (a * 165.0) as u8),
                    );
                }

                if let Some(ref tex) = cover_tex {
                    let crect = Rect::from_min_size(
                        Pos2::new(x_left, cy - cover_sz * 0.5),
                        Vec2::splat(cover_sz),
                    );
                    painter.image(
                        tex.id(),
                        crect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::from_rgba_unmultiplied(255, 255, 255, (a * 255.0) as u8),
                    );
                }
                let tx = x_left + cover_sz + 28.0;
                let c_title = Color32::from_rgba_unmultiplied(252, 248, 240, (a * 255.0) as u8);
                let c_sub = Color32::from_rgba_unmultiplied(232, 216, 184, (a * 238.0) as u8);
                let c_meta = Color32::from_rgba_unmultiplied(198, 190, 180, (a * 210.0) as u8);

                painter.text(
                    Pos2::new(tx, cy - 42.0),
                    Align2::LEFT_CENTER,
                    &args.title,
                    FontId::new(38.0, FontFamily::Proportional),
                    c_title,
                );
                painter.text(
                    Pos2::new(tx, cy + 4.0),
                    Align2::LEFT_CENTER,
                    &args.original_music,
                    FontId::new(20.0, FontFamily::Proportional),
                    c_sub,
                );
                painter.text(
                    Pos2::new(tx, cy + 36.0),
                    Align2::LEFT_CENTER,
                    format!("{}  ·  {}", args.circle, args.credits_line),
                    FontId::new(16.0, FontFamily::Proportional),
                    c_meta,
                );
                // Delicate Kairo Gold Gear-Note Emblem beside the opening card
                if let Some(ref em_t) = emblem_tex {
                    let erect = Rect::from_center_size(
                        Pos2::new(cx, cy - 118.0),
                        Vec2::splat(42.0),
                    );
                    painter.image(
                        em_t.id(),
                        erect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::from_rgba_unmultiplied(255, 242, 212, (a * 200.0) as u8),
                    );
                }
            }

            // 2) Subtle low-intrusion top-left booklet badge once lyrics take over
            let epilogue_hide = if args.full_finale {
                1.0 - ((local_t as f32 - 296.0) / 4.0).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let badge_alpha = (1.0 - hero_alpha) * ((local_t as f32 - 0.5) / 1.0).clamp(0.0, 1.0) * epilogue_hide;
            if badge_alpha > 0.01 {
                let a = badge_alpha * 0.86;
                let bx = 128.0;
                let by = 36.0;
                if let Some(ref tex) = cover_tex {
                    let crect = Rect::from_min_size(Pos2::new(bx, by), Vec2::splat(40.0));
                    painter.rect_filled(
                        crect.expand(2.0),
                        CornerRadius::same(8),
                        Color32::from_rgba_unmultiplied(10, 12, 20, (a * 140.0) as u8),
                    );
                    painter.image(
                        tex.id(),
                        crect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::from_rgba_unmultiplied(255, 255, 255, (a * 245.0) as u8),
                    );
                }
                painter.text(
                    Pos2::new(bx + 52.0, by + 11.0),
                    Align2::LEFT_CENTER,
                    &args.title,
                    FontId::new(16.0, FontFamily::Proportional),
                    Color32::from_rgba_unmultiplied(248, 244, 236, (a * 240.0) as u8),
                );
                painter.text(
                    Pos2::new(bx + 52.0, by + 30.0),
                    Align2::LEFT_CENTER,
                    &args.original_music,
                    FontId::new(12.0, FontFamily::Proportional),
                    Color32::from_rgba_unmultiplied(214, 202, 182, (a * 200.0) as u8),
                );
            }

            // 3) Bilingual AMLL Lyrics DEAD-CENTER inside the upper-center window sky!
            let lyric_alpha = (1.0 - hero_alpha * 0.92).clamp(0.0, 1.0) * epilogue_hide;
            lyrics_renderer.draw(
                ctx,
                &lyrics,
                1,
                t_sec,
                dt,
                accent_rgb,
                &metrics,
                true,
                true,
                lyric_alpha,
                18.0,
                logical_w,
            );

            // 4) Finale Yukari on Tracks + Editorial Luxury Artbook Staff & Band Acknowledgements Epilogue!
            if args.full_finale && local_t > 301.0 {
                let ep_t = (local_t - 301.0) as f32;
                let ep_in = (ep_t / 2.8).clamp(0.0, 1.0);
                let ep_out = (1.0 - ((ep_t - 15.0) / 3.0).clamp(0.0, 1.0)).max(0.0);
                let a = (ep_in * ep_in * (3.0 - 2.0 * ep_in)) * ep_out;
                if a > 0.01 {
                    let cx = logical_w * 0.5;
                    let cy = logical_h * 0.5;
                    let c_gold = Color32::from_rgba_unmultiplied(232, 198, 138, (a * 245.0) as u8);
                    let c_gold_soft = Color32::from_rgba_unmultiplied(212, 182, 128, (a * 165.0) as u8);
                    let c_gold_line = Color32::from_rgba_unmultiplied(218, 186, 128, (a * 88.0) as u8);
                    let c_ivory = Color32::from_rgba_unmultiplied(244, 239, 230, (a * 240.0) as u8);
                    let c_role = Color32::from_rgba_unmultiplied(176, 168, 158, (a * 190.0) as u8);

                    // Left Zone: Kairo Emblem hovering delicately above Yukari on the Railroad Tracks
                    let lx = cx - 355.0;
                    if let Some(ref em) = emblem_tex {
                        let erect = Rect::from_center_size(Pos2::new(lx, cy - 270.0), Vec2::splat(36.0));
                        painter.image(
                            em.id(),
                            erect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::from_rgba_unmultiplied(238, 206, 148, (a * 185.0) as u8),
                        );
                    }
                    if let Some(ref yk) = yukari_tex {
                        let yrect = Rect::from_center_size(Pos2::new(lx, cy + 20.0), Vec2::splat(490.0));
                        painter.image(
                            yk.id(),
                            yrect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::from_rgba_unmultiplied(240, 228, 206, (a * 228.0) as u8),
                        );
                    }

                    // Architectural 1px antique-gold vertical divider separating illustration & typography
                    let div_x = cx - 55.0;
                    painter.line_segment(
                        [Pos2::new(div_x, cy - 285.0), Pos2::new(div_x, cy + 285.0)],
                        egui::Stroke::new(1.0_f32, c_gold_line),
                    );

                    // Right Zone: Editorial Film / Artbook Typography
                    let rx = cx + 18.0;
                    let mut y = cy - 278.0;

                    // Small-caps wide-tracked kicker
                    painter.text(
                        Pos2::new(rx, y),
                        Align2::LEFT_TOP,
                        "F I N A L   T R A C K   ·   H I R O S H I G E   N O . 3 6",
                        FontId::new(11.5, FontFamily::Proportional),
                        c_gold_soft,
                    );
                    y += 28.0;

                    // Graceful two-line display album title
                    painter.text(
                        Pos2::new(rx, y),
                        Align2::LEFT_TOP,
                        "The world is too small(wide)",
                        FontId::new(30.0, FontFamily::Proportional),
                        c_gold,
                    );
                    y += 38.0;
                    painter.text(
                        Pos2::new(rx, y),
                        Align2::LEFT_TOP,
                        "we are to live comfortably.",
                        FontId::new(26.0, FontFamily::Proportional),
                        c_ivory,
                    );
                    y += 38.0;

                    // Sweeping Golden 5-Line Musical Staff Arc underlining the title block
                    if let Some(ref arc_t) = rail_arcs_tex {
                        let arc_w = 560.0;
                        let arc_h = arc_w * (302.0 / 2400.0);
                        let arect = Rect::from_min_size(Pos2::new(rx - 18.0, y - 10.0), Vec2::new(arc_w, arc_h));
                        painter.image(
                            arc_t.id(),
                            arect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::from_rgba_unmultiplied(240, 212, 158, (a * 140.0) as u8),
                        );
                    }
                    y += 46.0;

                    // Section 1: Band (`回路 -kairo-`) in airy 2x2 editorial grid (small role above large name)
                    painter.text(
                        Pos2::new(rx, y),
                        Align2::LEFT_TOP,
                        "回路  - k a i r o -",
                        FontId::new(13.0, FontFamily::Proportional),
                        c_gold_soft,
                    );
                    y += 26.0;
                    let band_grid = [
                        (0.0, 0.0, "VOCAL", "556t"),
                        (260.0, 0.0, "GUITAR", "ke   ·   ZAAKUN"),
                        (0.0, 52.0, "BASS", "megane<scream>"),
                        (260.0, 52.0, "DRUMS", "麿"),
                    ];
                    for (dx, dy, role, name) in band_grid {
                        painter.text(
                            Pos2::new(rx + dx, y + dy),
                            Align2::LEFT_TOP,
                            role,
                            FontId::new(10.5, FontFamily::Proportional),
                            c_role,
                        );
                        painter.text(
                            Pos2::new(rx + dx, y + dy + 15.0),
                            Align2::LEFT_TOP,
                            name,
                            FontId::new(18.0, FontFamily::Proportional),
                            c_ivory,
                        );
                    }
                    y += 116.0;

                    // Fine antique-gold horizontal hairline rule
                    painter.line_segment(
                        [Pos2::new(rx, y), Pos2::new(rx + 540.0, y)],
                        egui::Stroke::new(0.8_f32, c_gold_line),
                    );
                    y += 20.0;

                    // Section 2: Production, Illustration & Original Music
                    let staff_rows = [
                        ("PRODUCE · MIX · MASTER", "ke"),
                        ("COVER ILLUSTRATION", "カヲル"),
                        ("BOOKLET ILLUSTRATION", "Kaoru Yoshida"),
                        ("ART DIRECTION & DESIGN", "Shinpei Fujishiro"),
                        ("ORIGINAL MUSIC", "ZUN (上海アリス幻樂団)  ·  あきやまうに"),
                    ];
                    for (role, name) in staff_rows {
                        painter.text(
                            Pos2::new(rx, y + 2.0),
                            Align2::LEFT_TOP,
                            role,
                            FontId::new(11.0, FontFamily::Proportional),
                            c_role,
                        );
                        painter.text(
                            Pos2::new(rx + 215.0, y),
                            Align2::LEFT_TOP,
                            name,
                            FontId::new(15.5, FontFamily::Proportional),
                            c_ivory,
                        );
                        y += 30.0;
                    }

                    // Bottom Colophon
                    y += 18.0;
                    painter.text(
                        Pos2::new(rx, y),
                        Align2::LEFT_TOP,
                        "2014.11.24 博麗神社秋季例大祭1   ·   ©2014 kairo   ·   Arualis HDR10",
                        FontId::new(11.5, FontFamily::Proportional),
                        c_gold_soft,
                    );
                }
            }
        });

        let clipped_primitives = egui_ctx.tessellate(full_output.shapes, ppp);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [w, h],
            pixels_per_point: ppp,
        };
        for (id, delta) in &full_output.textures_delta.set {
            egui_renderer.update_texture(&device, &queue, *id, delta);
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Offline HDR10 Frame Encoder"),
        });

        egui_renderer.update_buffers(&device, &queue, &mut encoder, &clipped_primitives, &screen_desc);

        // Pass 1: Render 3D Light-Sea (Grid + Billboards) into 4K HDR Scene
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("3D Light-Sea HDR"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&grid_pipeline);
            rp.set_bind_group(0, &camera_bg, &[]);
            rp.draw(0..6, 0..1);
            if dot_count > 0 {
                rp.set_pipeline(&billboard_pipeline);
                rp.set_bind_group(0, &camera_bg, &[]);
                rp.set_vertex_buffer(0, dot_instance_buffer.slice(..));
                rp.draw(0..4, 0..dot_count as u32);
            }
        }

        // Pass 2: 4-Mip Jimenez Dual-Filter Bloom Pyramid
        for i in 0..4 {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Bloom Down"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &mips[i],
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&downsample_pipeline);
            rp.set_bind_group(0, &down_bgs[i], &[]);
            rp.draw(0..3, 0..1);
        }
        for (idx, target_mip) in [2usize, 1, 0].into_iter().enumerate() {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Bloom Up"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &mips[target_mip],
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&upsample_pipeline);
            rp.set_bind_group(0, &up_bgs[idx], &[]);
            rp.draw(0..3, 0..1);
        }

        // Pass 3: Render 4K egui UI overlay (Lyrics + Booklet Card)
        {
            let rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("4K UI Overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &ui_overlay_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut rp = rp.forget_lifetime();
            egui_renderer.render(&mut rp, &clipped_primitives, &screen_desc);
        }

        // Pass 4: Composite Physical Atmosphere + Clouds + Skyline + Light-Sea + Hifuu Train + UI -> BT.2020 PQ
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Hifuu HDR10 Composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &pq_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&hifuu_pipeline);
            rp.set_bind_group(0, &hifuu_bg, &[]);
            rp.draw(0..3, 0..1);
        }

        // Pass 5: GPU Compute Pack BT.2020 PQ -> exact 10-bit `p010le` YUV 4:2:0
        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Pack P010LE"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&pack_pipeline);
            cp.set_bind_group(0, &pack_bg, &[]);
            let wg_x = (w / 2).div_ceil(8);
            let wg_y = (h / 2).div_ceil(8);
            cp.dispatch_workgroups(wg_x, wg_y, 1);
        }

        encoder.copy_buffer_to_buffer(&p010_gpu_buf, 0, &p010_staging, 0, p010_bytes);
        queue.submit(Some(encoder.finish()));

        // Read back 24.8 MB `p010le` frame and pipe straight to FFmpeg VAAPI
        let slice = p010_staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().expect("Failed to map P010 staging buffer");
        {
            let data = slice.get_mapped_range();
            ff_stdin
                .write_all(&data)
                .expect("Failed writing frame to ffmpeg stdin");
        }
        p010_staging.unmap();

        for id in &full_output.textures_delta.free {
            egui_renderer.free_texture(id);
        }

        if (frame_i + 1) % (fps as u64 * 5) == 0 || frame_i + 1 == total_frames {
            let elapsed = t_wall_start.elapsed().as_secs_f64();
            let cur_fps = (frame_i + 1) as f64 / elapsed.max(0.01);
            println!(
                "[Progress] {}/{} frames ({:.0}%) | {:.1} fps | elapsed {:.1}s",
                frame_i + 1,
                total_frames,
                100.0 * (frame_i + 1) as f64 / total_frames as f64,
                cur_fps,
                elapsed
            );
        }
    }

    drop(ff_stdin);
    let status = ffmpeg.wait().expect("Failed waiting for ffmpeg");
    if !status.success() {
        panic!("ffmpeg exited with status {status}");
    }
    println!(
        "[Done] Exported 4K HDR10 MKV to {} in {:.1}s!",
        args.output.display(),
        t_wall_start.elapsed().as_secs_f64()
    );
}
