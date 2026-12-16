use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;
use winit::window::Window;

use crate::visual::{BillboardDot, CameraUniform, VisualizerScene};

const MAX_DOTS: usize = 65_536;
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const UI_OVERLAY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CompositeUniforms {
    params: [f32; 4],
    dock_rect: [f32; 4],
    dock_style: [f32; 4],
    drawer_rect: [f32; 4],
    drawer_style: [f32; 4],
    bg_col0: [f32; 4],
    bg_col1: [f32; 4],
    bg_col2: [f32; 4],
    glass_tuning: [f32; 4],
    /// Album color-infusion radial wave: `[origin_u, origin_v, radius_norm (0..1), strength (0..1)]`
    ripple: [f32; 4],
    /// Platform HDR scRGB calibration: `[ui_white_scale, scene_hdr_gain, rim_hdr_gain, 0.0]`
    hdr_calib: [f32; 4],
}

/// Optional GPU-frosted liquid-glass capsule/card region reported by the HUD each frame (in logical points).
#[derive(Clone, Copy, Debug, Default)]
pub struct DockGlassSpec {
    pub center_x: f32,
    pub center_y: f32,
    pub half_w: f32,
    pub half_h: f32,
    pub corner_radius: f32,
    pub alpha: f32,
}

/// Combined GPU HUD glass rects + ambient showcase boost + album color-infusion ripple.
#[derive(Clone, Copy, Debug, Default)]
pub struct HudGlassSpecs {
    pub dock: DockGlassSpec,
    pub drawer: DockGlassSpec,
    /// `0.0..1.0` ambient album-aurora lift when paused / song finished / showcase visible.
    pub showcase_boost: f32,
    /// `[origin_u, origin_v, eased_progress (0..1), active_strength (0..1)]`
    pub color_ripple: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct MipParams {
    texel_size: [f32; 2],
    threshold: f32,
    radius: f32,
}

/// 4-level UE5/Jimenez Dual-Filter Bloom pyramid (`1/2`, `1/4`, `1/8`, `1/16` res).
struct BloomPyramid {
    hdr_view: wgpu::TextureView,
    ui_overlay_view: wgpu::TextureView,
    mips: [wgpu::TextureView; 4],
    down_bgs: [wgpu::BindGroup; 4], // hdr->m0, m0->m1, m1->m2, m2->m3
    up_bgs: [wgpu::BindGroup; 3],   // m3->m2, m2->m1, m1->m0 (additive!)
    composite_bg: wgpu::BindGroup,
}

/// `wgpu` HDR + 4-Mip Jimenez/Tent Pyramid Bloom renderer.
pub struct Renderer {
    #[allow(dead_code)]
    instance: wgpu::Instance,
    #[allow(dead_code)]
    adapter: wgpu::Adapter,
    pub surface: wgpu::Surface<'static>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
    pub size: winit::dpi::PhysicalSize<u32>,
    pending_size: Option<winit::dpi::PhysicalSize<u32>>,

    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,

    grid_pipeline: wgpu::RenderPipeline,
    billboard_pipeline: wgpu::RenderPipeline,

    downsample_pipeline: wgpu::RenderPipeline,
    upsample_pipeline: wgpu::RenderPipeline,
    composite_pipeline_sdr: wgpu::RenderPipeline,
    composite_pipeline_hdr: Option<wgpu::RenderPipeline>,
    sdr_format: wgpu::TextureFormat,
    pub hdr_surface_supported: bool,
    current_hdr_active: bool,
    #[cfg(target_os = "windows")]
    win_hwnd: Option<isize>,
    #[cfg(target_os = "windows")]
    hdr_format_capable: bool,
    #[cfg(target_os = "windows")]
    win_sdr_white_scale: f32,
    #[cfg(target_os = "windows")]
    last_hdr_probe: std::time::Instant,

    mip_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,
    linear_sampler: wgpu::Sampler,
    composite_uniform: wgpu::Buffer,
    pyramid: BloomPyramid,

    dot_instance_buffer: wgpu::Buffer,
    pub egui_renderer: egui_wgpu::Renderer,
}

impl Renderer {
    pub async fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        #[cfg(target_os = "windows")]
        let win_hwnd = win_hdr::extract_hwnd(&window);

        #[cfg(target_os = "android")]
        let backends = wgpu::Backends::VULKAN | wgpu::Backends::GL;
        #[cfg(not(target_os = "android"))]
        let backends = wgpu::Backends::PRIMARY;

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let surface = instance
            .create_surface(window)
            .expect("Failed to create wgpu surface");

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .expect("Failed to find a suitable GPU adapter");

        #[cfg(target_os = "android")]
        let required_limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
        #[cfg(not(target_os = "android"))]
        let required_limits = wgpu::Limits::default();

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("Prismaton GPU Device"),
                    required_features: wgpu::Features::empty(),
                    required_limits,
                    memory_hints: Default::default(),
                },
                None,
            )
            .await
            .expect("Failed to create GPU device");

        let caps = surface.get_capabilities(&adapter);
        let sdr_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        #[cfg_attr(target_os = "android", allow(unused_variables))]
        let hdr_format_capable = caps.formats.contains(&wgpu::TextureFormat::Rgba16Float);
        #[cfg(target_os = "windows")]
        let win_hdr_info = win_hdr::query_monitor_hdr_info(win_hwnd);
        #[cfg(target_os = "windows")]
        let hdr_surface_supported = hdr_format_capable && win_hdr_info.hdr_enabled;
        // On Android, exposing an uncalibrated Rgba16Float scRGB swapchain without Android
        // SurfaceControl HDR headroom negotiation causes the OS HDR brightness manager to fight
        // with in-app brightness/bloom controls. Keep the internal 16-bit Linear BT.2020 + AgX
        // pipeline and present cleanly to sRGB!
        #[cfg(target_os = "android")]
        let hdr_surface_supported = false;
        #[cfg(not(any(target_os = "windows", target_os = "android")))]
        let hdr_surface_supported = hdr_format_capable;

        #[cfg(target_os = "windows")]
        log::info!(
            "Surface formats: {:?} (sdr={:?}, rgba16f_capable={}, win_hdr_enabled={}, sdr_white={:.2}x / {:.0} nits)",
            caps.formats,
            sdr_format,
            hdr_format_capable,
            win_hdr_info.hdr_enabled,
            win_hdr_info.sdr_white_scale,
            win_hdr_info.sdr_white_scale * 80.0,
        );
        #[cfg(not(target_os = "windows"))]
        log::info!(
            "Surface formats: {:?} (sdr={:?}, hdr_scrgb_supported={})",
            caps.formats,
            sdr_format,
            hdr_surface_supported
        );
        let format = sdr_format;

        // Prefer Mailbox on desktop (zero-tearing VSync without blocking Wayland/KWin resize!),
        // and Fifo on Android (SurfaceFlinger native VSync, avoids thermal throttling / driver quirks).
        #[cfg(target_os = "android")]
        let present_mode = wgpu::PresentMode::Fifo;
        #[cfg(not(target_os = "android"))]
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 1,
        };
        surface.configure(&device, &config);

        let camera_uniform = CameraUniform::zeroed();
        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Camera Uniform"),
            contents: bytemuck::bytes_of(&camera_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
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

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Camera Bind Group"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Prismaton AC8 HDR Pyramid Bloom Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Scene Pipeline Layout"),
            bind_group_layouts: &[&camera_bgl],
            push_constant_ranges: &[],
        });

        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };

        // 1. Exact Dot-Aligned Perspective Floor Grid -> HDR_FORMAT
        let grid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Floor Grid Pipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_grid"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_grid"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 2. Crisp HDR Billboard Orbs & Soft Vertical Light Beams -> HDR_FORMAT
        let dot_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<BillboardDot>() as wgpu::BufferAddress,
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
        };

        let billboard_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("HDR Crisp Orb & Beam Pipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_billboard"),
                buffers: &[dot_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_billboard"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(additive_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 3. 4-Mip Pyramid Bloom Pipelines
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Pyramid Linear Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let mip_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Bloom Mip BGL"),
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

        let mip_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Bloom Mip Layout"),
            bind_group_layouts: &[&mip_bgl],
            push_constant_ranges: &[],
        });

        let downsample_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Bloom Downsample Pipeline"),
            layout: Some(&mip_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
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

        // Upsample blends ADDITIVELY onto the finer mip level (exact Jimenez/UE5 tent accumulation!)
        let upsample_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Bloom Upsample Pipeline"),
            layout: Some(&mip_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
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

        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Composite BGL"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let composite_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Composite Layout"),
            bind_group_layouts: &[&composite_bgl],
            push_constant_ranges: &[],
        });

        let mk_composite = |target_fmt: wgpu::TextureFormat, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&composite_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_composite"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_fmt,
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
            })
        };

        let composite_pipeline_sdr = mk_composite(sdr_format, "AgX SDR Composite Pipeline");
        let composite_pipeline_hdr = if hdr_surface_supported {
            Some(mk_composite(
                wgpu::TextureFormat::Rgba16Float,
                "AgX HDR scRGB Composite Pipeline",
            ))
        } else {
            None
        };

        let composite_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Composite Params"),
            contents: bytemuck::bytes_of(&CompositeUniforms {
                params: [1.0, 1.05, 0.0, 1.15],
                dock_rect: [0.0; 4],
                dock_style: [0.0; 4],
                drawer_rect: [0.0; 4],
                drawer_style: [0.0; 4],
                bg_col0: [0.0; 4],
                bg_col1: [0.0; 4],
                bg_col2: [0.0; 4],
                glass_tuning: [2.1, 0.92, 0.28, 0.09],
                ripple: [0.5, 0.5, 1.0, 0.0],
                hdr_calib: [1.0, 1.65, 1.4, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let pyramid = create_bloom_pyramid(
            &device,
            config.width,
            config.height,
            &mip_bgl,
            &composite_bgl,
            &linear_sampler,
            &composite_uniform,
        );

        let dot_instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Billboard Dot & Beam Buffer"),
            size: (MAX_DOTS * std::mem::size_of::<BillboardDot>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Single offscreen Rgba8UnormSrgb egui renderer — composited linearly in fs_composite
        // so both SDR and HDR (Rgba16Float scRGB) get crisp sRGB-decoded UI without milky washout!
        let egui_renderer = egui_wgpu::Renderer::new(&device, UI_OVERLAY_FORMAT, None, 1, false);

        Self {
            instance,
            adapter,
            surface,
            device,
            queue,
            config,
            size,
            pending_size: None,
            camera_buffer,
            camera_bind_group,
            grid_pipeline,
            billboard_pipeline,
            downsample_pipeline,
            upsample_pipeline,
            composite_pipeline_sdr,
            composite_pipeline_hdr,
            sdr_format,
            hdr_surface_supported,
            current_hdr_active: false,
            #[cfg(target_os = "windows")]
            win_hwnd,
            #[cfg(target_os = "windows")]
            hdr_format_capable,
            #[cfg(target_os = "windows")]
            win_sdr_white_scale: win_hdr_info.sdr_white_scale,
            #[cfg(target_os = "windows")]
            last_hdr_probe: std::time::Instant::now(),
            mip_bgl,
            composite_bgl,
            linear_sampler,
            composite_uniform,
            pyramid,
            dot_instance_buffer,
            egui_renderer,
        }
    }

    /// Recreate the `wgpu::Surface` after Android `suspended()` -> `resumed()` lifecycle
    /// transitions where the OS destroys and recreates the `ANativeWindow`, keeping the
    /// GPU device, render pipelines, and egui font/cover textures intact.
    #[cfg(target_os = "android")]
    pub fn recreate_surface(&mut self, window: Arc<Window>) {
        let size = window.inner_size();
        match self.instance.create_surface(window) {
            Ok(surface) => {
                let caps = surface.get_capabilities(&self.adapter);
                if !caps.alpha_modes.is_empty() {
                    self.config.alpha_mode = caps.alpha_modes[0];
                }
                self.surface = surface;
                self.size = size;
                self.config.width = size.width.max(1);
                self.config.height = size.height.max(1);
                self.pending_size = None;
                self.surface.configure(&self.device, &self.config);
                self.pyramid = create_bloom_pyramid(
                    &self.device,
                    self.config.width,
                    self.config.height,
                    &self.mip_bgl,
                    &self.composite_bgl,
                    &self.linear_sampler,
                    &self.composite_uniform,
                );
            }
            Err(e) => log::error!("Failed to recreate Android wgpu surface: {e}"),
        }
    }

    /// Coalesce rapid OS resize events (Wayland/KWin fires dozens per drag) so Vulkan swapchain
    /// & 6-texture bloom pyramid only rebuild AT MOST ONCE per rendered frame!
    pub fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        self.pending_size = Some(new_size);
    }

    /// Force-reconfigure on `SurfaceError::Lost | Outdated`.
    pub fn force_reconfigure(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        self.size = new_size;
        self.config.width = new_size.width;
        self.config.height = new_size.height;
        self.pending_size = None;
        self.surface.configure(&self.device, &self.config);
        self.pyramid = create_bloom_pyramid(
            &self.device,
            self.config.width,
            self.config.height,
            &self.mip_bgl,
            &self.composite_bgl,
            &self.linear_sampler,
            &self.composite_uniform,
        );
    }

    pub fn render_frame(
        &mut self,
        scene: &VisualizerScene,
        egui_ctx: &egui::Context,
        full_output: egui::FullOutput,
        screen_descriptor: egui_wgpu::ScreenDescriptor,
        hud_glass: HudGlassSpecs,
    ) -> Result<(), wgpu::SurfaceError> {
        let mut need_configure = false;
        let mut need_pyramid = false;

        if let Some(new_size) = self.pending_size.take() {
            if new_size.width > 0
                && new_size.height > 0
                && (new_size.width != self.config.width || new_size.height != self.config.height)
            {
                self.size = new_size;
                self.config.width = new_size.width;
                self.config.height = new_size.height;
                need_configure = true;
                need_pyramid = true;
            }
        }

        // Periodically refresh Windows HDR enable state & system SDR white-level slider
        // (handles moving the window across monitors or toggling Windows HDR live).
        #[cfg(target_os = "windows")]
        if self.last_hdr_probe.elapsed() >= std::time::Duration::from_millis(1500) {
            self.last_hdr_probe = std::time::Instant::now();
            let info = win_hdr::query_monitor_hdr_info(self.win_hwnd);
            let new_supported = self.hdr_format_capable && info.hdr_enabled;
            if new_supported != self.hdr_surface_supported
                || (info.sdr_white_scale - self.win_sdr_white_scale).abs() > 0.02
            {
                log::info!(
                    "Windows HDR display update: enabled={} sdr_white={:.2}x ({:.0} nits)",
                    info.hdr_enabled,
                    info.sdr_white_scale,
                    info.sdr_white_scale * 80.0,
                );
                self.hdr_surface_supported = new_supported;
                self.win_sdr_white_scale = info.sdr_white_scale;
            }
        }

        // Live swapchain reconfiguration when toggling between SDR (Rgba8UnormSrgb)
        // and Native HDR (Rgba16Float scRGB Linear) — both egui renderers stay alive so
        // font atlas & album cover textures are NEVER lost!
        let want_hdr = scene.config.output_color == crate::visual::OutputColorMode::HdrBt2020Pq
            && self.hdr_surface_supported;
        if want_hdr != self.current_hdr_active {
            self.current_hdr_active = want_hdr;
            self.config.format = if want_hdr {
                wgpu::TextureFormat::Rgba16Float
            } else {
                self.sdr_format
            };
            need_configure = true;
        }

        if self.config.width == 0 || self.config.height == 0 {
            return Ok(());
        }

        if need_configure {
            self.surface.configure(&self.device, &self.config);
        }
        if need_pyramid {
            self.pyramid = create_bloom_pyramid(
                &self.device,
                self.config.width,
                self.config.height,
                &self.mip_bgl,
                &self.composite_bgl,
                &self.linear_sampler,
                &self.composite_uniform,
            );
        }

        let output = self.surface.get_current_texture()?;
        let swap_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let cam_u = CameraUniform::from_scene(scene, aspect);
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_u));

        let output_mode = if self.current_hdr_active { 1.0_f32 } else { 0.0_f32 };
        let ppp = full_output.pixels_per_point;
        let _ = screen_descriptor;
        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: ppp,
        };
        let (sky_stops, music_energy) = scene.ambient_sky_stops();
        let dock_glass = hud_glass.dock;
        let drawer_glass = hud_glass.drawer;
        let comp_u = CompositeUniforms {
            params: [
                scene.effective_bloom(),
                scene.config.brightness_gain,
                output_mode,
                scene.config.chroma_compensation,
            ],
            dock_rect: [
                dock_glass.center_x * ppp,
                dock_glass.center_y * ppp,
                dock_glass.half_w * ppp,
                dock_glass.half_h * ppp,
            ],
            dock_style: [
                dock_glass.corner_radius * ppp,
                dock_glass.alpha,
                self.config.width.max(1) as f32,
                self.config.height.max(1) as f32,
            ],
            drawer_rect: [
                drawer_glass.center_x * ppp,
                drawer_glass.center_y * ppp,
                drawer_glass.half_w * ppp,
                drawer_glass.half_h * ppp,
            ],
            drawer_style: [
                drawer_glass.corner_radius * ppp,
                drawer_glass.alpha,
                scene.time,
                music_energy,
            ],
            bg_col0: [
                sky_stops[0][0],
                sky_stops[0][1],
                sky_stops[0][2],
                hud_glass.showcase_boost.clamp(0.0, 1.0),
            ],
            bg_col1: [
                sky_stops[1][0],
                sky_stops[1][1],
                sky_stops[1][2],
                scene.config.sky_wash_gain,
            ],
            bg_col2: [
                sky_stops[2][0],
                sky_stops[2][1],
                sky_stops[2][2],
                scene.config.ui_hdr_gain,
            ],
            glass_tuning: [
                scene.config.glass_blur_radius,
                scene.config.glass_opacity,
                scene.config.glass_frost_gain,
                scene.config.glass_border_alpha,
            ],
            ripple: hud_glass.color_ripple,
            #[cfg(target_os = "windows")]
            hdr_calib: [
                self.win_sdr_white_scale,
                self.win_sdr_white_scale * 1.15,
                self.win_sdr_white_scale * 1.10,
                0.0,
            ],
            #[cfg(not(target_os = "windows"))]
            hdr_calib: [1.0, 1.65, 1.4, 0.0],
        };
        self.queue
            .write_buffer(&self.composite_uniform, 0, bytemuck::bytes_of(&comp_u));

        let dot_count = scene.dots.len().min(MAX_DOTS);
        if dot_count > 0 {
            self.queue.write_buffer(
                &self.dot_instance_buffer,
                0,
                bytemuck::cast_slice(&scene.dots[..dot_count]),
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Prismaton HDR Frame Encoder"),
            });

        // PASS 1: Render crisp 3D scene into offscreen Rgba16Float HDR buffer
        let bg = scene.background_rgba();
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("HDR 3D Scene Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.pyramid.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg[0],
                            g: bg[1],
                            b: bg[2],
                            a: bg[3],
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            rpass.set_bind_group(0, &self.camera_bind_group, &[]);
            rpass.set_pipeline(&self.grid_pipeline);
            rpass.draw(0..6, 0..1);

            if dot_count > 0 {
                rpass.set_pipeline(&self.billboard_pipeline);
                rpass.set_vertex_buffer(0, self.dot_instance_buffer.slice(..));
                rpass.draw(0..6, 0..dot_count as u32);
            }
        }

        // PASS 2..5: Downsample pyramid (HDR -> mip0 -> mip1 -> mip2 -> mip3)
        for i in 0..4 {
            run_fs_pass(
                &mut encoder,
                "Bloom Downsample",
                &self.pyramid.mips[i],
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                &self.downsample_pipeline,
                &self.pyramid.down_bgs[i],
            );
        }

        // PASS 6..8: Additive Tent-Filter Upsample (mip3 -> mip2 -> mip1 -> mip0)
        for i in (0..3).rev() {
            run_fs_pass(
                &mut encoder,
                "Bloom Upsample",
                &self.pyramid.mips[i],
                wgpu::LoadOp::Load, // Additive accumulation onto finer mip!
                &self.upsample_pipeline,
                &self.pyramid.up_bgs[i],
            );
        }

        // PASS 9: Render egui HUD into offscreen Rgba8UnormSrgb overlay (transparent clear)
        let paint_jobs = egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, image_delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, image_delta);
        }
        self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen_descriptor,
        );

        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui HUD Offscreen Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.pyramid.ui_overlay_view,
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
            self.egui_renderer
                .render(&mut rpass.forget_lifetime(), &paint_jobs, &screen_descriptor);
        }

        // PASS 10: AgX Composite + Linear UI Overlay (HDR scRGB or SDR Rec.709 -> swapchain)
        let active_composite = if self.current_hdr_active {
            self.composite_pipeline_hdr
                .as_ref()
                .unwrap_or(&self.composite_pipeline_sdr)
        } else {
            &self.composite_pipeline_sdr
        };
        run_fs_pass(
            &mut encoder,
            "AgX Composite",
            &swap_view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            active_composite,
            &self.pyramid.composite_bg,
        );

        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();
        Ok(())
    }
}

fn run_fs_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    target: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    rpass.set_pipeline(pipeline);
    rpass.set_bind_group(0, bind_group, &[]);
    rpass.draw(0..3, 0..1);
}

fn create_tex(
    device: &wgpu::Device,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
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
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_hdr_tex(device: &wgpu::Device, w: u32, h: u32, label: &str) -> wgpu::TextureView {
    create_tex(device, w, h, HDR_FORMAT, label)
}

fn create_bloom_pyramid(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    mip_bgl: &wgpu::BindGroupLayout,
    composite_bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    composite_uniform: &wgpu::Buffer,
) -> BloomPyramid {
    let hdr_view = create_hdr_tex(device, width, height, "HDR Scene");
    let ui_overlay_view = create_tex(device, width, height, UI_OVERLAY_FORMAT, "UI Overlay sRGB");

    let sizes = [
        ((width / 2).max(1), (height / 2).max(1)),
        ((width / 4).max(1), (height / 4).max(1)),
        ((width / 8).max(1), (height / 8).max(1)),
        ((width / 16).max(1), (height / 16).max(1)),
    ];
    let mips = [
        create_hdr_tex(device, sizes[0].0, sizes[0].1, "Bloom Mip 0"),
        create_hdr_tex(device, sizes[1].0, sizes[1].1, "Bloom Mip 1"),
        create_hdr_tex(device, sizes[2].0, sizes[2].1, "Bloom Mip 2"),
        create_hdr_tex(device, sizes[3].0, sizes[3].1, "Bloom Mip 3"),
    ];

    let mk_bg = |label: &str, src: &wgpu::TextureView, src_w: u32, src_h: u32, threshold: f32, radius: f32| {
        let params = MipParams {
            texel_size: [1.0 / src_w.max(1) as f32, 1.0 / src_h.max(1) as f32],
            threshold,
            radius,
        };
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: mip_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buf.as_entire_binding(),
                },
            ],
        })
    };

    let down_bgs = [
        mk_bg("Down 0", &hdr_view, width, height, 0.45, 1.0),
        mk_bg("Down 1", &mips[0], sizes[0].0, sizes[0].1, 0.0, 1.0),
        mk_bg("Down 2", &mips[1], sizes[1].0, sizes[1].1, 0.0, 1.0),
        mk_bg("Down 3", &mips[2], sizes[2].0, sizes[2].1, 0.0, 1.0),
    ];

    let up_bgs = [
        mk_bg("Up 1->0", &mips[1], sizes[1].0, sizes[1].1, 0.0, 1.25),
        mk_bg("Up 2->1", &mips[2], sizes[2].0, sizes[2].1, 0.0, 1.35),
        mk_bg("Up 3->2", &mips[3], sizes[3].0, sizes[3].1, 0.0, 1.45),
    ];

    let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Composite BG"),
        layout: composite_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&mips[0]),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: composite_uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&ui_overlay_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&mips[3]),
            },
        ],
    });

    BloomPyramid {
        hdr_view,
        ui_overlay_view,
        mips,
        down_bgs,
        up_bgs,
        composite_bg,
    }
}

#[cfg(target_os = "windows")]
mod win_hdr {
    use std::ffi::c_void;
    use std::mem::size_of;

    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use winit::window::Window;
    use windows::Win32::Devices::Display::{
        DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO,
        DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
        DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO, DISPLAYCONFIG_MODE_INFO, DISPLAYCONFIG_PATH_INFO,
        DISPLAYCONFIG_SDR_WHITE_LEVEL, DISPLAYCONFIG_SOURCE_DEVICE_NAME,
        DisplayConfigGetDeviceInfo, GetDisplayConfigBufferSizes, QDC_ONLY_ACTIVE_PATHS,
        QueryDisplayConfig,
    };
    use windows::Win32::Foundation::{HWND, WIN32_ERROR};
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFOEXW, MonitorFromWindow,
    };

    #[derive(Clone, Copy, Debug)]
    pub struct WinMonitorHdrInfo {
        pub hdr_enabled: bool,
        /// Multiplier relative to Windows scRGB 80-nit reference white (`SDRWhiteLevel / 1000.0`).
        /// E.g. 200 nits -> 2.5, 240 nits -> 3.0.
        pub sdr_white_scale: f32,
    }

    impl Default for WinMonitorHdrInfo {
        fn default() -> Self {
            Self {
                hdr_enabled: false,
                sdr_white_scale: 2.5, // Safe 200-nit fallback
            }
        }
    }

    pub fn extract_hwnd(window: &Window) -> Option<isize> {
        let handle = window.window_handle().ok()?;
        match handle.as_raw() {
            RawWindowHandle::Win32(h) => Some(h.hwnd.get()),
            _ => None,
        }
    }

    pub fn query_monitor_hdr_info(hwnd: Option<isize>) -> WinMonitorHdrInfo {
        unsafe { query_monitor_hdr_info_inner(hwnd).unwrap_or_default() }
    }

    unsafe fn query_monitor_hdr_info_inner(hwnd: Option<isize>) -> Option<WinMonitorHdrInfo> {
        let target_gdi_name = hwnd.and_then(|raw| {
            let hmon = MonitorFromWindow(HWND(raw as *mut c_void), MONITOR_DEFAULTTONEAREST);
            if hmon.is_invalid() {
                return None;
            }
            let mut mi = MONITORINFOEXW::default();
            mi.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
            if GetMonitorInfoW(hmon, &mut mi.monitorInfo as *mut _).as_bool() {
                let len = mi
                    .szDevice
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(mi.szDevice.len());
                Some(mi.szDevice[..len].to_vec())
            } else {
                None
            }
        });

        let mut path_count = 0u32;
        let mut mode_count = 0u32;
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut path_count, &mut mode_count)
            != WIN32_ERROR(0)
            || path_count == 0
        {
            return None;
        }

        let mut paths = vec![DISPLAYCONFIG_PATH_INFO::default(); path_count as usize];
        let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); mode_count as usize];
        if QueryDisplayConfig(
            QDC_ONLY_ACTIVE_PATHS,
            &mut path_count,
            paths.as_mut_ptr(),
            &mut mode_count,
            modes.as_mut_ptr(),
            None,
        ) != WIN32_ERROR(0)
        {
            return None;
        }
        paths.truncate(path_count as usize);

        let mut matched_path: Option<&DISPLAYCONFIG_PATH_INFO> = None;
        if let Some(ref want_name) = target_gdi_name {
            for p in &paths {
                let mut src_name = DISPLAYCONFIG_SOURCE_DEVICE_NAME::default();
                src_name.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
                src_name.header.size = size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32;
                src_name.header.adapterId = p.sourceInfo.adapterId;
                src_name.header.id = p.sourceInfo.id;
                if DisplayConfigGetDeviceInfo(&mut src_name.header) == 0 {
                    let len = src_name
                        .viewGdiDeviceName
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(src_name.viewGdiDeviceName.len());
                    if &src_name.viewGdiDeviceName[..len] == want_name.as_slice() {
                        matched_path = Some(p);
                        break;
                    }
                }
            }
        }
        let path = matched_path.or_else(|| paths.first())?;

        // 1. Check whether Windows Advanced Color (HDR) is actually enabled on this display
        let mut adv_info = DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO::default();
        adv_info.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO;
        adv_info.header.size = size_of::<DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO>() as u32;
        adv_info.header.adapterId = path.targetInfo.adapterId;
        adv_info.header.id = path.targetInfo.id;
        let hdr_enabled = if DisplayConfigGetDeviceInfo(&mut adv_info.header) == 0 {
            // Bit 1 = advancedColorEnabled
            (adv_info.Anonymous.value & 0x2) != 0
        } else {
            false
        };

        // 2. Query Windows "SDR content brightness" white level (1000 = 80 nits, 2500 = 200 nits)
        let mut white_info = DISPLAYCONFIG_SDR_WHITE_LEVEL::default();
        white_info.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL;
        white_info.header.size = size_of::<DISPLAYCONFIG_SDR_WHITE_LEVEL>() as u32;
        white_info.header.adapterId = path.targetInfo.adapterId;
        white_info.header.id = path.targetInfo.id;
        let sdr_white_scale = if DisplayConfigGetDeviceInfo(&mut white_info.header) == 0
            && white_info.SDRWhiteLevel >= 1000
        {
            (white_info.SDRWhiteLevel as f32 / 1000.0).clamp(1.0, 6.0)
        } else {
            2.5
        };

        Some(WinMonitorHdrInfo {
            hdr_enabled,
            sdr_white_scale,
        })
    }
}
