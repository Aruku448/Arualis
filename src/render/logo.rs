//! The mark shares egui's transparent pass and the scene's SDR/HDR composite.
use bytemuck::{Pod, Zeroable};
use egui_wgpu::{Callback, CallbackResources, CallbackTrait};
use wgpu::util::DeviceExt;

use super::UI_OVERLAY_FORMAT;

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct LogoFrame {
    pub shadow: [f32; 3],
    pub tint: f32,
    pub primary: [f32; 3],
    pub crest: f32,
    pub highlight: [f32; 3],
    pub wake: f32,
    pub phase: f32,
    pub glint: f32,
    opacity: f32,
    _pad: f32,
}

// All callbacks prepare before any of them paint. Keep independent opacity
// for each placement, including the outgoing art during a crossfade.
#[derive(Clone, Copy)]
pub(crate) enum LogoSlot {
    Dock,
    Drawer,
    Preview,
}

const SLOT_COUNT: usize = LogoSlot::Preview as usize + 1;

struct LogoPaint {
    slot: LogoSlot,
    frame: LogoFrame,
}

impl LogoFrame {
    pub fn paint(&self, ui: &egui::Ui, rect: egui::Rect, slot: LogoSlot, opacity: f32) {
        let opacity = opacity * ui.opacity();
        if opacity <= 0.001 || !ui.is_rect_visible(rect) {
            return;
        }
        let frame = Self { opacity, ..*self };
        ui.painter().add(Callback::new_paint_callback(
            rect,
            LogoPaint { slot, frame },
        ));
    }
}

struct Resources {
    pipeline: wgpu::RenderPipeline,
    bindings: wgpu::BindGroup,
    frames: wgpu::Buffer,
    last: [LogoFrame; SLOT_COUNT],
}

pub(crate) fn install(
    renderer: &mut egui_wgpu::Renderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) {
    renderer
        .callback_resources
        .insert(Resources::new(device, queue));
}

impl Resources {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let label = Some("Arualis logo");
        // The small sizes have a wider aperture and one fewer fold. Keep these
        // as real mip levels so that high-DPI scaling selects the right artwork.
        let levels: [&[u8]; 5] = [
            include_bytes!("../../assets/brand/arualis-256.png"),
            include_bytes!("../../assets/brand/arualis-128.png"),
            include_bytes!("../../assets/brand/arualis-64.png"),
            include_bytes!("../../assets/brand/arualis-32.png"),
            include_bytes!("../../assets/brand/arualis-16.png"),
        ];
        let pixels_per_level = [256, 128, 64, 32, 16].map(|side| side * side);
        let mut pixels = Vec::with_capacity(pixels_per_level.iter().sum::<usize>() * 4);
        for (png, count) in levels.into_iter().zip(pixels_per_level) {
            let image = image::load_from_memory_with_format(png, image::ImageFormat::Png)
                .expect("embedded logo PNG")
                .into_rgba8();
            assert_eq!(image.len(), count * 4);
            pixels.extend_from_slice(&image);
        }
        let texture = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label,
                size: wgpu::Extent3d {
                    width: 256,
                    height: 256,
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::default(),
            &pixels,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shader = device.create_shader_module(wgpu::include_wgsl!("logo.wgsl"));
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label,
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragment"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: UI_OVERLAY_FORMAT,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let frames = device.create_buffer(&wgpu::BufferDescriptor {
            label,
            size: size_of::<[LogoFrame; SLOT_COUNT]>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view = texture.create_view(&Default::default());
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frames.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        Self {
            pipeline,
            bindings,
            frames,
            last: [LogoFrame::default(); SLOT_COUNT],
        }
    }
}

impl CallbackTrait for LogoPaint {
    fn prepare(
        &self,
        _: &wgpu::Device,
        queue: &wgpu::Queue,
        _: &egui_wgpu::ScreenDescriptor,
        _: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let gpu = resources
            .get_mut::<Resources>()
            .expect("logo initialized with the HUD renderer");
        let slot = self.slot as usize;
        if gpu.last[slot] != self.frame {
            let offset = (slot * size_of::<LogoFrame>()) as u64;
            queue.write_buffer(&gpu.frames, offset, bytemuck::bytes_of(&self.frame));
            gpu.last[slot] = self.frame;
        }
        Vec::new()
    }

    fn paint(
        &self,
        _: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &CallbackResources,
    ) {
        let gpu = resources.get::<Resources>().expect("logo prepared");
        pass.set_pipeline(&gpu.pipeline);
        pass.set_bind_group(0, &gpu.bindings, &[]);
        let i = self.slot as u32;
        pass.draw(0..3, i..i + 1);
    }
}

#[test]
fn shader_accepts_all_logo_placements() {
    use wgpu::naga::{self, valid};
    let module = naga::front::wgsl::parse_str(include_str!("logo.wgsl")).unwrap();
    valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
        .validate(&module)
        .unwrap();
    let (_, frames) = module
        .global_variables
        .iter()
        .find(|(_, v)| v.space == naga::AddressSpace::Uniform)
        .unwrap();
    let naga::TypeInner::Array {
        size: naga::ArraySize::Constant(count),
        stride,
        ..
    } = module.types[frames.ty].inner
    else {
        panic!("expected one logo uniform per placement");
    };
    assert_eq!(count.get() as usize, SLOT_COUNT);
    assert_eq!(stride as usize, size_of::<LogoFrame>());
}
