//! Reuse the desktop composite without the train projection or glass HUD.
use super::HDR_FORMAT;
use crate::visual::VisualizerScene;
use wgpu::*;

pub(super) struct LivePass {
    pipeline: RenderPipeline,
    uniform: Buffer,
    group: BindGroup,
}
impl LivePass {
    pub fn new(
        device: &Device,
        scene: &TextureView,
        bloom: &TextureView,
        coarse: &TextureView,
        ui: &TextureView,
        sampler: &Sampler,
    ) -> Self {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Live sea to PQ"),
            source: ShaderSource::Wgsl(
                concat!(
                    include_str!("../render/shader.wgsl"),
                    "\n",
                    include_str!("live_pq.wgsl")
                )
                .into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Live sea HDR10"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs_live_pq"),
                targets: &[Some(HDR_FORMAT.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let uniform = device.create_buffer(&BufferDescriptor {
            label: Some("Live composite"),
            size: 11 * 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let resources = [
            BindingResource::TextureView(scene),
            BindingResource::TextureView(bloom),
            BindingResource::Sampler(sampler),
            uniform.as_entire_binding(),
            BindingResource::TextureView(ui),
            BindingResource::TextureView(coarse),
        ];
        let entries: Vec<_> = resources
            .into_iter()
            .enumerate()
            .map(|(i, resource)| BindGroupEntry {
                binding: i as u32,
                resource,
            })
            .collect();
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Self {
            pipeline,
            uniform,
            group,
        }
    }
    pub fn bind(
        &self,
        q: &Queue,
        pass: &mut RenderPass<'_>,
        s: &VisualizerScene,
        w: u32,
        h: u32,
        fade: f32,
    ) {
        let (sky, energy) = s.ambient_sky_stops();
        let stop = |i: usize, a| [sky[i][0], sky[i][1], sky[i][2], a];
        // Same layout as CompositeUniforms in render/shader.wgsl. The reserved
        // hdr_calib.w carries a whole-frame fade after the desktop composite.
        let params = [
            [
                s.effective_bloom(),
                s.config.brightness_gain,
                1.,
                s.config.chroma_compensation,
            ],
            [0.; 4],
            [0., 0., w as f32, h as f32],
            [0.; 4],
            [0., 0., s.time, energy],
            stop(0, 0.),
            stop(1, s.config.sky_wash_gain),
            stop(2, 1.),
            [0.; 4],
            [0.; 4],
            [1., 1.65, 1.4, fade],
        ];
        q.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&params));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
    }
}
