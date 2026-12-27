use std::io::{self, Write};
use std::sync::mpsc;

struct PendingFrame {
    slot: usize,
    submission: wgpu::SubmissionIndex,
    mapped: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

/// Submit the next frame before feeding its predecessor to the encoder.
/// Two staging buffers bound memory even when FFmpeg applies backpressure.
pub(super) struct FrameReadback<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    source: &'a wgpu::Buffer,
    staging: [wgpu::Buffer; 2],
    pending: Option<PendingFrame>,
}

impl<'a> FrameReadback<'a> {
    pub fn new(device: &'a wgpu::Device, queue: &'a wgpu::Queue, source: &'a wgpu::Buffer) -> Self {
        let staging = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("P010 Staging"),
                size: source.size(),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        Self {
            device,
            queue,
            source,
            staging,
            pending: None,
        }
    }

    pub fn submit(
        &mut self,
        mut encoder: wgpu::CommandEncoder,
        out: &mut impl Write,
    ) -> io::Result<()> {
        let slot = self
            .pending
            .as_ref()
            .map_or(0, |previous| 1 - previous.slot);
        let staging = &self.staging[slot];
        encoder.copy_buffer_to_buffer(self.source, 0, staging, 0, self.source.size());
        let submission = self.queue.submit(Some(encoder.finish()));
        let (tx, mapped) = mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });

        let frame = PendingFrame {
            slot,
            submission,
            mapped,
        };
        if let Some(previous) = self.pending.replace(frame) {
            self.write_frame(previous, out)?;
        }
        Ok(())
    }

    pub fn finish(mut self, out: &mut impl Write) -> io::Result<()> {
        if let Some(last) = self.pending.take() {
            self.write_frame(last, out)?;
        }
        Ok(())
    }

    fn write_frame(&self, frame: PendingFrame, out: &mut impl Write) -> io::Result<()> {
        self.device
            .poll(wgpu::Maintain::WaitForSubmissionIndex(frame.submission));
        frame
            .mapped
            .recv()
            .map_err(io::Error::other)?
            .map_err(io::Error::other)?;
        let staging = &self.staging[frame.slot];
        let result = out.write_all(&staging.slice(..).get_mapped_range());
        staging.unmap();
        result
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn readback_preserves_frame_order_and_flushes_the_last_frame() {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) =
        pollster::block_on(adapter.request_device(&Default::default(), None)).unwrap();
    let source = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    for count in [1, 2, 7] {
        let mut frames = FrameReadback::new(&device, &queue, &source);
        let mut out = Vec::new();
        for i in 0..count {
            queue.write_buffer(&source, 0, &[i; 16]);
            let encoder = device.create_command_encoder(&Default::default());
            frames.submit(encoder, &mut out).unwrap();
            assert_eq!(out.len(), i as usize * 16);
        }
        frames.finish(&mut out).unwrap();
        let expected: Vec<u8> = (0..count).flat_map(|i| [i; 16]).collect();
        assert_eq!(out, expected);
    }
}
