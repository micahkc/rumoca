//! Device ownership and the one pass this phase needs: a per-pixel compute
//! dispatch of a compiled Modelica kernel into a float image.

use crate::kernel::Kernel;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub adapter: wgpu::Adapter,
}

impl Gpu {
    pub async fn headless() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        Self::with(&instance, None).await
    }

    pub async fn with(
        instance: &wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self, String> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: surface,
                force_fallback_adapter: false,
            })
            .await
            .map_err(|e| format!("no GPU adapter: {e}"))?;
        let adapter_name = adapter.get_info().name;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("rumoca-render"),
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no GPU device: {e}"))?;
        Ok(Self { device, queue, adapter_name, adapter })
    }

    /// Compile generated WGSL with the checks `runtime_checks` selects.
    pub fn trusted_module(&self, label: &str, source: String) -> wgpu::ShaderModule {
        let descriptor = wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(source.into()) };
        // SAFETY: the source is compiler output; see `runtime_checks` for what it guarantees.
        unsafe { self.device.create_shader_module_trusted(descriptor, runtime_checks()) }
    }

    pub fn wait(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Frame {
    width: u32,
    height: u32,
    time: f32,
    pad: u32,
}

pub struct PixelPass {
    pub width: u32,
    pub height: u32,
    frame: wgpu::Buffer,
    inputs: wgpu::Buffer,
    pub image: wgpu::Texture,
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
}

/// Which of wgpu's injected shader checks to keep, from `RUMOCA_RENDER_CHECKS`.
///
/// The default trusts the compiler: every loop the typed-function printer emits
/// has a trip count fixed at translation, and every runtime subscript is either
/// proven in range by Solve or checked by the kernel, which reports a fault.
/// `bounds` keeps wgpu's index clamping, and `all` also keeps its loop guards.
fn runtime_checks() -> wgpu::ShaderRuntimeChecks {
    match std::env::var("RUMOCA_RENDER_CHECKS").as_deref() {
        Ok("all") => wgpu::ShaderRuntimeChecks::checked(),
        Ok("bounds") => wgpu::ShaderRuntimeChecks { bounds_checks: true, force_loop_bounding: false },
        _ => wgpu::ShaderRuntimeChecks::unchecked(),
    }
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

impl PixelPass {
    pub fn new(gpu: &Gpu, kernel: &Kernel, width: u32, height: u32) -> Result<Self, String> {
        let device = &gpu.device;
        let source = kernel.pixel_shader()?;

        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = gpu.trusted_module("modelica pixel kernel", source);
        let frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size: size_of::<Frame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let inputs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kernel inputs"),
            size: (kernel.p_count.max(1) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let image = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("linear image"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pixel pass"),
            layout: None,
            module: &module,
            entry_point: Some("pixel"),
            compilation_options: Default::default(),
            cache: None,
        });
        let view = image.create_view(&Default::default());
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pixel pass"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: inputs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&view) },
            ],
        });
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("the generated kernel was rejected by the GPU:\n{error}"));
        }
        Ok(Self { width, height, frame, inputs, image, pipeline, bind })
    }

    pub fn upload(&self, gpu: &Gpu, inputs: &[f32], time: f32) {
        let frame = Frame { width: self.width, height: self.height, time, pad: 0 };
        gpu.queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
        if !inputs.is_empty() {
            gpu.queue.write_buffer(&self.inputs, 0, bytemuck::cast_slice(inputs));
        }
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
    }

    pub fn dispatch(&self, gpu: &Gpu) {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.encode(&mut encoder);
        gpu.queue.submit([encoder.finish()]);
    }

    /// Linear RGBA float pixels, row-major, top row first.
    pub fn read(&self, gpu: &Gpu) -> Result<Vec<f32>, String> {
        let row = (self.width * 16).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: u64::from(row) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.image.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        let (send, receive) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        gpu.wait();
        receive
            .recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("readback failed: {e}"))?;
        let data = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((self.width * self.height * 4) as usize);
        for y in 0..self.height as usize {
            let start = y * row as usize;
            let bytes = &data[start..start + self.width as usize * 16];
            pixels.extend(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
        }
        Ok(pixels)
    }
}
