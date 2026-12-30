//! Interactive presentation: render every frame and show the presented image.
//!
//! Dragging orbits and the wheel zooms, by changing the scene value the
//! manifest names in `frame.orbit`. The camera itself is a Modelica kernel.

use crate::{
    frame::FrameGraph,
    gpu::{Gpu, PixelPass},
    kernel::Kernel,
};
use std::{path::PathBuf, sync::Arc, time::Instant};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

pub enum Content {
    Pixel { kernel: Kernel, inputs: Vec<f32>, width: u32, height: u32 },
    Frame { manifest: PathBuf, kernels: PathBuf, set: Vec<(String, Vec<f32>)> },
}

enum Scene {
    Pixel { pass: PixelPass, inputs: Vec<f32> },
    Frame(FrameGraph),
}

/// Presentation only. The image is already display-encoded; this copies it.
const PRESENT: &str = r#"
@group(0) @binding(0) var image: texture_2d<f32>;
@vertex fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}
@fragment fn show(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(image));
    let texel = vec2<i32>(at.xy / vec2<f32>(SURFACE_W, SURFACE_H) * size);
    return vec4(clamp(textureLoad(image, texel, 0).rgb, vec3(0.0), vec3(1.0)), 1.0);
}
"#;

struct Live {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Gpu,
    scene: Scene,
    present: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    began: Instant,
    counted: (Instant, u32),
    dragging: bool,
    cursor: Option<(f64, f64)>,
}

struct App {
    content: Option<Content>,
    live: Option<Live>,
    error: Option<String>,
}

impl App {
    fn start(&mut self, event_loop: &ActiveEventLoop) -> Result<Live, String> {
        let content = self.content.take().ok_or("already started")?;
        let (width, height) = match &content {
            Content::Pixel { width, height, .. } => (*width, *height),
            Content::Frame { manifest, .. } => {
                let text = std::fs::read_to_string(manifest).map_err(|e| format!("{}: {e}", manifest.display()))?;
                let parsed: crate::frame::Manifest = toml::from_str(&text).map_err(|e| e.to_string())?;
                (parsed.frame.size[0], parsed.frame.size[1])
            }
        };
        let attributes = Window::default_attributes()
            .with_title("rumoca-render")
            .with_resizable(false)
            .with_inner_size(PhysicalSize::new(width, height));
        let window = Arc::new(event_loop.create_window(attributes).map_err(|e| e.to_string())?);
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone()).map_err(|e| e.to_string())?;
        let gpu = pollster::block_on(Gpu::with(&instance, Some(&surface)))?;
        let actual = window.inner_size();
        let mut config = surface
            .get_default_config(&gpu.adapter, actual.width.max(1), actual.height.max(1))
            .ok_or("the window surface is not supported by this GPU")?;
        // Kernels publish display-encoded color, so the surface must not encode again.
        config.format = config.format.remove_srgb_suffix();
        surface.configure(&gpu.device, &config);

        let scene = match content {
            Content::Pixel { kernel, inputs, width, height } => {
                Scene::Pixel { pass: PixelPass::new(&gpu, &kernel, width, height)?, inputs }
            }
            Content::Frame { manifest, kernels, set } => Scene::Frame(FrameGraph::load(&gpu, &manifest, &kernels, &set, None)?),
        };
        let source = PRESENT
            .replace("SURFACE_W", &format!("{}.0", config.width))
            .replace("SURFACE_H", &format!("{}.0", config.height));
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("present"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let present = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("present"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("corner"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("show"),
                targets: &[Some(config.format.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let owned;
        let view = match &scene {
            Scene::Pixel { pass, .. } => {
                owned = pass.image.create_view(&Default::default());
                &owned
            }
            Scene::Frame(graph) => graph.present_view(),
        };
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present"),
            layout: &present.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) }],
        });
        let now = Instant::now();
        Ok(Live { window, surface, config, gpu, scene, present, bind, began: now, counted: (now, 0), dragging: false, cursor: None })
    }

    fn draw(&mut self) -> Result<(), String> {
        let Some(live) = &mut self.live else { return Ok(()) };
        let time = live.began.elapsed().as_secs_f32();
        let frame = match live.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
                live.surface.configure(&live.gpu.device, &live.config);
                return Ok(());
            }
            Err(error) => return Err(error.to_string()),
        };
        let view = frame.texture.create_view(&Default::default());
        let mut encoder = live.gpu.device.create_command_encoder(&Default::default());
        let size = match &mut live.scene {
            Scene::Pixel { pass, inputs } => {
                pass.upload(&live.gpu, inputs, time);
                pass.encode(&mut encoder);
                (pass.width, pass.height)
            }
            Scene::Frame(graph) => {
                graph.advance(&live.gpu, time);
                graph.encode(&live.gpu, &mut encoder, time);
                graph.index += 1;
                graph.present_size()
            }
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("present"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&live.present);
            pass.set_bind_group(0, &live.bind, &[]);
            pass.draw(0..3, 0..1);
        }
        live.gpu.queue.submit([encoder.finish()]);
        frame.present();

        live.counted.1 += 1;
        let span = live.counted.0.elapsed().as_secs_f64();
        if span >= 1.0 {
            let rate = f64::from(live.counted.1) / span;
            live.window.set_title(&format!("rumoca-render  {}x{}  {rate:.0} fps  {}", size.0, size.1, live.gpu.adapter_name));
            eprintln!("presented {rate:.0} frames/s at {}x{}", size.0, size.1);
            live.counted = (Instant::now(), 0);
        }
        live.window.request_redraw();
        Ok(())
    }

    /// Change the orbit scene value: azimuth and elevation in radians, distance by a factor.
    fn orbit(&mut self, azimuth: f32, elevation: f32, zoom: f32) {
        let Some(Live { scene: Scene::Frame(graph), .. }) = &mut self.live else { return };
        let Some(name) = graph.orbit.clone() else { return };
        if let Some([a, e, d]) = graph.scene_value(&name) {
            *a += azimuth;
            *e = (*e + elevation).clamp(-1.5, 1.5);
            *d *= zoom;
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.live.is_some() {
            return;
        }
        match self.start(event_loop) {
            Ok(live) => {
                live.window.request_redraw();
                self.live = Some(live);
            }
            Err(error) => {
                self.error = Some(error);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => {
                if let Err(error) = self.draw() {
                    self.error = Some(error);
                    event_loop.exit();
                }
            }
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                if let Some(live) = &mut self.live {
                    live.dragging = state == ElementState::Pressed;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let Some(live) = &mut self.live else { return };
                let last = live.cursor.replace((position.x, position.y));
                if let (true, Some((x, y))) = (live.dragging, last) {
                    self.orbit(-(position.x - x) as f32 * 0.006, (position.y - y) as f32 * 0.006, 1.0);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(position) => position.y as f32 / 40.0,
                };
                self.orbit(0.0, 0.0, 0.9f32.powf(steps));
            }
            _ => {}
        }
    }
}

pub fn run(content: Content) -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| e.to_string())?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App { content: Some(content), live: None, error: None };
    event_loop.run_app(&mut app).map_err(|e| e.to_string())?;
    app.error.map_or(Ok(()), Err)
}
