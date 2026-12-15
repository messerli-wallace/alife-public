//! Windowed viewer: a thin wgpu surface around the simulation.
//!
//! Deliberately dumb — it owns no simulation state beyond the `Sim`, so the
//! same code path can be replaced by a headless recorder later.

use crate::cli::Args;
use crate::config::SimConfig;
use crate::gpu::{Backend, Gpu};
use crate::sim::spawn::Instance;
use crate::sim::Sim;
use anyhow::{Context, Result};
use std::borrow::Cow;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

pub fn run(cfg: SimConfig, args: &Args) -> Result<()> {
    let event_loop = EventLoop::new().context("failed to create event loop")?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App {
        cfg,
        backend: Backend::parse(args.backend.as_deref().unwrap_or("auto"))?,
        substeps: args.substeps.unwrap_or(1).max(1),
        gpu: None,
        window: None,
        surface: None,
        surface_cfg: None,
        sim: None,
        raster: None,
        frame: 0,
        loop_count: 0,
        paused: false,
        max_frames: args.frames,
        hidden: args.hidden,
        fps_timer: Instant::now(),
        fps_frames: 0,
        fps: 0.0,
    };
    event_loop.run_app(&mut app).context("event loop error")?;
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Draw {
    Ok,
    Skip,
    Reconfigure,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Camera {
    sx: f32,
    sy: f32,
    exposure: f32,
    world: f32,
    field_res: f32,
    food_max: f32,
    gain: f32,
    /// 0 = additive glow on black, 1 = ink on paper.
    theme: f32,
    /// Floats per field cell (the tensor stride).
    field_channels: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

pub struct Raster {
    light: bool,
    pipeline: wgpu::RenderPipeline,
    field_pipeline: wgpu::RenderPipeline,
    camera: wgpu::Buffer,
    bind: wgpu::BindGroup,
    field_bind: wgpu::BindGroup,
}

impl Raster {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        camera: wgpu::Buffer,
        field: &wgpu::Buffer,
        light: bool,
    ) -> Self {
        let src = include_str!("shaders/sprite.wgsl");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sprite"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(src)),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera-bgl"),
            entries: &[crate::gpu::uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sprite-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sprite-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Instance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32,
                            offset: 8,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Unorm8x4,
                            offset: 12,
                            shader_location: 2,
                        },
                    ],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(if light {
                        // Ink on paper: alpha blend so specks occlude each other.
                        wgpu::BlendState::ALPHA_BLENDING
                    } else {
                        wgpu::BlendState {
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
                        }
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera-bind"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            }],
        });

        // --- field background ------------------------------------------------
        let field_src = include_str!("shaders/field_vis.wgsl");
        let field_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("field_vis"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(field_src)),
        });
        let field_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("field-bgl"),
            entries: &[
                crate::gpu::uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                crate::gpu::storage_entry(1, true, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let field_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("field-layout"),
            bind_group_layouts: &[Some(&field_bgl)],
            immediate_size: 0,
        });
        let blend = Some(wgpu::BlendState {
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
        });
        let field_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("field-pipeline"),
            layout: Some(&field_layout),
            vertex: wgpu::VertexState {
                module: &field_module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &field_module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let field_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("field-bind"),
            layout: &field_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: field.as_entire_binding(),
                },
            ],
        });

        Self {
            light,
            pipeline,
            field_pipeline,
            camera,
            bind,
            field_bind,
        }
    }

    pub fn update(&self, queue: &wgpu::Queue, w: u32, h: u32, cfg: &crate::config::SimConfig) {
        let half = cfg.world_half * 1.02 / cfg.zoom.max(0.05);
        let aspect = w as f32 / h.max(1) as f32;
        let (hx, hy) = if aspect >= 1.0 {
            (half * aspect, half)
        } else {
            (half, half / aspect.max(1e-3))
        };
        let cam = Camera {
            sx: 1.0 / hx,
            sy: 1.0 / hy,
            exposure: 0.5,
            world: cfg.world_half,
            field_res: cfg.field_grid().0 as f32,
            food_max: cfg.food_max.max(1e-6),
            gain: 1.0,
            theme: if self.light { 1.0 } else { 0.0 },
            field_channels: crate::config::FIELD_CHANNELS as f32,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        queue.write_buffer(&self.camera, 0, bytemuck::bytes_of(&cam));
    }

    /// Background colour for this theme.
    pub fn clear(&self) -> wgpu::Color {
        if self.light {
            wgpu::Color {
                r: 0.94,
                g: 0.93,
                b: 0.90,
                a: 1.0,
            }
        } else {
            wgpu::Color {
                r: 0.008,
                g: 0.010,
                b: 0.020,
                a: 1.0,
            }
        }
    }

    /// Record the field background and the particle draw into an already-open
    /// render pass. Shared by the window surface and the offscreen capture path.
    pub fn record(&self, pass: &mut wgpu::RenderPass<'_>, sim: &Sim) {
        // The chemistry wash only makes sense on a dark canvas.
        if !self.light {
            pass.set_pipeline(&self.field_pipeline);
            pass.set_bind_group(0, &self.field_bind, &[]);
            pass.draw(0..6, 0..1);
        }

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_vertex_buffer(0, sim.instances().slice(..));
        pass.draw_indirect(sim.indirect(), 0);
    }
}

struct App {
    cfg: SimConfig,    backend: Backend,
    substeps: u32,
    gpu: Option<Gpu>,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    surface_cfg: Option<wgpu::SurfaceConfiguration>,
    sim: Option<Sim>,
    raster: Option<Raster>,
    frame: u64,
    loop_count: u64,
    paused: bool,
    max_frames: Option<u64>,
    hidden: bool,
    fps_timer: Instant,
    fps_frames: u32,
    fps: f32,
}

impl App {
    fn configure_surface(&mut self) {
        let (Some(gpu), Some(surface), Some(window)) =
            (self.gpu.as_ref(), self.surface.as_ref(), self.window.as_ref())
        else {
            return;
        };
        let size = window.inner_size();
        let w = size.width.max(1);
        let h = size.height.max(1);

        let mut cfg = surface
            .get_default_config(&gpu.adapter, w, h)
            .expect("surface not supported on this adapter");
        cfg.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&gpu.device, &cfg);
        self.surface_cfg = Some(cfg);
    }

    fn resize(&mut self, w: u32, h: u32) {
        let (Some(gpu), Some(surface)) = (self.gpu.as_ref(), self.surface.as_ref()) else {
            return;
        };
        if w == 0 || h == 0 {
            return;
        }
        if let Some(cfg) = self.surface_cfg.as_mut() {
            cfg.width = w;
            cfg.height = h;
            surface.configure(&gpu.device, cfg);
        }
    }

    fn redraw(&mut self) {
        if !self.paused {
            if let Some(sim) = self.sim.as_mut() {
                for _ in 0..self.substeps {
                    sim.tick();
                }
            }
        }

        match self.draw_frame() {
            Draw::Skip => {}
            Draw::Reconfigure => self.configure_surface(),
            Draw::Ok => {
                self.frame += 1;
                self.fps_frames += 1;                if self.fps_timer.elapsed().as_millis() >= 500 {
                    let dt = self.fps_timer.elapsed().as_secs_f32().max(1e-3);
                    self.fps = self.fps_frames as f32 / dt;
                    self.fps_timer = Instant::now();
                    self.fps_frames = 0;
                    self.update_title();
                }
            }
        }
    }

    /// Draw one frame. Takes `&self` so the surface reconfiguration path can be
    /// handled by the caller without fighting the borrow checker.
    fn draw_frame(&self) -> Draw {
        let (Some(gpu), Some(surface), Some(sim), Some(raster)) =
            (self.gpu.as_ref(), self.surface.as_ref(), self.sim.as_ref(), self.raster.as_ref())
        else {
            return Draw::Skip;
        };

        let (frame, suboptimal) = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) => (f, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(f) => (f, true),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                return Draw::Reconfigure;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                log::trace!("surface not ready (timeout/occluded)");
                return Draw::Skip;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log::error!("surface validation error");
                return Draw::Skip;
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });

        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("particles"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(raster.clear()),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            raster.record(&mut pass, sim);
        }

        gpu.queue.submit([enc.finish()]);
        gpu.queue.present(frame);

        if suboptimal {
            Draw::Reconfigure
        } else {
            Draw::Ok
        }
    }

    fn update_title(&mut self) {
        let (Some(window), Some(sim)) = (self.window.as_ref(), self.sim.as_mut()) else {
            return;
        };
        if let Some(s) = sim.read_stats() {
            window.set_title(&format!(
                "alife — {} px  {:.0} fps  |  pop {}  born {}  died {}  E {:.2}  \
                 species [{},{},{},{}]",
                crate::config::fmt_count(s.alive),
                self.fps,
                s.alive,
                s.births,
                s.deaths,
                s.mean_energy,
                s.species[0],
                s.species[1],
                s.species[2],
                s.species[3],
            ));
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("alife")
            .with_inner_size(LogicalSize::new(1600.0, 900.0))
            .with_visible(!self.hidden);
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                log::error!("failed to create window: {e}");
                event_loop.exit();
                return;
            }
        };

        let gpu = match Gpu::new(self.backend) {
            Ok(g) => g,
            Err(e) => {
                log::error!("{e:#}");
                event_loop.exit();
                return;
            }
        };
        gpu.device
            .on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| log::error!("{e}")));

        let surface = match gpu.instance.create_surface(window.clone()) {
            Ok(s) => s,
            Err(e) => {
                log::error!("failed to create surface: {e}");
                event_loop.exit();
                return;
            }
        };

        self.window = Some(window);
        self.gpu = Some(gpu);
        self.surface = Some(surface);
        self.configure_surface();

        let (Some(gpu), Some(scfg)) = (self.gpu.as_ref(), self.surface_cfg.as_ref()) else {
            return;
        };

        let camera = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera"),
            size: std::mem::size_of::<Camera>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        log::info!("sim: {} slots", self.cfg.max_particles);
        // The sim owns the field buffer the background renderer samples.
        let sim = Sim::new(gpu, self.cfg.clone());
        let raster = Raster::new(&gpu.device, scfg.format, camera, sim.field_buffer(), self.cfg.light);
        raster.update(&gpu.queue, scfg.width, scfg.height, &self.cfg);
        self.raster = Some(raster);
        self.sim = Some(sim);
        self.fps_timer = Instant::now();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                self.resize(size.width, size.height);
                if let (Some(gpu), Some(raster), Some(cfg)) = (
                    self.gpu.as_ref(),
                    self.raster.as_ref(),
                    self.surface_cfg.as_ref(),
                ) {
                    raster.update(&gpu.queue, cfg.width, cfg.height, &self.cfg);
                }
            }
            WindowEvent::RedrawRequested => self.redraw(),
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed {
                    match event.physical_key {
                        PhysicalKey::Code(KeyCode::Escape) => event_loop.exit(),
                        PhysicalKey::Code(KeyCode::Space) => {
                            self.paused = !self.paused;
                            log::info!("paused = {}", self.paused);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.loop_count = self.loop_count.wrapping_add(1);
        // Count loop iterations rather than drawn frames: a hidden/occluded
        // window never asks for a redraw, so frame count would never advance.
        if let Some(max) = self.max_frames {
            if self.loop_count >= max {
                log::info!("self-test finished after {} frames", self.frame);
                event_loop.exit();
                return;
            }
        }
        if let Some(w) = self.window.as_ref() {
            w.request_redraw();
        }
    }
}





