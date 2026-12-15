//! Field-only engine: `alife pure ...`.
//!
//! A from-scratch rebuild of Fraser Price's design as he described it (see
//! DESIGN-fraser.md): particles never touch each other, every interaction goes
//! through a multi-channel field, and each cell is a small recurrent net that
//! decides what to absorb, what to emit, where to steer and when to divide.
//! Without a neighbour list a tick is linear in particles and grid cells, so
//! this runs at millions of particles where the pairwise engine managed ~150k.
//!
//! The shaders are in `pure.wgsl`. This file is config, GPU plumbing, the CPU
//! body analysis and the video recorder.

use crate::gpu::{Backend, Gpu, storage_entry, storage_init, uniform_entry};
use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;

const C: usize = 8;
const GS: usize = 332;
const NI: usize = 14;
const NH: usize = 8;
const NO: usize = 16;
const B1: usize = NH * (NI + NH);
const W2: usize = B1 + NH;
const B2: usize = W2 + NO * NH;
const G_CLADE: usize = B2 + NO;
const STATS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n_max: u32,
    res: u32,
    tick: u32,
    seed: u32,
    world: f32,
    cell: f32,
    max_speed: f32,
    damping: f32,
    pressure: f32,
    noise: f32,
    taxis_gain: f32,
    sun: f32,
    food_max: f32,
    absorb_max: f32,
    share_max: f32,
    emit_max: f32,
    emit_cost: f32,
    upkeep: f32,
    move_cost: f32,
    div_energy: f32,
    lifespan: u32,
    mut_rate: f32,
    mut_scale: f32,
    spot_amp: f32,
    spot_radius: f32,
    spot_speed: f32,
    div_cost: f32,
    min_div_age: u32,
    season: f32,
    share_eff: f32,
    waste_frac: f32,
    tox: f32,
    waste_yield: f32,
    waste_max: f32,
    enz_k: f32,
    enz_base: f32,
    diet_mode: f32,
    ramp: f32,
    shade: f32,
    diet_pow: f32,
    diff: [f32; 8],
    decay: [f32; 8],
    scale: [f32; 8],
    rho_max: f32,
    crowd_cost: f32,
    encl_r: f32,
    cohesion: f32,
    g_split: u32,
    _y: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Particle {
    pub pos: [f32; 2],
    pub vel: [f32; 2],
    pub energy: f32,
    pub age: u32,
    pub alive: u32,
    pub colour: u32,
}

/// Every tunable, settable from the command line as `--name value`.
#[derive(Clone, Debug)]
pub struct PureCfg {
    pub n_max: u32,
    pub n_init: u32,
    pub res: u32,
    pub seed: u32,
    pub ticks: u32,
    pub report_every: u32,
    pub max_speed: f32,
    pub damping: f32,
    pub pressure: f32,
    pub noise: f32,
    pub taxis_gain: f32,
    pub sun: f32,
    pub food_max: f32,
    pub absorb_max: f32,
    pub share_max: f32,
    pub share_eff: f32,
    pub waste_frac: f32,
    pub tox: f32,
    pub waste_yield: f32,
    pub waste_max: f32,
    pub enz_k: f32,
    pub enz_base: f32,
    pub diet_mode: f32,
    pub ramp: f32,
    pub shade: f32,
    pub diet_pow: f32,
    pub diet_bias: f32,
    pub rho_max: f32,
    pub crowd_cost: f32,
    pub encl_r: f32,
    pub cohesion: f32,
    /// shade and diet_pow phase in over this many ticks from the run's start
    /// (which is the checkpoint's tick on --load), so a population can adapt.
    pub phase_in: f32,
    pub start_tick: u32,
    /// Set by the engine: first slot whose genome lives in the second buffer.
    pub g_split: u32,
    /// Load this checkpoint tiled k x k into a world k times wider (k = res /
    /// checkpoint res), living cells only.
    pub tile: Option<String>,
    pub emit_max: f32,
    pub emit_cost: f32,
    pub upkeep: f32,
    pub move_cost: f32,
    pub div_energy: f32,
    pub div_cost: f32,
    pub min_div_age: u32,
    pub lifespan: u32,
    pub mut_rate: f32,
    pub mut_scale: f32,
    pub spot_amp: f32,
    pub spot_radius: f32,
    pub spot_speed: f32,
    pub season: f32,
    pub diff: [f32; 8],
    pub decay: [f32; 8],
    pub scale: [f32; 8],
    pub init_weight: f32,
    // output
    pub video: Option<String>,
    pub frames: u32,
    pub frame_every: u32,
    pub zoom: f32,
    pub size: u32,
    pub snap: Option<String>,
    pub snap_zoom: f32,
    pub save: Option<String>,
    pub load: Option<String>,
}

impl Default for PureCfg {
    fn default() -> Self {
        Self {
            n_max: 1_000_000,
            n_init: 200_000,
            res: 768,
            seed: 7,
            ticks: 20_000,
            report_every: 1000,
            max_speed: 0.6,
            damping: 0.25,
            pressure: 0.04,
            noise: 0.05,
            taxis_gain: 0.25,
            sun: 0.004,
            food_max: 1.0,
            absorb_max: 0.02,
            share_max: 0.01,
            share_eff: 0.9,
            waste_frac: 0.6,
            tox: 0.01,
            waste_yield: 0.7,
            waste_max: 0.02,
            enz_k: 0.3,
            enz_base: 0.15,
            diet_mode: 0.0,
            ramp: 5000.0,
            shade: 0.0,
            diet_pow: 0.0,
            diet_bias: f32::NAN,
            rho_max: 0.0,
            crowd_cost: 0.0,
            encl_r: 0.0,
            cohesion: 0.0,
            phase_in: 20000.0,
            start_tick: 0,
            g_split: 0,
            tile: None,
            emit_max: 0.02,
            emit_cost: 0.15,
            upkeep: 0.004,
            move_cost: 0.002,
            div_energy: 1.0,
            div_cost: 0.1,
            min_div_age: 30,
            lifespan: 3000,
            mut_rate: 0.03,
            mut_scale: 0.3,
            spot_amp: 0.004,
            spot_radius: 0.35,
            spot_speed: 0.0004,
            season: 0.0,
            // energy, density, waste, then five signals from short to long range
            diff: [0.12, 0.0, 0.08, 0.12, 0.12, 0.2, 0.24, 0.24],
            decay: [0.0, 0.0, 0.01, 0.02, 0.03, 0.01, 0.003, 0.0008],
            scale: [0.5, 3.0, 0.3, 0.3, 0.5, 1.0, 2.0, 4.0],
            init_weight: 0.7,
            video: None,
            frames: 600,
            frame_every: 4,
            zoom: 1.0,
            size: 1080,
            snap: None,
            snap_zoom: 1.0,
            save: None,
            load: None,
        }
    }
}

impl PureCfg {
    pub fn parse(args: impl Iterator<Item = String>) -> Result<Self> {
        let mut c = Self::default();
        let v: Vec<String> = args.collect();
        let mut i = 0;
        while i < v.len() {
            let k = v[i].trim_start_matches("--").replace('-', "_");
            let val = v.get(i + 1).cloned().context(format!("--{k} needs a value"))?;
            c.set(&k, &val)?;
            i += 2;
        }
        Ok(c)
    }

    fn set(&mut self, k: &str, v: &str) -> Result<()> {
        let f = || -> Result<f32> { Ok(v.parse::<f32>()?) };
        let u = || -> Result<u32> { Ok(v.parse::<f32>()? as u32) };
        let arr = || -> Result<[f32; 8]> {
            let xs: Vec<f32> = v.split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?;
            if xs.len() != 8 {
                bail!("expected 8 comma-separated values");
            }
            Ok(xs.try_into().unwrap())
        };
        match k {
            "n_max" | "particles" => self.n_max = u()?,
            "n_init" => self.n_init = u()?,
            "res" => self.res = u()?,
            "seed" => self.seed = u()?,
            "ticks" => self.ticks = u()?,
            "report_every" => self.report_every = u()?,
            "max_speed" => self.max_speed = f()?,
            "damping" => self.damping = f()?,
            "pressure" => self.pressure = f()?,
            "noise" => self.noise = f()?,
            "taxis_gain" => self.taxis_gain = f()?,
            "sun" => self.sun = f()?,
            "food_max" => self.food_max = f()?,
            "absorb_max" => self.absorb_max = f()?,
            "share_max" => self.share_max = f()?,
            "share_eff" => self.share_eff = f()?,
            "waste_frac" => self.waste_frac = f()?,
            "tox" => self.tox = f()?,
            "waste_yield" => self.waste_yield = f()?,
            "waste_max" => self.waste_max = f()?,
            "enz_k" => self.enz_k = f()?,
            "enz_base" => self.enz_base = f()?,
            "diet_mode" => self.diet_mode = f()?,
            "ramp" => self.ramp = f()?,
            "shade" => self.shade = f()?,
            "diet_pow" => self.diet_pow = f()?,
            "diet_bias" => self.diet_bias = f()?,
            "rho_max" => self.rho_max = f()?,
            "crowd_cost" => self.crowd_cost = f()?,
            "encl_r" => self.encl_r = f()?,
            "cohesion" => self.cohesion = f()?,
            "tile" => self.tile = Some(v.to_string()),
            "phase_in" => self.phase_in = f()?,
            "phase_start" => self.start_tick = u()?,
            "emit_max" => self.emit_max = f()?,
            "emit_cost" => self.emit_cost = f()?,
            "upkeep" => self.upkeep = f()?,
            "move_cost" => self.move_cost = f()?,
            "div_energy" => self.div_energy = f()?,
            "div_cost" => self.div_cost = f()?,
            "min_div_age" => self.min_div_age = u()?,
            "lifespan" => self.lifespan = u()?,
            "mut_rate" => self.mut_rate = f()?,
            "mut_scale" => self.mut_scale = f()?,
            "spot_amp" => self.spot_amp = f()?,
            "spot_radius" => self.spot_radius = f()?,
            "spot_speed" => self.spot_speed = f()?,
            "season" => self.season = f()?,
            "diff" => self.diff = arr()?,
            "decay" => self.decay = arr()?,
            "scale" => self.scale = arr()?,
            "init_weight" => self.init_weight = f()?,
            "video" => self.video = Some(v.to_string()),
            "frames" => self.frames = u()?,
            "frame_every" => self.frame_every = u()?,
            "zoom" => self.zoom = f()?,
            "size" => self.size = u()?,
            "snap" => self.snap = Some(v.to_string()),
            "snap_zoom" => self.snap_zoom = f()?,
            "save" => self.save = Some(v.to_string()),
            "load" => self.load = Some(v.to_string()),
            _ => bail!("unknown option --{k}"),
        }
        Ok(())
    }

    fn phase(&self, tick: u32) -> f32 {
        (tick.saturating_sub(self.start_tick) as f32 / self.phase_in.max(1.0)).min(1.0)
    }

    fn params(&self, tick: u32) -> Params {
        let world = 1.0f32;
        Params {
            n_max: self.n_max,
            res: self.res,
            tick,
            seed: self.seed,
            world,
            cell: 2.0 * world / self.res as f32,
            max_speed: self.max_speed,
            damping: self.damping,
            pressure: self.pressure,
            noise: self.noise,
            taxis_gain: self.taxis_gain,
            sun: self.sun,
            food_max: self.food_max,
            absorb_max: self.absorb_max,
            share_max: self.share_max,
            emit_max: self.emit_max,
            emit_cost: self.emit_cost,
            upkeep: self.upkeep,
            move_cost: self.move_cost,
            div_energy: self.div_energy,
            lifespan: self.lifespan,
            mut_rate: self.mut_rate,
            mut_scale: self.mut_scale,
            spot_amp: self.spot_amp,
            spot_radius: self.spot_radius,
            spot_speed: self.spot_speed,
            div_cost: self.div_cost,
            min_div_age: self.min_div_age,
            season: self.season,
            share_eff: self.share_eff,
            waste_frac: self.waste_frac,
            tox: self.tox,
            waste_yield: self.waste_yield,
            waste_max: self.waste_max,
            enz_k: self.enz_k,
            enz_base: self.enz_base,
            diet_mode: self.diet_mode,
            ramp: self.ramp,
            shade: self.shade * self.phase(tick),
            diet_pow: if self.diet_pow > 0.0 { 1.0 + (self.diet_pow - 1.0) * self.phase(tick) } else { 0.0 },
            diff: self.diff.map(|d| d.clamp(0.0, 0.24)),
            decay: self.decay,
            scale: self.scale,
            rho_max: self.rho_max,
            crowd_cost: self.crowd_cost,
            encl_r: self.encl_r,
            cohesion: self.cohesion,
            g_split: self.g_split,
            _y: [0; 3],
        }
    }
}

/// Tiny deterministic RNG for initialisation.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) ^ self.0) as u32
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }
}

pub struct Engine {
    gpu: Gpu,
    pub cfg: PureCfg,
    pub tick: u32,
    params: wgpu::Buffer,
    particles: wgpu::Buffer,
    genomes: wgpu::Buffer,
    genomes_b: wgpu::Buffer,
    hidden: wgpu::Buffer,
    field: wgpu::Buffer,
    field_next: wgpu::Buffer,
    delta: wgpu::Buffer,
    stats: wgpu::Buffer,
    behave: wgpu::Buffer,
    bind: wgpu::BindGroup,
    p_field: wgpu::ComputePipeline,
    p_agents: wgpu::ComputePipeline,
    p_divide: wgpu::ComputePipeline,
}

#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub alive: u32,
    pub births: u32,
    pub deaths: u32,
    pub energy: f32,
    pub absorb: f32,
    pub share: f32,
    pub emit: f32,
    pub gate: f32,
    pub speed: f32,
    pub rho: f32,
    pub light: f32,
    pub diet: f32,
}

impl Engine {
    pub fn new(mut cfg: PureCfg) -> Result<Self> {
        let gpu = Gpu::new(Backend::Auto)?;
        let device = &gpu.device;
        let queue = &gpu.queue;
        let n = cfg.n_max as u64;
        let cells = (cfg.res as u64) * (cfg.res as u64);
        // Two genome buffers, half the slots each, so ~2x the single-binding cap.
        let split = (n + 1) / 2;
        cfg.g_split = split as u32;
        let bytes_a = split * GS as u64 * 4;
        let bytes_b = (n - split).max(1) * GS as u64 * 4;
        let lim = device.limits();
        let cap = (lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size);
        if bytes_a > cap {
            bail!(
                "genome buffers 2 x {} MB exceed device limit {} MB each; lower --particles",
                bytes_a >> 20,
                cap >> 20
            );
        }

        // --- initial state ---------------------------------------------------
        let mut rng = Rng(0x5EED_0000_0000_0000 ^ cfg.seed as u64);
        let mut parts = vec![Particle::default(); n as usize];
        let n_init = cfg.n_init.min(cfg.n_max) as usize;
        let mut genomes = vec![0f32; n_init * GS];
        for i in 0..n_init {
            parts[i] = Particle {
                pos: [rng.f() * 1.96 - 0.98, rng.f() * 1.96 - 0.98],
                vel: [0.0, 0.0],
                energy: 0.5 + 0.3 * rng.f(),
                age: 1 + (rng.next() % 500),
                alive: 1,
                colour: 0xff808080,
            };
            let g = &mut genomes[i * GS..(i + 1) * GS];
            for (q, w) in g.iter_mut().enumerate().take(G_CLADE) {
                let fan = if q < B1 { (NI + NH) as f32 } else if q < W2 { 1.0 } else if q < B2 { NH as f32 } else { 1.0 };
                *w = (rng.f() * 2.0 - 1.0) * cfg.init_weight * (3.0 / fan.sqrt()).min(1.0);
            }
            // A founder that does not eat dies before selection can act.
            g[B2 + 13] = 2.0 + rng.f();
            // Quiet by default: emission costs energy.
            for k in 0..6 {
                g[B2 + k] = -3.0 + rng.f();
            }
            g[B2 + 1] = 0.5 + rng.f();
            // Founders eat sunlight; waste-eating has to evolve.
            g[B2] = if cfg.diet_bias.is_finite() { cfg.diet_bias } else if cfg.diet_mode > 1.5 { -2.0 } else { -4.5 } + rng.f();
            g[B2 + 14] = -3.0;
            g[B2 + 15] = rng.f() * 2.0 - 1.0;
            g[G_CLADE] = (rng.next() % 24) as f32;
        }
        let mut field = vec![0f32; cells as usize * C];
        for c in 0..cells as usize {
            field[c * C] = cfg.food_max * 0.5;
            // Seed the enzyme at its working level: a long-lived enzyme takes
            // longer to build up than a founder can go without eating.
            field[c * C + 3] = cfg.enz_k;
        }

        let particles = storage_init(device, queue, "particles", bytemuck::cast_slice(&parts), n * 32);
        let genomes_buf = storage_init(device, queue, "genomes", &[], bytes_a);
        let genomes_b = storage_init(device, queue, "genomes_b", &[], bytes_b);
        {
            let s = split as usize;
            let a = n_init.min(s);
            queue.write_buffer(&genomes_buf, 0, bytemuck::cast_slice(&genomes[..a * GS]));
            if n_init > s {
                queue.write_buffer(&genomes_b, 0, bytemuck::cast_slice(&genomes[s * GS..n_init * GS]));
            }
        }
        let hidden = storage_init(device, queue, "hidden", &[], n * 32);
        let field_buf = storage_init(device, queue, "field", bytemuck::cast_slice(&field), cells * C as u64 * 4);
        let field_next = storage_init(device, queue, "field_next", &[], cells * C as u64 * 4);
        let delta = storage_init(device, queue, "delta", &[], cells * C as u64 * 4);
        let stats = storage_init(device, queue, "stats", &[], STATS as u64 * 4);
        let gate = storage_init(device, queue, "gate", &[], n * 4);
        let behave = storage_init(device, queue, "behave", &[], n * 32);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pure-params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let vis = wgpu::ShaderStages::COMPUTE;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pure"),
            entries: &[
                uniform_entry(0, vis),
                storage_entry(1, false, vis),
                storage_entry(2, false, vis),
                storage_entry(3, false, vis),
                storage_entry(4, true, vis),
                storage_entry(5, false, vis),
                storage_entry(6, false, vis),
                storage_entry(7, false, vis),
                storage_entry(8, false, vis),
                storage_entry(9, false, vis),
                storage_entry(10, false, vis),
            ],
        });
        fn e(b: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> { wgpu::BindGroupEntry { binding: b, resource: buf.as_entire_binding() } }
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pure"),
            layout: &layout,
            entries: &[
                e(0, &params),
                e(1, &particles),
                e(2, &genomes_buf),
                e(3, &hidden),
                e(4, &field_buf),
                e(5, &field_next),
                e(6, &delta),
                e(7, &stats),
                e(8, &gate),
                e(9, &behave),
                e(10, &genomes_b),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pure"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = gpu.shader("pure", include_str!("pure.wgsl"));
        let mk = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let p_field = mk("field_step");
        let p_agents = mk("agents");
        let p_divide = mk("divide");

        let mut eng = Self {
            gpu,
            cfg,
            tick: 0,
            params,
            particles,
            genomes: genomes_buf,
            genomes_b,
            hidden,
            field: field_buf,
            field_next,
            delta,
            stats,
            behave,
            bind,
            p_field,
            p_agents,
            p_divide,
        };
        if let Some(path) = eng.cfg.load.clone() {
            eng.load(&path)?;
        } else if let Some(path) = eng.cfg.tile.clone() {
            eng.load_tiled(&path)?;
        }
        Ok(eng)
    }

    pub fn step(&mut self, n: u32) {
        let device = &self.gpu.device;
        let queue = &self.gpu.queue;
        let cells = self.cfg.res * self.cfg.res;
        let field_bytes = cells as u64 * C as u64 * 4;
        // Bound how far the CPU runs ahead of the GPU. Without this, thousands
        // of submissions (each holding its params upload) pile up between
        // readbacks until the driver reports Out of Memory and drops the device.
        let mut pending: Option<wgpu::SubmissionIndex> = None;
        for t in 0..n {
            self.tick += 1;
            queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.cfg.params(self.tick)));
            let mut enc = device.create_command_encoder(&Default::default());
            enc.clear_buffer(&self.stats, 0, None);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &self.bind, &[]);
                pass.set_pipeline(&self.p_field);
                pass.dispatch_workgroups(cells.div_ceil(64), 1, 1);
            }
            enc.copy_buffer_to_buffer(&self.field_next, 0, &self.field, 0, field_bytes);
            enc.clear_buffer(&self.delta, 0, None);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &self.bind, &[]);
                pass.set_pipeline(&self.p_agents);
                pass.dispatch_workgroups(self.cfg.n_max.div_ceil(128), 1, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &self.bind, &[]);
                pass.set_pipeline(&self.p_divide);
                pass.dispatch_workgroups(self.cfg.n_max.div_ceil(128), 1, 1);
            }
            let idx = queue.submit([enc.finish()]);
            if t % 32 == 31 {
                if let Some(p) = pending.take() {
                    let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(p), timeout: None });
                }
                pending = idx;
            }
        }
    }

    fn read(&self, buf: &wgpu::Buffer, size: u64) -> Vec<u8> {
        let device = &self.gpu.device;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
        self.gpu.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let out = slice.get_mapped_range().expect("mapped").to_vec();
        staging.unmap();
        out
    }

    pub fn stats(&self) -> Stats {
        let raw = self.read(&self.stats, STATS as u64 * 4);
        let s: &[u32] = bytemuck::cast_slice(&raw);
        let a = s[0].max(1) as f32;
        Stats {
            alive: s[0],
            births: s[1],
            deaths: s[2],
            energy: s[3] as f32 / 100.0 / a,
            absorb: s[4] as f32 / 100.0 / a,
            share: s[5] as f32 / 100.0 / a,
            emit: s[6] as f32 / 100.0 / a,
            gate: s[7] as f32 / 100.0 / a,
            speed: s[8] as f32 / 100.0 / a,
            rho: s[9] as f32 / 100.0 / a,
            light: s[10] as f32 / 100.0 / a,
            diet: s[11] as f32 / 100.0 / a,
        }
    }

    pub fn particles(&self) -> Vec<Particle> {
        let raw = self.read(&self.particles, self.cfg.n_max as u64 * 32);
        bytemuck::cast_slice(&raw).to_vec()
    }

    pub fn behaviour(&self) -> Vec<[f32; 8]> {
        let raw = self.read(&self.behave, self.cfg.n_max as u64 * 32);
        bytemuck::cast_slice(&raw).to_vec()
    }

    pub fn energy_field(&self) -> Vec<f32> {
        let cells = (self.cfg.res * self.cfg.res) as u64;
        let raw = self.read(&self.field, cells * C as u64 * 4);
        let f: &[f32] = bytemuck::cast_slice(&raw);
        f.chunks(C).map(|c| c[0]).collect()
    }

    /// Stream every genome row, in slot order, through `f` in chunks; the rows
    /// span both genome buffers.
    fn genome_rows(&self, mut f: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
        let n = self.cfg.n_max as u64;
        let split = self.cfg.g_split as u64;
        let row = GS as u64 * 4;
        let device = &self.gpu.device;
        for (buf, rows) in [(&self.genomes, split), (&self.genomes_b, n - split)] {
            let total = rows * row;
            let chunk = 65536 * row;
            let mut off = 0u64;
            while off < total {
                let len = chunk.min(total - off);
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("g-readback"),
                    size: len,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut enc = device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(buf, off, &staging, 0, len);
                self.gpu.queue.submit([enc.finish()]);
                let slice = staging.slice(..);
                slice.map_async(wgpu::MapMode::Read, |_| {});
                let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
                f(&slice.get_mapped_range().expect("mapped"))?;
                staging.unmap();
                off += len;
            }
        }
        Ok(())
    }

    /// Write genome rows (slot order, starting at slot 0) across both buffers.
    fn write_genome_rows(&self, data: &[u8]) {
        let row = GS * 4;
        let split = self.cfg.g_split as usize;
        let rows = data.len() / row;
        let a = rows.min(split);
        let q = &self.gpu.queue;
        q.write_buffer(&self.genomes, 0, &data[..a * row]);
        if rows > split {
            q.write_buffer(&self.genomes_b, 0, &data[split * row..rows * row]);
        }
    }

    pub fn genome_clades(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.cfg.n_max as usize);
        let _ = self.genome_rows(|raw| {
            let g: &[f32] = bytemuck::cast_slice(raw);
            out.extend(g.chunks(GS).map(|r| r[G_CLADE]));
            Ok(())
        });
        out
    }

    /// Checkpoint: everything needed to resume bit-exactly.
    pub fn save(&self, path: &str) -> Result<()> {
        let n = self.cfg.n_max as u64;
        let cells = (self.cfg.res * self.cfg.res) as u64;
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(b"PURE0001")?;
        f.write_all(&self.tick.to_le_bytes())?;
        f.write_all(&self.cfg.n_max.to_le_bytes())?;
        f.write_all(&self.cfg.res.to_le_bytes())?;
        f.write_all(&self.read(&self.particles, n * 32))?;
        f.write_all(&self.read(&self.hidden, n * 32))?;
        f.write_all(&self.read(&self.field, cells * C as u64 * 4))?;
        // Genomes in slot order (the file format is the same as with one buffer).
        self.genome_rows(|raw| Ok(f.write_all(raw)?))?;
        Ok(())
    }

    fn load(&mut self, path: &str) -> Result<()> {
        let data = std::fs::read(path).with_context(|| format!("reading {path}"))?;
        if &data[0..8] != b"PURE0001" {
            bail!("{path} is not a pure checkpoint");
        }
        let rd = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
        let (tick, n, res) = (rd(8), rd(12), rd(16));
        if n != self.cfg.n_max || res != self.cfg.res {
            bail!("checkpoint is {n} particles at res {res}; pass the same --particles/--res");
        }
        let n = n as usize;
        let cells = (res * res) as usize;
        let mut o = 20;
        let q = &self.gpu.queue;
        q.write_buffer(&self.particles, 0, &data[o..o + n * 32]);
        o += n * 32;
        q.write_buffer(&self.hidden, 0, &data[o..o + n * 32]);
        o += n * 32;
        q.write_buffer(&self.field, 0, &data[o..o + cells * C * 4]);
        o += cells * C * 4;
        self.write_genome_rows(&data[o..o + n * GS * 4]);
        self.tick = tick;
        Ok(())
    }

    /// Seed a bigger world from a smaller checkpoint: k x k copies of its
    /// living cells, field and all, where k = this res / its res. Positions map
    /// into each tile; speeds and field are in grid units, so the physics each
    /// copy sees is unchanged. The copies diverge at once (noise is per slot).
    fn load_tiled(&mut self, path: &str) -> Result<()> {
        let data = std::fs::read(path).with_context(|| format!("reading {path}"))?;
        if &data[0..8] != b"PURE0001" {
            bail!("{path} is not a pure checkpoint");
        }
        let rd = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
        let (tick, n, res) = (rd(8) as u32, rd(12) as usize, rd(16));
        if self.cfg.res % res != 0 {
            bail!("--res {} is not a multiple of the checkpoint's res {res}", self.cfg.res);
        }
        let k = (self.cfg.res / res) as usize;
        let cells = (res * res) as usize;
        let mut o = 20;
        let parts: &[Particle] = bytemuck::cast_slice(&data[o..o + n * 32]);
        o += n * 32;
        let hid = &data[o..o + n * 32];
        o += n * 32;
        let fld: &[f32] = bytemuck::cast_slice(&data[o..o + cells * C * 4]);
        o += cells * C * 4;
        let gens = &data[o..o + n * GS * 4];
        let alive: Vec<usize> = (0..n).filter(|&i| parts[i].alive != 0).collect();
        let need = alive.len() * k * k;
        if need > self.cfg.n_max as usize {
            bail!("{} living cells x {} tiles = {need} > --particles {}", alive.len(), k * k, self.cfg.n_max);
        }
        let nm = self.cfg.n_max as usize;
        let mut np = vec![Particle::default(); nm];
        let mut nh = vec![0u8; nm * 32];
        let mut ng = vec![0u8; need * GS * 4];
        let big = self.cfg.res as usize;
        let mut nf = vec![0f32; big * big * C];
        let mut s = 0usize;
        for ty in 0..k {
            for tx in 0..k {
                // Tile (tx, ty) covers [-1 + 2tx/k, -1 + 2(tx+1)/k] in x.
                let (ox, oy) = (-1.0 + (2 * tx + 1) as f32 / k as f32, -1.0 + (2 * ty + 1) as f32 / k as f32);
                for &i in &alive {
                    let mut pp = parts[i];
                    pp.pos = [pp.pos[0] / k as f32 + ox, pp.pos[1] / k as f32 + oy];
                    np[s] = pp;
                    nh[s * 32..(s + 1) * 32].copy_from_slice(&hid[i * 32..(i + 1) * 32]);
                    ng[s * GS * 4..(s + 1) * GS * 4].copy_from_slice(&gens[i * GS * 4..(i + 1) * GS * 4]);
                    s += 1;
                }
                let r = res as usize;
                for y in 0..r {
                    let dst = ((ty * r + y) * big + tx * r) * C;
                    nf[dst..dst + r * C].copy_from_slice(&fld[y * r * C..(y + 1) * r * C]);
                }
            }
        }
        let q = &self.gpu.queue;
        q.write_buffer(&self.particles, 0, bytemuck::cast_slice(&np));
        q.write_buffer(&self.hidden, 0, &nh);
        q.write_buffer(&self.field, 0, bytemuck::cast_slice(&nf));
        self.write_genome_rows(&ng);
        self.tick = tick;
        println!("tiled {path}: {} living cells x {}x{} = {need} at res {}", alive.len(), k, k, big);
        Ok(())
    }
}

// --- analysis ------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
pub struct Body {
    pub size: usize,
    pub cx: f32,
    pub cy: f32,
    pub radius: f32,
    /// Distance between the mean behaviour of rim cells and interior cells.
    pub strat: f32,
    /// The same, in units of the body's own behavioural spread.
    pub strat_z: f32,
    pub rim_n: usize,
    pub int_n: usize,
}

#[derive(Debug, Default)]
pub struct Morph {
    pub bodies: Vec<Body>,
    pub in_bodies: f32,
    pub alive: usize,
    /// Mean diet (0 sunlight, 1 waste) of rim cells, interior cells, everyone;
    /// and the fraction of all cells that are waste specialists (diet > 0.7).
    pub diet: [f32; 4],
}

/// Bodies = 4-connected components of grid cells that are denser than twice the
/// world average. Rim cells touch a non-body cell; the rest are interior.
pub fn analyse(cfg: &PureCfg, parts: &[Particle], beh: &[[f32; 8]], min_size: usize) -> Morph {
    let g = (cfg.res / 2).max(16) as usize;
    let cellw = 2.0 / g as f32;
    let mut count = vec![0u32; g * g];
    let mut which = vec![usize::MAX; parts.len()];
    let mut alive = 0usize;
    for (i, p) in parts.iter().enumerate() {
        if p.alive == 0 {
            continue;
        }
        alive += 1;
        let x = (((p.pos[0] + 1.0) / cellw) as isize).clamp(0, g as isize - 1) as usize;
        let y = (((p.pos[1] + 1.0) / cellw) as isize).clamp(0, g as isize - 1) as usize;
        which[i] = y * g + x;
        count[y * g + x] += 1;
    }
    let mean = alive as f32 / (g * g) as f32;
    let thr = (2.0 * mean).max(2.0);
    let occ: Vec<bool> = count.iter().map(|&c| c as f32 >= thr).collect();
    let mut label = vec![u32::MAX; g * g];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    let mut stack = Vec::new();
    for s in 0..g * g {
        if !occ[s] || label[s] != u32::MAX {
            continue;
        }
        let id = comps.len() as u32;
        let mut cells = Vec::new();
        label[s] = id;
        stack.push(s);
        while let Some(c) = stack.pop() {
            cells.push(c);
            let (x, y) = (c % g, c / g);
            let nb = [
                (x > 0).then(|| c - 1),
                (x + 1 < g).then(|| c + 1),
                (y > 0).then(|| c - g),
                (y + 1 < g).then(|| c + g),
            ];
            for n in nb.into_iter().flatten() {
                if occ[n] && label[n] == u32::MAX {
                    label[n] = id;
                    stack.push(n);
                }
            }
        }
        comps.push(cells);
    }
    let rim = |c: usize| -> bool {
        let (x, y) = (c % g, c / g);
        let id = label[c];
        x == 0 || y == 0 || x + 1 == g || y + 1 == g
            || label[c - 1] != id || label[c + 1] != id || label[c - g] != id || label[c + g] != id
    };
    // Per-component accumulators.
    let k = comps.len();
    let mut n = vec![0usize; k];
    let mut sx = vec![0f64; k];
    let mut sy = vec![0f64; k];
    let mut rim_sum = vec![[0f64; 8]; k];
    let mut int_sum = vec![[0f64; 8]; k];
    let mut sq = vec![[0f64; 8]; k];
    let mut rim_n = vec![0usize; k];
    let mut int_n = vec![0usize; k];
    let is_rim: Vec<bool> = (0..g * g).map(|c| label[c] != u32::MAX && rim(c)).collect();
    let mut dg = [0f64; 6];
    for (i, p) in parts.iter().enumerate() {
        if p.alive == 0 { continue; }
        let d = beh[i][0] as f64;
        dg[4] += d;
        if d > 0.7 { dg[5] += 1.0; }
        let c = which[i];
        if c != usize::MAX && label[c] != u32::MAX {
            if is_rim[c] { dg[0] += d; dg[1] += 1.0; } else { dg[2] += d; dg[3] += 1.0; }
        }
    }
    let a = alive.max(1) as f64;
    let diet = [(dg[0] / dg[1].max(1.0)) as f32, (dg[2] / dg[3].max(1.0)) as f32, (dg[4] / a) as f32, (dg[5] / a) as f32];
    for (i, p) in parts.iter().enumerate() {
        let c = which[i];
        if c == usize::MAX || label[c] == u32::MAX {
            continue;
        }
        let id = label[c] as usize;
        n[id] += 1;
        sx[id] += p.pos[0] as f64;
        sy[id] += p.pos[1] as f64;
        let b = &beh[i];
        let tgt = if is_rim[c] { &mut rim_sum[id] } else { &mut int_sum[id] };
        for d in 0..8 {
            tgt[d] += b[d] as f64;
            sq[id][d] += (b[d] as f64) * (b[d] as f64);
        }
        if is_rim[c] {
            rim_n[id] += 1;
        } else {
            int_n[id] += 1;
        }
    }
    let mut bodies = Vec::new();
    let mut in_b = 0usize;
    for id in 0..k {
        if n[id] < min_size {
            continue;
        }
        in_b += n[id];
        let (mut dist2, mut var) = (0f64, 0f64);
        for d in 0..8 {
            let all = (rim_sum[id][d] + int_sum[id][d]) / n[id] as f64;
            var += sq[id][d] / n[id] as f64 - all * all;
            if rim_n[id] > 0 && int_n[id] > 0 {
                let a = rim_sum[id][d] / rim_n[id] as f64;
                let b = int_sum[id][d] / int_n[id] as f64;
                dist2 += (a - b) * (a - b);
            }
        }
        let strat = dist2.sqrt() as f32;
        bodies.push(Body {
            size: n[id],
            cx: (sx[id] / n[id] as f64) as f32,
            cy: (sy[id] / n[id] as f64) as f32,
            radius: ((comps[id].len() as f32) / std::f32::consts::PI).sqrt() * cellw,
            strat,
            strat_z: strat / (var.max(1e-9).sqrt() as f32),
            rim_n: rim_n[id],
            int_n: int_n[id],
        });
    }
    bodies.sort_by(|a, b| b.size.cmp(&a.size));
    Morph { in_bodies: in_b as f32 / alive.max(1) as f32, bodies, alive, diet }
}

pub fn morph_line(m: &Morph) -> String {
    let b = &m.bodies;
    if b.is_empty() {
        return format!("morph: no bodies  alive {}  diet all {:.2} eaters {:.0}%", m.alive, m.diet[2], 100.0 * m.diet[3]);
    }
    let sizes: Vec<usize> = b.iter().map(|x| x.size).collect();
    let mean = sizes.iter().sum::<usize>() as f32 / sizes.len() as f32;
    let med = sizes[sizes.len() / 2];
    // Stratification over bodies with a real interior, size-weighted.
    let (mut sw, mut s, mut sz) = (0f32, 0f32, 0f32);
    for x in b.iter().filter(|x| x.int_n >= 20 && x.rim_n >= 20) {
        sw += x.size as f32;
        s += x.strat * x.size as f32;
        sz += x.strat_z * x.size as f32;
    }
    let (s, sz) = if sw > 0.0 { (s / sw, sz / sw) } else { (0.0, 0.0) };
    format!(
        "morph: bodies {}  mean {:.0}  median {}  largest {} ({:.1}% of pop)  in-bodies {:.0}%  strat {:.3}  strat_z {:.2}  diet rim {:.2} int {:.2} all {:.2} eaters {:.0}%",
        b.len(),
        mean,
        med,
        sizes[0],
        100.0 * sizes[0] as f32 / m.alive.max(1) as f32,
        100.0 * m.in_bodies,
        s,
        sz,
        m.diet[0],
        m.diet[1],
        m.diet[2],
        100.0 * m.diet[3]
    )
}

// --- rendering -------------------------------------------------------------------

pub struct View {
    pub cx: f32,
    pub cy: f32,
    pub zoom: f32,
}

pub fn render(cfg: &PureCfg, parts: &[Particle], energy: &[f32], view: &View, w: usize, h: usize) -> Vec<u8> {
    let mut buf = vec![0u8; w * h * 4];
    let half = 1.0 / view.zoom; // half-extent of the view in world units (vertical)
    let px_per_world = h as f32 / (2.0 * half);
    let res = cfg.res as usize;
    // Background: the energy field, dark maroon where rich, near-black where
    // grazed out. Depletion halos around bodies show up here.
    for y in 0..h {
        let wy = view.cy + (y as f32 - h as f32 / 2.0) / px_per_world;
        for x in 0..w {
            let wx = view.cx + (x as f32 - w as f32 / 2.0) / px_per_world;
            let o = (y * w + x) * 4;
            let (r, g, b) = if wx.abs() < 1.0 && wy.abs() < 1.0 {
                let gx = (((wx + 1.0) / 2.0) * res as f32) as usize;
                let gy = (((wy + 1.0) / 2.0) * res as f32) as usize;
                let e = (energy[gy.min(res - 1) * res + gx.min(res - 1)] / cfg.food_max).clamp(0.0, 1.0);
                (12.0 + 70.0 * e, 6.0 + 10.0 * e, 14.0 + 24.0 * e)
            } else {
                (0.0, 0.0, 0.0)
            };
            buf[o] = r as u8;
            buf[o + 1] = g as u8;
            buf[o + 2] = b as u8;
            buf[o + 3] = 255;
        }
    }
    let cell_px = px_per_world * 2.0 / res as f32;
    let rad = (cell_px * 0.45).clamp(0.6, 6.0);
    let ri = rad.ceil() as isize;
    for p in parts.iter().filter(|p| p.alive != 0) {
        let sx = (p.pos[0] - view.cx) * px_per_world + w as f32 / 2.0;
        let sy = (p.pos[1] - view.cy) * px_per_world + h as f32 / 2.0;
        if sx < -8.0 || sy < -8.0 || sx > w as f32 + 8.0 || sy > h as f32 + 8.0 {
            continue;
        }
        let col = [(p.colour & 255) as f32, ((p.colour >> 8) & 255) as f32, ((p.colour >> 16) & 255) as f32];
        for dy in -ri..=ri {
            for dx in -ri..=ri {
                let px = sx as isize + dx;
                let py = sy as isize + dy;
                if px < 0 || py < 0 || px >= w as isize || py >= h as isize {
                    continue;
                }
                let ddx = px as f32 + 0.5 - sx;
                let ddy = py as f32 + 0.5 - sy;
                let d = (ddx * ddx + ddy * ddy).sqrt();
                let a = (rad + 0.5 - d).clamp(0.0, 1.0);
                if a <= 0.0 {
                    continue;
                }
                // Light from the upper left gives the dots a little volume.
                let shade = 1.0 + 0.35 * (-(ddx + ddy) / (rad * 1.5 + 0.5)).clamp(-1.0, 1.0);
                let o = (py as usize * w + px as usize) * 4;
                for c in 0..3 {
                    let v = (col[c] * shade).min(255.0);
                    buf[o + c] = (buf[o + c] as f32 * (1.0 - a) + v * a) as u8;
                }
            }
        }
    }
    buf
}

fn write_png(path: &str, buf: &[u8], w: usize, h: usize) -> Result<()> {
    let file = std::fs::File::create(path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(buf)?;
    Ok(())
}

/// Centre of the most stratified big body, else the biggest one, else origin.
fn pick_view(m: &Morph, zoom: f32) -> View {
    let best = m
        .bodies
        .iter()
        .filter(|b| b.size >= 200 && b.int_n >= 20)
        .max_by(|a, b| (a.strat_z * (a.size as f32).sqrt()).total_cmp(&(b.strat_z * (b.size as f32).sqrt())))
        .or(m.bodies.first());
    let lim = 1.0 - 1.0 / zoom;
    match best {
        Some(b) if zoom > 1.0 => View { cx: b.cx.clamp(-lim, lim), cy: b.cy.clamp(-lim, lim), zoom },
        _ => View { cx: 0.0, cy: 0.0, zoom: zoom.max(1.0) },
    }
}

fn hud(buf: &mut [u8], w: usize, h: usize, line: &str) {
    crate::video::panel(buf, w, h, 0, 0, line.len() * 12 + 16, 26, [0, 0, 0], 0.6);
    crate::video::text(buf, w, h, 8, 6, 2, line, [230, 230, 230], 1.0);
}

// --- driver ------------------------------------------------------------------------

pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let cfg = PureCfg::parse(args)?;
    println!("pure: {:?}", cfg);
    let mut eng = Engine::new(cfg.clone())?;
    let t0 = Instant::now();
    let mut last = Instant::now();
    let mut last_tick = eng.tick;
    let end = eng.tick + cfg.ticks;
    while eng.tick < end {
        let n = cfg.report_every.min(end - eng.tick);
        eng.step(n);
        let s = eng.stats();
        let dt = last.elapsed().as_secs_f32();
        println!(
            "tick {:>7}  pop {:>8}  born {:>6}  died {:>6}  E {:.3}  absorb {:.2}  share {:.2}  emit {:.2}  gate {:.2}  speed {:.2}  rho {:.1}  light {:.2}  diet {:.2}  {:.0} t/s",
            eng.tick, s.alive, s.births, s.deaths, s.energy, s.absorb, s.share, s.emit, s.gate, s.speed, s.rho, s.light, s.diet,
            (eng.tick - last_tick) as f32 / dt
        );
        last = Instant::now();
        last_tick = eng.tick;
        if s.alive == 0 {
            println!("extinct");
            break;
        }
        let big = eng.tick % (cfg.report_every * 5) == 0 || eng.tick >= end;
        if big {
            let parts = eng.particles();
            let beh = eng.behaviour();
            let m = analyse(&eng.cfg, &parts, &beh, 50);
            println!("  {}", morph_line(&m));
            if let Some(snap) = &cfg.snap {
                let e = eng.energy_field();
                let view = pick_view(&m, cfg.snap_zoom);
                let mut img = render(&eng.cfg, &parts, &e, &View { cx: 0.0, cy: 0.0, zoom: 1.0 }, 900, 900);
                hud(&mut img, 900, 900, &format!("tick {}  pop {}", eng.tick, s.alive));
                write_png(&snap.replace("{t}", &eng.tick.to_string()), &img, 900, 900)?;
                if cfg.snap_zoom > 1.0 {
                    let mut zimg = render(&eng.cfg, &parts, &e, &view, 900, 900);
                    hud(&mut zimg, 900, 900, &format!("tick {}  zoom {:.0}x", eng.tick, view.zoom));
                    write_png(&snap.replace("{t}", &format!("{}-zoom", eng.tick)), &zimg, 900, 900)?;
                }
            }
        }
    }
    let parts = eng.particles();
    let beh = eng.behaviour();
    let m = analyse(&eng.cfg, &parts, &beh, 50);
    println!("final {}", morph_line(&m));
    for (i, b) in m.bodies.iter().take(8).enumerate() {
        println!(
            "  body {i}: size {}  centre ({:.2},{:.2})  r {:.3}  rim {} int {}  strat {:.3}  z {:.2}",
            b.size, b.cx, b.cy, b.radius, b.rim_n, b.int_n, b.strat, b.strat_z
        );
    }
    let clades = eng.genome_clades();
    let mut cc = [0usize; 24];
    for (p, c) in parts.iter().zip(&clades) {
        if p.alive != 0 {
            cc[(*c as usize).min(23)] += 1;
        }
    }
    let surviving = cc.iter().filter(|&&x| x > 0).count();
    println!("founder clades surviving: {surviving}/24  {:?}", cc);
    println!("ran {} ticks in {:.1}s", cfg.ticks, t0.elapsed().as_secs_f32());
    if let Some(path) = &cfg.save {
        eng.save(path)?;
        println!("saved {path}");
    }

    if let Some(out) = cfg.video.clone() {
        record(&mut eng, &out, &m)?;
    }
    Ok(())
}

fn record(eng: &mut Engine, out: &str, m: &Morph) -> Result<()> {
    let cfg = eng.cfg.clone();
    let (w, h) = (cfg.size as usize, cfg.size as usize);
    let mut view = pick_view(m, cfg.zoom);
    let mut child = Command::new(crate::video::ffmpeg_cmd())
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s"])
        .arg(format!("{w}x{h}"))
        .args(["-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "medium"])
        .arg(out)
        .stdin(Stdio::piped())
        .spawn()
        .context("starting ffmpeg")?;
    let stdin = child.stdin.as_mut().context("ffmpeg stdin")?;
    for f in 0..cfg.frames {
        if f > 0 {
            eng.step(cfg.frame_every);
        }
        let parts = eng.particles();
        let e = eng.energy_field();
        if cfg.zoom > 1.0 && f % 60 == 59 {
            // Follow the body: re-pick the nearest big body to the current view.
            let beh = eng.behaviour();
            let m2 = analyse(&cfg, &parts, &beh, 50);
            if let Some(b) = m2.bodies.iter().filter(|b| b.size >= 200).min_by(|a, b| {
                let da = (a.cx - view.cx).powi(2) + (a.cy - view.cy).powi(2);
                let db = (b.cx - view.cx).powi(2) + (b.cy - view.cy).powi(2);
                da.total_cmp(&db)
            }) {
                let lim = 1.0 - 1.0 / cfg.zoom;
                view.cx += (b.cx.clamp(-lim, lim) - view.cx) * 0.5;
                view.cy += (b.cy.clamp(-lim, lim) - view.cy) * 0.5;
            }
        }
        let alive = parts.iter().filter(|p| p.alive != 0).count();
        let mut img = render(&cfg, &parts, &e, &view, w, h);
        hud(&mut img, w, h, &format!("tick {}  pop {}  zoom {:.1}x", eng.tick, alive, view.zoom));
        stdin.write_all(&img)?;
    }
    drop(child.stdin.take());
    let st = child.wait()?;
    if !st.success() {
        bail!("ffmpeg failed");
    }
    println!("wrote {out}");
    Ok(())
}
