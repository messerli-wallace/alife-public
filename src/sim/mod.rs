//! The simulation: buffer layout, pass wiring and the tick order.
//!
//! Every pass is a separate compute module with its own bind group, so the
//! evolutionary mechanics can be swapped without touching physics, inference or
//! rendering. Tick order matters and is documented in [`Sim::tick`].

pub mod spawn;
pub mod state;
pub mod wgsl;

use crate::config::{
    SimConfig, SimParams, CH_FOOD, CH_SIGNAL, CH_TOXIN, FIELD_CHANNELS, GENOME_STRIDE,
    PERCEPTION_STRIDE,
};
use crate::gpu::{Gpu, storage_entry, uniform_entry};
use spawn::{Instance, Particle};
use bytemuck::Zeroable;
use std::sync::mpsc;

// --- GPU-side layout constants (mirrored into WGSL by `sim::wgsl`) ----------

/// Floor for the spatial hash bucket size; the real value is per-simulation.
pub const CELL_CAP_MIN: u32 = 512;
pub const FLAG_ALIVE: u32 = 1;
pub const INVALID_SLOT: u32 = 0xFFFF_FFFF;

pub const COUNTER_PFREE: u32 = 0;
pub const COUNTER_GFREE: u32 = 1;
pub const COUNTER_DRAW: u32 = 2;

pub const STAT_BIRTHS: u32 = 0;
pub const STAT_DEATHS: u32 = 1;
pub const STAT_ENERGY: u32 = 2;
pub const STAT_ALIVE: u32 = 3;
pub const STAT_SPECIES: u32 = 4;
pub const STATS_LEN: u32 = 8;

const COMPUTE: wgpu::ShaderStages = wgpu::ShaderStages::COMPUTE;

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub alive: u32,
    pub births: u32,
    pub deaths: u32,
    pub mean_energy: f32,
    pub species: [u32; 4],
}

impl Stats {
    /// Effective number of species: exp(Shannon entropy). 1.0 means one clade
    /// has taken everything; near 4.0 means the four are evenly mixed.
    pub fn diversity(&self) -> f32 {
        let total: u32 = self.species.iter().sum();
        if total == 0 {
            return 0.0;
        }
        let mut h = 0.0f32;
        for &c in &self.species {
            if c > 0 {
                let p = c as f32 / total as f32;
                h -= p * p.ln();
            }
        }
        h.exp()
    }
}

#[allow(dead_code)]
pub struct Sim {
    pub cfg: SimConfig,
    pub params: SimParams,
    /// Genome pool element type, needed to decode readbacks.
    use_f16: bool,

    // --- buffers ---------------------------------------------------------
    // These are the canonical handles for every GPU resource. Bind groups hold
    // their own references, so a few are only touched at construction time;
    // they stay here so later passes and debug readbacks can reach them by name.
    #[allow(dead_code)]
    pub particles: wgpu::Buffer,
    #[allow(dead_code)]
    accel: wgpu::Buffer,
        intent: wgpu::Buffer,
    /// Predation ledger: `[2i]` energy gained this tick, `[2i+1]` energy lost.
    bite: wgpu::Buffer,
    perception: wgpu::Buffer,
    /// Current field tensor, `FIELD_CHANNELS` floats per cell — read by particles
    /// and the field renderer.
    pub field: wgpu::Buffer,
    /// Scratch grid written by the diffusion pass, then copied back into
    /// `field`. A copy is cheaper than ping-ponging every bind group.
    field_next: wgpu::Buffer,
    /// Brain state and division gate (per slot), kept out of the Particle
    /// struct so its 56-byte layout stays cache-friendly.
    hidden: wgpu::Buffer,
    gate: wgpu::Buffer,
    chem: wgpu::Buffer,
    sense_range: wgpu::Buffer,
    aim: wgpu::Buffer,
    clade_id: wgpu::Buffer,
    chem2: wgpu::Buffer,
    chem3: wgpu::Buffer,
    /// Fixed-point atomic accumulator for grazing and emissions.
    delta: wgpu::Buffer,
    phase_acc: wgpu::Buffer,
    genomes: wgpu::Buffer,
    genome_refs: wgpu::Buffer,
    genome_free: wgpu::Buffer,
    pfree: wgpu::Buffer,
    /// Birth staging buffer: `decide` writes here, `apply` publishes it.
    born: wgpu::Buffer,
    counters: wgpu::Buffer,
    stats: wgpu::Buffer,
    population: wgpu::Buffer,
    stats_read: wgpu::Buffer,
    cell_count: wgpu::Buffer,
    cell_start: wgpu::Buffer,
    cell_total: wgpu::Buffer,
    cell_items: wgpu::Buffer,
    instances: wgpu::Buffer,
    indirect: wgpu::Buffer,
    params_buf: wgpu::Buffer,

    // --- passes ----------------------------------------------------------
    p_hash: wgpu::ComputePipeline,
    b_hash: wgpu::BindGroup,
    p_hash_scan: wgpu::ComputePipeline,
    b_hash_scan: wgpu::BindGroup,
    p_scan_blocks: wgpu::ComputePipeline,
    b_scan_blocks: wgpu::BindGroup,
    p_scan_add: wgpu::ComputePipeline,
    b_scan_add: wgpu::BindGroup,
    p_hash_place: wgpu::ComputePipeline,
    b_hash_place: wgpu::BindGroup,
    p_hash_sort: wgpu::ComputePipeline,
    b_hash_sort: wgpu::BindGroup,
    p_interact: wgpu::ComputePipeline,
    b_interact: wgpu::BindGroup,
    p_brain: wgpu::ComputePipeline,
    b_brain: wgpu::BindGroup,
    p_integrate: wgpu::ComputePipeline,
    b_integrate: wgpu::BindGroup,
    p_life: wgpu::ComputePipeline,
    b_life: wgpu::BindGroup,
    p_repro: wgpu::ComputePipeline,
    b_repro: wgpu::BindGroup,
    p_repro_apply: wgpu::ComputePipeline,
    p_gc: wgpu::ComputePipeline,
    p_gc_scan: wgpu::ComputePipeline,
    b_gc: wgpu::BindGroup,
    p_field_step: wgpu::ComputePipeline,
    b_field_step: wgpu::BindGroup,
    p_phase_sum: wgpu::ComputePipeline,
    b_phase_sum: wgpu::BindGroup,
    p_field_sense: wgpu::ComputePipeline,
    b_field_sense: wgpu::BindGroup,
    p_prep: wgpu::ComputePipeline,
    p_finalize: wgpu::ComputePipeline,
    b_prep: wgpu::BindGroup,

    device: wgpu::Device,
    queue: wgpu::Queue,
}

/// Pack genome floats for upload as either f16 or f32 storage.
fn pack_genomes(values: &[f32], f16: bool) -> Vec<u8> {
    if !f16 {
        return bytemuck::cast_slice(values).to_vec();
    }
    let mut out = Vec::with_capacity(values.len() * 2);
    for v in values {
        out.extend_from_slice(&half::f16::from_f32(*v).to_bits().to_le_bytes());
    }
    out
}

pub fn shader_source(name: &str, f16: bool, cell_cap: u32) -> String {
    let body = match name {
        "hash" => include_str!("../shaders/hash.wgsl"),
        "interaction" => include_str!("../shaders/interaction.wgsl"),
        "brain" => include_str!("../shaders/brain.wgsl"),
        "integrate" => include_str!("../shaders/integrate.wgsl"),
        "life" => include_str!("../shaders/life.wgsl"),
        "reproduce" => include_str!("../shaders/reproduce.wgsl"),
        "gc" => include_str!("../shaders/gc.wgsl"),
        "field_step" => include_str!("../shaders/field_step.wgsl"),
        "phase_sum" => include_str!("../shaders/phase_sum.wgsl"),
        "field_sense" => include_str!("../shaders/field_sense.wgsl"),
        "prep" => include_str!("../shaders/prep.wgsl"),
        other => unreachable!("unknown shader {other}"),
    };
    let genome_ty = if f16 { "array<f16>" } else { "array<f32>" };
    let writable = name == "reproduce";
    let body = body
        .replace("GENOME_ARRAY", genome_ty)
        .replace("//@genome", wgsl::genome_accessors(f16, writable));
    let mut s = wgsl::prelude(f16, cell_cap);
    s.push_str(&body);
    s
}

#[allow(clippy::too_many_arguments)]
fn make_pass(
    device: &wgpu::Device,
    label: &str,
    shader: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
    bindings: &[wgpu::BindGroupEntry<'_>],
    entry_point: &str,
) -> (wgpu::ComputePipeline, wgpu::BindGroup) {
    let (pipeline, bind_group, _) =
        make_pass_full(device, label, shader, entries, bindings, entry_point);
    (pipeline, bind_group)
}

/// As [`make_pass`], but also hands back the pipeline layout so a shader with a
/// second entry point can share the identical bind group and module resources.
#[allow(clippy::too_many_arguments)]
fn make_pass_full(
    device: &wgpu::Device,
    label: &str,
    shader: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
    bindings: &[wgpu::BindGroupEntry<'_>],
    entry_point: &str,
) -> (wgpu::ComputePipeline, wgpu::BindGroup, wgpu::PipelineLayout) {
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(&format!("{label}-bgl")),
        entries,
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{label}-layout")),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(&format!("{label}-shader")),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(&format!("{label}-pipeline")),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("{label}-bind")),
        layout: &bgl,
        entries: bindings,
    });
    (pipeline, bind_group, layout)
}

fn buf_entry(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buf.as_entire_binding(),
    }
}

impl Sim {
    pub fn new(gpu: &Gpu, cfg: SimConfig) -> Self {
        let device = &gpu.device;
        let queue = gpu.queue.clone();

        // The genome pool is the memory wall, not the particle count: one slot is
        // GENOME_STRIDE floats, and Vulkan caps a single buffer at 2 GiB. Clamp
        // the pool to what actually fits; when it fills, births clone instead of
        // mutating, which is a graceful degradation rather than a crash.
        let mut cfg = cfg;
        let slot_bytes = (GENOME_STRIDE * if gpu.use_f16 { 2 } else { 4 }) as u64;
        let max_genomes = (device.limits().max_buffer_size / slot_bytes) as u32;
        if cfg.genome_capacity > max_genomes {
            log::warn!(
                "genome pool {} exceeds the {:.1} GiB single-buffer limit at {slot_bytes} B/slot; \
                 capping at {}",
                cfg.genome_capacity,
                device.limits().max_buffer_size as f64 / (1024.0 * 1024.0 * 1024.0),
                max_genomes
            );
            cfg.genome_capacity = max_genomes;
        }
        cfg.initial_genomes = cfg.initial_genomes.clamp(1, cfg.genome_capacity);

        let params = SimParams::new(&cfg);

        let max = cfg.max_particles as u64;
        let cap = cfg.genome_capacity as u64;
        let grid = cfg.grid_dim() as u64;
        let n_cells = grid * grid;

        let init = spawn::build(&cfg);

        // Small storage buffer reused for anything with a handful of entries.
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: std::mem::size_of::<SimParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let particles = crate::gpu::storage_init(
            device,
            &queue,
            "particles",
            bytemuck::cast_slice(&init.particles),
            max * std::mem::size_of::<Particle>() as u64,
        );
        let genomes = crate::gpu::storage_init(
            device,
            &queue,
            "genomes",
            &pack_genomes(&init.genomes, gpu.use_f16),
            cap * GENOME_STRIDE as u64 * if gpu.use_f16 { 2 } else { 4 },
        );
        let genome_refs = crate::gpu::storage_init(
            device,
            &queue,
            "genome_refs",
            bytemuck::cast_slice(&init.genome_refs),
            cap * 4,
        );
        let genome_free = crate::gpu::storage_init(
            device,
            &queue,
            "genome_free",
            bytemuck::cast_slice(&init.genome_free),
            cap * 4,
        );
        let born = crate::gpu::storage_init(
            device,
            &queue,
            "born",
            bytemuck::cast_slice(&vec![Particle::zeroed(); max as usize]),
            max * std::mem::size_of::<Particle>() as u64,
        );
        let pfree = crate::gpu::storage_init(
            device,
            &queue,
            "pfree",
            bytemuck::cast_slice(&init.pfree),
            max * 4,
        );

        let counters_init = [
            init.pfree_count,
            init.genome_free_count,
            0u32,
            0u32,
        ];
        let counters = crate::gpu::storage_init(
            device,
            &queue,
            "counters",
            bytemuck::cast_slice(&counters_init),
            16,
        );

        let accel = crate::gpu::storage_init(
            device,
            &queue, "accel", &[], max * 8);
        let intent = crate::gpu::storage_init(
            device,
            &queue, "intent", &[], max * 16);
        let bite = crate::gpu::storage_init(
            device,
            &queue, "bite", &[], max * 8);
        let perception = crate::gpu::storage_init(
            device,
            &queue, "perception", &[], max * PERCEPTION_STRIDE as u64 * 16);
        // Recurrent state, one vec4f per slot, and the brain's division gate.
        let hidden = crate::gpu::storage_init(device, &queue, "hidden", &[], max * 16);
        let gate = crate::gpu::storage_init(device, &queue, "gate", &[], max * 4);
        // Cached per-slot chemistry (aim, energy response, velocity response,
        // split). Written by the brain so the sense pass never reads a genome.
        let chem = crate::gpu::storage_init(device, &queue, "chem", &[], max * 16);
        // Sense radius per slot (field cells), cached with the chemistry.
        let sense_range = crate::gpu::storage_init(device, &queue, "sense_range", &[], max * 4);
        // Normalised aim mixture over the free channels.
        let aim = crate::gpu::storage_init(device, &queue, "aim", &[], max * 16);
        let clade_id = crate::gpu::storage_init(device, &queue, "clade_id", &[], max * 4);
        let chem2 = crate::gpu::storage_init(device, &queue, "chem2", &[], max * 16);
        let chem3 = crate::gpu::storage_init(device, &queue, "chem3", &[], max * 16);
        let stats = crate::gpu::storage_init(
            device,
            &queue, "stats", &[], STATS_LEN as u64 * 4);
        // Last tick's live count, kept outside the per-tick stats clear so the
        // field step can scale food supply by how full the world is.
        let population = crate::gpu::storage_init(device, &queue, "population", &[], 8);
        let cell_count = crate::gpu::storage_init(
            device,
            &queue, "cell_count", &[], n_cells * 4);
        let cell_start = crate::gpu::storage_init(
            device,
            &queue, "cell_start", &[], n_cells * 4);
        let cell_total = crate::gpu::storage_init(
            device,
            &queue, "cell_total", &[], n_cells * 4);
        // Exact capacity: the counting sort stores every alive slot exactly once.
        let cell_items = crate::gpu::storage_init(
            device,
            &queue,
            "cell_items",
            &[],
            cfg.max_particles as u64 * 4,
        );
        // One partial sum per 1024-cell block of the parallel prefix scan.
        let block_sum = crate::gpu::storage_init(
            device,
            &queue,
            "block_sum",
            &[],
            (n_cells / 1024 + 2) * 4,
        );

        let field_floats = cfg.field_cells() as u64 * FIELD_CHANNELS as u64;
        let field_bytes = field_floats * 4;
        let field = crate::gpu::storage_init(
            device,
            &queue,
            "field",
            bytemuck::cast_slice(&init.field),
            field_bytes,
        );
        let field_next = crate::gpu::storage_init(device, &queue, "field_next", &[], field_bytes);
        // One fixed-point accumulator per (cell, channel).
        let delta = crate::gpu::storage_init(device, &queue, "delta", &[], field_bytes);
        // Global phase-field sum (fixed point), for the zero-mean projection.
        let phase_acc = crate::gpu::storage_init(device, &queue, "phase_acc", &[], 128);
        let instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances"),
            size: max * std::mem::size_of::<Instance>() as u64,
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let indirect = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("indirect"),
            size: 16,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let stats_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats_read"),
            size: STATS_LEN as u64 * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- passes ---------------------------------------------------------
        let u = |b: u32| uniform_entry(b, COMPUTE);
        let r = |b: u32| storage_entry(b, true, COMPUTE);
        let w = |b: u32| storage_entry(b, false, COMPUTE);

        // Counting-sort hash. All entry points share one declaration set, so each
        // layout lists all six bindings; the unused ones are simply not touched.
        let hash_entries = [u(0), r(1), w(2), w(3), w(4), w(5), w(6)];
        fn hash_bindings_b<'a>(
            params: &'a wgpu::Buffer,
            particles: &'a wgpu::Buffer,
            cell_count: &'a wgpu::Buffer,
            cell_items: &'a wgpu::Buffer,
            cell_start: &'a wgpu::Buffer,
            cell_total: &'a wgpu::Buffer,
            block_sum: &'a wgpu::Buffer,
        ) -> [wgpu::BindGroupEntry<'a>; 7] {
            [
                buf_entry(0, params),
                buf_entry(1, particles),
                buf_entry(2, cell_count),
                buf_entry(3, cell_items),
                buf_entry(4, cell_start),
                buf_entry(5, cell_total),
                buf_entry(6, block_sum),
            ]
        }
        let (p_hash, b_hash) = make_pass(
            device,
            "hash",
            &shader_source("hash", gpu.use_f16, cfg.cell_capacity),
            &hash_entries,
            &hash_bindings_b(
                &params_buf,
                &particles,
                &cell_count,
                &cell_items,
                &cell_start,
                &cell_total,
                &block_sum,
            ),
            "count",
        );

        let (p_hash_scan, b_hash_scan) = make_pass(
            device,
            "hash_scan",
            &shader_source("hash", gpu.use_f16, cfg.cell_capacity),
            &hash_entries,
            &hash_bindings_b(
                &params_buf,
                &particles,
                &cell_count,
                &cell_items,
                &cell_start,
                &cell_total,
                &block_sum,
            ),
            "scan_local",
        );
        let hb = || {
            hash_bindings_b(
                &params_buf,
                &particles,
                &cell_count,
                &cell_items,
                &cell_start,
                &cell_total,
                &block_sum,
            )
        };
        let hash_src = shader_source("hash", gpu.use_f16, cfg.cell_capacity);
        let (p_scan_blocks, b_scan_blocks) =
            make_pass(device, "scan_blocks", &hash_src, &hash_entries, &hb(), "scan_blocks");
        let (p_scan_add, b_scan_add) =
            make_pass(device, "scan_add", &hash_src, &hash_entries, &hb(), "scan_add");

        let (p_hash_place, b_hash_place) = make_pass(
            device,
            "hash_place",
            &shader_source("hash", gpu.use_f16, cfg.cell_capacity),
            &hash_entries,
            &hash_bindings_b(
                &params_buf,
                &particles,
                &cell_count,
                &cell_items,
                &cell_start,
                &cell_total,
                &block_sum,
            ),
            "place",
        );

        let (p_hash_sort, b_hash_sort) = make_pass(
            device,
            "hash_sort",
            &shader_source("hash", gpu.use_f16, cfg.cell_capacity),
            &hash_entries,
            &hash_bindings_b(
                &params_buf,
                &particles,
                &cell_count,
                &cell_items,
                &cell_start,
                &cell_total,
                &block_sum,
            ),
            "sort_cells",
        );

        let (p_interact, b_interact) = make_pass(
            device,
            "interact",
            &shader_source("interaction", gpu.use_f16, cfg.cell_capacity),
            &[u(0), r(1), r(2), r(3), w(4), w(5), r(6), w(7), r(8)],
            &[
                buf_entry(0, &params_buf),
                buf_entry(1, &particles),
                buf_entry(2, &cell_start),
                buf_entry(3, &cell_items),
                buf_entry(4, &accel),
                buf_entry(5, &perception),
                buf_entry(6, &intent),
                buf_entry(7, &bite),
                buf_entry(8, &cell_total),
            ],
            "interact",
        );

        let (p_brain, b_brain) = make_pass(
            device,
            "brain",
            &shader_source("brain", gpu.use_f16, cfg.cell_capacity),
            &[u(0), r(1), r(2), r(3), w(4), w(5), w(6), w(7), w(8), w(9), w(10), w(11), w(12)],
            &[
                buf_entry(0, &params_buf),
                buf_entry(1, &particles),
                buf_entry(2, &genomes),
                buf_entry(3, &perception),
                buf_entry(4, &intent),
                buf_entry(5, &hidden),
                buf_entry(6, &gate),
                buf_entry(7, &chem),
                buf_entry(8, &sense_range),
                buf_entry(9, &aim),
                buf_entry(10, &chem2),
                buf_entry(11, &chem3),
                buf_entry(12, &clade_id),
            ],
            "think",
        );

        let (p_integrate, b_integrate) = make_pass(
            device,
            "integrate",
            &shader_source("integrate", gpu.use_f16, cfg.cell_capacity),
            &[u(0), w(1), r(2), r(3)],
            &[
                buf_entry(0, &params_buf),
                buf_entry(1, &particles),
                buf_entry(2, &accel),
                buf_entry(3, &intent),
            ],
            "integrate",
        );

        let (p_life, b_life) = make_pass(
            device,
            "life",
            &shader_source("life", gpu.use_f16, cfg.cell_capacity),
            &[u(0), w(1), w(2), w(3), w(4), w(5), w(6), r(7)],
            &[
                buf_entry(0, &params_buf),
                buf_entry(1, &particles),
                buf_entry(2, &counters),
                buf_entry(3, &pfree),
                buf_entry(4, &genome_refs),
                buf_entry(5, &stats),
                buf_entry(6, &bite),
                buf_entry(7, &intent),
            ],
            "metabolise",
        );

        let (p_field_step, b_field_step) = make_pass(
            device,
            "field_step",
            &shader_source("field_step", gpu.use_f16, cfg.cell_capacity),
            &[u(0), r(1), w(2), r(3), r(4), r(5)],
            &[
                buf_entry(0, &params_buf),
                buf_entry(1, &field),
                buf_entry(2, &field_next),
                buf_entry(3, &delta),
                buf_entry(4, &population),
                buf_entry(5, &phase_acc),
            ],
            "step",
        );

        let (p_phase_sum, b_phase_sum) = make_pass(
            device,
            "phase_sum",
            &shader_source("phase_sum", gpu.use_f16, cfg.cell_capacity),
            &[u(0), r(1), w(2)],
            &[
                buf_entry(0, &params_buf),
                buf_entry(1, &field),
                buf_entry(2, &phase_acc),
            ],
            "sum_phase",
        );

        let (p_field_sense, b_field_sense) = make_pass(
            device,
            "field_sense",
            &shader_source("field_sense", gpu.use_f16, cfg.cell_capacity),
            &[u(0), w(1), r(2), w(3), w(4), w(5), r(6), r(7), r(8), r(9), r(10), w(11), r(12)],
            &[
                buf_entry(0, &params_buf),
                buf_entry(1, &particles),
                buf_entry(2, &field),
                buf_entry(3, &delta),
                buf_entry(4, &accel),
                buf_entry(5, &perception),
                buf_entry(6, &intent),
                buf_entry(7, &chem),
                buf_entry(8, &sense_range),
                buf_entry(9, &aim),
                buf_entry(10, &chem2),
                buf_entry(11, &chem3),
                buf_entry(12, &clade_id),
            ],
            "sense",
        );

        let (p_repro, b_repro, repro_layout) = make_pass_full(
            device,
            "reproduce",
            &shader_source("reproduce", gpu.use_f16, cfg.cell_capacity),
            &[u(0), w(1), w(2), w(3), w(4), w(5), w(6), r(7), r(8), r(9), w(10), w(11), w(12), w(13), w(14), w(15), w(16), w(17)],
            &[
                buf_entry(0, &params_buf),
                buf_entry(1, &particles),
                buf_entry(2, &genomes),
                buf_entry(3, &genome_refs),
                buf_entry(4, &genome_free),
                buf_entry(5, &pfree),
                buf_entry(6, &counters),
                buf_entry(7, &population),
                buf_entry(8, &perception),
                buf_entry(9, &gate),
                buf_entry(10, &hidden),
                buf_entry(11, &chem),
                buf_entry(12, &sense_range),
                buf_entry(13, &aim),
                buf_entry(14, &chem2),
                buf_entry(15, &chem3),
                buf_entry(16, &clade_id),
                buf_entry(17, &born),
            ],
            "decide",
        );
        let repro_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("reproduce-apply-shader"),
            source: wgpu::ShaderSource::Wgsl(
                shader_source("reproduce", gpu.use_f16, cfg.cell_capacity).into(),
            ),
        });
        let p_repro_apply = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("reproduce-apply-pipeline"),
            layout: Some(&repro_layout),
            module: &repro_module,
            entry_point: Some("apply"),
            compilation_options: Default::default(),
            cache: None,
        });

        let (p_gc, b_gc) = make_pass(
            device,
            "gc",
            &shader_source("gc", gpu.use_f16, cfg.cell_capacity),
            &[u(0), w(1), w(2), w(3)],
            &[
                buf_entry(0, &params_buf),
                buf_entry(1, &genome_refs),
                buf_entry(2, &genome_free),
                buf_entry(3, &counters),
            ],
            "reset",
        );
        let (p_gc_scan, _) = make_pass(
            device,
            "gc_scan",
            &shader_source("gc", gpu.use_f16, cfg.cell_capacity),
            &[u(0), w(1), w(2), w(3)],
            &[
                buf_entry(0, &params_buf),
                buf_entry(1, &genome_refs),
                buf_entry(2, &genome_free),
                buf_entry(3, &counters),
            ],
            "scan",
        );

        let (p_prep, b_prep) = make_pass(
            device,
            "prep",
            &shader_source("prep", gpu.use_f16, cfg.cell_capacity),
            &[u(0), r(1), w(2), w(3), w(4)],
            &[
                buf_entry(0, &params_buf),
                buf_entry(1, &particles),
                buf_entry(2, &instances),
                buf_entry(3, &counters),
                buf_entry(4, &indirect),
            ],
            "prepare",
        );
        let (p_finalize, _) = make_pass(
            device,
            "finalize",
            &shader_source("prep", gpu.use_f16, cfg.cell_capacity),
            &[u(0), r(1), w(2), w(3), w(4)],
            &[
                buf_entry(0, &params_buf),
                buf_entry(1, &particles),
                buf_entry(2, &instances),
                buf_entry(3, &counters),
                buf_entry(4, &indirect),
            ],
            "finalize",
        );

        let sim = Self {
            cfg,
            params,
            use_f16: gpu.use_f16,
            particles,
            accel,
            intent,
            bite,
            perception,
            field,
            field_next,
            hidden,
            gate,
            chem,
            sense_range,
            aim,
            clade_id,
            chem2,
            chem3,
            delta,
            phase_acc,
            genomes,
            genome_refs,
            genome_free,
            pfree,
            born,
            counters,
            stats,
            population,
            stats_read,
            cell_count,
            cell_start,
            cell_total,
            cell_items,
            instances,
            indirect,
            params_buf,
            p_hash,
            b_hash,
            p_hash_scan,
            b_hash_scan,
            p_scan_blocks,
            b_scan_blocks,
            p_scan_add,
            b_scan_add,
            p_hash_place,
            b_hash_place,
            p_hash_sort,
            b_hash_sort,
            p_interact,
            b_interact,
            p_brain,
            b_brain,
            p_integrate,
            b_integrate,
            p_life,
            b_life,
            p_repro,
            b_repro,
            p_repro_apply,
            p_gc,
            p_gc_scan,
            b_gc,
            p_field_step,
            b_field_step,
            p_phase_sum,
            b_phase_sum,
            p_field_sense,
            b_field_sense,
            p_prep,
            p_finalize,
            b_prep,
            device: device.clone(),
            queue,
        };
        sim.upload_params();
        sim
    }

    fn upload_params(&self) {
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
    }

    /// Advance one simulation tick.
    ///
    /// Order is load-bearing:
    ///   1. hash      — bucket live particles
    ///   2. interact  — pairwise forces + perception
    ///   3. think     — per-individual MLP adds steering
    ///   4. integrate — velocity/position
    ///   5. metabolise— energy in/out, deaths release slots
    ///   6. reproduce — births consume the slots freed in step 5
    ///   7. gc        — rebuild the genome free list (periodic)
    ///   8. prep      — compact render instances + indirect args
    pub fn tick(&mut self) {
        self.params.tick = self.params.tick.wrapping_add(1);
        self.params.time += self.params.dt;
        self.upload_params();

        let wg = 256u32;
        let groups = self.cfg.max_particles.div_ceil(wg);
        let brain_groups = groups;
        let repro_groups = groups;

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tick"),
            });

        enc.clear_buffer(&self.stats, 0, None);
        enc.clear_buffer(&self.counters, COUNTER_DRAW as u64 * 4, Some(4));
        enc.clear_buffer(&self.cell_count, 0, None);

        // --- chemistry, before anything reads it -------------------------
        // 1. diffuse/decay/regrow the grid, folding in last tick's deposits
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("field_step"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_field_step);
            pass.set_bind_group(0, &self.b_field_step, &[]);
            pass.dispatch_workgroups(self.cfg.field_cells().div_ceil(64), 1, 1);
        }
        // 2. publish it, then start a fresh delta accumulation
        let field_bytes = self.cfg.field_cells() as u64 * FIELD_CHANNELS as u64 * 4;
        enc.copy_buffer_to_buffer(&self.field_next, 0, &self.field, 0, field_bytes);
        enc.clear_buffer(&self.delta, 0, None);
        // 3. sum the new phase field so next tick can project it to zero mean
        enc.clear_buffer(&self.phase_acc, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("phase_sum"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_phase_sum);
            pass.set_bind_group(0, &self.b_phase_sum, &[]);
            pass.dispatch_workgroups(self.cfg.field_cells().div_ceil(64), 1, 1);
        }

        {
            // Counting sort: tally, prefix-sum, place, then canonicalise order.
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hash"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_hash);
            pass.set_bind_group(0, &self.b_hash, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hash_scan"),
                timestamp_writes: None,
            });
            let cells = self.cfg.grid_dim() * self.cfg.grid_dim();
            pass.set_pipeline(&self.p_hash_scan);
            pass.set_bind_group(0, &self.b_hash_scan, &[]);
            pass.dispatch_workgroups(cells.div_ceil(1024), 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scan_blocks"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_scan_blocks);
            pass.set_bind_group(0, &self.b_scan_blocks, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let cells = self.cfg.grid_dim() * self.cfg.grid_dim();
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scan_add"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_scan_add);
            pass.set_bind_group(0, &self.b_scan_add, &[]);
            pass.dispatch_workgroups(cells.div_ceil(256), 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hash_place"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_hash_place);
            pass.set_bind_group(0, &self.b_hash_place, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        {
            // Canonical neighbour order: sort each bucket by slot index so float
            // sums do not depend on atomic append order.
            let cells = self.cfg.grid_dim() * self.cfg.grid_dim();
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hash_sort"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_hash_sort);
            pass.set_bind_group(0, &self.b_hash_sort, &[]);
            pass.dispatch_workgroups(cells.div_ceil(64), 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("interact"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_interact);
            pass.set_bind_group(0, &self.b_interact, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sense"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_field_sense);
            pass.set_bind_group(0, &self.b_field_sense, &[]);
            pass.dispatch_workgroups(brain_groups, 1, 1);
        }
        if self.params.tick % self.params.brain_interval == 0 {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("think"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_brain);
            pass.set_bind_group(0, &self.b_brain, &[]);
            pass.dispatch_workgroups(brain_groups, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("integrate"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_integrate);
            pass.set_bind_group(0, &self.b_integrate, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("metabolise"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_life);
            pass.set_bind_group(0, &self.b_life, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reproduce"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_repro);
            pass.set_bind_group(0, &self.b_repro, &[]);
            pass.dispatch_workgroups(repro_groups, 1, 1);
        }
        {
            // Publish staged births in a second pass, so no thread of `decide`
            // can observe a particle another thread is writing.
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reproduce-apply"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_repro_apply);
            pass.set_bind_group(0, &self.b_repro, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        if self.params.tick % self.params.gc_interval == 0 {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gc"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_gc);
            pass.set_bind_group(0, &self.b_gc, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.p_gc_scan);
            pass.set_bind_group(0, &self.b_gc, &[]);
            pass.dispatch_workgroups(self.cfg.genome_capacity.div_ceil(128), 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("prep"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_prep);
            pass.set_bind_group(0, &self.b_prep, &[]);
            pass.dispatch_workgroups(groups, 1, 1);

            pass.set_pipeline(&self.p_finalize);
            pass.set_bind_group(0, &self.b_prep, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // Publish this tick's live count for next tick's biomass feedback.
        enc.copy_buffer_to_buffer(&self.stats, STAT_ALIVE as u64 * 4, &self.population, 0, 4);
        enc.copy_buffer_to_buffer(&self.stats, STAT_ENERGY as u64 * 4, &self.population, 4, 4);

        self.queue.submit([enc.finish()]);
    }

    pub fn instances(&self) -> &wgpu::Buffer {
        &self.instances
    }

    /// The current chemistry grid, for renderers that want to display it.
    pub fn field_buffer(&self) -> &wgpu::Buffer {
        &self.field
    }

    pub fn indirect(&self) -> &wgpu::Buffer {
        &self.indirect
    }

    /// Blocking readback of the per-tick statistics. Call every N frames, not
    /// every frame: it stalls until the GPU drains.
    pub fn read_stats(&mut self) -> Option<Stats> {
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("stats"),
            });
        enc.copy_buffer_to_buffer(&self.stats, 0, &self.stats_read, 0, STATS_LEN as u64 * 4);
        self.queue.submit([enc.finish()]);

        let slice = self.stats_read.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        if self
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .is_err()
        {
            return None;
        }
        rx.recv().ok()?.ok()?;

        let data = slice.get_mapped_range().ok()?;
        let words: &[u32] = bytemuck::cast_slice(&data);
        let alive = words[STAT_ALIVE as usize];
        let stats = Stats {
            alive,
            births: words[STAT_BIRTHS as usize],
            deaths: words[STAT_DEATHS as usize],
            mean_energy: if alive > 0 {
                words[STAT_ENERGY as usize] as f32 / 1000.0 / alive as f32
            } else {
                0.0
            },
            species: [
                words[STAT_SPECIES as usize],
                words[STAT_SPECIES as usize + 1],
                words[STAT_SPECIES as usize + 2],
                words[STAT_SPECIES as usize + 3],
            ],
        };
        drop(data);
        self.stats_read.unmap();
        Some(stats)
    }

    /// Mean attack and emit intent across live particles, plus mean steering
    /// magnitude. This is the readout that says whether brains are actually
    /// deciding anything.
    pub fn read_intent_means(&mut self) -> (f32, f32, f32, f32, f32) {
        let size = self.intent.size();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("intent_read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let parts_size = self.particles.size();
        let parts_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("intent_parts"),
            size: parts_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("intent_read"),
            });
        enc.copy_buffer_to_buffer(&self.intent, 0, &staging, 0, size);
        enc.copy_buffer_to_buffer(&self.particles, 0, &parts_staging, 0, parts_size);
        self.queue.submit([enc.finish()]);

        let read = |buf: &wgpu::Buffer| -> Option<Vec<u8>> {
            let slice = buf.slice(..);
            let (tx, rx) = mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            rx.recv().ok()?.ok()?;
            let data = slice.get_mapped_range().ok()?.to_vec();
            buf.unmap();
            Some(data)
        };

        let Some(intent_bytes) = read(&staging) else {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        };
        let Some(part_bytes) = read(&parts_staging) else {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        };
        let intents: &[[f32; 4]] = bytemuck::cast_slice(&intent_bytes);
        let parts: &[Particle] = bytemuck::cast_slice(&part_bytes);

        let (mut attack, mut emit, mut force, mut diet, mut crawl, mut n) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (p, it) in parts.iter().zip(intents.iter()) {
            if (p.flags & FLAG_ALIVE) == 0 {
                continue;
            }
            force += ((it[0] * it[0] + it[1] * it[1]) as f64).sqrt();
            attack += it[2] as f64;
            emit += it[3] as f64;
            diet += p.diet as f64;
            crawl += p.crawl as f64;
            n += 1.0;
        }
        if n == 0.0 {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        }
        (
            (force / n) as f32,
            (attack / n) as f32,
            (emit / n) as f32,
            (diet / n) as f32,
            (crawl / n) as f32,
        )
    }

    /// Write one channel of one field cell straight from the host.
    ///
    /// Nothing in the sim writes the free channels (4..8) yet, so this is how a
    /// test can prove they exist and diffuse. It is also the seam a diagnostic
    /// or an interactive brush tool would use.
    pub fn poke_field(&self, cell: u32, channel: u32, value: f32) {
        debug_assert!(channel < FIELD_CHANNELS);
        let off = (cell * FIELD_CHANNELS + channel) as u64 * 4;
        self.queue
            .write_buffer(&self.field, off, bytemuck::bytes_of(&value));
    }

    /// Raw field tensor readback (`FIELD_CHANNELS` floats per cell). Channel 3 is
    /// habitat fertility, so this also reports the habitat map.
    pub fn read_field_raw(&mut self) -> Vec<f32> {
        let size = self.field.size();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("field_raw"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("field_raw"),
            });
        enc.copy_buffer_to_buffer(&self.field, 0, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        if rx.recv().ok().and_then(|r| r.ok()).is_none() {
            return Vec::new();
        }
        let out = match slice.get_mapped_range() {
            Ok(d) => bytemuck::cast_slice(&d).to_vec(),
            Err(_) => Vec::new(),
        };
        staging.unmap();
        out
    }

    /// Mean food / signal / toxin across the grid (debug + headless reporting).
    pub fn read_field_means(&mut self) -> (f32, f32, f32) {
        let size = self.field.size();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("field_read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("field_read"),
            });
        enc.copy_buffer_to_buffer(&self.field, 0, &staging, 0, size);
        self.queue.submit([enc.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        if rx.recv().ok().and_then(|r| r.ok()).is_none() {
            return (0.0, 0.0, 0.0);
        }
        let data = match slice.get_mapped_range() {
            Ok(d) => d,
            Err(_) => return (0.0, 0.0, 0.0),
        };
        let cells: &[f32] = bytemuck::cast_slice(&data);
        let stride = FIELD_CHANNELS as usize;
        let n = (cells.len() / stride).max(1) as f32;
        let (mut food, mut signal, mut toxin) = (0.0f64, 0.0f64, 0.0f64);
        for c in cells.chunks_exact(stride) {
            food += c[CH_FOOD as usize] as f64;
            signal += c[CH_SIGNAL as usize] as f64;
            toxin += c[CH_TOXIN as usize] as f64;
        }
        drop(data);
        staging.unmap();
        (
            (food / n as f64) as f32,
            (signal / n as f64) as f32,
            (toxin / n as f64) as f32,
        )
    }

    /// Read back the division-gate buffer (one value per slot).
    pub fn read_gate(&mut self) -> Vec<f32> {
        let size = self.gate.size();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gate_read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gate_read"),
            });
        enc.copy_buffer_to_buffer(&self.gate, 0, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        if rx.recv().ok().and_then(|r| r.ok()).is_none() {
            return Vec::new();
        }
        let out = match slice.get_mapped_range() {
            Ok(d) => bytemuck::cast_slice(&d).to_vec(),
            Err(_) => Vec::new(),
        };
        staging.unmap();
        out
    }

    /// Largest bucket occupancy in the last built spatial hash.
    ///
    /// This is the determinism sentinel: if it exceeds `cell_capacity`, the hash
    /// dropped an arbitrary subset of particles and two runs of the same seed can
    /// diverge. A reproducible run must report this below the capacity.
    pub fn read_cell_max(&mut self) -> u32 {
        let cells = self.cfg.grid_dim() * self.cfg.grid_dim();
        let size = cells as u64 * 4;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cell_count_read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cell_count_read"),
            });
        enc.copy_buffer_to_buffer(&self.cell_total, 0, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        if rx.recv().ok().and_then(|r| r.ok()).is_none() {
            return 0;
        }
        let out = match slice.get_mapped_range() {
            Ok(d) => bytemuck::cast_slice::<u8, u32>(&d).iter().copied().max().unwrap_or(0),
            Err(_) => 0,
        };
        staging.unmap();
        out
    }

    /// Read back the genome pool (debugging / headless metrics).
    ///
    /// Guard this by pool size: at 1 M slots it is ~1.5 GB of f32.
    pub fn read_genomes(&mut self) -> Vec<f32> {
        let size = self.genomes.size();
        if size > 64 << 20 {
            return Vec::new();
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("genomes_read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("genomes_read"),
            });
        enc.copy_buffer_to_buffer(&self.genomes, 0, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        if rx.recv().ok().and_then(|r| r.ok()).is_none() {
            return Vec::new();
        }
        let out = match slice.get_mapped_range() {
            Ok(d) => {
                if self.use_f16 {
                    d.chunks_exact(2)
                        .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                        .collect()
                } else {
                    bytemuck::cast_slice(&d).to_vec()
                }
            }
            Err(_) => Vec::new(),
        };
        staging.unmap();
        out
    }

    /// Read back the whole particle array (debugging / headless metrics).
    ///
    /// Retries once: a mapped read can fail transiently, and returning an empty
    /// vector made the headless summary report "population extinct" on a run
    /// that was perfectly healthy.
    pub fn read_particles(&mut self) -> Vec<Particle> {
        let first = self.read_particles_once();
        if first.is_empty() {
            self.read_particles_once()
        } else {
            first
        }
    }

    fn read_particles_once(&mut self) -> Vec<Particle> {
        let size = self.particles.size();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles_read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("particles_read"),
            });
        enc.copy_buffer_to_buffer(&self.particles, 0, &staging, 0, size);
        self.queue.submit([enc.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        if rx.recv().ok().and_then(|r| r.ok()).is_none() {
            return Vec::new();
        }
        let data = match slice.get_mapped_range() {
            Ok(d) => d,
            Err(_) => return Vec::new(),
        };
        let out: Vec<Particle> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        out
    }
}




























