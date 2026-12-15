//! CPU-side genome construction and initial population spawning.
//!
//! The GPU owns mutation once the sim is running; this module only ever runs at
//! startup (and for tests).

use crate::config::*;
use bytemuck::{Pod, Zeroable};

/// 56 bytes, mirrors the WGSL `Particle` struct exactly.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Particle {
    pub pos: [f32; 2],
    pub vel: [f32; 2],
    /// Lineage tag. Inherited nearly unchanged, so popcount(tag_a ^ tag_b) is a
    /// cheap kinship measure: close tags stick together, distant ones repel.
    pub tag: u32,
    pub energy: f32,
    pub genome: u32,
    pub seed: u32,
    pub flags: u32,
    pub species: u32,
    /// Signal emission rate, scaled by this individual's emit gene.
    pub emit: f32,
    /// Foraging strategy in [0,1]: fast-and-fragile to slow-and-tough.
    pub diet: f32,
    /// How hard this lineage chases food in [0,1] (0 = drifter, 1 = crawler).
    pub crawl: f32,
    /// Ticks lived; drives ageing death.
    pub age: u32,
}

/// 16 bytes, mirrors the WGSL `Instance` struct.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Instance {
    pub pos: [f32; 2],
    pub size: f32,
    pub color: [u8; 4],
}

const _: () = assert!(std::mem::size_of::<Particle>() == 56);
const _: () = assert!(std::mem::size_of::<Instance>() == 16);

/// Small, fast, deterministic RNG so runs are reproducible from `--seed`.
pub struct Rng(u32);

impl Rng {
    pub fn new(seed: u32) -> Self {
        Self(seed | 1)
    }

    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    pub fn f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }

    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.f32() * (hi - lo)
    }

    /// Approximate standard normal (sum of uniforms is good enough here).
    pub fn normal(&mut self) -> f32 {
        let s = self.f32() + self.f32() + self.f32() + self.f32() - 2.0;
        s * 1.732
    }
}

// --- habitat --------------------------------------------------------------

fn lattice(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x1F1F_1F1F) ^ (y as u32).wrapping_mul(0x9E37_79B9) ^ seed;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Smooth 2D value noise in [0, 1].
fn value_noise(x: f32, y: f32, seed: u32) -> f32 {
    let xi = x.floor();
    let yi = y.floor();
    let (fx, fy) = (x - xi, y - yi);
    let (ix, iy) = (xi as i32, yi as i32);
    let u = fx * fx * (3.0 - 2.0 * fx);
    let v = fy * fy * (3.0 - 2.0 * fy);
    let a = lattice(ix, iy, seed);
    let b = lattice(ix + 1, iy, seed);
    let c = lattice(ix, iy + 1, seed);
    let d = lattice(ix + 1, iy + 1, seed);
    let top = a + (b - a) * u;
    let bottom = c + (d - c) * u;
    top + (bottom - top) * v
}

/// Multi-octave habitat map: a few large patches with finer detail on top, so
/// fertility is structured at several spatial scales at once.
fn fertility_at(cx: u32, cy: u32, res: u32, seed: u32) -> f32 {
    let mut total = 0.0f32;
    let mut amp = 1.0f32;
    let mut norm = 0.0f32;
    let mut freq = 4.0f32; // patches across the whole arena
    for octave in 0..4u32 {
        let u = cx as f32 / res as f32 * freq;
        let v = cy as f32 / res as f32 * freq;
        total += value_noise(u, v, seed ^ octave.wrapping_mul(0x9E37_79B9)) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    (total / norm).clamp(0.0, 1.0)
}

/// One random genome: a species tag, an affinity row, and small MLP weights.
pub fn random_genome(rng: &mut Rng, fidelity: f32) -> Vec<f32> {
    let mut g = vec![0.0f32; GENOME_STRIDE];

    g[OFF_SPECIES] = rng.range(0.0, N_SPECIES as f32 - 0.001);
    g[OFF_GAIN] = 1.0;
    g[OFF_EMIT] = 1.0;
    g[OFF_DIET] = 0.5;
    g[OFF_CRAWL] = 0.5;
    // Start at the configured fidelity: accurate copies cost energy, so the
    // value a lineage settles on is something selection decides.
    g[OFF_FIDELITY] = fidelity.clamp(0.0, 1.0);
    // Architecture starts fully expressed and single-layer; mutation can drop a
    // sense, narrow the hidden layer, switch recurrence off, or switch the
    // second layer on. Unused weights still cost upkeep, so a bigger
    // architecture has to earn its keep.
    g[OFF_RECUR] = 1.0;
    g[OFF_SENSE] = 1.0;
    g[OFF_WIDTH] = 1.0;
    g[OFF_LAYERS] = 0.0;
    // Chemistry starts as the harmless default: aim at the lineage's own
    // colour, absorb it as food, be attracted by it, split evenly.
    g[OFF_AIM] = rng.range(0.0, 0.999);
    g[OFF_AIM1] = rng.range(0.0, 1.0);
    g[OFF_AIM2] = rng.range(0.0, 1.0);
    g[OFF_AIM3] = rng.range(0.0, 1.0);
    g[OFF_CHEM1] = 1.0;
    g[OFF_CHEM2] = 1.0;
    g[OFF_CHEM3] = 1.0;
    g[OFF_SETTLE] = rng.range(0.0, 1.0);
    g[OFF_CLADE] = (rng.next_u32() % 24) as f32;
    // Velocity response per channel: start mildly attractive, so a lineage has
    // its own adhesion to build on instead of beginning with none.
    for k in 3..6 {
        g[OFF_CHEM1 + k] = 0.5;
    }
    g[OFF_CHEM_E] = 1.0;
    g[OFF_CHEM_V] = 1.0;
    g[OFF_SPLIT] = 0.5;
    g[OFF_RANGE] = 0.2;

    // Small initial weights: an untrained brain should be a mild perturbation,
    // not a random walk. Scale with fan-in so tanh stays in its linear range.
    let s1 = (1.0 / (BRAIN_IN as f32).sqrt()) * 1.2;
    for w in &mut g[OFF_W1..OFF_B1] {
        *w = rng.normal() * s1;
    }
    for b in &mut g[OFF_B1..OFF_W2] {
        *b = 0.0;
    }
    let s2 = (1.0 / (BRAIN_HIDDEN as f32).sqrt()) * 1.2;
    for w in &mut g[OFF_W2..OFF_B2] {
        *w = rng.normal() * s2;
    }
    for b in &mut g[OFF_B2..OFF_W3] {
        *b = 0.0;
    }
    let s3 = (1.0 / (BRAIN_HIDDEN as f32).sqrt()) * 1.2;
    for w in &mut g[OFF_W3..OFF_B3] {
        *w = rng.normal() * s3;
    }
    for b in &mut g[OFF_B3..GENOME_USED] {
        *b = 0.0;
    }

    g
}

pub struct InitialState {
    pub particles: Vec<Particle>,
    pub genomes: Vec<f32>,
    pub genome_refs: Vec<u32>,
    pub genome_free: Vec<u32>,
    pub genome_free_count: u32,
    pub pfree: Vec<u32>,
    pub pfree_count: u32,
    /// Chemistry grid, `vec4f` per cell, `fg = (food, signal, toxin, 0)`.
    pub field: Vec<f32>,
}

pub fn build(cfg: &SimConfig) -> InitialState {
    let mut rng = Rng::new(cfg.seed);
    let max = cfg.max_particles as usize;
    let cap = cfg.genome_capacity as usize;
    let pop = (cfg.initial_population as usize).min(max);
    let n_gen = (cfg.initial_genomes as usize).clamp(1, cap);

    // --- genomes ------------------------------------------------------------
    let mut genomes = vec![0.0f32; cap * GENOME_STRIDE];
    // One genome row per slot: a birth mutates the row of the slot it occupies,
    // so there is no genome pool and no allocation race.
    for g in 0..pop.min(cap) {
        let dna = random_genome(&mut rng, cfg.fidelity_init);
        genomes[g * GENOME_STRIDE..(g + 1) * GENOME_STRIDE].copy_from_slice(&dna);
    }

    // --- particles ----------------------------------------------------------
    // Seed each clade in its own patch rather than interleaved round-robin.
    // Kinship forces can only keep clades apart if they do not start on top of
    // each other; interleaved spawning guarantees one chimaeric mass.
    let world = cfg.world_half * 0.98;
    let clade_centre: Vec<[f32; 2]> = (0..n_gen)
        .map(|_| [rng.range(-world, world), rng.range(-world, world)])
        .collect();
    let mut particles = vec![Particle::zeroed(); max];
    for i in 0..pop {
        let gid = (i % n_gen) as u32;
        let own = i as u32;
        let gbase = own as usize * GENOME_STRIDE;
        let species = genomes[gbase + OFF_SPECIES].clamp(0.0, N_SPECIES as f32 - 1.0) as u32;
        // Each founding genome gets a lineage tag; descendants inherit it.
        let tag = rng.next_u32();

        let angle = rng.range(0.0, std::f32::consts::TAU);
        let speed = rng.range(0.0, cfg.max_speed * 0.5);

        let c = clade_centre[gid as usize];
        let jitter = cfg.radius * 6.0;
        particles[i] = Particle {
            pos: [
                (c[0] + rng.range(-jitter, jitter)).clamp(-world, world),
                (c[1] + rng.range(-jitter, jitter)).clamp(-world, world),
            ],
            vel: [angle.cos() * speed, angle.sin() * speed],
            tag,
            energy: cfg.repro_energy * 0.9,
            genome: own,
            seed: rng.next_u32(),
            flags: crate::sim::FLAG_ALIVE,
            species,
            emit: 1.0,
            age: rng.next_u32() % (cfg.lifespan.max(1) / 4 + 1),
            diet: 0.5,
            crawl: 0.5,
        };
    }

    // --- bookkeeping --------------------------------------------------------
    let mut genome_refs = vec![0u32; cap];
    for p in particles.iter().take(pop) {
        genome_refs[p.genome as usize] += 1;
    }
    let genome_free: Vec<u32> = (n_gen..cap as usize).map(|g| g as u32).collect();

    let pfree: Vec<u32> = (pop..max).map(|i| i as u32).collect();

    // Start with food proportional to fertility so rich regions start rich.
    let cells = cfg.field_cells() as usize;
    let res = cfg.field_grid().0;
    let contrast = cfg.fertility_contrast.clamp(0.0, 1.0);
    let stride = FIELD_CHANNELS as usize;
    let mut field = vec![0.0f32; cells * stride];
    for cy in 0..res {
        for cx in 0..res {
            let c = (cy * res + cx) as usize;
            // Noise in [0,1] mapped around 1.0 with full contrast: at
            // contrast 0.95 this spans nearly-barren to twice-as-fertile, so the
            // map has refuges rather than a gentle gradient.
            let n = fertility_at(cx, cy, res, cfg.seed ^ 0x1CE_5EED);
            let fertility = 1.0 + contrast * (n * 2.0 - 1.0);
            field[c * stride + CH_FOOD as usize] = cfg.food_max * 0.5 * fertility;
            field[c * stride + CH_FERT as usize] = fertility;
            // Start at the spinodal (mean zero): the double well is unstable
            // there, so deposition can seed domains immediately. Channels 4..6
            // are the per-lineage order parameters.
            for k in 4..FIELD_CHANNELS as usize {
                field[c * stride + k] = 0.0;
            }
            field[c * stride + CH_PHASE as usize] = 0.0;
        }
    }

    InitialState {
        particles,
        genomes,
        genome_refs,
        genome_free_count: genome_free.len() as u32,
        genome_free,
        pfree_count: pfree.len() as u32,
        pfree,
        field,
    }
}












