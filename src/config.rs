//! Simulation configuration and the GPU parameter block.
//!
//! Everything that tunes behaviour lives here. The single source of truth for
//! GPU-side constants is [`params`] + [`PARAM_FIELDS`]; the WGSL prelude is
//! generated from them (see `sim::wgsl`), so shaders can never drift.

use bytemuck::{Pod, Zeroable};

// ---------------------------------------------------------------------------
// Genome layout — one flat f32 array per genome.
//
// A genome is a tiny MLP plus a "chemical" identity:
//
//   [ species | attraction row (4) | W1 | b1 | W2 | b2 ]
//
// The attraction row is the classic particle-life matrix row for this
// individual's species, so the baseline behaviour is already evolvable before
// the brain has learned anything.
// ---------------------------------------------------------------------------

pub const GENOME_STRIDE: usize = 576;

pub const N_SPECIES: usize = 4;

/// Senses. 12 body/motion plus the full 8-channel field vector, one gradient
/// direction and four recurrent feedback inputs:
///
///   [pos x, pos y, vel x, vel y, energy, density,
///    ch4, ch5, ch6, ch7, alignment, bias,
///    ch0(food), grad x, grad y, ch2(toxin), ch1(signal), ch3(fertility),
///    colour grad x, colour grad y,
///    state0, state1, state2, state3]
pub const BRAIN_IN: usize = 24;
pub const BRAIN_HIDDEN: usize = 12;
/// Steering (2), attack, emit, and the division gate.
pub const BRAIN_OUT: usize = 5;
/// Width of the recurrent feedback: the first `BRAIN_STATE` hidden units are
/// fed back as inputs on the next tick, which turns the MLP into an RNN
/// without the cost of a second weight matrix.
pub const BRAIN_STATE: usize = 4;

/// Fixed-point scale for the per-slot bite accumulator (predation).
pub const BITE_FIXED: f32 = 65536.0;

pub const OFF_SPECIES: usize = 0;
/// Per-individual scale on its neural output. Lets selection amplify or
/// silence the brain instead of us guessing one global strength.
pub const OFF_GAIN: usize = 1;
/// Per-individual signal emission. Costs energy, so "stay silent" is a real
/// alternative a lineage can evolve into.
pub const OFF_EMIT: usize = 2;
/// Foraging tradeoff: high = eats fast but is toxin-sensitive, low = slow but
/// tolerant. This is what gives a niche something to reward.
pub const OFF_DIET: usize = 3;
/// How hard this lineage chases food. 0 = drifter, 1 = committed crawler.
pub const OFF_CRAWL: usize = 4;
/// Copy fidelity, 0..1. Higher costs energy at every division and suppresses
/// mutation, so a lineage can buy a lower error rate — the error threshold is
/// something selection sets rather than something the simulation imposes.
pub const OFF_FIDELITY: usize = 5;
// --- architecture genes ----------------------------------------------------
// The network has a fixed maximum size, but which parts of it are expressed is
// itself evolvable. That is the difference between tuning a brain and evolving
// one: per Fraser, *"otherwise a basic MLP"*.
/// Recurrence switch: 0.5 or above feeds the previous hidden state back.
pub const OFF_RECUR: usize = 6;
/// Sense mask: 0..1 quantised to 8 bits, one per field channel.
pub const OFF_SENSE: usize = 7;
/// Hidden-width mask: 0..1 quantised to 12 bits, one per hidden unit.
pub const OFF_WIDTH: usize = 8;
/// Second hidden layer on (0.5 or above) or off.
pub const OFF_LAYERS: usize = 9;
// --- chemistry genes -------------------------------------------------------
// What the field does to *this* particle, rather than what the field is. The
// same concentration can feed one lineage and poison another, which is the
// tradeoff that makes "colour = behaviour".
/// Which colour channel this lineage writes to and reads. Evolvable, so colour
/// is decoupled from kinship: lineages can feed each other (symbiogenesis).
pub const OFF_AIM: usize = 10;
/// Energy gained per unit absorbed from the aim channel. Negative = the cell is
/// harmed by its own field, which is how "heat" emerges rather than being coded.
pub const OFF_CHEM_E: usize = 11;
/// Velocity response per unit gradient of the aim channel. Negative = repelled
/// by its own field, which can hold a shell open instead of collapsing.
pub const OFF_CHEM_V: usize = 12;
/// Fraction of division energy the child gets (vs the parent).
pub const OFF_SPLIT: usize = 13;
/// Sense range, 0..1 mapped to 1..8 field cells. A body 10 cells across cannot
/// be sensed by a one-cell stencil, so the radius a lineage samples is a trait.
pub const OFF_RANGE: usize = 14;
pub const OFF_W1: usize = 16;
pub const OFF_B1: usize = OFF_W1 + BRAIN_IN * BRAIN_HIDDEN;
pub const OFF_W2: usize = OFF_B1 + BRAIN_HIDDEN;
pub const OFF_B2: usize = OFF_W2 + BRAIN_HIDDEN * BRAIN_OUT;
/// Optional second hidden layer (same width), only used when `OFF_LAYERS` is on.
pub const OFF_W3: usize = OFF_B2 + BRAIN_OUT;
pub const OFF_B3: usize = OFF_W3 + BRAIN_HIDDEN * BRAIN_HIDDEN;
/// Aim vector: three softmax weights, so a cell writes into and reads from a
/// mixture of channels rather than a single one.
pub const OFF_AIM1: usize = OFF_B3 + BRAIN_HIDDEN;
pub const OFF_AIM2: usize = OFF_AIM1 + 1;
pub const OFF_AIM3: usize = OFF_AIM1 + 2;
/// Per-channel chemistry: what absorbing each free channel does to this cell.
/// Signed, so one channel can be food and another poison for the same lineage.
pub const OFF_CHEM1: usize = OFF_AIM3 + 1;
pub const OFF_CHEM2: usize = OFF_CHEM1 + 1;
pub const OFF_CHEM3: usize = OFF_CHEM1 + 2;
/// How strongly this lineage settles inside its own territory (0..1).
pub const OFF_SETTLE: usize = OFF_CHEM1 + 6;
/// Stable clade identity, inherited verbatim. Unlike the tag it never mutates,
/// so a lineage's territory channel cannot be relabelled by drift.
pub const OFF_CLADE: usize = OFF_SETTLE + 1;

/// Number of genome floats that carry meaning (the rest of the stride is pad).
pub const GENOME_USED: usize = OFF_CLADE + 1;

const _: () = assert!(GENOME_USED <= GENOME_STRIDE);

// --- field channels --------------------------------------------------------
// The field is a tensor: every cell holds FIELD_CHANNELS floats laid out
// contiguously (`cell * FIELD_CHANNELS + channel`). It is a communication
// substrate, not just four chemicals — a particle can deposit into any channel
// and its neighbours pick it up by diffusion. That is what gives structure a
// length scale set by sqrt(diffusion / decay) rather than by the interaction
// radius.
//
// Channels 0..3 keep the original roles so the existing ecology is unchanged:
// food is consumed by grazing, signal and toxin are emitted by metabolism, and
// the 4th is habitat fertility. 4..8 are free: nothing writes them until the
// brain learns to (see TODO.md step 3).
pub const FIELD_CHANNELS: u32 = 32;

pub const CH_FOOD: u32 = 0;
pub const CH_SIGNAL: u32 = 1;
pub const CH_TOXIN: u32 = 2;
/// Habitat fertility. Not a chemical: set once at init, never diffuses or decays.
pub const CH_FERT: u32 = 3;
/// Phase field: a Cahn-Hilliard order parameter, not a diffusing chemical.
/// It has a double-well free energy, so it separates into ±1 domains with a
/// sharp interface at φ = 0. That interface is the membrane.
pub const CH_PHASE: u32 = 7;
/// First clade-indexed phase field. Channels `CH_CLADE0 .. FIELD_CHANNELS` are
/// one Cahn-Hilliard order parameter per clade (24 of them at 32 channels), so a
/// lineage's territory is owned rather than approximated.
pub const CH_CLADE0: u32 = 8;
pub const N_CLADES: u32 = FIELD_CHANNELS - CH_CLADE0;
/// Fixed-point scale for the phase-field mean reduction.
pub const PHASE_SUM_SCALE: f32 = 1024.0;
/// Number of colour channels lineages can aim at (4..7 reserved, 7 is phase,
/// so 4..6 are the three colours).
pub const N_COLOURS: u32 = 3;

/// Number of `vec4f` written per particle by the perception passes.
///
/// 0: density and species fractions; 1: energy / alignment; 2: food, food
/// gradient, toxin; 3: signal, fertility; 4: free channels 4..7; 5: the
/// particle's own colour gradient.
pub const PERCEPTION_STRIDE: usize = 6;

/// Fixed-point scale for the atomic delta buffer (field deposits/eating).
pub const FIELD_FIXED: f32 = 4096.0;

// ---------------------------------------------------------------------------
// Tunables
// ---------------------------------------------------------------------------

/// The density at which `sun_rate` is defined. Food regrows per *cell*, and
/// cells per unit area scale as 1/radius², so per-capita supply falls as
/// 1/neighbours. Scaling sunlight by `neighbours / REFERENCE_NEIGHBOURS` keeps
/// the ecology density-independent, which is what lets `--neighbours` be varied
/// to change structure size without also starving the population.
pub const REFERENCE_NEIGHBOURS: f32 = 22.0;

/// World area per particle slot. Derived from [`SimConfig::target_neighbours`]:
/// the arena grows with the particle count so that density — and therefore
/// neighbour count, compute cost and the physical scale of structures — stays
/// the same whether you asked for 50k or 5M particles.
pub const AREA_PER_PARTICLE: f32 = 2.0e-5;

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub max_particles: u32,
    pub initial_population: u32,
    pub genome_capacity: u32,
    pub initial_genomes: u32,

    /// Half-extent of the world; particles live in `[-world, world]^2`.
    pub world_half: f32,
    /// Interaction radius. Cell size is pinned to this so a 3x3 cell scan is exact.
    pub radius: f32,
    /// Hard-core fraction of the radius (particle-life `beta`).
    pub beta: f32,

    pub force_scale: f32,
    pub brain_scale: f32,
    pub max_speed: f32,
    pub damping: f32,
    pub dt: f32,

    // --- energy economy -----------------------------------------------------
    /// Food regrowth per field cell per second (the "sun").
    pub sun_rate: f32,
    /// How strongly a creature follows a food gradient.
    pub chemotaxis: f32,
    /// Baseline upkeep per second.
    pub metabolic_base: f32,
    /// Additional upkeep per genome parameter per second (selection against big brains).
    pub metabolic_per_param: f32,
    /// Upkeep proportional to kinetic energy (moving is expensive).
    pub move_cost: f32,

    // --- reproduction -------------------------------------------------------
    pub repro_energy: f32,
    /// Probability per second of splitting when above `repro_energy`.
    pub repro_rate: f32,
    /// Energy burned by the act of dividing.
    pub repro_cost: f32,

    pub mutation_rate: f32,
    pub mutation_scale: f32,
    /// Energy charged per division per unit of the lineage's fidelity gene.
    pub fidelity_cost: f32,
    /// Fraction of the mutation rate removed at fidelity = 1.
    pub fidelity_mutation: f32,
    /// Starting value of the fidelity gene for every founder (0..1).
    pub fidelity_init: f32,

    // --- field layer --------------------------------------------------------
    /// Field cell size as a multiple of the interaction radius.
    pub field_cell_scale: f32,
    /// Diffusion per second, per channel (food, signal, toxin).
    pub diffusion: [f32; 3],
    /// Decay per second, per channel.
    pub decay: [f32; 3],
    /// Diffusion and decay for the free field channels (4..8).
    pub diffusion_extra: f32,
    pub decay_extra: f32,
    /// Moving Gaussian energy sources: peak injection per second, radius in
    /// world units, and angular speed. A shifting, limited supply is what makes
    /// structure track the environment instead of filling the arena.
    pub source_amp: f32,
    pub source_radius: f32,
    pub source_speed: f32,
    /// Maximum food a single cell can hold.
    pub food_max: f32,
    /// Food a creature can strip from its cell per second (capped by supply).
    pub graze_rate: f32,
    /// Half-saturation of grazing: intake falls smoothly as a cell empties.
    /// This is what makes crowding bite instead of a hard per-particle cap.
    pub half_sat: f32,
    /// Energy per unit of food eaten.
    pub food_energy: f32,
    /// Signal emitted per creature per second (scaled by its `emit` gene).
    pub signal_rate: f32,
    /// Signal absorbed per creature per second. Zero = classic Keller-Segel
    /// chemotaxis, which collapses above a critical mass; positive = cells eat
    /// their own attractant, which hollows out the centre and leaves a shell.
    pub signal_uptake: f32,
    /// Strength of attraction to a lineage's own colour channel (4..7). Zero
    /// uses the shared signal channel instead.
    pub colour_gain: f32,
    /// The brain's division gate must exceed this for a cell to split.
    pub div_gate: f32,
    /// Fraction of each bite deposited into the cell's colour channel, where
    /// neighbours can eat it. Emitting is costly, so this only pays when kin
    /// are close enough to benefit — the public-goods route to multicellularity.
    pub colour_share: f32,
    /// Energy recovered per unit of colour channel absorbed. 1.0 makes recycling
    /// lossless; below that, sharing is a real cost to the sharer.
    pub uptake_gain: f32,
    /// Crowding pressure: force per unit of excess own-channel density, down the
    /// density gradient. Without it a clump is a compressible wave; with it the
    /// interior is pushed to the rim, which is what gives a body a boundary.
    pub pressure: f32,
    /// Density above which pressure applies.
    pub pressure_rho: f32,
    /// Emission stops as the local field approaches this concentration. Interior
    /// cells then go quiet while the rim keeps emitting, so the attractant peaks
    /// at the boundary and cells pile there instead of at the centre. 0 = off.
    pub emit_quorum: f32,
    /// Constant emission into the short-range channel (1): contact adhesion.
    pub glue_rate: f32,
    /// Concentration at which taxis flips from attraction to repulsion. Cells
    /// settle on that isocontour, which is a boundary layer rather than a filled
    /// blob. 0 = plain monotonic attraction.
    pub taxis_star: f32,
    /// Cahn-Hilliard mobility of the phase field.
    pub ch_mobility: f32,
    /// Linear penalty that arrests coarsening, setting the domain scale.
    pub ch_lambda: f32,
    /// Order parameter deposited per cell per second.
    pub phase_deposit: f32,
    /// Local colour density at which phase deposition saturates. Deposition is
    /// proportional to density² so only an existing clump nucleates a domain;
    /// lone cells never push the field out of the −1 well.
    pub phase_seed: f32,
    /// Strength of the force that pulls cells onto the interface (φ = 0).
    pub membrane_gain: f32,
    /// Every birth claims its own genome slot; no clone sharing. Gives literally
    /// one neural net per cell, at the cost of the reference-counted saving.
    pub unique_genomes: bool,
    /// The brain's emit writes into the energy channel itself (absorb/emit one
    /// field), instead of a separate signal channel.
    pub energy_emit: bool,
    /// Generic channel mode: emit and absorb go to the lineage's own free
    /// channel, with no attraction and no designed machinery.
    pub channel_mode: bool,
    /// Absorption bonus per unit of local density: grouping pays.
    pub quorum_gain: f32,
    /// Upkeep per unit of depth inside the lineage's own domain.
    pub membrane_cost: f32,
    /// Fraction of the global mean removed per tick (1 = full projection).
    pub phase_mean_rate: f32,
    /// How much slower a cell moves inside its own +φ territory.
    pub settle_slow: f32,
    pub settle_bonus: f32,
    /// Energy per second paid for being outside the lineage's own +φ domain.
    pub outside_cost: f32,
    /// Deadband on a clade field's mean; mass beyond it is removed.
    pub phase_band: f32,
    /// Force repelling a cell from a neighbouring clade's boundary.
    pub boundary: f32,
    /// If > 0, cells settle on the isocontour `own_phi == ring_phi` instead of
    /// climbing to the peak: below it they climb, above it they slide back down,
    /// so the equilibrium is a closed curve with an empty core.
    pub ring_phi: f32,
    /// Per-second relaxation of the clade fields toward 0, applied after the
    /// Cahn-Hilliard step and before this tick's deposits. With quorum-limited
    /// emission (rim emits, interior is quiet) the attractant becomes a shell.
    pub clade_decay: f32,
    pub _padq1: f32,
    pub _padq2: f32,
    /// Energy cost per unit of signal emitted — what makes silence viable.
    pub signal_cost: f32,
    /// Predation: energy per second an attacker can drain at full attack intent.
    pub predate_rate: f32,
    /// Fraction of drained energy that actually reaches the attacker.
    pub predate_efficiency: f32,
    /// Energy per second spent at full attack intent.
    pub attack_cost: f32,
    /// Habitat contrast: 0 = uniform fertility, 1 = strong patchiness.
    pub fertility_contrast: f32,
    /// Hard lifespan in ticks; 0 disables ageing. Ageing makes turnover
    /// independent of food supply — without it a comfortable equilibrium
    /// breeds almost never, and nothing evolves.
    pub lifespan: u32,
    /// Toxin emitted per creature per second.
    pub toxin_rate: f32,
    /// Energy lost per second per unit of toxin present.
    pub toxin_damage: f32,
    /// Toxin below this concentration is harmless. A threshold keeps sparse
    /// ground free while crowded clumps become genuinely deadly, which is what
    /// makes tolerance a niche instead of a global tax.
    pub toxin_threshold: f32,
    /// Strength of attraction up the self-emitted signal gradient. This is what
    /// lets bodies hold together independently of the pairwise table.
    pub signal_attract: f32,
    /// Receptor saturation: attraction falls off as `1/(1 + signal * sat)`, which
    /// is what stops every creature collapsing onto one point.
    pub signal_saturation: f32,
    /// Strength of repulsion down the toxin gradient.
    pub toxin_repel: f32,
    /// Fraction of signal emitted unconditionally, regardless of the brain.
    /// A body odour you cannot switch off is what keeps an attractant present
    /// when selection mutes communication.
    pub signal_basal: f32,
    /// How strongly emission tracks local food: the fed edge of a body then
    /// out-signals its depleted edge, dragging the mass toward fresh ground.
    pub signal_fed: f32,
    /// Sprite size multiplier (render only): the ink-on-paper theme draws
    /// small specks, the glow theme draws soft blobs.
    pub sprite_scale: f32,
    /// Ink-on-paper rendering: pale background, small hard specks, alpha blend.
    pub light: bool,
    /// Self-attraction / cross-repulsion chemistry instead of a random matrix.
    pub matrix_self: bool,
    /// Camera magnification. >1 renders a sub-region of the world, so bodies
    /// fill the frame the way a microscope view does.
    pub zoom: f32,
    /// Repulsive tail strength (0 = plain particle life).
    pub shell_repel: f32,
    /// Where attraction flips to repulsion, as a fraction of the radius.
    pub shell_mid: f32,
    /// Food-supply gain proportional to how full the world is. 0 = off; a few
    /// units lets density hold at capacity without anyone starving, which is what
    /// lets bodies grow large enough to close into shells.
    pub biomass: f32,
    /// Local density needed for a body to bud (n / target_neighbours).
    pub bud_density: f32,
    /// Local mean energy needed for a body to bud.
    pub bud_energy: f32,
    /// Attraction between kin (identical lineage tags).
    pub kin_attract: f32,
    /// Repulsion between unrelated lineages.
    pub kin_repel: f32,
    /// Ticks over which newborn locomotion ramps in: a young body stays put so
    /// it can accrete instead of scattering.
    pub crawl_ramp: f32,

    /// Ticks between genome-pool garbage collections.
    pub gc_interval: u32,

    /// Physics ticks per brain evaluation. Brains are expensive because each
    /// read is a cold 1 KB of genome, so they run slower than the physics.
    pub brain_interval: u32,
    pub seed: u32,
    /// Simulation ticks advanced per rendered frame.
    pub substeps: u32,
    /// Cap used for the spatial hash bucket size. Derived from
    /// `target_neighbours` so dense worlds do not silently drop neighbours.
    pub cell_capacity: u32,
    /// How many neighbours each creature should perceive at the target density.
    /// This is the main knob for both compute cost (linear in it) and the
    /// physical scale of emergent structures.
    pub target_neighbours: f32,

    /// Global affinity matrix (see [`SimParams::attract`]). Regenerated from
    /// the seed by [`SimConfig::auto_size`].
    pub attract: [[f32; 4]; 4],
}

impl Default for SimConfig {
    fn default() -> Self {
        let mut cfg = Self {
            max_particles: 1_000_000,
            initial_population: 300_000,
            genome_capacity: 0, // 0 = derive from max_particles
            initial_genomes: 256,

            world_half: 1.0,
            radius: 0.012,
            beta: 0.3,

            force_scale: 0.4,
            brain_scale: 0.25,
            max_speed: 0.08,
            damping: 3.0,
            dt: 1.0 / 60.0,

            sun_rate: 0.9,
            chemotaxis: 1.5,
            metabolic_base: 0.15,
            metabolic_per_param: 0.00025,
            move_cost: 0.5,

            repro_energy: 1.0,
            repro_rate: 1.0,
            repro_cost: 0.15,

            mutation_rate: 0.02,
            mutation_scale: 0.15,
            // Mild by default: 5% of a division's energy at full fidelity for
            // half the mutation rate. Stronger settings are a real tradeoff, but
            // at 0.25 / 0.9 the default ecology starves out (the extra cost
            // throttles births).
            fidelity_cost: 0.05,
            fidelity_mutation: 0.5,
            fidelity_init: 0.5,

            field_cell_scale: 1.0,
            diffusion: [0.20, 1.20, 0.15],
            decay: [0.02, 1.80, 0.50],
            // Free channels: a slow, long-range default so a deposited signal
            // spreads several cells before fading (length ~ sqrt(D/decay)).
            diffusion_extra: 0.20,
            decay_extra: 0.25,
            source_amp: 0.0,
            source_radius: 0.18,
            source_speed: 0.05,
            food_max: 4.0,
            graze_rate: 0.5,
            half_sat: 0.5,
            food_energy: 1.0,
            signal_rate: 0.5,
            signal_uptake: 0.0,
            colour_gain: 0.0,
            div_gate: 0.5,
            colour_share: 0.0,
            uptake_gain: 0.0,
            pressure: 0.0,
            pressure_rho: 0.2,
            emit_quorum: 0.0,
            glue_rate: 0.0,
            taxis_star: 0.0,
            ch_mobility: 1.0,
            ch_lambda: 0.02,
            phase_deposit: 0.0,
            phase_seed: 1.0,
            membrane_gain: 0.0,
            unique_genomes: false,
            energy_emit: false,
            channel_mode: false,
            quorum_gain: 0.0,
            membrane_cost: 0.0,
            phase_mean_rate: 1.0,
            settle_slow: 0.0,
            settle_bonus: 0.0,
            outside_cost: 0.0,
            phase_band: 0.0,
            boundary: 0.0,
            ring_phi: 0.0,
            clade_decay: 0.0,
            _padq1: 0.0,
            _padq2: 0.0,
            signal_cost: 0.05,
            predate_rate: 0.35,
            predate_efficiency: 0.45,
            attack_cost: 0.10,
            lifespan: 900,
            fertility_contrast: 0.9,
            toxin_rate: 0.02,
            toxin_damage: 0.5,
            toxin_threshold: 0.18,
            signal_attract: 2.0,
            signal_saturation: 2.0,
            toxin_repel: 0.8,
            signal_basal: 1.0,
            signal_fed: 0.6,
            sprite_scale: 1.0,
            light: false,
            matrix_self: false,
            zoom: 1.0,
            shell_repel: 0.0,
            shell_mid: 0.7,
            biomass: 0.0,
            bud_density: 0.0,
            bud_energy: 0.25,
            kin_attract: 1.0,
            kin_repel: 1.1,
            crawl_ramp: 80.0,

            gc_interval: 10,
            brain_interval: 4,
            seed: 0x5EED_1234,
            substeps: 1,
            cell_capacity: 64,
            target_neighbours: 22.0,
            attract: [[0.0; 4]; 4],
        };
        cfg.auto_size();
        cfg
    }
}

impl SimConfig {
    /// Scale the arena and the genome pool from the requested capacity.
    ///
    /// The arena is scaled so density (and therefore neighbour counts) is
    /// independent of how many particles we asked for. The genome pool is sized
    /// one-slot-per-individual: with mutation on every birth, nearly every
    /// living creature carries a distinct genome, and a smaller pool silently
    /// degrades reproduction into cloning.
    pub fn auto_size(&mut self) {
        let area = self.area_per_particle() * self.max_particles as f32;
        self.world_half = (area * 0.25).sqrt().max(0.25);
        // A hash bucket must hold a dense cell without dropping anyone. Cells are
        // sized at one radius, so the expected occupancy is the neighbour count;
        // allow 6x for clustering, rounded up to a power of two. The floor is high
        // on purpose: which particles get dropped on overflow depends on atomic
        // arrival order, so *any* overflow destroys run-to-run reproducibility.
        let want = (self.target_neighbours * 6.0).max(512.0) as u32;
        self.cell_capacity = want.next_power_of_two();
        if self.genome_capacity == 0 {
            self.genome_capacity = self.max_particles.max(2048);
        }
        self.initial_genomes = self.initial_genomes.clamp(1, self.genome_capacity);

        if self.matrix_self {
            // Structured chemistry: every lineage pulls its own kind and pushes
            // every other kind away. That is what keeps bodies *separate* — a
            // random matrix lets everything merge into one connected sheet at
            // high density, because nothing repels between bodies. It also gives
            // coexistence for free: different lineages stop competing for the
            // same patch instead of one excluding the others.
            for i in 0..N_SPECIES {
                for j in 0..N_SPECIES {
                    self.attract[i][j] = if i == j { 1.0 } else { -0.85 };
                }
            }
            return;
        }

        // Deterministic random chemistry: asymmetric on purpose, because the
        // asymmetry (a != b for a pair) is what produces orbits and blobs
        // instead of symmetric collapse.
        let mut x = self.seed ^ 0xA77A_C710;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        for row in self.attract.iter_mut() {
            for v in row.iter_mut() {
                *v = next();
            }
        }
    }

    pub fn grid_dim(&self) -> u32 {
        ((2.0 * self.world_half) / self.radius).ceil().max(1.0) as u32
    }

    /// Field grid resolution (cells per axis) and cell size in world units.
    pub fn field_grid(&self) -> (u32, f32) {
        let cell = (self.radius * self.field_cell_scale).max(1e-6);
        let res = ((2.0 * self.world_half) / cell).ceil().max(8.0) as u32;
        (res, cell)
    }

    pub fn field_cells(&self) -> u32 {
        let (res, _) = self.field_grid();
        res * res
    }

    /// Area each particle slot may occupy, chosen so that the expected
    /// neighbour count inside `radius` equals `target_neighbours`.
    pub fn area_per_particle(&self) -> f32 {
        let n = self.target_neighbours.max(1.0);
        (std::f32::consts::PI * self.radius * self.radius / n).max(1e-7)
    }

    /// Expected neighbours within `radius` at a given population.
    pub fn neighbours_at(&self, population: f32) -> f32 {
        let area = 4.0 * self.world_half * self.world_half;
        population * std::f32::consts::PI * self.radius * self.radius / area
    }
}

/// 1.2M / 980k style formatting for the window title.
pub fn fmt_count(n: u32) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f32 / 1e6)
    } else if n >= 1_000 {
        format!("{:.0}k", n as f32 / 1e3)
    } else {
        format!("{n}")
    }
}

// ---------------------------------------------------------------------------
// GPU parameter block
//
// Field order must match `PARAM_FIELDS` exactly. `sim::wgsl` regenerates the
// WGSL struct from the same list and asserts the byte size.
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SimParams {
    pub dt: f32,
    pub time: f32,
    pub tick: u32,
    pub max_slots: u32,

    pub world: f32,
    pub cell_size: f32,
    pub inv_cell: f32,
    pub radius: f32,

    pub beta: f32,
    pub force_scale: f32,
    pub brain_scale: f32,
    pub max_speed: f32,

    pub damping: f32,
    pub sun_rate: f32,
    pub chemotaxis: f32,
    pub metabolic_base: f32,

    pub metabolic_per_param: f32,
    pub repro_energy: f32,
    pub repro_rate: f32,
    pub repro_cost: f32,

    pub mutation_rate: f32,
    pub mutation_scale: f32,
    pub fidelity_cost: f32,
    pub fidelity_mutation: f32,
    pub _padm0: f32,
    pub _padm1: f32,
    pub genome_capacity: u32,
    pub grid_w: u32,

    pub grid_h: u32,
    pub seed: u32,
    pub gc_interval: u32,
    pub move_cost: f32,

    /// Brain evaluations per physics tick (e.g. 4 = think every 4th tick).
    pub brain_interval: u32,
    /// 1 / target_neighbours: normalises perceived density so the crowding
    /// budget is expressed in units of the target density.
    pub inv_neighbours: f32,

    // --- field layer --------------------------------------------------------
    pub field_res: u32,
    pub field_cells: u32,
    pub field_channels: u32,
    /// Signal a creature absorbs per second from its own cell. Dense patches
    /// then deplete the attractant faster than they emit it, so the gradient
    /// points inward from the rim: shells instead of a collapsed point.
    pub signal_uptake: f32,
    /// Attraction to a lineage's *own* colour channel (channels 4..7, chosen by
    /// the low bits of its tag). Zero keeps everyone on the shared signal, so
    /// every clump attracts every other and they merge; positive gives each
    /// colour its own attractant, which is phase separation with no pairwise
    /// force at all.
    pub colour_gain: f32,
    /// Division gate threshold: a cell only divides when the network's gate
    /// output exceeds this. 2.0 disables reproduction entirely, which is how the
    /// gate's contribution is tested.
    pub div_gate: f32,
    /// Fraction of a bite that is deposited into the cell's colour channel as a
    /// public good (scaled by emit intent).
    pub colour_share: f32,
    /// Energy recovered per unit absorbed from the colour channel.
    pub uptake_gain: f32,
    pub pressure: f32,
    pub pressure_rho: f32,
    pub _padc0: f32,
    pub glue_rate: f32,
    pub emit_quorum: f32,
    /// Isocontour where taxis flips from attraction to repulsion. Cells pile on
    /// this contour around their own emission peak, which is a boundary layer —
    /// a membrane — instead of a filled blob. 0 = plain monotonic attraction.
    pub taxis_star: f32,
    /// Phase-field dynamics (Cahn-Hilliard): mobility of the order parameter,
    /// and a linear penalty that arrests domain coarsening.
    pub ch_mobility: f32,
    pub ch_lambda: f32,
    /// How much order parameter a cell deposits per second (pushes its
    /// neighbourhood toward +1, so a clump becomes a domain).
    pub phase_deposit: f32,
    /// Local density at which deposition saturates (nucleation threshold).
    pub phase_seed: f32,
    /// Force toward the interface (φ = 0): -gain * φ ∇φ.
    pub membrane_gain: f32,
    /// 1.0 = every birth needs its own genome slot (no clone sharing), which is
    /// the faithful "one net per cell" mode.
    pub unique_genomes: f32,
    /// 1.0 = the brain's emit output writes into the energy channel itself,
    /// rather than a separate signal channel.
    pub energy_emit: f32,
    /// 1.0 = generic channel mode: cells emit into and absorb from their chosen
    /// field channel with no attraction, no phase field, no designed chemistry.
    pub channel_mode: f32,
    /// Density bonus on absorption: grouping pays. The local glue channel is a
    /// short-range proxy for how many cells are here.
    pub quorum_gain: f32,
    /// Upkeep per unit of depth inside the lineage's own +φ domain.
    pub membrane_cost: f32,
    /// Fraction of the global mean removed per tick. 1.0 pins the mean (caps
    /// total domain mass); 0.0 removes it and lets patches set their own size
    /// against the field's decay, so a clade can hold several.
    pub phase_mean_rate: f32,
    /// How much slower a cell moves inside its own +φ territory.
    pub settle_slow: f32,
    pub settle_bonus: f32,
    /// Energy per second paid for being outside the lineage's own +φ domain.
    pub outside_cost: f32,
    /// Deadband on a clade field's mean; mass beyond it is removed.
    pub phase_band: f32,
    pub _padq5: f32,
    pub _padq6: f32,
    pub _padq7: f32,
    pub boundary: f32,
    /// Isocontour of the clade field that cells settle on (0 = climb to the peak).
    pub ring_phi: f32,
    pub clade_decay: f32,
    pub _padp0: f32,
    pub _padp1: f32,
    pub _padp2: f32,
    pub field_inv_cell: f32,
    pub diffusion_food: f32,

    pub diffusion_signal: f32,
    pub diffusion_toxin: f32,
    pub decay_food: f32,
    pub decay_signal: f32,

    pub decay_toxin: f32,
    pub food_max: f32,
    pub graze_rate: f32,
    pub food_energy: f32,

    pub toxin_rate: f32,
    pub toxin_damage: f32,
    /// Toxin below this concentration is harmless. A threshold keeps sparse
    /// ground free while crowded clumps become genuinely deadly, which is what
    /// makes tolerance a niche instead of a global tax.
    pub toxin_threshold: f32,
    pub signal_rate: f32,
    pub signal_cost: f32,
    pub half_sat: f32,
    pub predate_rate: f32,
    pub predate_efficiency: f32,
    pub attack_cost: f32,
    pub lifespan: u32,
    pub signal_attract: f32,
    pub signal_saturation: f32,
    pub toxin_repel: f32,
    /// Fraction of signal emitted unconditionally, regardless of the brain.
    /// A body odour you cannot switch off is what keeps an attractant present
    /// when selection mutes communication.
    pub signal_basal: f32,
    /// How strongly emission tracks local food. The fed side of a body then
    /// out-signals its depleted side, dragging the body toward fresh ground
    /// instead of leaving it parked on what it already ate — locomotion rather
    /// than just cohesion. Kept below 1 so a starving clump cannot silence
    /// itself apart.
    pub signal_fed: f32,
    /// Sprite size multiplier; the ink-on-paper theme uses small specks.
    pub sprite_scale: f32,
    /// Repulsive tail beyond `shell_mid`: makes bodies hold a preferred radius
    /// instead of collapsing into a solid disc.
    pub shell_repel: f32,
    /// Fraction of the radius where attraction flips to repulsion.
    pub shell_mid: f32,
    pub biomass: f32,
    /// Local density needed for a body to bud (n / target_neighbours).
    pub bud_density: f32,
    /// Local mean energy needed for a body to bud.
    pub bud_energy: f32,
    /// Attraction between kin (identical lineage tags).
    pub kin_attract: f32,
    /// Repulsion between unrelated lineages.
    pub kin_repel: f32,
    pub crawl_ramp: f32,
    /// Diffusion and decay for the free field channels (4..8). Kept separate
    /// from the three chemistry channels so the tensor can hold slow, long-range
    /// signals without changing food/toxin behaviour.
    pub diffusion_extra: f32,
    pub decay_extra: f32,
    pub source_amp: f32,
    pub source_radius: f32,
    pub source_speed: f32,
    pub _pads0: f32,

    /// Global affinity matrix: row i is how species i feels about species j.
    /// Shared by everyone — this is the "chemistry" that makes coherent
    /// structures possible. Evolution acts on the brain, not on this table.
    pub attract: [[f32; 4]; 4],
}

/// `(name, wgsl_type)` pairs — order must mirror [`SimParams`].
pub const PARAM_FIELDS: &[(&str, &str)] = &[
    ("dt", "f32"),
    ("time", "f32"),
    ("tick", "u32"),
    ("max_slots", "u32"),
    ("world", "f32"),
    ("cell_size", "f32"),
    ("inv_cell", "f32"),
    ("radius", "f32"),
    ("beta", "f32"),
    ("force_scale", "f32"),
    ("brain_scale", "f32"),
    ("max_speed", "f32"),
    ("damping", "f32"),
    ("sun_rate", "f32"),
    ("chemotaxis", "f32"),
    ("metabolic_base", "f32"),
    ("metabolic_per_param", "f32"),
    ("repro_energy", "f32"),
    ("repro_rate", "f32"),
    ("repro_cost", "f32"),
    ("mutation_rate", "f32"),
    ("mutation_scale", "f32"),
    ("fidelity_cost", "f32"),
    ("fidelity_mutation", "f32"),
    ("_padm0", "f32"),
    ("_padm1", "f32"),
    ("genome_capacity", "u32"),
    ("grid_w", "u32"),
    ("grid_h", "u32"),
    ("seed", "u32"),
    ("gc_interval", "u32"),
    ("move_cost", "f32"),
    ("brain_interval", "u32"),
    ("inv_neighbours", "f32"),
    ("field_res", "u32"),
    ("field_cells", "u32"),
    ("field_channels", "u32"),
    ("signal_uptake", "f32"),
    ("colour_gain", "f32"),
    ("div_gate", "f32"),
    ("colour_share", "f32"),
    ("uptake_gain", "f32"),
    ("pressure", "f32"),
    ("pressure_rho", "f32"),
    ("_padc0", "f32"),
    ("glue_rate", "f32"),
    ("emit_quorum", "f32"),
    ("taxis_star", "f32"),
    ("ch_mobility", "f32"),
    ("ch_lambda", "f32"),
    ("phase_deposit", "f32"),
    ("phase_seed", "f32"),
    ("membrane_gain", "f32"),
    ("unique_genomes", "f32"),
    ("energy_emit", "f32"),
    ("channel_mode", "f32"),
    ("quorum_gain", "f32"),
    ("membrane_cost", "f32"),
    ("phase_mean_rate", "f32"),
    ("settle_slow", "f32"),
    ("settle_bonus", "f32"),
    ("outside_cost", "f32"),
    ("phase_band", "f32"),
    ("_padq5", "f32"),
    ("_padq6", "f32"),
    ("_padq7", "f32"),
    ("boundary", "f32"),
    ("ring_phi", "f32"),
    ("clade_decay", "f32"),
    ("_padp0", "f32"),
    ("_padp1", "f32"),
    ("_padp2", "f32"),
    ("field_inv_cell", "f32"),
    ("diffusion_food", "f32"),
    ("diffusion_signal", "f32"),
    ("diffusion_toxin", "f32"),
    ("decay_food", "f32"),
    ("decay_signal", "f32"),
    ("decay_toxin", "f32"),
    ("food_max", "f32"),
    ("graze_rate", "f32"),
    ("food_energy", "f32"),
    ("toxin_rate", "f32"),
    ("toxin_damage", "f32"),
    ("toxin_threshold", "f32"),
    ("signal_rate", "f32"),
    ("signal_cost", "f32"),
    ("half_sat", "f32"),
    ("predate_rate", "f32"),
    ("predate_efficiency", "f32"),
    ("attack_cost", "f32"),
    ("lifespan", "u32"),
    ("signal_attract", "f32"),
    ("signal_saturation", "f32"),
    ("toxin_repel", "f32"),
    ("signal_basal", "f32"),
    ("signal_fed", "f32"),
    ("sprite_scale", "f32"),
    ("shell_repel", "f32"),
    ("shell_mid", "f32"),
    ("biomass", "f32"),
    ("bud_density", "f32"),
    ("bud_energy", "f32"),
    ("kin_attract", "f32"),
    ("kin_repel", "f32"),
    ("crawl_ramp", "f32"),
    ("diffusion_extra", "f32"),
    ("decay_extra", "f32"),
    ("source_amp", "f32"),
    ("source_radius", "f32"),
    ("source_speed", "f32"),
    ("_pads0", "f32"),
];

const _: () = assert!(PARAM_FIELDS.len() * 4 + 64 == std::mem::size_of::<SimParams>());
// WGSL pads a struct member to 16 bytes for the `array<vec4f, 4>` at the end, so
// the scalar block must already land on a 16-byte boundary.
const _: () = assert!(PARAM_FIELDS.len() % 4 == 0);

impl SimParams {
    pub fn new(cfg: &SimConfig) -> Self {
        let fgrid = cfg.field_grid();
        Self {
            dt: cfg.dt,
            time: 0.0,
            tick: 0,
            max_slots: cfg.max_particles,

            world: cfg.world_half,
            cell_size: cfg.radius,
            inv_cell: 1.0 / cfg.radius,
            radius: cfg.radius,

            beta: cfg.beta,
            force_scale: cfg.force_scale,
            brain_scale: cfg.brain_scale,
            max_speed: cfg.max_speed,

            damping: cfg.damping,
            sun_rate: cfg.sun_rate * (cfg.target_neighbours / REFERENCE_NEIGHBOURS),
            chemotaxis: cfg.chemotaxis,
            metabolic_base: cfg.metabolic_base,

            metabolic_per_param: cfg.metabolic_per_param,
            repro_energy: cfg.repro_energy,
            repro_rate: cfg.repro_rate,
            repro_cost: cfg.repro_cost,

            mutation_rate: cfg.mutation_rate,
            mutation_scale: cfg.mutation_scale,
            fidelity_cost: cfg.fidelity_cost,
            fidelity_mutation: cfg.fidelity_mutation,
            _padm0: 0.0,
            _padm1: 0.0,
            genome_capacity: cfg.genome_capacity,
            grid_w: cfg.grid_dim(),

            grid_h: cfg.grid_dim(),
            seed: cfg.seed,
            gc_interval: cfg.gc_interval.max(1),
            move_cost: cfg.move_cost,

            brain_interval: cfg.brain_interval.max(1),
            inv_neighbours: 1.0 / cfg.target_neighbours.max(1.0),

            field_res: fgrid.0,
            field_cells: fgrid.0 * fgrid.0,
            field_channels: FIELD_CHANNELS,
            signal_uptake: cfg.signal_uptake.max(0.0),
            colour_gain: cfg.colour_gain.max(0.0),
            div_gate: cfg.div_gate,
            colour_share: cfg.colour_share.clamp(0.0, 1.0),
            uptake_gain: cfg.uptake_gain.max(0.0),
            pressure: cfg.pressure,
            pressure_rho: cfg.pressure_rho,
            _padc0: 0.0,
            glue_rate: cfg.glue_rate.max(0.0),
            emit_quorum: cfg.emit_quorum,
            taxis_star: cfg.taxis_star.max(0.0),
            ch_mobility: cfg.ch_mobility.max(0.0),
            ch_lambda: cfg.ch_lambda.max(0.0),
            phase_deposit: cfg.phase_deposit.max(0.0),
            phase_seed: cfg.phase_seed.max(1e-3),
            membrane_gain: cfg.membrane_gain.max(0.0),
            unique_genomes: if cfg.unique_genomes { 1.0 } else { 0.0 },
            energy_emit: if cfg.energy_emit { 1.0 } else { 0.0 },
            channel_mode: if cfg.channel_mode { 1.0 } else { 0.0 },
            quorum_gain: cfg.quorum_gain.max(0.0),
            membrane_cost: cfg.membrane_cost.max(0.0),
            phase_mean_rate: cfg.phase_mean_rate.clamp(0.0, 1.0),
            settle_slow: cfg.settle_slow.max(0.0),
            settle_bonus: cfg.settle_bonus.max(0.0),
            outside_cost: cfg.outside_cost.max(0.0),
            phase_band: cfg.phase_band.max(0.0),
            _padq5: 0.0,
            _padq6: 0.0,
            _padq7: 0.0,
            boundary: cfg.boundary.max(0.0),
            ring_phi: cfg.ring_phi.max(0.0),
            clade_decay: cfg.clade_decay.max(0.0),
            _padp0: 0.0,
            _padp1: 0.0,
            _padp2: 0.0,
            field_inv_cell: 1.0 / fgrid.1,
            diffusion_food: cfg.diffusion[0],

            diffusion_signal: cfg.diffusion[1],
            diffusion_toxin: cfg.diffusion[2],
            decay_food: cfg.decay[0],
            decay_signal: cfg.decay[1],

            decay_toxin: cfg.decay[2],
            food_max: cfg.food_max,
            graze_rate: cfg.graze_rate,
            food_energy: cfg.food_energy,

            toxin_rate: cfg.toxin_rate,
            toxin_damage: cfg.toxin_damage,
            signal_rate: cfg.signal_rate,
            signal_cost: cfg.signal_cost,
            half_sat: cfg.half_sat.max(1e-4),
            predate_rate: cfg.predate_rate,
            predate_efficiency: cfg.predate_efficiency,
            attack_cost: cfg.attack_cost,
            lifespan: cfg.lifespan,
            toxin_threshold: cfg.toxin_threshold
                * (cfg.target_neighbours / REFERENCE_NEIGHBOURS),
            signal_attract: cfg.signal_attract,
            signal_saturation: cfg.signal_saturation.max(1e-3),
            toxin_repel: cfg.toxin_repel,
            signal_basal: cfg.signal_basal,
            signal_fed: cfg.signal_fed,
            sprite_scale: cfg.sprite_scale,
            shell_repel: cfg.shell_repel,
            shell_mid: cfg.shell_mid.clamp(0.05, 0.99),
            biomass: cfg.biomass,
            bud_density: cfg.bud_density,
            bud_energy: cfg.bud_energy,
            kin_attract: cfg.kin_attract,
            kin_repel: cfg.kin_repel,
            crawl_ramp: cfg.crawl_ramp.max(1.0),
            diffusion_extra: cfg.diffusion_extra,
            decay_extra: cfg.decay_extra.max(0.0),
            source_amp: cfg.source_amp.max(0.0),
            source_radius: cfg.source_radius.max(0.01),
            source_speed: cfg.source_speed,
            _pads0: 0.0,

            attract: cfg.attract,
        }
    }
}
















































































