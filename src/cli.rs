//! Minimal argument parsing (no clap: one binary, a dozen flags).

use anyhow::{Result, bail};
use crate::config::SimConfig;

pub const HELP: &str = "\
alife — GPU artificial life with neural controllers

USAGE:
  alife [OPTIONS]

OPTIONS:
  --particles N        Slot capacity (default 1000000)
  --genomes N          Genome pool size (default: one slot per particle)
  --substeps N         Sim ticks per displayed frame (default 1)
  --seed N             RNG seed (u32)
  --backend NAME       auto | vulkan | dx12   (default auto = vulkan)
  --headless           Run without a window
  --hidden             Windowed run with an invisible window (self-test)
  --frames N           Headless: ticks to run / windowed: frames then exit
  --stats-every N      Headless: print stats every N ticks (default 60)
  --mutation-rate F    Per-gene mutation probability (default 0.02)
  --brain-scale F      Weight of the neural steering force (default 0.35)
  --force-scale F      Weight of the particle-life pairwise force (default 0.6)
  --brain-interval N   Physics ticks per brain evaluation (default 4)
  --sun-rate F         Food regrowth per cell per second (default 0.9)
  --graze-rate F       Max food a creature strips per second (default 0.5)
  --toxin-rate F       Toxin emitted per creature per second (default 0.02)
  --toxin-repel F      Repulsion from the toxin gradient (default 0.8)
  --signal-cost F      Energy per unit of signal emitted (default 0.05)
  --signal-uptake F    Signal absorbed per creature per second (default 0)
  --signal-diffusion F Diffusion of the signal channel per second
  --signal-decay F     Decay of the signal channel per second
  --colour-gain F      Attraction to a lineage's own colour channel (4..7)
  --colour-diffusion F Diffusion of the colour channels (body length ~ sqrt(D/decay))
  --colour-decay F     Decay of the colour channels
  --colour-share F     Fraction of a bite deposited into the colour channel
  --uptake-gain F      Energy recovered per unit absorbed from the colour channel
  --source-amp F       Moving Gaussian energy sources: peak injection/s
  --source-radius F    Source radius in world units
  --source-speed F     Angular speed of the drifting sources
  --pressure F         Crowding pressure (push down the density gradient)
  --pressure-rho F     Density above which pressure applies
  --emit-quorum F      Emission stops near this local concentration (0 = off)
  --taxis-star F       Concentration where taxis flips to repulsion (0 = off)
  --glue-rate F        Contact adhesion emitted into the short-range channel
  --ch-mobility F      Phase-field (Cahn-Hilliard) mobility
  --ch-lambda F        Coarsening penalty; smaller = larger domains
  --phase-deposit F    Order parameter deposited per cell per second
  --phase-seed F       Local density at which deposition saturates
  --membrane-gain F    Force pulling cells onto the interface (phi = 0)
  --div-gate F         Division gate threshold (default 0.5)
  --fidelity-cost F    Energy per division per unit of copy fidelity
  --fidelity-mutation F Fraction of mutation removed at fidelity 1
  --neighbours F       Expected neighbours per creature (default 22)
  --radius F           Interaction radius (default 0.012)
  --damping F          Velocity drag per second (default 3)
  --max-speed F        Velocity clamp (default 0.08)
  --render-out FILE    After the run, render one frame to a PNG (headless)
  --video FILE         Render a clip to FILE (mp4) instead of simulating)
  --video-size WxH     Clip size (default 1600x900)
  --video-fps F        Clip frame rate (default 60)
  --render-size WxH    PNG size (default 1600x900)
  -h, --help           Show this message
";

#[derive(Default, Debug)]
pub struct Args {
    pub unique_genomes: bool,
    pub energy_emit: bool,
    pub channel_mode: bool,
    pub quorum_gain: Option<f32>,
    pub membrane_cost: Option<f32>,
    pub phase_mean_rate: Option<f32>,
    pub settle_slow: Option<f32>,
    pub settle_bonus: Option<f32>,
    pub outside_cost: Option<f32>,
    pub phase_band: Option<f32>,
    pub boundary: Option<f32>,
    pub ring_phi: Option<f32>,
    pub clade_decay: Option<f32>,
    pub save_every: Option<u32>,
    pub save_dir: Option<String>,
    pub load: Option<String>,
    pub fraser: bool,
    pub particles: Option<u32>,
    pub genomes: Option<u32>,
    pub substeps: Option<u32>,
    pub seed: Option<u32>,
    pub backend: Option<String>,
    pub headless: bool,
    pub frames: Option<u64>,
    pub stats_every: Option<u64>,
    pub mutation_rate: Option<f32>,
    pub brain_scale: Option<f32>,
    pub force_scale: Option<f32>,
    pub brain_interval: Option<u32>,
    pub radius: Option<f32>,
    pub neighbours: Option<f32>,
    pub sun_rate: Option<f32>,
    pub graze_rate: Option<f32>,
    pub toxin_rate: Option<f32>,
    pub toxin_repel: Option<f32>,
    pub signal_cost: Option<f32>,
    pub repro_energy: Option<f32>,
    pub predate_rate: Option<f32>,
    pub lifespan: Option<u32>,
    pub fertility: Option<f32>,
    pub warmup: Option<u32>,
    pub beta: Option<f32>,
    pub signal_attract: Option<f32>,
    pub signal_basal: Option<f32>,
    pub signal_fed: Option<f32>,
    pub signal_uptake: Option<f32>,
    pub signal_diffusion: Option<f32>,
    pub signal_decay: Option<f32>,
    pub colour_gain: Option<f32>,
    pub colour_diffusion: Option<f32>,
    pub colour_decay: Option<f32>,
    pub colour_share: Option<f32>,
    pub uptake_gain: Option<f32>,
    pub pressure: Option<f32>,
    pub pressure_rho: Option<f32>,
    pub emit_quorum: Option<f32>,
    pub taxis_star: Option<f32>,
    pub glue_rate: Option<f32>,
    pub ch_mobility: Option<f32>,
    pub ch_lambda: Option<f32>,
    pub phase_deposit: Option<f32>,
    pub phase_seed: Option<f32>,
    pub membrane_gain: Option<f32>,
    pub source_amp: Option<f32>,
    pub source_radius: Option<f32>,
    pub source_speed: Option<f32>,
    pub div_gate: Option<f32>,
    pub fidelity_cost: Option<f32>,
    pub fidelity_mutation: Option<f32>,
    pub fidelity_init: Option<f32>,
    pub chemotaxis: Option<f32>,
    pub pop_fill: Option<f32>,
    pub theme: Option<String>,
    pub matrix: Option<String>,
    pub zoom: Option<f32>,
    pub shell: Option<f32>,
    pub biomass: Option<f32>,
    pub bud_energy: Option<f32>,
    pub damping: Option<f32>,
    pub max_speed: Option<f32>,
    pub render_out: Option<String>,
    pub render_size: Option<(u32, u32)>,
    pub video: Option<String>,
    pub video_size: Option<(u32, u32)>,
    pub video_fps: Option<f32>,
    pub hidden: bool,
    pub help: bool,
}

impl Args {
    pub fn parse<I: Iterator<Item = String>>(mut it: I) -> Result<Self> {
        let mut a = Args::default();
        while let Some(arg) = it.next() {
            let mut need = |name: &str| -> Result<String> {
                it.next()
                    .ok_or_else(|| anyhow::anyhow!("{name} expects a value"))
            };
            match arg.as_str() {
                "-h" | "--help" => a.help = true,
                "--headless" => a.headless = true,
                "--hidden" => a.hidden = true,
                "--fraser" => a.fraser = true,
                "--channel-mode" => a.channel_mode = true,
                "--quorum-gain" => a.quorum_gain = Some(need("--quorum-gain")?.parse()?),
                "--membrane-cost" => a.membrane_cost = Some(need("--membrane-cost")?.parse()?),
                "--phase-mean-rate" => {
                    a.phase_mean_rate = Some(need("--phase-mean-rate")?.parse()?)
                }
                "--settle-slow" => a.settle_slow = Some(need("--settle-slow")?.parse()?),
                "--settle-bonus" => a.settle_bonus = Some(need("--settle-bonus")?.parse()?),
                "--outside-cost" => a.outside_cost = Some(need("--outside-cost")?.parse()?),
                "--phase-band" => a.phase_band = Some(need("--phase-band")?.parse()?),
                "--boundary" => a.boundary = Some(need("--boundary")?.parse()?),
                "--ring-phi" => a.ring_phi = Some(need("--ring-phi")?.parse()?),
                "--clade-decay" => a.clade_decay = Some(need("--clade-decay")?.parse()?),
                "--save-every" => a.save_every = Some(need("--save-every")?.parse()?),
                "--save-dir" => a.save_dir = Some(need("--save-dir")?),
                "--load" => a.load = Some(need("--load")?),
                "--unique-genomes" => a.unique_genomes = true,
                "--energy-emit" => a.energy_emit = true,
                "--particles" => a.particles = Some(need("--particles")?.parse()?),
                "--genomes" => a.genomes = Some(need("--genomes")?.parse()?),
                "--substeps" => a.substeps = Some(need("--substeps")?.parse()?),
                "--seed" => a.seed = Some(need("--seed")?.parse()?),
                "--backend" => a.backend = Some(need("--backend")?),
                "--frames" => a.frames = Some(need("--frames")?.parse()?),
                "--stats-every" => a.stats_every = Some(need("--stats-every")?.parse()?),
                "--mutation-rate" => a.mutation_rate = Some(need("--mutation-rate")?.parse()?),
                "--brain-scale" => a.brain_scale = Some(need("--brain-scale")?.parse()?),
                "--force-scale" => a.force_scale = Some(need("--force-scale")?.parse()?),
                "--brain-interval" => a.brain_interval = Some(need("--brain-interval")?.parse()?),
                "--radius" => a.radius = Some(need("--radius")?.parse()?),
                "--neighbours" => a.neighbours = Some(need("--neighbours")?.parse()?),
                "--sun-rate" => a.sun_rate = Some(need("--sun-rate")?.parse()?),
                "--graze-rate" => a.graze_rate = Some(need("--graze-rate")?.parse()?),
                "--toxin-rate" => a.toxin_rate = Some(need("--toxin-rate")?.parse()?),
                "--toxin-repel" => a.toxin_repel = Some(need("--toxin-repel")?.parse()?),
                "--signal-cost" => a.signal_cost = Some(need("--signal-cost")?.parse()?),
                "--repro-energy" => a.repro_energy = Some(need("--repro-energy")?.parse()?),
                "--predate-rate" => a.predate_rate = Some(need("--predate-rate")?.parse()?),
                "--lifespan" => a.lifespan = Some(need("--lifespan")?.parse()?),
                "--fertility" => a.fertility = Some(need("--fertility")?.parse()?),
                "--warmup" => a.warmup = Some(need("--warmup")?.parse()?),
                "--beta" => a.beta = Some(need("--beta")?.parse()?),
                "--signal-attract" => a.signal_attract = Some(need("--signal-attract")?.parse()?),
                "--signal-basal" => a.signal_basal = Some(need("--signal-basal")?.parse()?),
                "--signal-fed" => a.signal_fed = Some(need("--signal-fed")?.parse()?),
                "--signal-uptake" => a.signal_uptake = Some(need("--signal-uptake")?.parse()?),
                "--signal-diffusion" => {
                    a.signal_diffusion = Some(need("--signal-diffusion")?.parse()?)
                }
                "--signal-decay" => a.signal_decay = Some(need("--signal-decay")?.parse()?),
                "--colour-gain" => a.colour_gain = Some(need("--colour-gain")?.parse()?),
                "--colour-diffusion" => {
                    a.colour_diffusion = Some(need("--colour-diffusion")?.parse()?)
                }
                "--colour-decay" => a.colour_decay = Some(need("--colour-decay")?.parse()?),
                "--colour-share" => a.colour_share = Some(need("--colour-share")?.parse()?),
                "--uptake-gain" => a.uptake_gain = Some(need("--uptake-gain")?.parse()?),
                "--source-amp" => a.source_amp = Some(need("--source-amp")?.parse()?),
                "--pressure" => a.pressure = Some(need("--pressure")?.parse()?),
                "--pressure-rho" => a.pressure_rho = Some(need("--pressure-rho")?.parse()?),
                "--emit-quorum" => a.emit_quorum = Some(need("--emit-quorum")?.parse()?),
                "--taxis-star" => a.taxis_star = Some(need("--taxis-star")?.parse()?),
                "--glue-rate" => a.glue_rate = Some(need("--glue-rate")?.parse()?),
                "--ch-mobility" => a.ch_mobility = Some(need("--ch-mobility")?.parse()?),
                "--ch-lambda" => a.ch_lambda = Some(need("--ch-lambda")?.parse()?),
                "--phase-deposit" => a.phase_deposit = Some(need("--phase-deposit")?.parse()?),
                "--phase-seed" => a.phase_seed = Some(need("--phase-seed")?.parse()?),
                "--membrane-gain" => a.membrane_gain = Some(need("--membrane-gain")?.parse()?),
                "--source-radius" => a.source_radius = Some(need("--source-radius")?.parse()?),
                "--source-speed" => a.source_speed = Some(need("--source-speed")?.parse()?),
                "--div-gate" => a.div_gate = Some(need("--div-gate")?.parse()?),
                "--fidelity-cost" => a.fidelity_cost = Some(need("--fidelity-cost")?.parse()?),
                "--fidelity-mutation" => {
                    a.fidelity_mutation = Some(need("--fidelity-mutation")?.parse()?)
                }
                "--fidelity-init" => a.fidelity_init = Some(need("--fidelity-init")?.parse()?),
                "--chemotaxis" => a.chemotaxis = Some(need("--chemotaxis")?.parse()?),
                "--pop-fill" => a.pop_fill = Some(need("--pop-fill")?.parse()?),
                "--theme" => a.theme = Some(need("--theme")?),
                "--matrix" => a.matrix = Some(need("--matrix")?),
                "--zoom" => a.zoom = Some(need("--zoom")?.parse()?),
                "--shell" => a.shell = Some(need("--shell")?.parse()?),
                "--biomass" => a.biomass = Some(need("--biomass")?.parse()?),
                "--bud-energy" => a.bud_energy = Some(need("--bud-energy")?.parse()?),
                "--damping" => a.damping = Some(need("--damping")?.parse()?),
                "--max-speed" => a.max_speed = Some(need("--max-speed")?.parse()?),
                "--render-out" => a.render_out = Some(need("--render-out")?),
                "--video" => a.video = Some(need("--video")?),
                "--video-fps" => a.video_fps = Some(need("--video-fps")?.parse()?),
                "--video-size" => {
                    let v = need("--video-size")?;
                    let (w, h) = v
                        .split_once('x')
                        .ok_or_else(|| anyhow::anyhow!("--video-size expects e.g. 1600x900"))?;
                    a.video_size = Some((w.parse()?, h.parse()?));
                }
                "--render-size" => {
                    let v = need("--render-size")?;
                    let (w, h) = v
                        .split_once('x')
                        .ok_or_else(|| anyhow::anyhow!("--render-size expects e.g. 1280x720"))?;
                    a.render_size = Some((w.parse()?, h.parse()?));
                }
                other => bail!("unknown argument `{other}` (try --help)"),
            }
        }
        Ok(a)
    }

    pub fn config(&self) -> SimConfig {
        let mut cfg = SimConfig::default();
        if self.fraser {
            // Faithful minimal mode: no pairwise force, no predation, no colours,
            // no phase field, no public goods. One energy field, one net per
            // cell, absorb/emit it, divide, mutate, die.
            cfg.force_scale = 0.0;
            cfg.predate_rate = 0.0;
            cfg.signal_attract = 0.0;
            cfg.toxin_rate = 0.0;
            cfg.toxin_repel = 0.0;
            cfg.colour_gain = 0.0;
            cfg.colour_share = 0.0;
            cfg.glue_rate = 0.0;
            cfg.pressure = 0.0;
            cfg.phase_deposit = 0.0;
            cfg.membrane_gain = 0.0;
            cfg.signal_uptake = 0.0;
            cfg.energy_emit = true;
            cfg.unique_genomes = true;
        }
        if self.unique_genomes {
            cfg.unique_genomes = true;
        }
        if self.energy_emit {
            cfg.energy_emit = true;
        }
        if self.channel_mode {
            cfg.channel_mode = true;
        }
        if let Some(v) = self.quorum_gain {
            cfg.quorum_gain = v;
        }
        if let Some(v) = self.membrane_cost {
            cfg.membrane_cost = v;
        }
        if let Some(v) = self.phase_mean_rate {
            cfg.phase_mean_rate = v;
        }
        if let Some(v) = self.settle_slow {
            cfg.settle_slow = v;
        }
        if let Some(v) = self.settle_bonus {
            cfg.settle_bonus = v;
        }
        if let Some(v) = self.outside_cost {
            cfg.outside_cost = v;
        }
        if let Some(v) = self.phase_band {
            cfg.phase_band = v;
        }
        if let Some(v) = self.boundary {
            cfg.boundary = v;
        }
        if let Some(v) = self.clade_decay {
            cfg.clade_decay = v;
        }
        if let Some(v) = self.ring_phi {
            cfg.ring_phi = v;
        }
        if let Some(n) = self.particles {
            cfg.max_particles = n.max(1);
            // Start well below capacity so there is room to grow.
            cfg.initial_population = (cfg.max_particles * 3 / 10).max(1);
            cfg.genome_capacity = 0; // re-derive for the new capacity
        }
        if let Some(g) = self.genomes {
            cfg.genome_capacity = g.max(8);
        }
        if let Some(s) = self.seed {
            cfg.seed = s;
        }
        if let Some(s) = self.substeps {
            cfg.substeps = s.max(1);
        }
        if let Some(m) = self.mutation_rate {
            cfg.mutation_rate = m;
        }
        if let Some(b) = self.brain_scale {
            cfg.brain_scale = b;
        }
        if let Some(f) = self.force_scale {
            cfg.force_scale = f;
        }
        if let Some(b) = self.brain_interval {
            cfg.brain_interval = b.max(1);
        }
        if let Some(r) = self.radius {
            cfg.radius = r;
        }
        if let Some(n) = self.neighbours {
            cfg.target_neighbours = n;
        }
        if let Some(v) = self.sun_rate {
            cfg.sun_rate = v;
        }
        if let Some(v) = self.graze_rate {
            cfg.graze_rate = v;
        }
        if let Some(v) = self.toxin_rate {
            cfg.toxin_rate = v;
        }
        if let Some(v) = self.toxin_repel {
            cfg.toxin_repel = v;
        }
        if let Some(v) = self.signal_cost {
            cfg.signal_cost = v;
        }
        if let Some(v) = self.repro_energy {
            cfg.repro_energy = v;
        }
        if let Some(v) = self.predate_rate {
            cfg.predate_rate = v;
        }
        if let Some(v) = self.lifespan {
            cfg.lifespan = v;
        }
        if let Some(v) = self.bud_energy {
            cfg.bud_energy = v;
        }
        if let Some(v) = self.biomass {
            cfg.biomass = v.max(0.0);
        }
        if let Some(v) = self.shell {
            cfg.shell_repel = v;
        }
        if let Some(z) = self.zoom {
            cfg.zoom = z.max(0.05);
        }
        if let Some(m) = &self.matrix {
            cfg.matrix_self = m == "self";
        }
        if let Some(t) = &self.theme {
            if t == "light" {
                cfg.light = true;
                cfg.sprite_scale = 0.38;
            }
        }
        if let Some(v) = self.pop_fill {
            // Seed the arena at this fraction of capacity. 1.0 pins the
            // population: every birth then needs a death, which is a much
            // harder selective regime than a half-empty world.
            cfg.initial_population = ((cfg.max_particles as f32 * v.clamp(0.01, 1.0)) as u32).max(1);
        }
        if let Some(v) = self.chemotaxis {
            cfg.chemotaxis = v;
        }
        if let Some(v) = self.signal_fed {
            cfg.signal_fed = v;
        }
        if let Some(v) = self.signal_basal {
            cfg.signal_basal = v;
        }
        if let Some(v) = self.signal_attract {
            cfg.signal_attract = v;
        }
        if let Some(v) = self.signal_uptake {
            cfg.signal_uptake = v;
        }
        if let Some(v) = self.signal_diffusion {
            cfg.diffusion[1] = v;
        }
        if let Some(v) = self.signal_decay {
            cfg.decay[1] = v;
        }
        if let Some(v) = self.colour_gain {
            cfg.colour_gain = v;
        }
        if let Some(v) = self.colour_diffusion {
            cfg.diffusion_extra = v;
        }
        if let Some(v) = self.colour_decay {
            cfg.decay_extra = v;
        }
        if let Some(v) = self.colour_share {
            cfg.colour_share = v;
        }
        if let Some(v) = self.uptake_gain {
            cfg.uptake_gain = v;
        }
        if let Some(v) = self.source_amp {
            cfg.source_amp = v;
        }
        if let Some(v) = self.pressure {
            cfg.pressure = v;
        }
        if let Some(v) = self.pressure_rho {
            cfg.pressure_rho = v;
        }
        if let Some(v) = self.emit_quorum {
            cfg.emit_quorum = v;
        }
        if let Some(v) = self.taxis_star {
            cfg.taxis_star = v;
        }
        if let Some(v) = self.glue_rate {
            cfg.glue_rate = v;
        }
        if let Some(v) = self.ch_mobility {
            cfg.ch_mobility = v;
        }
        if let Some(v) = self.ch_lambda {
            cfg.ch_lambda = v;
        }
        if let Some(v) = self.phase_deposit {
            cfg.phase_deposit = v;
        }
        if let Some(v) = self.phase_seed {
            cfg.phase_seed = v;
        }
        if let Some(v) = self.membrane_gain {
            cfg.membrane_gain = v;
        }
        if let Some(v) = self.source_radius {
            cfg.source_radius = v;
        }
        if let Some(v) = self.source_speed {
            cfg.source_speed = v;
        }
        if let Some(v) = self.div_gate {
            cfg.div_gate = v;
        }
        if let Some(v) = self.fidelity_cost {
            cfg.fidelity_cost = v;
        }
        if let Some(v) = self.fidelity_mutation {
            cfg.fidelity_mutation = v;
        }
        if let Some(v) = self.fidelity_init {
            cfg.fidelity_init = v;
        }
        if let Some(v) = self.beta {
            cfg.beta = v.clamp(0.05, 0.95);
        }
        if let Some(v) = self.fertility {
            cfg.fertility_contrast = v;
        }
        if let Some(d) = self.damping {
            cfg.damping = d;
        }
        if let Some(m) = self.max_speed {
            cfg.max_speed = m;
        }
        cfg.auto_size();
        cfg
    }
}























