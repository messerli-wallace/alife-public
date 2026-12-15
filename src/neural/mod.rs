//! `alife neural`: an evolution sim built to Fraser Price's published design
//! (see `research/fraser/spec.md`). Particles are random recurrent nets with
//! energy that interact only through a G x G x 32 field: heritable chemistry
//! decides what absorbing each channel does (energy, push/pull); the net
//! decides when to split, what share the child gets, and how much energy to
//! write into which channels. Random newcomers spawn all the time. Nothing
//! else is designed in: whatever structure appears is selected for persisting.

use crate::gpu::{Backend, Gpu, storage_entry, storage_init, uniform_entry};
use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use std::io::{Read as _, Write as _};
use std::process::{Command, Stdio};
use std::time::Instant;

const F: usize = 32;
const H: usize = 32; // the default (and v1-v5 checkpoint) brain width; see Lay for others
const GW: usize = 5468; // brain v5 (bite output row); older checkpoints are padded with zeros on load

/// Genome layout for brain width h (max hidden units per layer), as in the shader. h = 32 gives v5.
#[derive(Clone, Copy, Debug)]
pub struct Lay {
    pub h: usize,
    pub gw: usize,
    pub off_chem: usize,
    pub off_trait: usize,
    pub off_t2: usize,
    pub off_sense: usize,
}

impl Lay {
    pub fn new(h: usize) -> Self {
        let (nin, nout) = (100, 36);
        let l1w = (nin + h) / 2;
        let l2w = h / 2 + 1;
        let l2rw = h + 1;
        let off_chem = h * l1w + nout * l2w;
        let off_trait = off_chem + 48;
        let off_t2 = off_trait + 4 + 2 * h * l2rw;
        let off_abs = off_t2 + 3;
        let off_sense = off_abs + F * l2w;
        let gw = off_sense + 16 + l2w;
        Self { h, gw, off_chem, off_trait, off_t2, off_sense }
    }
}
const GW_V4: usize = 5451;
const GW_V3: usize = 5435;
const GW_V1: usize = 2776;
const GW_V2: usize = 4891;
const ACT_V2: usize = 36;
const NL: usize = 3; // hidden-state slots per particle: NL * H
const ACT: usize = 72;
const ACT_V3: usize = 68;
const STATS: usize = 30; // 26: macro-mutations; 19..24: colour mode 6 genome-projection sums (centred, x256); 25: food lost to --balance
const NBUF: usize = 8;
const N_SRC: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n: u32,
    res: u32,
    tick: u32,
    seed: u32,
    cell: f32,
    noise: f32,
    max_speed: f32,
    damping: f32,
    move_gain: f32,
    absorb_max: f32,
    absorb_eff: f32,
    upkeep: f32,
    brain_cost: f32,
    move_cost: f32,
    write_max: f32,
    write_eff: f32,
    div_min: f32,
    div_cost: f32,
    fid_cost: f32,
    mut_rate: f32,
    mut_scale: f32,
    init_w: f32,
    sun_cap: f32,
    lifespan: u32,
    spawn_n: u32,
    spawn_e: f32,
    think_every: u32,
    per_buf: u32,
    n_src: u32,
    field_scale: f32,
    range_max: f32,
    init_n: u32,
    floor: f32,
    push_scale: f32,
    excrete: f32,
    sense_noise: f32,
    crowd_share: u32,
    ev_norm: u32,
    rate_min: f32,
    aim_gain: f32,
    colour_mode: u32,
    waste_mode: u32,
    phys: f32,
    poison_gain: f32,
    crowd_max: f32,
    cohere: f32,
    cohere_bias: f32,
    cohere_r: f32,
    push_mode: u32,
    max_layers: u32,
    signals: u32,
    signal_cost: f32,
    signal_pull: f32,
    absorb_ctl: f32,
    age_rate: f32,
    gate_static: f32,
    signed_writes: f32,
    sense_ch: f32,
    season: f32,
    _q: [f32; 1],
    gnorm: [[f32; 4]; 2],
    src: [[f32; 4]; N_SRC],
    src_ch: [[u32; 4]; N_SRC / 4],
    diff: [[f32; 4]; 8],
    decay: [[f32; 4]; 8],
    src_dir: [[f32; 4]; N_SRC / 2], // unit direction each source moves (two per vec4), for --sun-elong
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable, Debug)]
pub struct Particle {
    pub pos: [f32; 2],
    pub vel: [f32; 2],
    pub energy: f32,
    pub age: u32,
    pub alive: u32,
    pub colour: u32,
}

#[derive(Clone, Debug)]
pub struct Cfg {
    pub n_max: u32,
    pub n_init: u32,
    pub res: u32,
    pub seed: u32,
    pub ticks: u32,
    pub report_every: u32,
    pub noise: f32,
    pub max_speed: f32,
    pub damping: f32,
    pub move_gain: f32,
    pub absorb_max: f32,
    pub absorb_eff: f32,
    pub upkeep: f32,
    pub brain_cost: f32,
    pub move_cost: f32,
    pub write_max: f32,
    pub write_eff: f32,
    pub div_min: f32,
    pub div_cost: f32,
    pub fid_cost: f32,
    pub mut_rate: f32,
    pub mut_scale: f32,
    pub init_w: f32,
    pub sun_cap: f32,
    pub sun_amp: f32,
    pub sun_radius: f32,
    pub sun_speed: f32,
    pub sun_jump: u32,
    pub sun_channels: u32,
    pub n_src: u32,
    /// Linear world scale s: s x the field side, s^2 x the slots, start cells, spawns and
    /// suns, suns 1/s as wide and wandering 1/s as far, so every cell sees the same world.
    pub world_scale: f32,
    /// 1 = the net gates absorption (and so push) per channel: 32 more outputs.
    pub absorb_ctl: f32,
    /// > 0: evolved ageing. Each cell's net weights fade as exp(-r age), r = age_rate * sigm(heritable logit).
    pub age_rate: f32,
    /// Ablation: absorb gates use only their inherited bias (no sensing).
    pub gate_static: f32,
    /// 1 = writes use a signed aim: raise some channels, dig others down (energy lost).
    pub signed_writes: f32,
    /// 1 = each channel is sensed at its own evolved range (32 heritable range logits).
    pub sense_ch: f32,
    /// 1 = a write spends a fraction of the cell's energy (wamt * write_max * energy), not a capped amount:
    /// the net decides how much energy goes into the field (Fraser's spec).
    pub write_frac: f32,
    /// 1 = absorbing a channel pushes the cell, in proportion to how much it took (chemistry push
    /// from absorption, not from the gradient alone).
    pub push_absorb: f32,
    /// 0 = no energy cap (default: 8 x div_min).
    pub e_cap: f32,
    /// Probe: 1 = the write gate is always open (the net still sets the amount and the aim).
    pub write_force: f32,
    /// Test world (period in ticks, 0 = off): channels 1 and 3 flip between food and poison every
    /// half period, and channel 31 shows the season (0.5 in the + half, 0 in the - half, never eaten).
    pub season_flip: f32,
    /// Predation (0 = off): the most energy a cell can try to bite per tick (net output x this).
    /// Cells eat each other through their grid square; see the shader's PREDATION.
    pub predation: f32,
    /// share of bitten energy a biter keeps
    pub bite_eff: f32,
    /// Probe: 1 = report how far cells could steer by gating ('steer now / best' on the tick line).
    pub steer_probe: f32,
    /// Gene swap: per tick, the chance a cell has --hgt-len genome words overwritten by a neighbour's.
    pub hgt: f32,
    pub hgt_len: u32,
    /// Merging (symbiogenesis): per tick, the chance a cell bids to absorb a neighbour whole.
    pub merge: f32,
    /// Evolved ageing death: die when the net has faded below this (needs --age-rate); 0 = off.
    pub age_death: f32,
    /// Write recoil: writing channel c pushes the writer the opposite way to absorbing it; 0 = off.
    pub recoil: f32,
    /// Kin-aware predation (needs --predation): bites take only from strangers, and cost this
    /// fraction of what they try to take. See the shader's KIN_PRED.
    pub kin_bite: f32,
    /// Satiety: food converts at 1/(1+(e/(H*div_min))^2), so eating while full wastes food.
    pub satiety: f32,
    /// Two essential nutrients (0 = off): food from the two halves of the channels must be eaten in
    /// balance; gain = f0 + f1 - B |f0 - f1|. See the shader's BALANCE.
    pub balance: f32,
    /// Share of the --balance surplus excreted as waste instead of lost (syntrophy).
    pub balance_pass: f32,
    pub lifespan: u32,
    pub spawn_n: u32,
    /// 1 = random spawns keep coming at the cap, overwriting the cell in the drawn slot
    pub spawn_replace: u32,
    /// the last N slots are kept for random spawns only (births never land there; life is never overwritten)
    pub spawn_reserve: u32,
    /// random particles start with push/pull genes x this (1 = unchanged)
    pub spawn_push: f32,
    /// each random particle's push scale also x 2^(s*u), u uniform in [-1,1]: a weak soup with rare strong pushers
    pub spawn_push_spread: f32,
    /// --field-force k: chemistry also pushes by presence (k x push gene x gradient direction x tanh(gradient)),
    /// whether or not the cell absorbs it, so what one cell writes moves its neighbours. 0 = off.
    pub field_force: f32,
    /// --macro P: per division, the chance of one big jump in the child's genome: two food channels trade places
    /// (chemistry, senses, absorb gates, aim and the brain's inputs, so the lineage moves to a new food whole) or one
    /// channel's chemistry is redrawn at random. 0 = off.
    pub macro_p: f32,
    /// --sources 1: track where each cell's energy comes from (sun channels, other channels = what cells write and
    /// excrete, bites) and report ways of life.
    pub sources: u32,
    /// --catalyst K (needs --signals): the signal channels are enzymes that speed up absorbing their food channels
    /// by up to 1 + K; --catalyst-half: the enzyme level that gives half of that.
    pub catalyst: f32,
    pub catalyst_half: f32,
    /// --sun-elong L: each sun is L times longer along the way it moves than across (1 = round); its amplitude is
    /// divided by L so the total food stays the same.
    pub sun_elong: f32,
    /// --inherit 1: a child starts with a copy of its parent's net state instead of a blank one, so a cell's role
    /// can pass down through divisions (differentiation).
    pub inherit: u32,
    /// --corpse X: a dying cell drops X + its leftover energy into channel --corpse-ch (default: the last food channel).
    pub corpse: f32,
    pub corpse_ch: i32,
    /// --bite-tax T: biting at strength b cuts sun intake to (1 - T*b).
    pub bite_tax: f32,
    /// --focus K: food is worth n^-K where n is how many foods the cell's chemistry eats.
    pub focus: f32,
    pub focus_ref: f32,
    pub focus_ramp: f32,
    /// --diet-k K: a cell digests only its K best foods.
    pub diet_k: u32,
    /// --mineral-frac f: that fraction of the sources feed a mineral (the last food channel) instead of sunlight.
    /// Cells store minerals and need --mineral-div of them per division (see neural.wgsl MINERAL).
    pub mineral_frac: f32,
    pub mineral_div: f32,
    pub mineral_amp: f32,
    pub mineral_diff: f32,
    pub mineral_decay: f32,
    pub soil: u32,
    pub soil_depth: f32,
    pub mineral_leak: f32,
    pub mineral_tax: f32,
    pub write_all: u32,
    pub kin_share: f32,
    pub sky_sink: f32,
    /// --write-trail D: writes land D grid squares behind the cell along its velocity (Physarum trails).
    pub write_trail: f32,
    /// extrinsic mortality: per-tick chance any cell dies (not heritable; keeps generations turning over). 0 = off
    pub cull: f32,
    /// energy conservation: everything a cell loses goes back into the field; spawns take from it. 0 = off
    pub conserve: f32,
    /// fraction of a cell's stored energy it loses per tick (heat); 0 = off
    pub store_leak: f32,
    /// absorption push also scales with tanh(relative gradient x S); 0 = off (unit-direction push)
    pub push_grad: f32,
    /// absorb from a disc of this radius (grid squares) instead of the own square; 0 = off
    pub absorb_r: u32,
    /// emit/write into one channel only (argmax of the aim logits)
    pub aim_hard: f32,
    /// ageing fade on outputs only, not compounded through hidden layers
    pub fade_once: f32,
    /// limited intake: absorb gates scaled to sum to at most this (0 = off)
    pub gate_budget: f32,
    /// with --absorb-r: the absorb gate scales the capped take, not the request
    pub gate_after: f32,
    /// softmax absorb gates: sum to at most G (with a 0-logit shut option), capped at 1 per channel (0 = off)
    pub gate_softmax: f32,
    /// scales every layer's recurrence gate (0 = feedforward MLP, 1 = default)
    pub rec_scale: f32,
    /// 1 = deposit field deltas bilinearly onto the 4 surrounding grid squares (eliminates grid snapping)
    pub write_bilinear: f32,
    /// 1 = spawn as a 1-layer feedforward basic MLP (n2=n3=0, g1=g2=g3=0) and let mutation add depth/recurrence
    pub mlp_start: f32,
    /// > 0: separate decay rate for sun channels (c < sun_channels) so cell-emitted channels can persist as domains
    pub sun_decay: f32,
    /// 1 = deeper layers act as residual refinements so adding depth from --mlp-start doesn't wipe out L0
    pub res_layers: f32,
    /// 1 = sharp dual-channel signed write (deposit top aim, dig lowest aim, signed recoil)
    pub aim_signed: f32,
    /// 1 = scale --field-force by relative gradient * local value presence
    pub field_force_val: f32,
    /// 1 = compacted free-list slot allocation for division (reclaims every dead slot even at 99.9% cap)
    pub div_free: f32,
    /// > 0: minimum passive exposure to poison/heat channels (evc < 0) even when NN closes absorb gate
    pub poison_leak: f32,
    /// steric repulsion: fixed push down the head-count gradient (not heritable). 0 = off
    pub steric: f32,
    /// steric radius in grid squares
    pub steric_r: u32,
    pub share_evo: u32,
    pub share_bins: u32,
    pub spawn_e: f32,
    pub think_every: u32,
    pub field_scale: f32,
    pub range_max: f32,
    pub diff_min: f32,
    pub diff_max: f32,
    pub decay_min: f32,
    pub decay_max: f32,
    pub load: Option<String>,
    pub save: Option<String>,
    pub snap: Option<String>,
    pub snap_zoom: f32,
    pub video: Option<String>,
    /// particle-level recording for tools/replay.html (`frames` frames, `frame_every` ticks apart)
    pub replay: Option<String>,
    /// record the replay during the run (a frame every `frame_every` ticks from the start)
    /// instead of `frames` extra frames after it
    pub replay_during: bool,
    /// with replay_during: record `replay_bursts` bursts of `frames` frames, `frame_every` ticks
    /// apart, each ending at the end of one of `replay_bursts` equal parts of the run
    /// (0 = one frame every `frame_every` ticks over the whole run)
    pub replay_bursts: u32,
    /// 1: replays store only the channels cells write (leave out the sun channels 0..sun_channels)
    pub replay_life: u32,
    /// after the run: time N more ticks, per kernel (GPU timestamps) and wall clock
    pub profile: u32,
    pub frames: u32,
    pub frame_every: u32,
    pub size: u32,
    pub zoom: f32,
    pub cell_r: f32,
    pub floor: f32,
    pub push_scale: f32,
    pub excrete: f32,
    pub sense_noise: f32,
    pub crowd_share: u32,
    pub crf: u32,
    pub ev_norm: u32,
    pub rate_min: f32,
    pub aim_gain: f32,
    pub colour_mode: u32,
    pub waste_mode: u32,
    pub phys: f32,
    pub poison_gain: f32,
    pub crowd_max: f32,
    pub cohere: f32,
    pub cohere_bias: f32,
    pub cohere_r: f32,
    pub follow: u32,
    pub push_mode: u32,
    /// hidden layers the brain may grow (1 = the v1 brain; 2-3 = deeper, mutable layers)
    pub brain_layers: u32,
    /// max hidden units per layer (32 = the v5 brain, ~10.8k parameters; 64 = ~31.8k; multiples of 32)
    pub brain_width: u32,
    /// brain read by all 32 lanes together (coalesced, subgroup sum; same results to float rounding):
    /// 2 = auto (on for --brain-width > 32, where it is 1.8-2.6x faster; off at 32, where it is slower), 1 = on, 0 = off
    pub coop: u32,
    /// the last `signals` channels are signals: sensed and pushed by, never eaten; writes go
    /// there and cost `signal_cost` Ã— the amount written (0 = off: writes move energy)
    pub signals: u32,
    pub signal_cost: f32,
    /// --signal-decay d: decay per tick of the signal channels (overrides the random draw; 0 = keep it)
    pub signal_decay: f32,
    /// newborns' push response to the signal channels (+ = attracted); heritable after that
    pub signal_pull: f32,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            n_max: 1_000_000,
            n_init: 200_000,
            res: 1024,
            seed: 1,
            ticks: 20_000,
            report_every: 1000,
            noise: 0.05,
            max_speed: 0.6,
            damping: 0.2,
            move_gain: 0.1,
            absorb_max: 0.1,
            absorb_eff: 1.0,
            upkeep: 0.003,
            brain_cost: 0.00005,
            move_cost: 0.01,
            write_max: 0.005,
            write_eff: 0.9,
            div_min: 2.0,
            div_cost: 0.2,
            fid_cost: 0.05,
            mut_rate: 0.01,
            mut_scale: 0.15,
            init_w: 1.0,
            sun_cap: 1.0,
            sun_amp: 0.025,
            sun_radius: 0.2,
            sun_speed: 0.002,
            sun_jump: 0,
            sun_channels: 4,
            n_src: 8,
            lifespan: 3000,
            spawn_n: 200,
            spawn_replace: 0,
            spawn_reserve: 0,
            spawn_push: 1.0,
            spawn_push_spread: 0.0,
            field_force: 0.0,
            macro_p: 0.0,
            sources: 0,
            catalyst: 0.0,
            catalyst_half: 0.05,
            sun_elong: 1.0,
            inherit: 0,
            corpse: 0.0,
            corpse_ch: -1,
            bite_tax: 0.0,
            focus: 0.0,
            focus_ref: 1.0,
            focus_ramp: 0.0,
            diet_k: 0,
            mineral_frac: 0.0,
            mineral_div: 0.1,
            mineral_amp: 1.0,
            mineral_diff: -1.0,
            mineral_decay: -1.0,
            soil: 0,
            soil_depth: 0.5,
            mineral_leak: 0.0,
            mineral_tax: 0.0,
            write_all: 0,
            kin_share: 0.0,
            sky_sink: 0.0,
            write_trail: 0.0,
            cull: 0.0,
            conserve: 0.0,
            store_leak: 0.0,
            push_grad: 0.0,
            absorb_r: 0,
            aim_hard: 0.0,
            fade_once: 0.0,
            gate_budget: 0.0,
            gate_after: 0.0,
            gate_softmax: 0.0,
            rec_scale: 1.0,
            write_bilinear: 0.0,
            mlp_start: 0.0,
            sun_decay: 0.0,
            res_layers: 0.0,
            aim_signed: 0.0,
            field_force_val: 0.0,
            div_free: 0.0,
            poison_leak: 0.0,
            steric: 0.0,
            steric_r: 1,
            share_evo: 0,
            share_bins: 8,
            spawn_e: 1.0,
            think_every: 2,
            field_scale: 2.0,
            range_max: 6.0,
            diff_min: 0.0,
            diff_max: 0.2,
            decay_min: 0.001,
            decay_max: 0.02,
            load: None,
            save: None,
            snap: None,
            snap_zoom: 6.0,
            video: None,
            replay: None,
            replay_during: false,
            replay_bursts: 0,
            replay_life: 0,
            profile: 0,
            frames: 600,
            frame_every: 4,
            size: 1080,
            zoom: 1.0,
            cell_r: 1.6,
            floor: 0.005,
            push_scale: 20.0,
            excrete: 0.5,
            sense_noise: 0.0,
            crowd_share: 1,
            crf: 20,
            ev_norm: 0,
            rate_min: 0.0,
            aim_gain: 1.0,
            colour_mode: 0,
            waste_mode: 0,
            phys: 0.0,
            poison_gain: 1.0,
            crowd_max: 0.0,
            cohere: 0.0,
            cohere_bias: 0.0,
            cohere_r: 2.0,
            follow: 0,
            push_mode: 0,
            brain_layers: 1,
            brain_width: 32,
            coop: 2,
            signals: 0,
            signal_cost: 0.05,
            signal_decay: 0.0,
            signal_pull: 0.0,
            world_scale: 1.0,
            absorb_ctl: 0.0,
            age_rate: 0.0,
            gate_static: 0.0,
            signed_writes: 0.0,
            sense_ch: 0.0,
            write_frac: 0.0,
            push_absorb: 0.0,
            e_cap: 1.0,
            write_force: 0.0,
            season_flip: 0.0,
            predation: 0.0,
            bite_eff: 0.8,
            steer_probe: 0.0,
            hgt: 0.0,
            hgt_len: 64,
            merge: 0.0,
            age_death: 0.0,
            recoil: 0.0,
            kin_bite: 0.0,
            balance: 0.0,
            balance_pass: 0.0,
            satiety: 0.0,
        }
    }
}

impl Cfg {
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
        let s = c.world_scale;
        if s != 1.0 {
            let k = s * s;
            let m = |x: u32| (x as f32 * k).round() as u32;
            c.res = (c.res as f32 * s).round() as u32;
            c.n_max = m(c.n_max);
            c.n_init = m(c.n_init);
            c.spawn_n = m(c.spawn_n);
            c.n_src = m(c.n_src).min(N_SRC as u32);
            c.sun_radius /= s;
        }
        Ok(c)
    }

    /// --season-flip: +1 or -1 by the half of the period (0 when off).
    /// The mineral channel: the last food channel (must not be a sun channel: use --sun-channels below it).
    pub fn min_ch(&self) -> u32 {
        F as u32 - self.signals.min(F as u32 - 2) - 1
    }
    pub fn n_mineral(&self) -> usize {
        if self.mineral_frac <= 0.0 { 0 } else { ((self.n_src as f32 * self.mineral_frac).round() as usize).clamp(1, self.n_src as usize) }
    }
    pub fn season_at(&self, tick: u32) -> f32 {
        if self.season_flip <= 0.0 {
            return 0.0;
        }
        if (tick as f32 / self.season_flip).fract() < 0.5 { 1.0 } else { -1.0 }
    }

    fn set(&mut self, k: &str, v: &str) -> Result<()> {
        let f = || -> Result<f32> { Ok(v.parse::<f32>()?) };
        let u = || -> Result<u32> { Ok(v.parse::<f32>()? as u32) };
        match k {
            "n_max" | "particles" => self.n_max = u()?,
            "n_init" => self.n_init = u()?,
            "res" => self.res = u()?,
            "seed" => self.seed = u()?,
            "ticks" => self.ticks = u()?,
            "report_every" => self.report_every = u()?,
            "noise" => self.noise = f()?,
            "max_speed" => self.max_speed = f()?,
            "damping" => self.damping = f()?,
            "move_gain" => self.move_gain = f()?,
            "absorb_max" => self.absorb_max = f()?,
            "absorb_eff" => self.absorb_eff = f()?,
            "upkeep" => self.upkeep = f()?,
            "brain_cost" => self.brain_cost = f()?,
            "move_cost" => self.move_cost = f()?,
            "write_max" => self.write_max = f()?,
            "write_eff" => self.write_eff = f()?,
            "div_min" => self.div_min = f()?,
            "div_cost" => self.div_cost = f()?,
            "fid_cost" => self.fid_cost = f()?,
            "mut_rate" => self.mut_rate = f()?,
            "mut_scale" => self.mut_scale = f()?,
            "init_w" => self.init_w = f()?,
            "sun_cap" => self.sun_cap = f()?,
            "sun_amp" => self.sun_amp = f()?,
            "sun_radius" => self.sun_radius = f()?,
            "sun_speed" => self.sun_speed = f()?,
            "sun_jump" => self.sun_jump = u()?,
            "sun_channels" => self.sun_channels = u()?.clamp(1, F as u32),
            "n_src" => self.n_src = u()?.min(N_SRC as u32),
            "world_scale" => self.world_scale = f()?,
            "absorb_ctl" => self.absorb_ctl = f()?,
            "age_rate" => self.age_rate = f()?,
            "gate_static" => self.gate_static = f()?,
            "signed_writes" => self.signed_writes = f()?,
            "sense_ch" => self.sense_ch = f()?,
            "write_frac" => self.write_frac = f()?,
            "push_absorb" => self.push_absorb = f()?,
            "e_cap" => self.e_cap = f()?,
            // Fraser's spec in one switch (put it first: later flags override it). Field-only
            // competition, net-gated absorption, per-channel evolved senses, uncapped energy writes
            // chosen by the net, push from absorption, no waste/cap/noise, every-tick thinking,
            // evolved ageing instead of a lifespan, per-channel diffusion drawn from a wide range,
            // and a mutation rate at which the net can actually evolve within a run.
            "fraser" => {
                if f()? != 0.0 {
                    (self.absorb_ctl, self.crowd_share, self.sense_ch) = (1.0, 2, 1.0);
                    (self.write_frac, self.write_max, self.write_eff) = (1.0, 0.2, 1.0);
                    (self.push_absorb, self.e_cap, self.excrete) = (1.0, 0.0, 0.0);
                    (self.think_every, self.noise, self.lifespan, self.age_rate) = (1, 0.0, 0, 0.003);
                    (self.mut_rate, self.mut_scale, self.diff_min) = (0.2, 0.3, 0.001);
                    // Audit 2026-12-12: heritable physics ("randomly evolved per particle"),
                    // brains that can grow layers, and no brain cost (it prunes brains). Only
                    // where earlier flags left the defaults, so explicit values win.
                    self.brain_cost = 0.0;
                    if self.phys == 0.0 { self.phys = 0.5; }
                    if self.brain_layers == 1 { self.brain_layers = 3; }
                }
            }
            "write_force" => self.write_force = f()?,
            "season_flip" => self.season_flip = f()?,
            "predation" => self.predation = f()?,
            "bite_eff" => self.bite_eff = f()?,
            "steer_probe" => self.steer_probe = f()?,
            "hgt" => self.hgt = f()?,
            "hgt_len" => self.hgt_len = f()? as u32,
            "merge" => self.merge = f()?,
            "age_death" => self.age_death = f()?,
            "recoil" => self.recoil = f()?,
            "kin_bite" => self.kin_bite = f()?,
            "balance" => self.balance = f()?.clamp(0.0, 1.0),
            "balance_pass" => self.balance_pass = f()?.clamp(0.0, 1.0),
            "satiety" => self.satiety = f()?,
            "lifespan" => self.lifespan = u()?,
            "spawn_n" => self.spawn_n = u()?,
            "spawn_replace" => self.spawn_replace = u()?.min(1),
            "spawn_reserve" => self.spawn_reserve = u()?,
            "spawn_push" => self.spawn_push = f()?.max(0.0),
            "spawn_push_spread" => self.spawn_push_spread = f()?.clamp(0.0, 8.0),
            "field_force" => self.field_force = f()?,
            "macro" => self.macro_p = f()?,
            "sources" => self.sources = u()?,
            "catalyst" => self.catalyst = f()?,
            "catalyst_half" => self.catalyst_half = f()?,
            "sun_elong" => self.sun_elong = f()?.max(1.0),
            "inherit" => self.inherit = u()?,
            "corpse" => self.corpse = f()?,
            "corpse_ch" => self.corpse_ch = f()? as i32,
            "bite_tax" => self.bite_tax = f()?,
            "focus" => self.focus = f()?,
            "focus_ref" => self.focus_ref = f()?.max(0.01),
            "focus_ramp" => self.focus_ramp = f()?,
            "diet_k" => self.diet_k = u()?,
            "mineral_frac" => self.mineral_frac = f()?,
            "mineral_div" => self.mineral_div = f()?,
            "mineral_amp" => self.mineral_amp = f()?,
            "mineral_diff" => self.mineral_diff = f()?,
            "mineral_decay" => self.mineral_decay = f()?,
            "soil" => self.soil = u()?,
            "soil_depth" => self.soil_depth = f()?,
            "mineral_leak" => self.mineral_leak = f()?,
            "mineral_tax" => self.mineral_tax = f()?,
            "write_all" => self.write_all = u()?,
            "kin_share" => self.kin_share = f()?,
            "sky_sink" => self.sky_sink = f()?,
            "write_trail" => self.write_trail = f()?,
            "cull" => self.cull = f()?,
            "conserve" => self.conserve = f()?,
            "store_leak" => self.store_leak = f()?,
            "push_grad" => self.push_grad = f()?,
            "absorb_r" => self.absorb_r = f()? as u32,
            "aim_hard" => self.aim_hard = f()?,
            "fade_once" => self.fade_once = f()?,
            "gate_budget" => self.gate_budget = f()?,
            "gate_after" => self.gate_after = f()?,
            "gate_softmax" => self.gate_softmax = f()?,
            "rec_scale" => self.rec_scale = f()?,
            "write_bilinear" => self.write_bilinear = f()?,
            "mlp_start" => self.mlp_start = f()?,
            "sun_decay" => self.sun_decay = f()?,
            "res_layers" => self.res_layers = f()?,
            "aim_signed" => self.aim_signed = f()?,
            "field_force_val" => self.field_force_val = f()?,
            "div_free" => self.div_free = f()?,
            "poison_leak" => self.poison_leak = f()?,
            "steric" => self.steric = f()?,
            "steric_r" => self.steric_r = f()? as u32,
            "share_evo" => self.share_evo = u()?,
            "share_bins" => self.share_bins = u()?.max(1),
            "spawn_e" => self.spawn_e = f()?,
            "think_every" => self.think_every = u()?.max(1),
            "field_scale" => self.field_scale = f()?,
            "range_max" => self.range_max = f()?,
            "diff_min" => self.diff_min = f()?,
            "diff_max" => self.diff_max = f()?.min(0.24),
            "decay_min" => self.decay_min = f()?,
            "decay_max" => self.decay_max = f()?,
            "load" => self.load = Some(v.to_string()),
            "save" => self.save = Some(v.to_string()),
            "snap" => self.snap = Some(v.to_string()),
            "snap_zoom" => self.snap_zoom = f()?,
            "video" => self.video = Some(v.to_string()),
            "replay" => self.replay = Some(v.to_string()),
            "replay_during" => self.replay_during = u()? != 0,
            "replay_bursts" => self.replay_bursts = u()?,
            "replay_life" => self.replay_life = u()?,
            "profile" => self.profile = u()?,
            "frames" => self.frames = u()?,
            "frame_every" => self.frame_every = u()?.max(1),
            "size" => self.size = u()?,
            "zoom" => self.zoom = f()?,
            "cell_r" => self.cell_r = f()?,
            "floor" => self.floor = f()?,
            "push_scale" => self.push_scale = f()?,
            "excrete" => self.excrete = f()?,
            "sense_noise" => self.sense_noise = f()?,
            "crowd_share" => self.crowd_share = f()? as u32,
            "crf" => self.crf = f()? as u32,
            "ev_norm" => self.ev_norm = f()? as u32,
            "rate_min" => self.rate_min = f()?,
            "aim_gain" => self.aim_gain = f()?,
            "colour_mode" => self.colour_mode = f()? as u32,
            "waste_mode" => self.waste_mode = f()? as u32,
            "phys" => self.phys = f()?,
            "poison_gain" => self.poison_gain = f()?,
            "crowd_max" => self.crowd_max = f()?,
            "cohere" => self.cohere = f()?,
            "cohere_bias" => self.cohere_bias = f()?,
            "cohere_r" => self.cohere_r = f()?,
            "follow" => self.follow = f()? as u32,
            "push_mode" => self.push_mode = f()? as u32,
            "brain_layers" => self.brain_layers = (f()? as u32).clamp(1, 3),
            "brain_width" => self.brain_width = ((f()? as u32).clamp(32, 128) + 31) / 32 * 32,
            "coop" => self.coop = u()?.min(2),
            "signals" => self.signals = u()?.min(16),
            "signal_cost" => self.signal_cost = f()?,
            "signal_decay" => self.signal_decay = f()?,
            "signal_pull" => self.signal_pull = f()?,
            _ => bail!("unknown option --{k}"),
        }
        Ok(())
    }
}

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

/// Same hash as the shader's `pcg`, so the renderer can colour channels alike.
fn pcg(v: u32) -> u32 {
    let s = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
    (w >> 22) ^ w
}

fn channel_rgb(c: usize) -> [f32; 3] {
    let h = (pcg((c as u32).wrapping_mul(0x632BE5AB)) & 1023) as f32 / 1023.0 * std::f32::consts::TAU;
    [0.5 + 0.5 * h.cos(), 0.5 + 0.5 * (h - 2.094).cos(), 0.5 + 0.5 * (h + 2.094).cos()]
}

/// The world's fixed, seeded physics: channel rates and sunlight sources.
struct World {
    diff: [f32; F],
    decay: [f32; F],
    src: Vec<([f32; 2], [f32; 4], u32)>, // centre, (ax, ay, wx, wy) drift, channel
    phase: Vec<f32>,
}

impl World {
    fn new(c: &Cfg) -> Self {
        let mut r = Rng(0xF1E1D ^ ((c.seed as u64) << 20));
        let mut diff = [0f32; F];
        let mut decay = [0f32; F];
        for k in 0..F {
            diff[k] = c.diff_min + r.f() * (c.diff_max - c.diff_min);
            decay[k] = c.decay_min + r.f() * (c.decay_max - c.decay_min);
            if c.signal_decay > 0.0 && k >= F - c.signals as usize {
                decay[k] = c.signal_decay;
            }
        }
        if c.n_mineral() > 0 {
            let m = c.min_ch() as usize;
            if c.mineral_diff >= 0.0 { diff[m] = c.mineral_diff; }
            if c.mineral_decay >= 0.0 { decay[m] = c.mineral_decay; }
        }
        let mut src = Vec::new();
        let mut phase = Vec::new();
        for s in 0..c.n_src as usize {
            // at scale s: centres reach to 0.3/s of the edge, wander 1/s as far (same for s = 1)
            let (ws, cr) = (c.world_scale, 1.0 - 0.3 / c.world_scale);
            let centre = [r.f() * (2.0 * cr) - cr, r.f() * (2.0 * cr) - cr];
            let drift = [(0.2 + r.f() * 0.4) / ws, (0.2 + r.f() * 0.4) / ws, (0.5 + r.f()) * c.sun_speed, (0.5 + r.f()) * c.sun_speed];
            let ch = if s >= c.n_src as usize - c.n_mineral() { c.min_ch() } else { (s as u32) % c.sun_channels };
            src.push((centre, drift, ch));
            phase.push(r.f() * std::f32::consts::TAU);
        }
        Self { diff, decay, src, phase }
    }
}

pub struct Engine {
    gpu: Gpu,
    pub cfg: Cfg,
    world: World,
    pub tick: u32,
    per_buf: u32,
    lay: Lay,
    params: wgpu::Buffer,
    particles: wgpu::Buffer,
    hidden: wgpu::Buffer,
    act: wgpu::Buffer,
    field: wgpu::Buffer,
    field_next: wgpu::Buffer,
    delta: wgpu::Buffer,
    stats: wgpu::Buffer,
    jobs: wgpu::Buffer,
    genomes: Vec<wgpu::Buffer>,
    bind: wgpu::BindGroup,
    p_seed: wgpu::ComputePipeline,
    p_field: wgpu::ComputePipeline,
    p_spawn: wgpu::ComputePipeline,
    p_agents: wgpu::ComputePipeline,
    p_divide: wgpu::ComputePipeline,
    p_copy: wgpu::ComputePipeline,
    p_demand: wgpu::ComputePipeline,
    p_hgt_pick: wgpu::ComputePipeline,
    p_hgt_copy: wgpu::ComputePipeline,
    p_merge_pick: wgpu::ComputePipeline,
    p_merge_copy: wgpu::ComputePipeline,
    p_free: wgpu::ComputePipeline,
    free_off: u64,
    /// colour mode 6: population mean (row 0) and 1/sd (row 1) of the genome projection
    gnorm: [[f32; 4]; 2],
}

#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub alive: u32,
    pub births: u32,
    pub deaths: u32,
    pub spawns: u32,
    pub energy: f32,
    pub hidden: f32,
    pub write: f32,
    pub speed: f32,
    pub gain: f32,
    pub range: f32,
    pub fidelity: f32,
    pub split: f32,
    /// field dug out per cell per tick (signed writes)
    pub dig: f32,
    /// energy gained by biting, per cell per tick
    pub eat: f32,
    /// --steer-probe: mean actual push, and mean best push along a random direction by gating
    pub steer_now: f32,
    pub steer_best: f32,
    /// --hgt: gene swaps per cell per tick
    pub swaps: f32,
    /// --merge: merges per cell per tick
    pub merges: f32,
    /// --merge: mean heritable merge willingness (0..1)
    pub merge_will: f32,
    pub lost: f32,
    /// --macro: big jumps per cell per tick
    pub macros: f32,
    /// mean turning angle per tick of moving cells (degrees), and the share of cells moving
    pub turn: f32,
    pub moving: f32,
    /// fixed-point writes near the i32 limit this tick (energy accounting overflow)
    pub ovf: u32,
}

impl Engine {
    pub fn new(cfg: Cfg) -> Result<Self> {
        let gpu = Gpu::new(Backend::Auto)?;
        let device = &gpu.device;
        let queue = &gpu.queue;
        let n = cfg.n_max as u64;
        let cells = (cfg.res as u64) * (cfg.res as u64);
        let lim = device.limits();
        let cap = (lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size);
        let lay = Lay::new(cfg.brain_width as usize);
        let gwl = lay.gw;
        let per_buf = (cap / (gwl as u64 * 4)).min(n).max(1);
        let nbuf = n.div_ceil(per_buf);
        if nbuf > NBUF as u64 {
            bail!("{} slots need {} genome buffers (max {NBUF}); lower --particles", n, nbuf);
        }
        println!(
            "genomes: {} slots x {} B = {:.1} GB in {} buffers; field {}x{}x{}",
            n,
            gwl * 4,
            (n * gwl as u64 * 4) as f64 / 1e9,
            nbuf,
            cfg.res,
            cfg.res,
            F
        );
        let mut genomes = Vec::new();
        for b in 0..NBUF as u64 {
            let slots = if b < nbuf { per_buf.min(n - b * per_buf) } else { 1 };
            genomes.push(storage_init(device, queue, &format!("genomes{b}"), &[], slots * gwl as u64 * 4));
        }
        // F channels + head count per cell; crowd_share 2 adds last tick's demand per channel
        let extra = if cfg.crowd_share == 2 { F as u64 } else { 0 };
        // predation: per square, the energy held there and the bite demand
        let extra = extra + if cfg.predation > 0.0 { 2 } else { 0 };
        // kin-aware predation: biters' summed marker (2) and energy-weighted marker (2)
        let extra = extra + if cfg.predation > 0.0 && cfg.kin_bite > 0.0 { 4 } else { 0 };
        // kin sharing: per square, 8 lineage buckets x (energy given, minerals given, head count)
        let extra = extra + if cfg.kin_share > 0.0 { 3 * cfg.share_bins as u64 } else { 0 };
        let fsize = cells * (F as u64 + 1 + extra) * 4;
        let particles = storage_init(device, queue, "particles", &[], n * 32);
        let hidden = storage_init(device, queue, "hidden", &[], n * (NL * lay.h) as u64 * 4);
        // cached outputs, then 4 energy-source averages per slot (--sources; not checkpointed)
        let act = storage_init(device, queue, "act", &[], n * (ACT as u64 + 6) * 4);
        let field = storage_init(device, queue, "field", &[], fsize);
        let field_next = storage_init(device, queue, "field_next", &[], fsize);
        let delta = storage_init(device, queue, "delta", &[], fsize);
        let stats = storage_init(device, queue, "stats", &[], STATS as u64 * 4);
        // division jobs: count + 3 pad, then 4 words per job (MAX_JOBS in the shader)
        // gene swap (--hgt): then 3 words per swap job, then a donor key per grid square
        let hgt_don = 4 + 16384 * 4 + 16384 * 3;
        // merging (--merge): receiver keys after the donor keys, then 2 words per merge job
        let mrg_jobs = hgt_don + 2 * cells;
        let jobs_base = if cfg.merge > 0.0 { mrg_jobs + 16384 * 2 } else if cfg.hgt > 0.0 { hgt_don + cells } else { 4 + 16384 * 4 };
        let free_off = jobs_base;
        let jobs_words = if cfg.div_free != 0.0 { free_off + 2 + cfg.n_max as u64 } else { jobs_base };
        let jobs = storage_init(device, queue, "jobs", &[], jobs_words * 4);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("neural-params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let vis = wgpu::ShaderStages::COMPUTE;
        let mut entries = vec![uniform_entry(0, vis)];
        for b in 1..17u32 {
            entries.push(storage_entry(b, b == 4, vis));
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("neural"), entries: &entries });
        let mut be = vec![
            wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: particles.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: hidden.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: act.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: field.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: field_next.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: delta.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: stats.as_entire_binding() },
        ];
        for (b, g) in genomes.iter().enumerate() {
            be.push(wgpu::BindGroupEntry { binding: 8 + b as u32, resource: g.as_entire_binding() });
        }
        be.push(wgpu::BindGroupEntry { binding: 16, resource: jobs.as_entire_binding() });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("neural"), layout: &layout, entries: &be });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("neural"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        // brain width: the shader derives every genome offset from H
        let src = include_str!("neural.wgsl").replacen("const H: u32 = 32u;", &format!("const H: u32 = {}u;", lay.h), 1);
        let want = cfg.coop == 1 || (cfg.coop == 2 && lay.h > 32);
        let coop = want && gpu.subgroup32;
        if want && !coop {
            eprintln!("--coop: this GPU has no 32-wide subgroups; using the per-lane brain");
        }
        let src = if coop {
            src.replacen("fn lane_sum(v: f32) -> f32 { return v; }", "fn lane_sum(v: f32) -> f32 { return subgroupAdd(v); }", 1)
        } else {
            src
        };
        let module = gpu.shader("neural", &src);
        // Pipeline constants: features compiled in only when on, so runs without them keep their
        // exact old arithmetic.
        let consts: Vec<(&str, f64)> = vec![
            ("SENSE_CH", if cfg.sense_ch != 0.0 { 1.0 } else { 0.0 }),
            ("WRITE_FRAC", if cfg.write_frac != 0.0 { 1.0 } else { 0.0 }),
            ("PUSH_ABSORB", if cfg.push_absorb != 0.0 { 1.0 } else { 0.0 }),
            ("WRITE_FORCE", if cfg.write_force != 0.0 { 1.0 } else { 0.0 }),
            ("FREEZE_ALL", if cfg.gate_static >= 2.0 { 1.0 } else { 0.0 }),
            ("SEASON_FLIP", if cfg.season_flip > 0.0 { 1.0 } else { 0.0 }),
            ("PREDATION", if cfg.predation > 0.0 { 1.0 } else { 0.0 }),
            ("BITE_MAX", cfg.predation as f64),
            ("BITE_EFF", cfg.bite_eff as f64),
            ("PRED_OFF", (cfg.res as u64 * cfg.res as u64 * (F as u64 + 1 + if cfg.crowd_share == 2 { F as u64 } else { 0 })) as f64),
            ("HGT", if cfg.hgt > 0.0 { 1.0 } else { 0.0 }),
            ("HGT_P", cfg.hgt as f64),
            ("HGT_LEN", cfg.hgt_len.clamp(1, gwl as u32) as f64),
            ("HGT_DON", hgt_don as f64),
            ("MERGE", if cfg.merge > 0.0 { 1.0 } else { 0.0 }),
            ("AGE_DEATH", if cfg.age_death > 0.0 { 1.0 } else { 0.0 }),
            ("AGE_DEATH_AT", if cfg.age_death > 0.0 { cfg.age_death as f64 } else { 0.05 }),
            ("RECOIL", if cfg.recoil > 0.0 { 1.0 } else { 0.0 }),
            ("RECOIL_K", if cfg.recoil > 0.0 { cfg.recoil as f64 } else { 1.0 }),
            ("KIN_PRED", if cfg.kin_bite > 0.0 && cfg.predation > 0.0 { 1.0 } else { 0.0 }),
            ("KIN_BITE_COST", if cfg.kin_bite > 0.0 { cfg.kin_bite as f64 } else { 0.0 }),
            ("SATIETY", cfg.satiety.max(0.0) as f64),
            ("BALANCE", cfg.balance as f64),
            ("BAL_PASS", cfg.balance_pass as f64),
            ("COOP", coop as u32 as f64),
            ("SPAWN_REPLACE", cfg.spawn_replace as f64),
            ("SPAWN_RESERVE", cfg.spawn_reserve.min(cfg.n_max) as f64),
            ("SPAWN_PUSH", cfg.spawn_push as f64),
            ("SPAWN_SPREAD", cfg.spawn_push_spread as f64),
            ("FIELD_FORCE", cfg.field_force as f64),
            ("MACRO_P", cfg.macro_p as f64),
            ("SOURCES", if cfg.sources != 0 { 1.0 } else { 0.0 }),
            ("SUN_CH", cfg.sun_channels as f64),
            ("CATALYST", if cfg.signals > 0 { cfg.catalyst as f64 } else { 0.0 }),
            ("CAT_HALF", cfg.catalyst_half.max(1e-4) as f64),
            ("SUN_ELONG", cfg.sun_elong as f64),
            ("INHERIT", if cfg.inherit != 0 { 1.0 } else { 0.0 }),
            ("CORPSE", cfg.corpse as f64),
            ("CORPSE_CH", (if cfg.corpse_ch >= 0 { cfg.corpse_ch as usize } else { F - (cfg.signals as usize).min(F - 2) - 1 }) as f64),
            ("BITE_TAX", cfg.bite_tax as f64),
            ("FOCUS", cfg.focus as f64),
            ("FOCUS_REF", cfg.focus_ref as f64),
            ("FOCUS_RAMP", cfg.focus_ramp as f64),
            ("DIET_K", cfg.diet_k as f64),
            ("MINERAL", if cfg.mineral_frac > 0.0 { 1.0 } else { 0.0 }),
            ("MIN_CH", cfg.min_ch() as f64),
            ("N_DIV", cfg.mineral_div as f64),
            ("N_LEAK", cfg.mineral_leak as f64),
            ("N_TAX", cfg.mineral_tax as f64),
            ("WRITE_ALL", if cfg.write_all != 0 { 1.0 } else { 0.0 }),
            ("KIN_SHARE", cfg.kin_share as f64),
            ("SKY_SINK", cfg.sky_sink as f64),
            ("WRITE_TRAIL", cfg.write_trail as f64),
            ("CULL", cfg.cull as f64),
            ("CONSERVE", if cfg.conserve != 0.0 { 1.0 } else { 0.0 }),
            ("STORE_LEAK", cfg.store_leak as f64),
            ("PUSH_GRAD", cfg.push_grad as f64),
            ("ABSORB_R", cfg.absorb_r as f64),
            ("AIM_HARD", if cfg.aim_hard != 0.0 { 1.0 } else { 0.0 }),
            ("FADE_ONCE", if cfg.fade_once != 0.0 { 1.0 } else { 0.0 }),
            ("GATE_BUDGET", cfg.gate_budget as f64),
            ("GATE_AFTER", if cfg.gate_after != 0.0 { 1.0 } else { 0.0 }),
            ("GATE_SOFTMAX", cfg.gate_softmax as f64),
            ("REC_SCALE", cfg.rec_scale as f64),
            ("WRITE_BILINEAR", if cfg.write_bilinear != 0.0 { 1.0 } else { 0.0 }),
            ("MLP_START", if cfg.mlp_start != 0.0 { 1.0 } else { 0.0 }),
            ("SUN_DECAY", cfg.sun_decay as f64),
            ("WASTE_NONSELF", if cfg.waste_mode == 2 { 1.0 } else { 0.0 }),
            ("RES_LAYERS", if cfg.res_layers != 0.0 { 1.0 } else { 0.0 }),
            ("AIM_SIGNED", if cfg.aim_signed != 0.0 { 1.0 } else { 0.0 }),
            ("FF_VAL", if cfg.field_force_val != 0.0 { 1.0 } else { 0.0 }),
            ("DIV_FREE", if cfg.div_free != 0.0 { 1.0 } else { 0.0 }),
            ("FREE_OFF", free_off as f64),
            ("POISON_LEAK", cfg.poison_leak as f64),
            ("STERIC", cfg.steric as f64),
            ("STERIC_R", cfg.steric_r.max(1) as f64),
            ("SHARE_EVO", if cfg.share_evo != 0 { 1.0 } else { 0.0 }),
            ("SHARE_BINS", cfg.share_bins as f64),
            ("SHARE_PIPE", if cfg.share_evo == 2 { 1.0 } else { 0.0 }),
            ("SHARE_OFF", (cfg.res as u64 * cfg.res as u64 * (F as u64 + 1 + if cfg.crowd_share == 2 { F as u64 } else { 0 } + if cfg.predation > 0.0 { 2 } else { 0 } + if cfg.predation > 0.0 && cfg.kin_bite > 0.0 { 4 } else { 0 })) as f64),
            ("N_FOOD", (F as u32 - cfg.signals.min(F as u32 - 2)) as f64),
            ("MERGE_P", cfg.merge as f64),
            ("MRG_JOBS", mrg_jobs as f64),
            ("STEER_PROBE", if cfg.steer_probe != 0.0 { 1.0 } else { 0.0 }),
            ("NO_ECAP", if cfg.e_cap == 0.0 { 1.0 } else { 0.0 }),
            ("FIELD_COMPETE", if cfg.crowd_share == 2 { 1.0 } else { 0.0 }),
            // all genomes in one buffer: gw()/gw_set() skip the buffer switch and division
            ("ONE_GBUF", if nbuf == 1 { 1.0 } else { 0.0 }),
        ];
        let mk = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &consts, ..Default::default() },
                cache: None,
            })
        };
        let p_seed = mk("seed_pass");
        let p_field = mk("field_step");
        let p_spawn = mk("spawn");
        let p_agents = mk("agents");
        let p_divide = mk("divide");
        let p_copy = mk("divide_copy");
        let p_demand = mk("demand");
        let p_hgt_pick = mk("hgt_pick");
        let p_hgt_copy = mk("hgt_copy");
        let p_merge_pick = mk("merge_pick");
        let p_merge_copy = mk("merge_copy");
        let p_free = mk("free_collect");
        let world = World::new(&cfg);
        let mut eng = Self {
            gpu,
            cfg,
            world,
            tick: 0,
            per_buf: per_buf as u32,
            lay,
            params,
            particles,
            hidden,
            act,
            field,
            field_next,
            delta,
            stats,
            jobs,
            genomes,
            bind,
            p_seed,
            p_field,
            p_spawn,
            p_agents,
            p_divide,
            p_copy,
            p_demand,
            p_hgt_pick,
            p_hgt_copy,
            p_merge_pick,
            p_merge_copy,
            p_free,
            free_off,
            gnorm: [[0.0; 4], [1.0, 1.0, 1.0, 0.0]],
        };
        if let Some(path) = eng.cfg.load.clone() {
            eng.load(&path)?;
        } else {
            eng.seed();
        }
        Ok(eng)
    }

    fn params(&self, tick: u32) -> Params {
        let c = &self.cfg;
        let w = &self.world;
        let mut src = [[0f32; 4]; N_SRC];
        let mut src_ch = [[0u32; 4]; N_SRC / 4];
        let mut src_dir = [[0f32; 4]; N_SRC / 2];
        let t = tick as f32;
        for (s, (centre, d, ch)) in w.src.iter().enumerate() {
            let ph = w.phase[s];
            let mut x = (centre[0] + d[0] * (d[2] * t + ph).sin()).clamp(-0.95, 0.95);
            let mut y = (centre[1] + d[1] * (d[3] * t + ph * 1.7).cos()).clamp(-0.95, 0.95);
            // --sun-jump K: random injection (Fraser: "field injection is random"). Each source
            // sits at a random spot for K ticks, then jumps; sources are staggered so the world
            // gets a steady trickle of new drops that cells cannot settle on.
            if c.sun_jump > 0 {
                let off = (ph / std::f32::consts::TAU * c.sun_jump as f32) as u32;
                let epoch = (tick + off) / c.sun_jump;
                let mut h = (c.seed as u64) ^ ((s as u64) << 32) ^ ((epoch as u64) << 8) ^ 0x9E37_79B9_7F4A_7C15;
                let mut nx = || {
                    h = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = h;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
                };
                x = nx() * 1.9 - 0.95;
                y = nx() * 1.9 - 0.95;
            }
            // Seasons: each source waxes and wanes on its own slow cycle.
            let mut amp = c.sun_amp * (0.6 + 0.4 * (d[2] * 3.1 * t + ph * 2.3).sin()) / c.sun_elong;
            if c.n_mineral() > 0 && *ch == c.min_ch() { amp *= c.mineral_amp; }
            // --soil 1: sky and soil. Suns stay in the top half, mineral sources in the bottom half.
            if c.soil != 0 {
                let u = ((y + 0.95) / 1.9).clamp(0.0, 1.0) * c.soil_depth;
                y = if c.n_mineral() > 0 && *ch == c.min_ch() { -u } else { u };
            }
            src[s] = [x, y, c.sun_radius, amp];
            // direction of motion: the derivative of the drift above
            let (vx, vy) = (d[0] * d[2] * (d[2] * t + ph).cos(), -d[1] * d[3] * (d[3] * t + ph * 1.7).sin());
            let vl = (vx * vx + vy * vy).sqrt();
            let (ux, uy) = if vl > 1e-12 { (vx / vl, vy / vl) } else { (1.0, 0.0) };
            src_dir[s / 2][(s % 2) * 2] = ux;
            src_dir[s / 2][(s % 2) * 2 + 1] = uy;
            src_ch[s / 4][s % 4] = *ch;
        }
        let mut diff = [[0f32; 4]; 8];
        let mut decay = [[0f32; 4]; 8];
        for k in 0..F {
            diff[k / 4][k % 4] = w.diff[k];
            decay[k / 4][k % 4] = w.decay[k];
        }
        Params {
            n: c.n_max,
            res: c.res,
            tick,
            seed: c.seed,
            cell: 2.0 / c.res as f32,
            noise: c.noise,
            max_speed: c.max_speed,
            damping: c.damping,
            move_gain: c.move_gain,
            absorb_max: c.absorb_max,
            absorb_eff: c.absorb_eff,
            upkeep: c.upkeep,
            brain_cost: c.brain_cost,
            move_cost: c.move_cost,
            write_max: c.write_max,
            write_eff: c.write_eff,
            div_min: c.div_min,
            div_cost: c.div_cost,
            fid_cost: c.fid_cost,
            mut_rate: c.mut_rate,
            mut_scale: c.mut_scale,
            init_w: c.init_w,
            sun_cap: c.sun_cap,
            lifespan: c.lifespan,
            spawn_n: c.spawn_n,
            spawn_e: c.spawn_e,
            think_every: c.think_every,
            per_buf: self.per_buf,
            n_src: c.n_src,
            field_scale: c.field_scale,
            range_max: c.range_max,
            init_n: c.n_init,
            floor: c.floor,
            push_scale: c.push_scale,
            excrete: c.excrete,
            sense_noise: c.sense_noise,
            crowd_share: c.crowd_share,
            ev_norm: c.ev_norm,
            rate_min: c.rate_min,
            aim_gain: c.aim_gain,
            colour_mode: c.colour_mode,
            waste_mode: if c.waste_mode == 1 { 1 } else { 0 },
            phys: c.phys,
            poison_gain: c.poison_gain,
            crowd_max: c.crowd_max,
            cohere: c.cohere,
            cohere_bias: c.cohere_bias,
            cohere_r: c.cohere_r,
            push_mode: c.push_mode,
            max_layers: c.brain_layers,
            signals: c.signals,
            signal_cost: c.signal_cost,
            signal_pull: c.signal_pull,
            absorb_ctl: c.absorb_ctl,
            age_rate: c.age_rate,
            gate_static: c.gate_static,
            signed_writes: c.signed_writes,
            sense_ch: c.sense_ch,
            season: c.season_at(tick),
            _q: [0.0; 1],
            gnorm: self.gnorm,
            src,
            src_ch,
            diff,
            decay,
            src_dir,
        }
    }

    fn seed(&mut self) {
        let queue = &self.gpu.queue;
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.params(0)));
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_seed);
            pass.dispatch_workgroups(self.cfg.n_init.min(self.cfg.n_max).div_ceil(64), 1, 1);
        }
        queue.submit([enc.finish()]);
        // Let the sunlight build up before anyone eats: a few hundred field-only ticks.
        for _ in 0..300 {
            self.field_only();
        }
    }

    fn field_only(&mut self) {
        let cells = self.cfg.res * self.cfg.res;
        self.gpu.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.params(self.tick)));
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_field);
            pass.dispatch_workgroups(cells.div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.field_next, 0, &self.field, 0, self.field.size());
        self.gpu.queue.submit([enc.finish()]);
    }

    /// One tick's commands. With a query set, pass k writes timestamps 2k (start) and 2k+1 (end):
    /// 0 field, 1 spawn, 2 agents, 3 divide, 4 genome copies.
    fn encode_tick(&self, enc: &mut wgpu::CommandEncoder, qs: Option<&wgpu::QuerySet>) {
        let cells = self.cfg.res * self.cfg.res;
        let fbytes = self.field.size(); // channels, head count and (crowd_share 2) demand
        let desc = |k: u32| wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: qs.map(|q| wgpu::ComputePassTimestampWrites {
                query_set: q,
                beginning_of_pass_write_index: Some(2 * k),
                end_of_pass_write_index: Some(2 * k + 1),
            }),
        };
        enc.clear_buffer(&self.stats, 0, None);
        enc.clear_buffer(&self.jobs, 0, Some(16));
        if self.cfg.div_free != 0.0 {
            enc.clear_buffer(&self.jobs, self.free_off * 4, Some(8));
        }
        if self.cfg.hgt > 0.0 || self.cfg.merge > 0.0 {
            // donor (and merge receiver) keys, one per grid square
            let cells = self.cfg.res as u64 * self.cfg.res as u64;
            let n = if self.cfg.merge > 0.0 { 2 * cells } else { cells };
            enc.clear_buffer(&self.jobs, (4 + 16384 * 4 + 16384 * 3) * 4, Some(n * 4));
        }
        {
            let mut pass = enc.begin_compute_pass(&desc(0));
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_field);
            pass.dispatch_workgroups(cells.div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.field_next, 0, &self.field, 0, fbytes);
        enc.clear_buffer(&self.delta, 0, None);
        if self.cfg.spawn_n > 0 {
            let mut pass = enc.begin_compute_pass(&desc(1));
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_spawn);
            // one workgroup per spawn attempt
            pass.dispatch_workgroups(self.cfg.spawn_n, 1, 1);
        }
        {
            if self.cfg.crowd_share == 2 || self.cfg.predation > 0.0 || self.cfg.hgt > 0.0 || self.cfg.merge > 0.0 {
                // field-only competition / predation: register this tick's demand before anyone absorbs
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("demand"), timestamp_writes: None });
                pass.set_bind_group(0, &self.bind, &[]);
                pass.set_pipeline(&self.p_demand);
                pass.dispatch_workgroups(self.cfg.n_max.min(65535), self.cfg.n_max.div_ceil(65535), 1);
            }
        }
        {
            let mut pass = enc.begin_compute_pass(&desc(2));
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_agents);
            // One workgroup per slot (the shader's index is y * 65535 + x).
            pass.dispatch_workgroups(self.cfg.n_max.min(65535), self.cfg.n_max.div_ceil(65535), 1);
        }
        if self.cfg.div_free != 0.0 {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("free_collect"), timestamp_writes: None });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_free);
            pass.dispatch_workgroups(self.cfg.n_max.div_ceil(64), 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&desc(3));
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_divide);
            pass.dispatch_workgroups(self.cfg.n_max.div_ceil(64), 1, 1);
        }
        {
            // genome copies for this tick's divisions (workgroups loop over the job list)
            let mut pass = enc.begin_compute_pass(&desc(4));
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_copy);
            pass.dispatch_workgroups(256, 1, 1);
        }
        if self.cfg.hgt > 0.0 {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hgt"), timestamp_writes: None });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_hgt_pick);
            pass.dispatch_workgroups(self.cfg.n_max.div_ceil(64), 1, 1);
            pass.set_pipeline(&self.p_hgt_copy);
            pass.dispatch_workgroups(256, 1, 1);
        }
        if self.cfg.merge > 0.0 {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("merge"), timestamp_writes: None });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_merge_pick);
            pass.dispatch_workgroups(self.cfg.n_max.div_ceil(64), 1, 1);
            pass.set_pipeline(&self.p_merge_copy);
            pass.dispatch_workgroups(256, 1, 1);
        }
    }

    /// Time n ticks: wall clock with the normal pipelining, then GPU timestamps per kernel
    /// (each tick submitted and waited on alone, so the per-tick gap shows CPU/submit overhead).
    pub fn profile(&mut self, n: u32) -> String {
        let t0 = Instant::now();
        self.step(n);
        let _ = self.gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let wall = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
        let device = &self.gpu.device;
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return format!("profile: {wall:.3} ms/tick wall ({:.0} t/s); no GPU timestamps on this device", 1e3 / wall);
        }
        let qs = device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("prof"), ty: wgpu::QueryType::Timestamp, count: 10 });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prof-resolve"),
            size: 80,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let back = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prof-back"),
            size: 80 * n as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let t1 = Instant::now();
        for t in 0..n {
            self.tick += 1;
            self.gpu.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.params(self.tick)));
            let mut enc = device.create_command_encoder(&Default::default());
            self.encode_tick(&mut enc, Some(&qs));
            enc.resolve_query_set(&qs, 0..10, &resolve, 0);
            enc.copy_buffer_to_buffer(&resolve, 0, &back, 80 * t as u64, 80);
            let idx = self.gpu.queue.submit([enc.finish()]);
            let _ = device.poll(wgpu::PollType::Wait { submission_index: idx, timeout: None });
        }
        let synced = t1.elapsed().as_secs_f64() * 1e3 / n as f64;
        let slice = back.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let ts: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range().expect("mapped")).to_vec();
        back.unmap();
        let ns = self.gpu.queue.get_timestamp_period() as f64 / 1e6; // -> ms
        let mut k = [0f64; 5];
        let mut span = 0f64;
        for t in 0..n as usize {
            let q = &ts[t * 10..t * 10 + 10];
            for (p, kk) in k.iter_mut().enumerate() {
                if q[2 * p + 1] > q[2 * p] {
                    *kk += (q[2 * p + 1] - q[2 * p]) as f64 * ns / n as f64;
                }
            }
            span += (q[9].saturating_sub(q[0])) as f64 * ns / n as f64;
        }
        format!(
            "profile over {n} ticks (pop {}): wall {wall:.3} ms/tick ({:.0} t/s pipelined), {synced:.3} ms/tick submitted one by one\n  GPU per tick: field {:.3}  spawn {:.3}  agents {:.3}  divide {:.3}  copy {:.3}  first-start..last-end {:.3} ms",
            self.stats().alive,
            1e3 / wall,
            k[0],
            k[1],
            k[2],
            k[3],
            k[4],
            span
        )
    }

    pub fn step(&mut self, n: u32) {
        let device = &self.gpu.device;
        let queue = &self.gpu.queue;
        let mut pending: Option<wgpu::SubmissionIndex> = None;
        for t in 0..n {
            self.tick += 1;
            queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.params(self.tick)));
            let mut enc = device.create_command_encoder(&Default::default());
            self.encode_tick(&mut enc, None);
            let idx = queue.submit([enc.finish()]);
            // Colour mode 6: re-centre and re-scale the genome projection against the population
            // every 32 ticks (stats hold this tick's sums of d = proj - mean and d^2).
            if self.cfg.colour_mode == 6 && (self.tick < 8 || self.tick % 32 == 0) {
                self.gnorm = self.next_gnorm();
            }
            if t % 16 == 15 {
                if let Some(p) = pending.take() {
                    let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(p), timeout: None });
                }
                pending = idx;
            }
        }
    }

    fn read_at(&self, buf: &wgpu::Buffer, off: u64, size: u64) -> Vec<u8> {
        let device = &self.gpu.device;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, off, &staging, 0, size);
        self.gpu.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let out = slice.get_mapped_range().expect("mapped").to_vec();
        staging.unmap();
        out
    }

    fn read(&self, buf: &wgpu::Buffer) -> Vec<u8> {
        // Large buffers come back in 256 MB pieces.
        let size = buf.size();
        let mut out = Vec::with_capacity(size as usize);
        let mut off = 0;
        while off < size {
            let n = (size - off).min(256 << 20);
            out.extend(self.read_at(buf, off, n));
            off += n;
        }
        out
    }

    fn next_gnorm(&self) -> [[f32; 4]; 2] {
        let mut g = self.gnorm;
        let raw = self.read(&self.stats);
        let s: &[u32] = bytemuck::cast_slice(&raw);
        let n = s[0].max(1) as f32;
        for k in 0..3 {
            let m1 = (s[19 + k] as i32) as f32 / 256.0 / n;
            let m2 = s[22 + k] as f32 / 256.0 / n;
            let sd = (m2 - m1 * m1).max(1e-8).sqrt();
            g[0][k] += m1;
            g[1][k] = 1.0 / sd;
        }
        g
    }

    pub fn stats(&self) -> Stats {
        let raw = self.read(&self.stats);
        let s: &[u32] = bytemuck::cast_slice(&raw);
        let a = s[0].max(1) as f32;
        Stats {
            alive: s[0],
            births: s[1],
            deaths: s[2],
            spawns: s[3],
            energy: s[4] as f32 / 100.0 / a,
            hidden: s[5] as f32 / a,
            write: s[6] as f32 / 100000.0 / a,
            speed: s[7] as f32 / 100.0 / a,
            gain: s[8] as f32 / 100000.0 / a,
            range: s[9] as f32 / 100.0 / a,
            fidelity: s[10] as f32 / 100.0 / a,
            split: s[11] as f32 / 100.0 / a,
            dig: s[12] as f32 / 100000.0 / a,
            eat: s[13] as f32 / 100000.0 / a,
            steer_now: s[14] as f32 / 1000.0 / a,
            steer_best: s[15] as f32 / 1000.0 / a,
            swaps: s[16] as f32 / a,
            merges: s[17] as f32 / a,
            merge_will: s[18] as f32 / 1000.0 / a,
            lost: s[25] as f32 / 100000.0 / a,
            macros: s[26] as f32 / a,
            turn: s[27] as f32 / 10.0 / s[28].max(1) as f32,
            moving: s[28] as f32 / a,
            ovf: s[29],
        }
    }

    pub fn particles(&self) -> Vec<Particle> {
        bytemuck::cast_slice(&self.read(&self.particles)).to_vec()
    }

    /// Brain activity: mean |hidden unit| per layer over live cells, and the share of units near zero (<0.05).
    pub fn brain_activity(&self, parts: &[Particle]) -> Vec<(f32, f32)> {
        let hid: Vec<f32> = bytemuck::cast_slice(&self.read(&self.hidden)).to_vec();
        let h = self.lay.h as usize;
        let nl = NL as usize;
        (0..nl)
            .map(|l| {
                let (mut s, mut z, mut n) = (0.0f64, 0usize, 0usize);
                for (i, p) in parts.iter().enumerate() {
                    if p.alive == 0 {
                        continue;
                    }
                    for u in 0..h {
                        let v = hid[(i * nl + l) * h + u].abs();
                        s += v as f64;
                        if v < 0.05 {
                            z += 1;
                        }
                        n += 1;
                    }
                }
                ((s / n.max(1) as f64) as f32, z as f32 / n.max(1) as f32)
            })
            .collect()
    }

    pub fn field(&self) -> Vec<f32> {
        let cells = (self.cfg.res * self.cfg.res) as u64;
        bytemuck::cast_slice(&self.read_at(&self.field, 0, cells * F as u64 * 4)).to_vec()
    }

    // --- checkpoints: header, particles, hidden, act, field, then each live genome ---
    pub fn save(&self, path: &str) -> Result<()> {
        let parts = self.particles();
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        // v6 = a brain width other than 32: one more header word, the width
        let wide = self.lay.h != H;
        f.write_all(if wide { b"NEUR0006" } else { b"NEUR0005" })?;
        for v in [self.cfg.n_max, self.cfg.res, self.tick, self.per_buf] {
            f.write_all(&v.to_le_bytes())?;
        }
        if wide {
            f.write_all(&(self.lay.h as u32).to_le_bytes())?;
        }
        let gwl = self.lay.gw;
        f.write_all(bytemuck::cast_slice(&parts))?;
        f.write_all(&self.read(&self.hidden))?;
        f.write_all(&self.read_at(&self.act, 0, self.cfg.n_max as u64 * ACT as u64 * 4))?;
        f.write_all(&self.read(&self.field))?;
        let per = self.per_buf as usize;
        for (b, g) in self.genomes.iter().enumerate() {
            let lo = b * per;
            if lo >= parts.len() {
                break;
            }
            let hi = (lo + per).min(parts.len());
            if !parts[lo..hi].iter().any(|p| p.alive != 0) {
                continue;
            }
            let raw = self.read_at(g, 0, ((hi - lo) * gwl * 4) as u64);
            for s in lo..hi {
                if parts[s].alive != 0 {
                    f.write_all(&raw[(s - lo) * gwl * 4..(s - lo + 1) * gwl * 4])?;
                }
            }
        }
        Ok(())
    }

    fn load(&mut self, path: &str) -> Result<()> {
        let mut f = std::io::BufReader::new(std::fs::File::open(path).with_context(|| format!("open {path}"))?);
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        // v1 (NEUR0001): one hidden layer of state and 2776-word genomes; both are padded
        // with zeros, which the v2 shader treats as "no deeper layers" (the same brain).
        // v2 (NEUR0002): 4891-word genomes and 36 cached outputs; padded with zeros too.
        let ver = match &magic {
            b"NEUR0001" => 1,
            b"NEUR0002" => 2,
            b"NEUR0003" => 3,
            b"NEUR0004" => 4,
            b"NEUR0005" => 5,
            b"NEUR0006" => 6,
            _ => bail!("{path} is not a neural checkpoint"),
        };
        let v1 = ver == 1;
        let mut hdr = [0u32; 4];
        for h in hdr.iter_mut() {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            *h = u32::from_le_bytes(b);
        }
        // per_buf (hdr[3]) only described the writer's buffer split; genomes are stored in
        // slot order, so it need not match (it differs between v1 and v2 genome sizes).
        if hdr[0] != self.cfg.n_max || hdr[1] != self.cfg.res {
            bail!("checkpoint is n {} res {}; run with the same --particles/--res", hdr[0], hdr[1]);
        }
        let width = if ver == 6 {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            u32::from_le_bytes(b) as usize
        } else {
            H
        };
        if width != self.lay.h {
            bail!("checkpoint has brain width {width}; run with --brain-width {width}");
        }
        let gwl = self.lay.gw;
        self.tick = hdr[2];
        let q = &self.gpu.queue;
        let take = |buf: &wgpu::Buffer, f: &mut dyn std::io::Read| -> Result<Vec<u8>> {
            let mut v = vec![0u8; buf.size() as usize];
            f.read_exact(&mut v)?;
            q.write_buffer(buf, 0, &v);
            Ok(v)
        };
        let praw = take(&self.particles, &mut f)?;
        if v1 {
            let n = self.cfg.n_max as usize;
            let mut old = vec![0u8; n * H * 4];
            f.read_exact(&mut old)?;
            let mut new = vec![0u8; n * NL * H * 4];
            for s in 0..n {
                new[s * NL * H * 4..(s * NL * H + H) * 4].copy_from_slice(&old[s * H * 4..(s + 1) * H * 4]);
            }
            q.write_buffer(&self.hidden, 0, &new);
        } else {
            take(&self.hidden, &mut f)?;
        }
        if ver < 5 {
            // older checkpoints cached fewer outputs per particle: pad with zeros
            let n = self.cfg.n_max as usize;
            let oa = if ver < 3 { ACT_V2 } else { ACT_V3 };
            let mut old = vec![0u8; n * oa * 4];
            f.read_exact(&mut old)?;
            let mut new = vec![0u8; n * ACT * 4];
            for s in 0..n {
                new[s * ACT * 4..(s * ACT + oa) * 4].copy_from_slice(&old[s * oa * 4..(s + 1) * oa * 4]);
            }
            q.write_buffer(&self.act, 0, &new);
        } else {
            let mut v = vec![0u8; self.cfg.n_max as usize * ACT * 4];
            f.read_exact(&mut v)?;
            q.write_buffer(&self.act, 0, &v);
        }
        let parts: Vec<Particle> = bytemuck::cast_slice(&praw).to_vec();
        let stored = [0, GW_V1, GW_V2, GW_V3, GW_V4, GW, gwl][ver];
        // The field's extra planes (demand, predation) depend on the run's options and are rebuilt every tick:
        // a checkpoint written with fewer planes loads into the leading planes, the rest start at zero.
        {
            use std::io::Seek;
            let alive = parts.iter().filter(|p| p.alive != 0).count() as u64;
            let left = std::fs::metadata(path)?.len() - f.stream_position()?;
            let fbytes = left.saturating_sub(alive * stored as u64 * 4);
            let want = self.field.size();
            if fbytes > want || fbytes % ((self.cfg.res as u64) * (self.cfg.res as u64) * 4) != 0 {
                bail!("{path}: field of {fbytes} bytes does not fit this run's {want}");
            }
            let mut v = vec![0u8; want as usize];
            f.read_exact(&mut v[..fbytes as usize])?;
            if fbytes < want {
                eprintln!("load: field has {} of {} planes (the rest are rebuilt each tick)",
                    fbytes / (self.cfg.res as u64 * self.cfg.res as u64 * 4), want / (self.cfg.res as u64 * self.cfg.res as u64 * 4));
            }
            q.write_buffer(&self.field, 0, &v);
        }
        let per = self.per_buf as usize;
        let mut row = vec![0u8; gwl * 4];
        for (s, p) in parts.iter().enumerate() {
            if p.alive != 0 {
                f.read_exact(&mut row[..stored * 4])?;
                q.write_buffer(&self.genomes[s / per], ((s % per) * gwl * 4) as u64, &row);
            }
        }
        Ok(())
    }
}

impl Engine {
    /// What the chemistry has evolved to, over the live cells among the first
    /// `sample` slots: pull toward the cell's own writes, pull toward sunlit
    /// channels, energy from written (non-sun) channels, and how many write.
    /// The 48 chemistry words (energy value, push, rate per channel, as f16 pairs) of the given slots.
    fn read_chem(&self, slots: &[usize]) -> Vec<u32> {
        const CW: usize = 48;
        if slots.is_empty() {
            return Vec::new();
        }
        let device = &self.gpu.device;
        let size = (slots.len() * CW * 4) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chem readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let per = self.per_buf as usize;
        let mut enc = device.create_command_encoder(&Default::default());
        for (j, &s) in slots.iter().enumerate() {
            let src = ((s % per) * self.lay.gw + self.lay.off_chem) as u64 * 4;
            enc.copy_buffer_to_buffer(&self.genomes[s / per], src, &staging, (j * CW * 4) as u64, (CW * 4) as u64);
        }
        self.gpu.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let out: Vec<u32> = bytemuck::cast_slice(&slice.get_mapped_range().expect("mapped")).to_vec();
        staging.unmap();
        out
    }

    /// Ways of life (--sources): each cell's recent energy income (moving averages kept by the shader) from the sun
    /// channels, from the other channels (what cells write and excrete) and from bites. A cell lives one way when
    /// that source gives >= 60% of its income, else it is mixed. Bodies with >= 20% of their cells in each of two
    /// or more ways divide the work.
    pub fn sources_line(&self, parts: &[Particle], g: &Groups) -> String {
        let n = self.cfg.n_max as usize;
        let raw = self.read_at(&self.act, n as u64 * ACT as u64 * 4, n as u64 * 16);
        let src: &[f32] = bytemuck::cast_slice(&raw);
        let mut cnt = [0usize; 4];
        let mut inc = [0f64; 3];
        let mut per_body = vec![[0u32; 4]; g.bodies.len()];
        for (i, p) in parts.iter().enumerate() {
            if p.alive == 0 || p.age < 300 {
                continue;
            }
            let v = [src[i * 4].max(0.0), src[i * 4 + 1].max(0.0), src[i * 4 + 2].max(0.0)];
            let t = v[0] + v[1] + v[2];
            if t < 1e-7 {
                continue;
            }
            for k in 0..3 {
                inc[k] += v[k] as f64;
            }
            let way = (0..3).find(|&k| v[k] >= 0.6 * t).unwrap_or(3);
            cnt[way] += 1;
            let b = g.label[body_cell(p)];
            if b != u32::MAX {
                per_body[b as usize][way] += 1;
            }
        }
        let tot = cnt.iter().sum::<usize>().max(1) as f32;
        let sh: Vec<f32> = cnt.iter().map(|&c| c as f32 / tot).collect();
        let eff = (-sh.iter().filter(|&&x| x > 0.0).map(|x| x * x.ln()).sum::<f32>()).exp();
        let it = inc.iter().sum::<f64>().max(1e-12);
        let (mut mixed_bodies, mut nb) = (0, 0);
        for b in &per_body {
            let t: u32 = b.iter().sum();
            if t < 20 {
                continue;
            }
            nb += 1;
            if b.iter().filter(|&&c| c as f32 >= 0.2 * t as f32).count() >= 2 {
                mixed_bodies += 1;
            }
        }
        let mut minl = String::new();
        if self.cfg.n_mineral() > 0 {
            // Roots: cells whose mineral uptake would pay a division every ~500 ticks. Leaves: sun-living cells with
            // under a tenth of that. Bodies with both: roots and leaves each >= 10% of the body's cells.
            let rawn = self.read_at(&self.act, n as u64 * (ACT as u64 + 4) * 4, n as u64 * 8);
            let nv: &[f32] = bytemuck::cast_slice(&rawn);
            let nd = self.cfg.mineral_div.max(1e-6);
            let (mut roots, mut leaves, mut alive, mut ready) = (0usize, 0usize, 0usize, 0usize);
            let mut rb = vec![[0u32; 3]; g.bodies.len()];
            for (i, p) in parts.iter().enumerate() {
                if p.alive == 0 || p.age < 300 {
                    continue;
                }
                alive += 1;
                if nv[i * 2] >= nd {
                    ready += 1;
                }
                let r = nv[i * 2 + 1] * 500.0 / nd;
                let k = if r >= 0.5 { roots += 1; 0 } else if r < 0.1 { leaves += 1; 1 } else { 2 };
                let b = g.label[body_cell(p)];
                if b != u32::MAX {
                    rb[b as usize][k] += 1;
                }
            }
            let (mut both, mut big) = (0, 0);
            for b in &rb {
                let t: u32 = b.iter().sum();
                if t < 20 {
                    continue;
                }
                big += 1;
                if b[0] as f32 >= 0.1 * t as f32 && b[1] as f32 >= 0.1 * t as f32 {
                    both += 1;
                }
            }
            let a = alive.max(1) as f32;
            minl = format!(
                "
  minerals: roots {:.0}%  leaves {:.0}%  ready to divide {:.0}%  bodies with roots+leaves {}/{}",
                roots as f32 / a * 100.0, leaves as f32 / a * 100.0, ready as f32 / a * 100.0, both, big
            );
        }
        format!(
            "ways of life: sun {:.0}%  waste {:.0}%  prey {:.0}%  mixed {:.0}% (eff {:.2})  income sun/waste/prey {:.0}/{:.0}/{:.0}%  bodies dividing work {}/{}{}",
            sh[0] * 100.0, sh[1] * 100.0, sh[2] * 100.0, sh[3] * 100.0, eff,
            inc[0] / it * 100.0, inc[1] / it * 100.0, inc[2] / it * 100.0, mixed_bodies, nb, minl
        )
    }
    /// Creature types: bodies grouped by their cells' chemistry (what each channel is worth
    /// as food and how hard it pushes). Bodies whose mean chemistries are closer than twice the
    /// typical spread inside one body are merged (centroid linkage). Reports the number of types
    /// holding >= 5% of the cells in bodies, the effective number exp(entropy), and the largest types.
    pub fn types_line(&self, parts: &[Particle], g: &Groups) -> String {
        const D: usize = 64;
        const PER: usize = 80;
        let nb = g.bodies.len();
        if nb == 0 {
            return "types 0".into();
        }
        let mut per_body: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for (s, p) in parts.iter().enumerate() {
            if p.alive == 0 || p.age < 2 {
                continue;
            }
            let b = g.label[body_cell(p)];
            if b != u32::MAX && per_body[b as usize].len() < PER {
                per_body[b as usize].push(s);
            }
        }
        let slots: Vec<usize> = per_body.iter().flatten().copied().collect();
        let raw = self.read_chem(&slots);
        let half = |j: usize, h: usize| -> f32 {
            let w = raw[j * 48 + h / 2];
            half::f16::from_bits(if h % 2 == 0 { w as u16 } else { (w >> 16) as u16 }).to_f32()
        };
        let rmin = self.cfg.rate_min;
        let evn = self.cfg.ev_norm != 0;
        let pg = self.cfg.poison_gain;
        let feat = |j: usize| -> [f32; D] {
            let mut ev = [0f32; F];
            for (c, x) in ev.iter_mut().enumerate() {
                *x = half(j, c).clamp(-1.0, 1.0);
            }
            if evn {
                let mean = ev.iter().sum::<f32>() / F as f32;
                let nrm = ev.iter().map(|x| (x - mean).powi(2)).sum::<f32>().max(1e-6).sqrt();
                ev.iter_mut().for_each(|x| *x = (*x - mean) / nrm);
            }
            let mut f = [0f32; D];
            for c in 0..F {
                let rate = rmin + (1.0 - rmin) / (1.0 + (-half(j, 64 + c)).exp());
                let e = if ev[c] < 0.0 { ev[c] * pg } else { ev[c] };
                f[c] = e * rate;
                f[F + c] = half(j, 32 + c).clamp(-2.0, 2.0) * rate;
            }
            f
        };
        let dist = |a: &[f32; D], b: &[f32; D]| a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
        // 1. Cell chemistries -> chemistry types. Leader clustering (radius T/2), then centroid
        //    linkage of the leaders up to distance T. T is absolute: kin inside one lineage sit
        //    ~0.2-0.5 apart, unrelated lineages ~2.
        const T: f32 = 1.0;
        let fs: Vec<[f32; D]> = (0..slots.len()).map(feat).collect();
        let mut cen: Vec<([f32; D], f32)> = Vec::new();
        let mut of = vec![0usize; fs.len()];
        for (i, f) in fs.iter().enumerate() {
            let near = cen.iter().enumerate().map(|(k, c)| (dist(f, &c.0), k)).min_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            match near {
                Some((d, k)) if d < 0.5 * T => {
                    let c = &mut cen[k];
                    c.1 += 1.0;
                    for d in 0..D {
                        c.0[d] += (f[d] - c.0[d]) / c.1;
                    }
                    of[i] = k;
                }
                _ => {
                    of[i] = cen.len();
                    cen.push((*f, 1.0));
                }
            }
        }
        // merge leaders: root[k] = chemistry type of leader k
        let mut root: Vec<usize> = (0..cen.len()).collect();
        let mut live: Vec<usize> = (0..cen.len()).collect();
        loop {
            let mut best = (f32::MAX, 0, 0);
            for a in 0..live.len() {
                for b in a + 1..live.len() {
                    let d = dist(&cen[live[a]].0, &cen[live[b]].0);
                    if d < best.0 {
                        best = (d, a, b);
                    }
                }
            }
            if best.0 >= T {
                break;
            }
            let (ka, kb) = (live[best.1], live[best.2]);
            let (cb, wb) = cen[kb];
            let ca = &mut cen[ka];
            let w = ca.1 + wb;
            for d in 0..D {
                ca.0[d] = (ca.0[d] * ca.1 + cb[d] * wb) / w;
            }
            ca.1 = w;
            for r in root.iter_mut() {
                if *r == kb {
                    *r = ka;
                }
            }
            live.swap_remove(best.2);
        }
        let ty: Vec<usize> = of.iter().map(|&k| live.iter().position(|&l| l == root[k]).unwrap()).collect();
        let nt = live.len();
        // chemistry types weighted by the cells they stand for (each sample = its body's size / samples)
        let mut tw = vec![0f32; nt];
        // 2. Bodies -> kinds: the set of chemistry types making up >= 25% of the body.
        let mut kinds: std::collections::HashMap<Vec<usize>, (f32, usize, usize)> = Default::default();
        // Layering (Fraser's bodies have a distinct membrane): in a body of 2+ chemistry types, the
        // gap between the outermost and innermost type's mean distance from the centre (0..1, as a
        // share of the body's radius). Layered = gap >= 0.25.
        let (mut lay_cells, mut lay_n, mut multi_cells, mut gap_sum) = (0f32, 0usize, 0f32, 0f32);
        // Rim contrast (his bodies have a rim of a different genome colour, even within one lineage):
        // distance between the mean chemistry of rim cells (r >= 0.7 of the body radius) and core
        // cells (r <= 0.5), over the pooled spread inside each. >= 1 = a distinct rim.
        let (mut rim_cells, mut rim_sum, mut rim_hi) = (0f32, 0f32, 0f32);
        let mut j = 0;
        for (b, list) in per_body.iter().enumerate() {
            let k = list.len();
            if k == 0 {
                continue;
            }
            let w = g.bodies[b].0 as f32 / k as f32;
            let mut share = vec![0usize; nt];
            for i in j..j + k {
                share[ty[i]] += 1;
                tw[ty[i]] += w;
            }
            j += k;
            if k < 5 {
                continue;
            }
            let mut sig: Vec<usize> = (0..nt).filter(|&t| share[t] * 4 >= k).collect();
            sig.sort();
            if k >= 20 {
                let ps: Vec<[f32; 2]> = (j - k..j).map(|i| parts[slots[i]].pos).collect();
                let cx = ps.iter().map(|p| p[0]).sum::<f32>() / k as f32;
                let cy = ps.iter().map(|p| p[1]).sum::<f32>() / k as f32;
                let r: Vec<f32> = ps.iter().map(|p| ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt()).collect();
                let rmax = r.iter().cloned().fold(1e-9f32, f32::max);
                let rim: Vec<usize> = (0..k).filter(|&q| r[q] / rmax >= 0.7).map(|q| j - k + q).collect();
                let core: Vec<usize> = (0..k).filter(|&q| r[q] / rmax <= 0.5).map(|q| j - k + q).collect();
                if rim.len() >= 4 && core.len() >= 4 {
                    let mean = |s: &[usize]| -> [f32; D] {
                        let mut m = [0f32; D];
                        for &i in s {
                            for d in 0..D {
                                m[d] += fs[i][d] / s.len() as f32;
                            }
                        }
                        m
                    };
                    let (mr_, mc_) = (mean(&rim), mean(&core));
                    let spread = |s: &[usize], m: &[f32; D]| s.iter().map(|&i| dist(&fs[i], m).powi(2)).sum::<f32>() / s.len() as f32;
                    let pooled = ((spread(&rim, &mr_) + spread(&core, &mc_)) / 2.0).sqrt().max(1e-6);
                    let c = dist(&mr_, &mc_) / pooled;
                    let cells = g.bodies[b].0 as f32;
                    rim_cells += cells;
                    rim_sum += c * cells;
                    if c >= 1.0 {
                        rim_hi += cells;
                    }
                }
            }
            if sig.len() >= 2 && k >= 20 {
                let ps: Vec<[f32; 2]> = (j - k..j).map(|i| parts[slots[i]].pos).collect();
                let cx = ps.iter().map(|p| p[0]).sum::<f32>() / k as f32;
                let cy = ps.iter().map(|p| p[1]).sum::<f32>() / k as f32;
                let r: Vec<f32> = ps.iter().map(|p| ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt()).collect();
                let rmax = r.iter().cloned().fold(1e-9f32, f32::max);
                let mut mr: Vec<f32> = sig
                    .iter()
                    .map(|&t| {
                        let v: Vec<f32> = (j - k..j).filter(|&i| ty[i] == t).map(|i| r[i - (j - k)] / rmax).collect();
                        v.iter().sum::<f32>() / v.len().max(1) as f32
                    })
                    .collect();
                mr.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let gap = mr[mr.len() - 1] - mr[0];
                let cells = g.bodies[b].0 as f32;
                multi_cells += cells;
                gap_sum += gap * cells;
                if gap >= 0.25 {
                    lay_cells += cells;
                    lay_n += 1;
                }
            }
            let e = kinds.entry(sig).or_default();
            e.0 += g.bodies[b].0 as f32;
            e.1 += 1;
            e.2 += g.bodies[b].1 as usize;
        }
        let eff = |w: &mut dyn Iterator<Item = f32>| -> (usize, f32) {
            let v: Vec<f32> = w.collect();
            let tot: f32 = v.iter().sum::<f32>().max(1e-9);
            let big = v.iter().filter(|&&x| x / tot >= 0.05).count();
            (big, (-v.iter().map(|x| x / tot).filter(|&q| q > 0.0).map(|q| q * q.ln()).sum::<f32>()).exp())
        };
        let (ct, ce) = eff(&mut tw.iter().copied());
        let (kt, ke) = eff(&mut kinds.values().map(|v| v.0));
        let ktot: f32 = kinds.values().map(|v| v.0).sum::<f32>().max(1.0);
        let mut kl: Vec<_> = kinds.into_iter().collect();
        kl.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
        let top: Vec<String> = kl
            .iter()
            .take(5)
            .map(|(sig, (cells, n, sw))| {
                let s: Vec<String> = sig.iter().map(|t| t.to_string()).collect();
                format!("{{{}}} {:.0}%/{}b/{:.0}c/{:.0}%sw", s.join("+"), 100.0 * cells / ktot, n, cells / *n as f32, 100.0 * *sw as f32 / *n as f32)
            })
            .collect();
        let multi: f32 = kl.iter().filter(|(sig, _)| sig.len() >= 2).map(|(_, v)| v.0).sum();
        format!("types: chem {} (eff {:.1})  kinds {} (eff {:.1})  mixed {:.0}%  layered {} ({:.0}% of bodied, gap {:.2})  rim {:.2} ({:.0}% >= 1)  top [{}]", ct, ce, kt, ke, (100.0 * multi / ktot).max(0.0), lay_n, 100.0 * lay_cells / ktot, gap_sum / multi_cells.max(1.0), rim_sum / rim_cells.max(1.0), 100.0 * rim_hi / ktot, top.join("  "))
    }

    pub fn chem_line(&self, parts: &[Particle], sample: usize) -> String {
        let per = self.per_buf as usize;
        let k = sample.min(per).min(parts.len());
        let raw = self.read_at(&self.genomes[0], 0, (k * self.lay.gw * 4) as u64);
        let words: &[u32] = bytemuck::cast_slice(&raw);
        let actraw = self.read_at(&self.act, 0, (k * ACT * 4) as u64);
        let act: &[f32] = bytemuck::cast_slice(&actraw);
        let half = |s: usize, h: usize| -> f32 {
            let w = words[s * self.lay.gw + h / 2];
            half::f16::from_bits(if h % 2 == 0 { w as u16 } else { (w >> 16) as u16 }).to_f32()
        };
        let off = self.lay.off_chem * 2; // OFF_CHEM in halves
        let rmin = self.cfg.rate_min;
        let evn = self.cfg.ev_norm != 0;
        let pg = self.cfg.poison_gain;
        // Per slot: (energy value, absorption rate) per channel, as the shader sees them.
        let chem: Vec<[(f32, f32); F]> = (0..k)
            .map(|s| {
                let mut e = [(0f32, 0f32); F];
                for c in 0..F {
                    e[c] = (half(s, off + c).clamp(-1.0, 1.0), rmin + (1.0 - rmin) / (1.0 + (-half(s, off + 64 + c)).exp()));
                }
                if evn {
                    let mean = e.iter().map(|x| x.0).sum::<f32>() / F as f32;
                    let nrm = e.iter().map(|x| (x.0 - mean).powi(2)).sum::<f32>().max(1e-6).sqrt();
                    for x in e.iter_mut() {
                        x.0 = (x.0 - mean) / nrm;
                    }
                }
                for x in e.iter_mut() {
                    if x.0 < 0.0 {
                        x.0 *= pg;
                    }
                }
                e
            })
            .collect();
        let sunc = self.cfg.sun_channels as usize;
        let (mut n, mut selfp, mut sunp, mut eatw, mut writers, mut sun_e, mut selff, mut peak) = (0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
        for s in 0..k {
            if parts[s].alive == 0 || parts[s].age < 2 {
                continue;
            }
            n += 1.0;
            let a = &act[s * ACT..(s + 1) * ACT];
            if a[2] > 0.5 {
                writers += 1.0;
            }
            peak += a[4..4 + F].iter().cloned().fold(0f32, f32::max);
            for c in 0..F {
                let (ev, rate) = chem[s][c];
                let pv = half(s, off + 32 + c);
                selfp += a[4 + c] * pv * rate;
                selff += a[4 + c] * ev * rate;
                if c < sunc {
                    sunp += pv * rate;
                    sun_e += ev * rate;
                } else {
                    eatw += (ev * rate).max(0.0);
                }
            }
        }
        let n1 = n.max(1.0);
        // How each particle reacts to what a spatial neighbour writes, against a random
        // particle's writes: positive "nbr - rnd" pull/food means the ecology is coupled.
        #[allow(non_snake_case)]
        let CG = (128.0 * self.cfg.world_scale).round() as usize;
        let cell = |p: &Particle| {
            let x = (((p.pos[0] + 1.0) * 0.5 * CG as f32) as usize).min(CG - 1);
            let y = (((p.pos[1] + 1.0) * 0.5 * CG as f32) as usize).min(CG - 1);
            y * CG + x
        };
        let mut bucket: std::collections::HashMap<usize, Vec<usize>> = Default::default();
        for s in 0..k {
            if parts[s].alive != 0 && parts[s].age >= 2 {
                bucket.entry(cell(&parts[s])).or_default().push(s);
            }
        }
        let wm = self.cfg.waste_mode == 1;
        let ag = self.cfg.aim_gain;
        // What particle o puts into the field: its aim, or in waste_mode its waste.
        let out_dir = |o: usize| -> [f32; F] {
            let mut d = [0f32; F];
            if wm {
                let mut z = 0f32;
                for c in 0..F {
                    d[c] = (-ag * chem[o][c].0).exp();
                    z += d[c];
                }
                d.iter_mut().for_each(|x| *x /= z);
            } else {
                d.copy_from_slice(&act[o * ACT + 4..o * ACT + 4 + F]);
            }
            d
        };
        let react = |s: usize, o: usize| -> (f32, f32) {
            let a = out_dir(o);
            let (mut pull, mut food) = (0f32, 0f32);
            for c in 0..F {
                let (ev, rate) = chem[s][c];
                pull += a[c] * half(s, off + 32 + c) * rate;
                food += a[c] * ev * rate;
            }
            (pull, food)
        };
        let alive: Vec<usize> = bucket.values().flatten().copied().collect();
        let (mut np, mut nf, mut rp, mut rf, mut m) = (0f32, 0f32, 0f32, 0f32, 0f32);
        let mut h = 0x9E3779B9u32;
        for list in bucket.values() {
            for (j, &s) in list.iter().enumerate() {
                if list.len() < 2 {
                    continue;
                }
                let o = list[(j + 1) % list.len()];
                h = h.wrapping_mul(1664525).wrapping_add(1013904223);
                let r = alive[(h as usize >> 4) % alive.len()];
                let (a, b) = react(s, o);
                let (c, d) = react(s, r);
                np += a;
                nf += b;
                rp += c;
                rf += d;
                m += 1.0;
            }
        }
        let m1 = m.max(1.0);
        // Evolved physics: log2 multipliers of damping and movement gain (x phys).
        let (mut dsum, mut dsq, mut gsum, mut gsq, mut pn) = (0f32, 0f32, 0f32, 0f32, 0f32);
        let mut csum = 0f32;
        for &s in &alive {
            csum += self.cfg.cohere_bias + half(s, (self.lay.off_trait + 3) * 2).clamp(-2.0, 2.0);
            let d = half(s, (self.lay.off_trait + 2) * 2).clamp(-3.0, 3.0) * self.cfg.phys;
            let g = half(s, (self.lay.off_trait + 2) * 2 + 1).clamp(-3.0, 3.0) * self.cfg.phys;
            dsum += d;
            dsq += d * d;
            gsum += g;
            gsq += g * g;
            pn += 1.0;
        }
        let pn = pn.max(1.0);
        let (dm, gm) = (dsum / pn, gsum / pn);
        let mut phys = format!(
            "  phys: damp x{:.2} (log2 sd {:.2})  gain x{:.2} (log2 sd {:.2})  cohere {:+.2}",
            dm.exp2(),
            (dsq / pn - dm * dm).max(0.0).sqrt(),
            gm.exp2(),
            (gsq / pn - gm * gm).max(0.0).sqrt(),
            csum / pn
        );
        if self.cfg.absorb_ctl != 0.0 {
            // Absorb gates over the channels a cell actually tastes (rate > 0.3): mean, spread
            // across those channels, and on its foods vs its poisons.
            let (mut gm, mut gsd, mut gf, mut nf, mut gp, mut np, mut gn) = (0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
            for &s in &alive {
                let a = &act[s * ACT + 36..s * ACT + 36 + F];
                let (mut m, mut m2, mut c) = (0f32, 0f32, 0f32);
                for ch in 0..F {
                    let (ev, rate) = chem[s][ch];
                    if rate < 0.3 {
                        continue;
                    }
                    m += a[ch];
                    m2 += a[ch] * a[ch];
                    c += 1.0;
                    if ev > 0.0 {
                        gf += a[ch];
                        nf += 1.0;
                    } else {
                        gp += a[ch];
                        np += 1.0;
                    }
                }
                if c > 0.0 {
                    gm += m / c;
                    gsd += (m2 / c - (m / c).powi(2)).max(0.0).sqrt();
                    gn += 1.0;
                }
            }
            let gn = gn.max(1.0);
            phys += &format!(
                "  gates: mean {:.2}  spread {:.2}  food {:.2}  poison {:.2}",
                gm / gn,
                gsd / gn,
                gf / nf.max(1.0),
                gp / np.max(1.0)
            );
        }
        if self.cfg.season_flip > 0.0 {
            // Season-flip test: the absorb gate on the flipping channels (1, 3) of cells that taste them,
            // split by the sign of their own energy value. A net that tracks the season opens the
            // ev+ gate in the + season and the ev- gate in the - season.
            let (mut gp, mut np, mut gm, mut nm) = (0f32, 0f32, 0f32, 0f32);
            for &s in &alive {
                for ch in [1usize, 3] {
                    let (ev, rate) = chem[s][ch];
                    if rate < 0.3 || ev.abs() < 0.1 {
                        continue;
                    }
                    let g = if self.cfg.absorb_ctl != 0.0 { act[s * ACT + 36 + ch] } else { 1.0 };
                    if ev > 0.0 {
                        gp += g;
                        np += 1.0;
                    } else {
                        gm += g;
                        nm += 1.0;
                    }
                }
            }
            phys += &format!(
                "  flip: season {:+}  gate ev+ {:.2} (n {})  ev- {:.2} (n {})",
                self.cfg.season_at(self.tick),
                gp / np.max(1.0),
                np,
                gm / nm.max(1.0),
                nm
            );
        }
        if self.cfg.sense_ch != 0.0 {
            // Per-channel sense ranges over the channels a cell tastes (rate > 0.3): mean, spread
            // across those channels, and on its foods vs its poisons.
            let (mut rm, mut rsd, mut rf, mut nf, mut rp, mut np, mut rn) = (0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
            for &s in &alive {
                let (mut m, mut m2, mut c) = (0f32, 0f32, 0f32);
                for ch in 0..F {
                    let (ev, rate) = chem[s][ch];
                    if rate < 0.3 {
                        continue;
                    }
                    let r = 0.5 + self.cfg.range_max / (1.0 + (-half(s, self.lay.off_sense * 2 + ch)).exp());
                    m += r;
                    m2 += r * r;
                    c += 1.0;
                    if ev > 0.0 {
                        rf += r;
                        nf += 1.0;
                    } else {
                        rp += r;
                        np += 1.0;
                    }
                }
                if c > 0.0 {
                    rm += m / c;
                    rsd += (m2 / c - (m / c).powi(2)).max(0.0).sqrt();
                    rn += 1.0;
                }
            }
            let rn = rn.max(1.0);
            phys += &format!(
                "  senses: range {:.2}  spread {:.2}  food {:.2}  poison {:.2}",
                rm / rn,
                rsd / rn,
                rf / nf.max(1.0),
                rp / np.max(1.0)
            );
        }
        if self.cfg.age_rate > 0.0 {
            // Evolved ageing: mean rate, its half-life, mean age, and how faded the average net is.
            let (mut rs, mut ages, mut fade, mut an) = (0f32, 0f32, 0f32, 0f32);
            for &s in &alive {
                let r = self.cfg.age_rate / (1.0 + (-half(s, (self.lay.off_t2 + 2) * 2 + 1)).exp());
                let age = parts[s].age as f32;
                rs += r;
                ages += age;
                fade += (-r * age).exp();
                an += 1.0;
            }
            let an = an.max(1.0);
            phys += &format!(
                "  ageing: rate {:.5} (half-life {:.0})  age {:.0}  net strength {:.2}",
                rs / an,
                std::f32::consts::LN_2 / (rs / an).max(1e-9),
                ages / an,
                fade / an
            );
        }
        format!(
            "chem (n {}): writers {:.0}%  aim-peak {:.2}  self-pull {:+.3}  self-food {:+.3}  sun-pull {:+.2}  sun-food {:+.2}  eats-writes {:.2}  nbr-pull {:+.3} (rnd {:+.3})  nbr-food {:+.3} (rnd {:+.3})",
            n as u32,
            100.0 * writers / n1,
            peak / n1,
            selfp / n1,
            selff / n1,
            sunp / n1,
            sun_e / n1,
            eatw / n1,
            np / m1,
            rp / m1,
            nf / m1,
            rf / m1
        ) + &phys
    }
}

// --- analysis: how clumped is the population? ------------------------------------

#[derive(Debug, Default)]
pub struct Groups {
    pub n: usize,
    pub mean: f32,
    pub largest: usize,
    pub in_groups: f32,
    pub centres: Vec<(f32, f32, usize)>,
    /// Size-weighted mean polarisation |sum v| / sum |v| over groups (1 = swims as one body).
    pub pol: f32,
    /// Groups that swim as one (pol > 0.5) and groups that also are elongated (axis ratio > 2).
    pub swimmers: usize,
    pub comets: usize,
    /// Centres of groups that move as one (pol > 0.5), largest first.
    pub swim: Vec<(f32, f32, usize)>,
    /// Body index per 512^2 grid cell (u32::MAX = not in a body), and per body (size, swims, comet).
    pub label: Vec<u32>,
    pub bodies: Vec<(usize, bool, bool)>,
}

/// Side of the body grid: 512, times --world-scale (so a body is the same size in cells).
static BODY_G: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(512);

fn body_g() -> usize {
    BODY_G.load(std::sync::atomic::Ordering::Relaxed)
}

/// Grid cell of a particle in the body grid.
pub fn body_cell(p: &Particle) -> usize {
    let g = body_g();
    #[allow(non_snake_case)]
    let G = g;
    let x = (((p.pos[0] + 1.0) * 0.5 * G as f32) as usize).min(G - 1);
    let y = (((p.pos[1] + 1.0) * 0.5 * G as f32) as usize).min(G - 1);
    y * G + x
}

/// Connected clusters of particles on a 512^2 grid (cells holding >= 2).
pub fn groups(parts: &[Particle]) -> Groups {
    #[allow(non_snake_case)]
    let G = body_g();
    let mut cnt = vec![0u32; G * G];
    let mut vel = vec![[0f32; 3]; G * G];
    let mut alive = 0usize;
    for p in parts.iter().filter(|p| p.alive != 0) {
        let x = (((p.pos[0] + 1.0) * 0.5 * G as f32) as usize).min(G - 1);
        let y = (((p.pos[1] + 1.0) * 0.5 * G as f32) as usize).min(G - 1);
        cnt[y * G + x] += 1;
        let v = &mut vel[y * G + x];
        v[0] += p.vel[0];
        v[1] += p.vel[1];
        v[2] += (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1]).sqrt();
        alive += 1;
    }
    let mut seen = vec![false; G * G];
    let mut out = Groups::default();
    out.label = vec![u32::MAX; G * G];
    let mut grouped = 0usize;
    let mut stack = Vec::new();
    let mut members = Vec::new();
    for s in 0..G * G {
        if seen[s] || cnt[s] < 2 {
            continue;
        }
        let (mut size, mut sx, mut sy) = (0usize, 0f32, 0f32);
        let (mut vx, mut vy, mut vs) = (0f32, 0f32, 0f32);
        let (mut sxx, mut syy, mut sxy) = (0f32, 0f32, 0f32);
        stack.push(s);
        seen[s] = true;
        members.clear();
        while let Some(c) = stack.pop() {
            members.push(c);
            let k = cnt[c] as usize;
            size += k;
            sx += (c % G) as f32 * k as f32;
            sy += (c / G) as f32 * k as f32;
            let (fx, fy) = ((c % G) as f32, (c / G) as f32);
            sxx += fx * fx * k as f32;
            syy += fy * fy * k as f32;
            sxy += fx * fy * k as f32;
            vx += vel[c][0];
            vy += vel[c][1];
            vs += vel[c][2];
            let (x, y) = ((c % G) as i32, (c / G) as i32);
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= G as i32 || ny >= G as i32 {
                    continue;
                }
                let nc = ny as usize * G + nx as usize;
                if !seen[nc] && cnt[nc] >= 2 {
                    seen[nc] = true;
                    stack.push(nc);
                }
            }
        }
        if size >= 30 {
            out.n += 1;
            grouped += size;
            out.largest = out.largest.max(size);
            let f = size as f32;
            let pol = (vx * vx + vy * vy).sqrt() / vs.max(1e-9);
            let (mx, my) = (sx / f, sy / f);
            let (cxx, cyy, cxy) = (sxx / f - mx * mx, syy / f - my * my, sxy / f - mx * my);
            let tr = cxx + cyy;
            let disc = ((cxx - cyy) * (cxx - cyy) * 0.25 + cxy * cxy).sqrt();
            let ratio = ((tr * 0.5 + disc) / (tr * 0.5 - disc).max(1e-3)).sqrt();
            out.pol += pol * f;
            let id = out.bodies.len() as u32;
            for &c in &members {
                out.label[c] = id;
            }
            out.bodies.push((size, pol > 0.5, pol > 0.5 && ratio > 2.0));
            if pol > 0.5 {
                out.swimmers += 1;
                out.swim.push((sx / f / G as f32 * 2.0 - 1.0, sy / f / G as f32 * 2.0 - 1.0, size));
                if ratio > 2.0 {
                    out.comets += 1;
                }
            }
            out.centres.push((sx / f / G as f32 * 2.0 - 1.0, sy / f / G as f32 * 2.0 - 1.0, size));
        }
    }
    out.mean = if out.n > 0 { grouped as f32 / out.n as f32 } else { 0.0 };
    out.in_groups = grouped as f32 / alive.max(1) as f32;
    out.pol /= grouped.max(1) as f32;
    out.centres.sort_by(|a, b| b.2.cmp(&a.2));
    out.swim.sort_by(|a, b| b.2.cmp(&a.2));
    out
}

// --- rendering: Voronoi tiles around particles, over the field's own colours -----

#[derive(Clone, Copy)]
pub struct View {
    pub cx: f32,
    pub cy: f32,
    pub zoom: f32,
}

pub fn render(cfg: &Cfg, parts: &[Particle], field: &[f32], view: &View, w: usize, h: usize) -> Vec<u8> {
    let half = 1.0 / view.zoom;
    let scale = w as f32 / (2.0 * half);
    let rmax = (cfg.cell_r * 2.0 / cfg.res as f32 * scale).max(1.2);
    let bs = rmax.ceil().max(2.0) as usize;
    let (bw, bh) = (w / bs + 1, h / bs + 1);
    // Bucket the visible particles by pixel position.
    let mut head = vec![u32::MAX; bw * bh];
    let mut next = vec![u32::MAX; parts.len()];
    let mut px = vec![[0f32; 2]; parts.len()];
    for (i, p) in parts.iter().enumerate() {
        if p.alive == 0 {
            continue;
        }
        let x = (p.pos[0] - (view.cx - half)) * scale;
        let y = (p.pos[1] - (view.cy - half)) * scale;
        if x < -rmax || y < -rmax || x >= w as f32 + rmax || y >= h as f32 + rmax {
            continue;
        }
        px[i] = [x, y];
        let bx = (x.max(0.0) as usize / bs).min(bw - 1);
        let by = (y.max(0.0) as usize / bs).min(bh - 1);
        next[i] = head[by * bw + bx];
        head[by * bw + bx] = i as u32;
    }
    let res = cfg.res as usize;
    let crgb: Vec<[f32; 3]> = (0..F).map(channel_rgb).collect();
    let mut img = vec![0u8; w * h * 4];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let rows_per = h.div_ceil(threads);
    std::thread::scope(|sc| {
        for (ti, chunk) in img.chunks_mut(rows_per * w * 4).enumerate() {
            let (head, next, px, crgb) = (&head, &next, &px, &crgb);
            sc.spawn(move || {
                for (ry, row) in chunk.chunks_mut(w * 4).enumerate() {
                    let y = ti * rows_per + ry;
                    let fy = y as f32 + 0.5;
                    let by = (y / bs).min(bh - 1) as i32;
                    for x in 0..w {
                        let fx = x as f32 + 0.5;
                        let bx = (x / bs).min(bw - 1) as i32;
                        let (mut d1, mut d2, mut best) = (f32::MAX, f32::MAX, u32::MAX);
                        for oy in -1..=1 {
                            for ox in -1..=1 {
                                let (nx, ny) = (bx + ox, by + oy);
                                if nx < 0 || ny < 0 || nx >= bw as i32 || ny >= bh as i32 {
                                    continue;
                                }
                                let mut k = head[ny as usize * bw + nx as usize];
                                while k != u32::MAX {
                                    let q = px[k as usize];
                                    let d = (q[0] - fx).powi(2) + (q[1] - fy).powi(2);
                                    if d < d1 {
                                        d2 = d1;
                                        d1 = d;
                                        best = k;
                                    } else if d < d2 {
                                        d2 = d;
                                    }
                                    k = next[k as usize];
                                }
                            }
                        }
                        let o = x * 4;
                        let (r1, r2) = (d1.sqrt(), d2.sqrt());
                        let rgb = if best != u32::MAX && r1 < rmax {
                            let c = parts[best as usize].colour;
                            let base = [(c & 255) as f32 / 255.0, ((c >> 8) & 255) as f32 / 255.0, ((c >> 16) & 255) as f32 / 255.0];
                            // Squishy cell: bright middle, dark Voronoi border and outer rim.
                            let t = r1 / rmax;
                            let mut s = 1.05 - 0.45 * t * t;
                            if r2 - r1 < 0.9 {
                                s *= 0.45 + 0.55 * (r2 - r1) / 0.9;
                            }
                            if t > 0.8 {
                                s *= 1.0 - (t - 0.8) * 3.0;
                            }
                            [base[0] * s, base[1] * s, base[2] * s]
                        } else {
                            // Background: the field, each channel in its own hue.
                            let wx = (view.cx - half) + fx / scale;
                            let wy = (view.cy - half) + fy / scale;
                            let gx = (((wx + 1.0) * 0.5 * res as f32) as usize).min(res - 1);
                            let gy = (((wy + 1.0) * 0.5 * res as f32) as usize).min(res - 1);
                            let cell = &field[(gy * res + gx) * F..(gy * res + gx + 1) * F];
                            let mut a = [0.02f32, 0.025, 0.04];
                            for (k, v) in cell.iter().enumerate() {
                                let v = (v * 0.25).min(0.5);
                                a[0] += crgb[k][0] * v;
                                a[1] += crgb[k][1] * v;
                                a[2] += crgb[k][2] * v;
                            }
                            [a[0].min(0.55), a[1].min(0.55), a[2].min(0.55)]
                        };
                        row[o] = (rgb[0].clamp(0.0, 1.0) * 255.0) as u8;
                        row[o + 1] = (rgb[1].clamp(0.0, 1.0) * 255.0) as u8;
                        row[o + 2] = (rgb[2].clamp(0.0, 1.0) * 255.0) as u8;
                        row[o + 3] = 255;
                    }
                }
            });
        }
    });
    img
}

fn write_png(path: &str, buf: &[u8], w: usize, h: usize) -> Result<()> {
    let file = std::fs::File::create(path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(buf)?;
    Ok(())
}

fn hud(buf: &mut [u8], w: usize, h: usize, line: &str) {
    crate::video::panel(buf, w, h, 0, 0, line.len() * 12 + 16, 26, [0, 0, 0], 0.6);
    crate::video::text(buf, w, h, 8, 6, 2, line, [230, 230, 230], 1.0);
}

fn focus(g: &Groups, zoom: f32) -> View {
    let lim = 1.0 - 1.0 / zoom.max(1.0);
    match g.centres.first() {
        Some(&(x, y, _)) if zoom > 1.0 => View { cx: x.clamp(-lim, lim), cy: y.clamp(-lim, lim), zoom },
        _ => View { cx: 0.0, cy: 0.0, zoom: zoom.max(1.0) },
    }
}

// --- driver ------------------------------------------------------------------------

pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let cfg = Cfg::parse(args)?;
    println!("neural: {:?}", cfg);
    BODY_G.store((512.0 * cfg.world_scale).round() as usize, std::sync::atomic::Ordering::Relaxed);
    let mut eng = Engine::new(cfg.clone())?;
    let t0 = Instant::now();
    let end = eng.tick + cfg.ticks;
    let mut last = Instant::now();
    let mut last_tick = eng.tick;
    let start = eng.tick;
    // ticks at which to record replay frames during the run, ascending
    let mut shots: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
    let mut rw = match (&cfg.replay, cfg.replay_during) {
        (Some(out), true) => {
            if cfg.replay_bursts == 0 {
                shots.extend((0..=cfg.ticks / cfg.frame_every).map(|k| start + k * cfg.frame_every));
            } else {
                let b = cfg.replay_bursts;
                let span = (cfg.frames.max(1) - 1) * cfg.frame_every;
                for j in 1..=b {
                    let seg_end = start + (cfg.ticks as u64 * j as u64 / b as u64) as u32;
                    let s0 = seg_end.saturating_sub(span).max(start);
                    shots.extend((0..cfg.frames).map(|k| s0 + k * cfg.frame_every).filter(|&t| t <= seg_end));
                }
            }
            Some(ReplayWriter::open(&cfg, out)?)
        }
        _ => None,
    };
    if let Some(w) = rw.as_mut() {
        while shots.front() == Some(&eng.tick) {
            shots.pop_front();
            w.frame(&eng)?;
        }
    }
    const STALL_TICKS: f32 = 50_000.0;
    let mut slow = 0u32;
    while eng.tick < end {
        let n = cfg.report_every.min(end - eng.tick);
        if let Some(w) = rw.as_mut() {
            // step to each shot inside this report interval
            let stop = eng.tick + n;
            while eng.tick < stop {
                let next = shots.front().copied().unwrap_or(u32::MAX).min(stop);
                eng.step(next - eng.tick);
                while shots.front() == Some(&eng.tick) {
                    shots.pop_front();
                    w.frame(&eng)?;
                }
            }
        } else {
            eng.step(n);
        }
        let s = eng.stats();
        let dt = last.elapsed().as_secs_f32();
        println!(
            "tick {:>7}  pop {:>8}  born {:>5}  died {:>5}  spawn {:>4}  E {:.2}  gain {:.4}  write {:.4}  dig {:.1e}  eat {:.1e}  speed {:.2}  hid {:.1}  range {:.1}  fid {:.2}  split {:.2}  {:.0} t/s  turn {:.0}deg ({:.0}% moving) ovf {}{}",
            eng.tick, s.alive, s.births, s.deaths, s.spawns, s.energy, s.gain, s.write, s.dig, s.eat, s.speed, s.hidden, s.range, s.fidelity, s.split,
            (eng.tick - last_tick) as f32 / dt, s.turn, s.moving * 100.0, s.ovf,
            if cfg.steer_probe != 0.0 { format!("  steer now {:.3} best {:.3}", s.steer_now, s.steer_best) } else { String::new() } + &if cfg.hgt > 0.0 { format!("  swaps {:.1e}", s.swaps) } else { String::new() } + &if cfg.merge > 0.0 { format!("  merges {:.1e} will {:.3}", s.merges, s.merge_will) } else if cfg.share_evo != 0 { format!("  share {:.3}", s.merge_will) } else { String::new() } + &if cfg.balance > 0.0 { format!("  lost {:.4} ({:.0}% of food)", s.lost, 100.0 * s.lost / (s.gain + s.lost).max(1e-9)) } else { String::new() } + &if cfg.macro_p > 0.0 { format!("  jumps {:.1e}", s.macros) } else { String::new() }
        );
        last = Instant::now();
        last_tick = eng.tick;
        // Turnover watchdog. born/died above are counts for the LAST TICK only; say it in units that cannot be
        // misread, and shout when evolution has (nearly) stopped: too few births to replace the population.
        {
            let replace = if s.births > 0 { s.alive as f32 / s.births as f32 } else { f32::INFINITY };
            slow = if replace > STALL_TICKS { slow + 1 } else { 0 };
            if slow == 3 || (slow > 3 && slow % 10 == 0) {
                println!(
                    "  STALL: {} births/tick for {} cells = population replaced every {:.0} ticks (> {}) for {} reports; evolution has nearly stopped",
                    s.births, s.alive, replace, STALL_TICKS, slow
                );
            }
        }
        if s.alive == 0 && cfg.spawn_n == 0 {
            println!("extinct");
            break;
        }
        if eng.tick % (cfg.report_every * 5) == 0 || eng.tick >= end {
            let parts = eng.particles();
            let g = groups(&parts);
            println!("  groups {}  mean {:.0}  largest {}  in-groups {:.0}%  pol {:.2}  swimmers {}  comets {}", g.n, g.mean, g.largest, g.in_groups * 100.0, g.pol, g.swimmers, g.comets);
            println!("  {}", eng.types_line(&parts, &g));
            println!("  {}", eng.chem_line(&parts, 20000));
            if cfg.sources != 0 {
                println!("  {}", eng.sources_line(&parts, &g));
            }
            let fld = eng.field();
            {
                // Energy ledger: what the cells hold + what the field holds on the food channels.
                let sq = (cfg.res * cfg.res) as usize;
                let nf = F - cfg.signals as usize;
                let fe: f64 = (0..sq.min(fld.len() / F)).map(|q| (0..nf).map(|k| fld[q * F + k].max(0.0) as f64).sum::<f64>()).sum();
                let ce: f64 = parts.iter().filter(|p| p.alive != 0).map(|p| p.energy.max(0.0) as f64).sum();
                let neg: f64 = (0..sq.min(fld.len() / F)).map(|q| (0..nf).map(|k| fld[q * F + k].min(0.0) as f64).sum::<f64>()).sum();
                println!("  ledger: cells {:.1}  field {:.1}  total {:.1}  negative field {:.1}", ce, fe, ce + fe, neg);
                let ba = eng.brain_activity(&parts);
                println!("  brain: {}", ba.iter().enumerate().map(|(l, (m, z))| format!("L{l} mean|h| {m:.2} ({:.0}% off)", z * 100.0)).collect::<Vec<_>>().join("  "));
            }
            {
                let cells = fld.len() / F;
                let mut mean = [0f32; F];
                let mut max = [0f32; F];
                for c in 0..cells {
                    for k in 0..F {
                        let v = fld[c * F + k];
                        mean[k] += v / cells as f32;
                        max[k] = max[k].max(v);
                    }
                }
                let sun: Vec<String> = (0..cfg.sun_channels as usize).map(|k| format!("{:.3}/{:.2}", mean[k], max[k])).collect();
                let other: f32 = mean[cfg.sun_channels as usize..].iter().sum();
                println!("  field sun mean/max [{}]  other channels total mean {:.4}", sun.join(" "), other);
            }
            if let Some(snap) = &cfg.snap {
                let mut img = render(&eng.cfg, &parts, &fld, &View { cx: 0.0, cy: 0.0, zoom: 1.0 }, 900, 900);
                hud(&mut img, 900, 900, &format!("tick {}  pop {}", eng.tick, s.alive));
                write_png(&snap.replace("{t}", &eng.tick.to_string()), &img, 900, 900)?;
                if cfg.snap_zoom > 1.0 {
                    let v = focus(&g, cfg.snap_zoom);
                    let mut z = render(&eng.cfg, &parts, &fld, &v, 900, 900);
                    hud(&mut z, 900, 900, &format!("tick {}  zoom {:.0}x", eng.tick, v.zoom));
                    write_png(&snap.replace("{t}", &format!("{}-zoom", eng.tick)), &z, 900, 900)?;
                }
            }
        }
    }
    println!("ran {} ticks in {:.1}s", cfg.ticks, t0.elapsed().as_secs_f32());
    if cfg.profile > 0 {
        println!("{}", eng.profile(cfg.profile));
    }
    if let Some(path) = &cfg.save {
        eng.save(path)?;
        println!("saved {path}");
    }
    if let Some(out) = cfg.video.clone() {
        record(&mut eng, &out)?;
    }
    if let Some(w) = rw.take() {
        w.finish()?;
    } else if let Some(out) = cfg.replay.clone() {
        record_replay(&mut eng, &out)?;
    }
    Ok(())
}

/// Writes .alr replays (format below) one frame at a time.
struct ReplayWriter {
    f: std::io::BufWriter<std::fs::File>,
    out: String,
    res: usize,
    fres: usize,
    skip: usize,
    crgb: Vec<[f32; 3]>,
    frames: u32,
    bytes: usize,
}

impl ReplayWriter {
    fn open(cfg: &Cfg, out: &str) -> Result<Self> {
        use std::io::Write;
        let res = cfg.res as usize;
        // keep the field near full resolution (fine chemistry: membranes, trails), at most 512 across;
        // step = res / fres must divide res exactly or the stored field is cropped
        let fres = res / res.div_ceil(512);
        let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
        f.write_all(b"ALR1")?;
        for v in [1u32, cfg.res, cfg.cell_r.to_bits(), fres as u32] {
            f.write_all(&v.to_le_bytes())?;
        }
        let skip = if cfg.replay_life != 0 { cfg.sun_channels as usize } else { 0 };
        Ok(Self { f, out: out.to_string(), res, fres, skip, crgb: (0..F).map(channel_rgb).collect(), frames: 0, bytes: 0 })
    }

    fn frame(&mut self, eng: &Engine) -> Result<()> {
        use std::io::Write;
        let (res, fres) = (self.res, self.fres);
        let parts = eng.particles();
        let fld = eng.field();
        let alive: Vec<&Particle> = parts.iter().filter(|p| p.alive != 0).collect();
        let mut buf = Vec::with_capacity(8 + fres * fres * 3 + alive.len() * 8);
        buf.extend_from_slice(&eng.tick.to_le_bytes());
        buf.extend_from_slice(&(alive.len() as u32).to_le_bytes());
        let step = res / fres;
        for gy in 0..fres {
            for gx in 0..fres {
                // average the field over the stepÃ—step block, coloured like render()'s background
                let mut a = [0.0f32; 3];
                for sy in 0..step {
                    for sx in 0..step {
                        let c = (gy * step + sy) * res + gx * step + sx;
                        for (k, v) in fld[c * F..(c + 1) * F].iter().enumerate().skip(self.skip) {
                            let v = (v * 0.25).min(0.5);
                            for j in 0..3 {
                                a[j] += self.crgb[k][j] * v;
                            }
                        }
                    }
                }
                let n = (step * step) as f32;
                for j in 0..3 {
                    let v = (0.02 + 0.005 * j as f32 + a[j] / n).min(0.55);
                    buf.push((v * 255.0) as u8);
                }
            }
        }
        for p in alive {
            let q = |v: f32| (((v + 1.0) * 0.5).clamp(0.0, 1.0) * 65535.0) as u16;
            buf.extend_from_slice(&q(p.pos[0]).to_le_bytes());
            buf.extend_from_slice(&q(p.pos[1]).to_le_bytes());
            let c = p.colour;
            buf.extend_from_slice(&[(c & 255) as u8, ((c >> 8) & 255) as u8, ((c >> 16) & 255) as u8]);
            buf.push((p.energy * 127.5).clamp(0.0, 255.0) as u8);
        }
        self.bytes += buf.len();
        self.frames += 1;
        self.f.write_all(&buf)?;
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        use std::io::Write;
        self.f.flush()?;
        println!("wrote {} ({} frames, {:.0} MB)", self.out, self.frames, self.bytes as f64 / 1e6);
        Ok(())
    }
}

/// Particle-level recording for `tools/replay.html`. Little-endian:
///   header: b"ALR1", u32 version (1), u32 res, f32 cell_r, u32 field_res
///   frame:  u32 tick, u32 n, field_resÂ² Ã— RGB u8 (field background),
///           n Ã— { u16 x, u16 y (0..65535 over -1..1), u8 r, g, b, u8 energy (0..2 â†’ 0..255) }
fn record_replay(eng: &mut Engine, out: &str) -> Result<()> {
    let cfg = eng.cfg.clone();
    let mut w = ReplayWriter::open(&cfg, out)?;
    for fi in 0..cfg.frames {
        if fi > 0 {
            eng.step(cfg.frame_every);
        }
        w.frame(eng)?;
    }
    w.finish()
}

fn record(eng: &mut Engine, out: &str) -> Result<()> {
    let cfg = eng.cfg.clone();
    let (w, h) = (cfg.size as usize, cfg.size as usize);
    let mut child = Command::new(crate::video::ffmpeg_cmd())
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s"])
        .arg(format!("{w}x{h}"))
        .args(["-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium"]).args(["-crf", &cfg.crf.to_string()])
        .arg(out)
        .stdin(Stdio::piped())
        .spawn()
        .context("starting ffmpeg")?;
    let stdin = child.stdin.as_mut().context("ffmpeg stdin")?;
    let parts = eng.particles();
    let mut view = focus(&groups(&parts), cfg.zoom);
    if cfg.follow != 0 && cfg.zoom > 1.0 {
        // Start on the biggest group that moves as one body.
        let g = groups(&parts);
        if let Some(&(x, y, _)) = g.swim.first() {
            let lim = 1.0 - 1.0 / cfg.zoom;
            view.cx = x.clamp(-lim, lim);
            view.cy = y.clamp(-lim, lim);
        }
    }
    // Smooth camera: the target is re-picked every few frames, but the view glides toward it
    // with eased, speed-limited steps, and small target wobble (group centroids jitter as
    // members come and go) is ignored, so the picture never jerks.
    let (mut tx, mut ty) = (view.cx, view.cy);
    let (mut vx, mut vy) = (0f32, 0f32);
    let screen = 2.0 / cfg.zoom.max(1.0); // view width in world units
    for f in 0..cfg.frames {
        if f > 0 {
            eng.step(cfg.frame_every);
        }
        let parts = eng.particles();
        let every = if cfg.follow != 0 { 5 } else { 30 };
        if cfg.zoom > 1.0 && f % every == every - 1 {
            // Follow the nearest big group (with --follow 1: the nearest swimmer).
            let g = groups(&parts);
            let pool = if cfg.follow != 0 { &g.swim } else { &g.centres };
            let min = if cfg.follow != 0 { 30 } else { 100 };
            if let Some(&(x, y, _)) = pool.iter().filter(|c| c.2 >= min).min_by(|a, b| {
                ((a.0 - tx).powi(2) + (a.1 - ty).powi(2)).total_cmp(&((b.0 - tx).powi(2) + (b.1 - ty).powi(2)))
            }) {
                let lim = 1.0 - 1.0 / cfg.zoom;
                let (nx, ny) = (x.clamp(-lim, lim), y.clamp(-lim, lim));
                if ((nx - tx).powi(2) + (ny - ty).powi(2)).sqrt() > 0.08 * screen {
                    tx = nx;
                    ty = ny;
                }
            }
        }
        if cfg.zoom > 1.0 {
            // critically damped spring toward the target, top speed 0.6% of the view per frame
            let (k, d) = (0.004, 0.13);
            vx = vx * (1.0 - d) + (tx - view.cx) * k;
            vy = vy * (1.0 - d) + (ty - view.cy) * k;
            let sp = (vx * vx + vy * vy).sqrt();
            let max = 0.006 * screen;
            if sp > max {
                vx *= max / sp;
                vy *= max / sp;
            }
            view.cx += vx;
            view.cy += vy;
        }
        let fld = eng.field();
        let alive = parts.iter().filter(|p| p.alive != 0).count();
        let mut img = render(&cfg, &parts, &fld, &view, w, h);
        hud(&mut img, w, h, &format!("tick {}  pop {}  zoom {:.1}x", eng.tick, alive, view.zoom));
        stdin.write_all(&img)?;
    }
    drop(child.stdin.take());
    if !child.wait()?.success() {
        bail!("ffmpeg failed");
    }
    println!("wrote {out}");
    Ok(())
}
