// `alife neural`: an evolution sim built to Fraser Price's published spec.
//
// Particles never touch. A G x G x 32 field is the only medium: each particle
// absorbs from it, is pushed or pulled by what it absorbs, and writes energy
// back into it. What absorbing a channel does (energy gained or lost, push or
// pull, how fast) is a heritable per-particle "chemistry". A recurrent net with
// an evolvable number of active units reads the field and decides when to
// split, how much the child gets, and where (which channel mix) and how much
// energy to write. Random newcomers spawn every tick. Nothing else is coded:
// no roles for channels, no cohesion, no fitness -- only death.

const F: u32 = 32u;          // field channels
// Brain width: max hidden units per layer (--brain-width; Rust rewrites this line). Every genome offset below follows
// from it; at the default 32 they are the v5 layout (OFF_CHEM 2724 ... GW 5468). Each lane runs units l, l+32, ...
const H: u32 = 32u;          // max hidden units
const HU: u32 = H / 32u;     // hidden units per lane
const NIN: u32 = 100u;       // inputs: 32 values, 64 grads, energy, noise, bias, age
const L1: u32 = NIN + H;     // halves per W1 row (132 at H 32)
const L1W: u32 = L1 / 2u;    // words per W1 row
const NOUT: u32 = 36u;       // split, share, write gate, write amount, 32 aim logits
const L2W: u32 = H / 2u + 1u; // words per W2 row: H weights + bias + pad (17)
const OFF_W2: u32 = H * L1W; // 2112
const OFF_CHEM: u32 = OFF_W2 + NOUT * L2W; // 2724
const OFF_TRAIT: u32 = OFF_CHEM + 48u;     // 2772
// Deeper layers (brain v2): each row = 32 weights from the layer below, 32 recurrent
// weights, bias -> 33 words. All-zero = absent, so v1 genomes behave exactly as before.
const L2RW: u32 = H + 1u;    // H/2 words from below, H/2 recurrent, bias (33)
const OFF_L2: u32 = OFF_TRAIT + 4u;       // layer 2: H rows (2776)
const OFF_L3: u32 = OFF_L2 + H * L2RW;    // layer 3: H rows (3832)
const OFF_T2: u32 = OFF_L3 + H * L2RW;   // x: layer-2 units, y: layer-1 recurrence gate
                             // +1 x: layer-3 units, y: layer-2 recurrence gate
                             // +2 x: layer-3 recurrence gate
// Absorb gates (brain v3): 32 more output rows (L2W words each), one per channel. With
// --absorb-ctl the net decides how much of each channel to take in (and so be pushed by).
const OFF_ABS: u32 = OFF_T2 + 3u;          // 4891
// Per-channel sense ranges (brain v4): one range logit per channel, used with --sense-ch.
const OFF_SENSE: u32 = OFF_ABS + F * L2W;  // 5435
// A pipeline constant, not a uniform: without --sense-ch the branch is compiled out, so old runs
// keep exactly their old arithmetic (a uniform branch here changed the compiler's float code).
override SENSE_CH: bool = false;
// --crowd-share 2 (field-only competition), compiled in only when on, like SENSE_CH.
override FIELD_COMPETE: bool = false;
// Fraser-spec switches, compiled in only when on (runs without them keep their old arithmetic):
// --write-frac 1: a write spends wamt * write_max of the cell's energy (no fixed cap);
// --push-absorb 1: absorbing a channel pushes the cell, in proportion to what it took;
// --e-cap 0: no energy cap.
override WRITE_FRAC: bool = false;
override PUSH_ABSORB: bool = false;
override NO_ECAP: bool = false;
// Test world (--season-flip P): channels 1 and 3 are food in one half of each period and poison in
// the other (p.season = +1/-1); channel 31 shows the season to anyone who senses it.
override SEASON_FLIP: bool = false;
// Predation (--predation B): cells eat each other through their grid square. A net output 'bite'
// (0..1) times BITE_MAX is what a cell tries to take per tick; biters in a square share up to
// half of all the energy held there, every cell in the square loses the same fraction of its
// energy, and biters keep BITE_EFF of what they take. PRED_OFF: where the per-square energy
// pool and bite demand live in delta.
override PREDATION: bool = false;
override BITE_MAX: f32 = 0.0;
override BITE_EFF: f32 = 0.8;
override PRED_OFF: u32 = 0u;
// --kin-bite C: kin-aware predation. A cell's kin marker is its heritable lineage hue (unit vector).
// A bite takes energy only from cells unlike the square's biters, each in proportion to
// (1 - marker . biters' mean marker) / 2, so biting your own kind yields nothing; every bite also
// costs C times what it tries to take. Biting should then pay only where strangers are: body edges.
override KIN_PRED: bool = false;
override KIN_BITE_COST: f32 = 0.0;
// --satiety H (>0): food converts at 1 / (1 + (energy / (H div_min))^2); see the absorb step.
override SATIETY: f32 = 0.0;
// --balance B (0..1, 0 = off): two essential nutrients. Food from channels 0..F/2-1 (where the sun
// shines) and from F/2..F-1 must be eaten in balance: gain = food0 + food1 - B |food0 - food1|.
// B = 1 is Liebig's law (only 2 min(food0, food1) counts); the surplus is lost. With waste_mode 1 the
// second half is filled only by other chemistries' waste, so no lineage can live well on its own.
override BALANCE: f32 = 0.0;
// --balance-pass P: that share of the surplus is not lost but excreted along the waste direction (with waste_mode 1:
// the maker's worst channels), so a sun-eater's surplus becomes the second nutrient for others (syntrophy).
override BAL_PASS: f32 = 0.0;
// --coop 1 (default where the GPU has subgroups): every weight row is read by all 32 lanes at once (consecutive
// words, so the reads coalesce) and summed with one subgroup add, instead of each lane walking its own row. Same
// weights and inputs, same function; only the order of the additions differs (results agree to float rounding).
override COOP: bool = false;
// --spawn-replace 1: random spawning goes on at the cap, overwriting whichever cell holds the drawn slot
// (a steady rain of fresh random particles; off = spawn only into empty slots).
override SPAWN_REPLACE: bool = false;
// --spawn-reserve R: the last R slots belong to the random rain. Spawns only land there (topping up the band as
// its cells die); births only land below it. Life is never overwritten; the rain's share is at most R / n.
override SPAWN_RESERVE: u32 = 0u;
// --spawn-push k: random particles (start and spawns) get push/pull genes x k. Mutation keeps its own scale,
// so lineages can evolve stronger pushes; k < 1 makes the random soup sluggish.
override SPAWN_PUSH: f32 = 1.0;
// --field-force k: chemistry pushes by presence too, not only by what a cell absorbs: every channel pushes
// the cell along its gradient by its push/pull gene (k x pv x direction x tanh(|gradient| x push_scale)),
// eaten or not. What a lineage writes then moves its neighbours (kin drawn in, rivals shoved away).
override FIELD_FORCE: f32 = 0.0;
// --macro P: per division, the chance of one big jump in the child (see macro_src). N_FOOD = channels that can be food.
override MACRO_P: f32 = 0.0;
override N_FOOD: u32 = 32u;
// --sources 1: each cell keeps moving averages of its income from the sun channels (0..SUN_CH), the other food
// channels (what cells write and excrete) and bites, plus what bites took from it, after the act block.
override SOURCES: bool = false;
override SUN_CH: u32 = 4u;
// --catalyst K (needs --signals S): the signal channels are enzymes. Enzyme j speeds up how fast every cell there
// absorbs each food channel c with c % S == j, by up to 1 + K (Michaelis-Menten in the enzyme's level, half at
// CAT_HALF). A write is then a multiplier, not a transfer: it lets cells take more of food that would otherwise
// diffuse away, so it can pay the writer's body back more than it cost.
override CATALYST: f32 = 0.0;
override CAT_HALF: f32 = 0.05;
// --sun-elong L: suns are L times longer along their motion than across. --inherit: children copy the parent's net state.
override SUN_ELONG: f32 = 1.0;
override INHERIT: bool = false;
// --corpse X: every division costs the parent X more (the child's body); a dying cell gives that X back, plus what it
// still held, in channel CORPSE_CH, a food no sun feeds. Energy is conserved: corpses are paid for at birth.
// --bite-tax T: a cell biting at strength b takes (1 - T*b) of its sun, so hunting and grazing trade off.
override CORPSE: f32 = 0.0;
override CORPSE_CH: u32 = 0u;
override BITE_TAX: f32 = 0.0;
// --focus K: a cell's food is worth n^-K, where n = how many foods its chemistry eats (participation ratio of its
// positive energy values). Specialists digest well; a cell that eats everything gets little from each.
override FOCUS: f32 = 0.0;
override FOCUS_REF: f32 = 1.0;
override FOCUS_RAMP: f32 = 0.0;
// --diet-k K: a cell digests only its K best foods (highest energy values); every other food channel gives it
// nothing (poisons still hurt). Hard specialisation: nothing can eat everything.
override DIET_K: u32 = 0u;
// --mineral-src K: the last K sources feed a mineral (channel MIN_CH) instead of sunlight. Minerals are not food: a
// cell stores what it absorbs (N, per cell) and a division costs N_DIV of it. Writing to MIN_CH spends N (not
// energy), so cells can pass minerals on through the field; a dying cell returns its N there. Cells need two
// resources found in different places (Liebig; Biomaker CA's roots and leaves), so no cell is self-sufficient.
override MINERAL: bool = false;
override MIN_CH: u32 = 0u;
override N_DIV: f32 = 0.1;
override N_LEAK: f32 = 0.0;
override N_TAX: f32 = 0.0;
// --kin-share R (DISHTINY-style resource sharing in kin groups): every tick each cell puts R of its energy (and of its
// minerals) into a pool for its square and lineage bucket (lineage hue in 8 bins), and the pool is split evenly among
// the bucket's cells there. Conserves both exactly; strangers in the same square share nothing.
override KIN_SHARE: f32 = 0.0;
// --sky-sink K (with --soil): minerals in the sky half (world y > 0) decay at K per tick, so only soil holds them
// and a sky cell can get minerals only from kin (--kin-share) or by reaching down.
override SKY_SINK: f32 = 0.0;
override SHARE_OFF: u32 = 0u;
// --share-bins B: lineage-hue bins for --kin-share (default 8). Hue drifts ~0.01 per division, so 64 bins = close family.
override SHARE_BINS: u32 = 8u;
// --share-evo 1: each cell's share is KIN_SHARE * sigm(2w), w = genome half OFF_TRAIT+3 .y (0 at founding, so half of
// KIN_SHARE; mutates like the other traits). Unused by anything else unless --merge is on. Cheats keep more.
override SHARE_EVO: bool = false;
// --share-evo 2: a two-way pipe (gap junction) instead of a pool: cell i gives r_i of what it holds and gets
// r_i * (sum r_j x_j) / (sum r_j), so it moves toward the openness-weighted mean at its own rate. Conserved;
// a closed cell (r = 0) neither gives nor gets, so there is nothing to free-ride.
override SHARE_PIPE: bool = false;
fn share_rate(i: u32) -> f32 {
  if (!SHARE_EVO) { return KIN_SHARE; }
  return KIN_SHARE * sigm(2.0 * unpack2x16float(gw(i, OFF_TRAIT + 3u)).y);
}
fn share_slot(i: u32, ci: u32) -> u32 {
  let b = min(u32(unpack2x16float(gw(i, OFF_TRAIT + 1u)).y * f32(SHARE_BINS)), SHARE_BINS - 1u);
  return SHARE_OFF + (ci * SHARE_BINS + b) * 3u;
}
// --write-all 1 (with signals): Fraser's write. The aim spans every channel: the share aimed at food channels is energy
// (it costs that much energy and lands as food), the share aimed at signal channels costs signal_cost per unit.
override WRITE_ALL: bool = false;   // --mineral-leak L: a cell's stored minerals seep out at rate L per tick, where it stands
fn nslot(i: u32) -> u32 { return p.n * (ACT + 4u) + i * 2u; }  // --focus-ramp T: K grows from 0 to its value over the first T ticks   // --focus-ref r: food is worth (n/r)^-K, so a cell eating r foods is unchanged
fn sun_tax(i: u32, c: u32) -> f32 {
  if (c >= SUN_CH) { return 1.0; }
  var t = 1.0;
  if (BITE_TAX != 0.0 && PREDATION) { t = max(1.0 - BITE_TAX * act[i * ACT + 68u], 0.0); }
  if (N_TAX != 0.0 && MINERAL) {
    // --mineral-tax T: a cell's inherited mineral uptake rate r (0..1) cuts its sunlight to (1 - T*r): roots or leaves.
    let av = unpack2x16float(gw(i, OFF_CHEM + 32u + MIN_CH / 2u));
    let r = sigm(select(av.x, av.y, (MIN_CH & 1u) == 1u));
    t *= max(1.0 - N_TAX * r, 0.0);
  }
  return t;
}
// --spawn-push-spread s: each random particle's push scale is also x 2^(s * u), u uniform in [-1, 1] per particle,
// so most of the soup is weak and a rare few start strong.
override SPAWN_SPREAD: f32 = 0.0;
// LANE_SUM: replaced by Rust with a subgroupAdd when the device has subgroups.
fn lane_sum(v: f32) -> f32 { return v; }
// Probe (--steer-probe 1): how far can a cell steer by gating? Per cell per tick, a random
// direction u; 'best' = the largest push along u it could get by choosing its absorb gates
// (sum over channels of the positive part of each channel's ungated push along u, capped at 1
// like the real push), 'now' = its actual push. Measures only; changes nothing.
override STEER_PROBE: bool = false;
// Gene swap (--hgt P, Agüera y Arcas's 'computational life': programs change by rewriting each
// other on contact, not only by mutation). Each tick a random half of the cells may donate; each
// cell of the other half, with probability HGT_P, has HGT_LEN genome words overwritten by a
// donor's in its grid square (one donor per square, picked by hash). Donors are never receivers in
// the same tick, so the result is deterministic. Donor keys and swap jobs live in the jobs buffer.
override HGT: bool = false;
override HGT_P: f32 = 0.0;
override HGT_LEN: u32 = 64u;
override HGT_DON: u32 = 0u;      // jobs-buffer offset of the per-square donor keys
const HGT_JOBS: u32 = 65540u;     // 4 + MAX_JOBS * 4: swap jobs, 3 words each
const MAX_HGT: u32 = 16384u;
// Merging (--merge P, symbiogenesis): a cell absorbs a neighbour whole. Per grid square, one
// would-be donor and one would-be receiver are picked by hash (as for gene swap). The receiver
// keeps all its own net units and gains the donor's as extra units in every layer (up to H per
// layer; the two halves start unconnected), sums both halves' outputs (biases averaged), keeps for
// each channel whichever chemistry absorbs it faster, and takes the donor's energy; the donor
// dies. Only brains of the same depth merge. Receiver keys follow the donor keys in jobs.
// Evolved ageing death (--age-death 1, Fraser's 'evolved aging'): with --age-rate, a cell's net
// fades as exp(-rate * age) at a heritable rate; it dies once the net has faded below AGE_DEATH_AT.
override AGE_DEATH: bool = false;
override AGE_DEATH_AT: f32 = 0.05;
override CULL: f32 = 0.0;
// --conserve: energy is conserved everywhere except the sun (source) and field decay (sink): absorption
// losses, upkeep, moving, dividing all go back into the field; spawned cells take their energy from it.
override CONSERVE: bool = false;
override STORE_LEAK: f32 = 0.0;
override PUSH_GRAD: f32 = 0.0;
override ABSORB_R: i32 = 0;
override AIM_HARD: bool = false;
override STERIC: f32 = 0.0;
override STERIC_R: i32 = 1;
// Write recoil (--recoil K): writing channel c pushes the writer the opposite way to absorbing it
// (-push/pull gene × the channel's gradient direction × tanh(written × push_scale × 5 × K)). The
// writer gets a steering lever of its own, separate from eating; nothing else changes.
override RECOIL: bool = false;
override RECOIL_K: f32 = 1.0;
override MERGE: bool = false;
override MERGE_P: f32 = 0.0;
override MRG_JOBS: u32 = 0u;     // jobs-buffer offset of the merge jobs (2 words each)
const MAX_MRG: u32 = 16384u;
fn hgt_role(i: u32) -> u32 { return pcg(i * 0x9E3779B1u ^ p.tick * 0x85EBCA77u ^ p.seed * 0xC2B2AE3Du); }
// Probe (--write-force 1): the write gate is always open; the net still sets amount and aim.
override WRITE_FORCE: bool = false;
// Ablation (--gate-static 2): the whole net freezes after a cell's first ticks (split, child share,
// writes, aim, absorb gates): does anything the net does in the moment matter?
override FREEZE_ALL: bool = false;
// Bite output row (brain v5, --predation): one more output row, L2W words.
const OFF_BITE: u32 = OFF_SENSE + 16u;     // 5451
const GW: u32 = OFF_BITE + L2W;   // words per genome (two f16 per word): 5468 at H 32
const NL: u32 = 3u;          // hidden-state slots per particle: NL * H
const FIX: f32 = 65536.0;
const INV_FIX: f32 = 1.0 / 65536.0;
const ACT: u32 = 72u;        // cached net outputs per particle (36 + 32 absorb gates + bite + 3 spare)

struct Params {
  n: u32, res: u32, tick: u32, seed: u32,
  cell: f32, noise: f32, max_speed: f32, damping: f32,
  move_gain: f32, absorb_max: f32, absorb_eff: f32, upkeep: f32,
  brain_cost: f32, move_cost: f32, write_max: f32, write_eff: f32,
  div_min: f32, div_cost: f32, fid_cost: f32, mut_rate: f32,
  mut_scale: f32, init_w: f32, sun_cap: f32, lifespan: u32,
  spawn_n: u32, spawn_e: f32, think_every: u32, per_buf: u32,
  n_src: u32, field_scale: f32, range_max: f32, init_n: u32,
  floor: f32, push_scale: f32, excrete: f32, sense_noise: f32,
  crowd_share: u32, ev_norm: u32, rate_min: f32, aim_gain: f32,
  colour_mode: u32, waste_mode: u32, phys: f32, poison_gain: f32,
  crowd_max: f32, cohere: f32, cohere_bias: f32, cohere_r: f32,
  push_mode: u32, max_layers: u32, signals: u32, signal_cost: f32,
  signal_pull: f32, absorb_ctl: f32, age_rate: f32, gate_static: f32,
  signed_writes: f32, sense_ch: f32, season: f32, _q3: f32,
  gnorm: array<vec4f, 2>,   // colour mode 6: population mean and 1/sd of the genome projection
  src: array<vec4f, 256>,   // x, y (world), radius, amplitude
  src_ch: array<vec4u, 64>,   // channel each source feeds
  diff: array<vec4f, 8>,
  decay: array<vec4f, 8>,
  src_dir: array<vec4f, 128>,   // unit direction each source moves, two per vec4 (--sun-elong)
};

struct Particle {
  pos: vec2f,
  vel: vec2f,
  energy: f32,
  age: u32,
  alive: u32,
  colour: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> hidden: array<f32>;
@group(0) @binding(3) var<storage, read_write> act: array<f32>;
@group(0) @binding(4) var<storage, read> field: array<f32>;
@group(0) @binding(5) var<storage, read_write> field_next: array<f32>;
@group(0) @binding(6) var<storage, read_write> delta: array<atomic<i32>>;
@group(0) @binding(7) var<storage, read_write> stats: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> g0: array<u32>;
@group(0) @binding(9) var<storage, read_write> g1: array<u32>;
@group(0) @binding(10) var<storage, read_write> g2: array<u32>;
@group(0) @binding(11) var<storage, read_write> g3: array<u32>;
@group(0) @binding(12) var<storage, read_write> g4: array<u32>;
@group(0) @binding(13) var<storage, read_write> g5: array<u32>;
@group(0) @binding(14) var<storage, read_write> g6: array<u32>;
@group(0) @binding(15) var<storage, read_write> g7: array<u32>;
// Division jobs for this tick: [0] = count, then (parent, child, key, sigma bits) per job.
// `divide` decides and records; `divide_copy` copies the genomes with many threads each.
@group(0) @binding(16) var<storage, read_write> jobs: array<atomic<u32>>;
const MAX_JOBS: u32 = 16384u;

// --- genome storage: slots are spread over 8 buffers (a binding caps at 2 GB) ---
// One genome buffer (the usual case up to ~90k slots): plain indexing, no switch or division,
// so the compiler can issue the weight loads of a loop together.
override ONE_GBUF: bool = false;

fn gw(slot: u32, w: u32) -> u32 {
  if (ONE_GBUF) { return g0[slot * GW + w]; }
  let b = slot / p.per_buf;
  let o = (slot - b * p.per_buf) * GW + w;
  switch b {
    case 0u: { return g0[o]; }
    case 1u: { return g1[o]; }
    case 2u: { return g2[o]; }
    case 3u: { return g3[o]; }
    case 4u: { return g4[o]; }
    case 5u: { return g5[o]; }
    case 6u: { return g6[o]; }
    default: { return g7[o]; }
  }
}

fn gw_set(slot: u32, w: u32, v: u32) {
  if (ONE_GBUF) { g0[slot * GW + w] = v; return; }
  let b = slot / p.per_buf;
  let o = (slot - b * p.per_buf) * GW + w;
  switch b {
    case 0u: { g0[o] = v; }
    case 1u: { g1[o] = v; }
    case 2u: { g2[o] = v; }
    case 3u: { g3[o] = v; }
    case 4u: { g4[o] = v; }
    case 5u: { g5[o] = v; }
    case 6u: { g6[o] = v; }
    default: { g7[o] = v; }
  }
}

fn gh(slot: u32, half: u32) -> f32 {
  let v = unpack2x16float(gw(slot, half >> 1u));
  return select(v.x, v.y, (half & 1u) == 1u);
}

// --- small helpers -------------------------------------------------------------
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rnd(v: u32) -> f32 { return f32(pcg(v) >> 8u) / 16777216.0; }
fn sigm(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

fn cidx(x: i32, y: i32) -> u32 {
  let r = i32(p.res);
  return u32(clamp(y, 0, r - 1)) * p.res + u32(clamp(x, 0, r - 1));
}
fn grid_of(pos: vec2f) -> vec2f { return (pos + vec2f(1.0)) / p.cell - vec2f(0.5); }

fn diff_of(c: u32) -> f32 { return p.diff[c / 4u][c % 4u]; }
fn decay_of(c: u32) -> f32 { return p.decay[c / 4u][c % 4u]; }

fn sample(g: vec2f, c: u32) -> f32 {
  let i = vec2i(floor(g));
  let f = g - floor(g);
  let a = field[cidx(i.x, i.y) * F + c];
  let b = field[cidx(i.x + 1, i.y) * F + c];
  let d = field[cidx(i.x, i.y + 1) * F + c];
  let e = field[cidx(i.x + 1, i.y + 1) * F + c];
  return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}

fn fx(v: f32) -> i32 { if (abs(v) > 16384.0) { atomicAdd(&stats[29], 1u); } return i32(round(v * FIX)); }

// Deposits/removals go to the nearest grid cell (one atomic per channel).
fn put(g: vec2f, c: u32, amount: f32) {
  let i = vec2i(round(g));
  atomicAdd(&delta[cidx(i.x, i.y) * F + c], fx(amount));
}

override WRITE_BILINEAR: bool = false;
fn flush_delta(g: vec2f, c: u32, v: i32) {
  if (v == 0) { return; }
  if (WRITE_BILINEAR) {
    let i = vec2i(floor(g));
    let f = g - floor(g);
    let fv = f32(v);
    let v00 = i32(round(fv * (1.0 - f.x) * (1.0 - f.y)));
    let v10 = i32(round(fv * f.x * (1.0 - f.y)));
    let v01 = i32(round(fv * (1.0 - f.x) * f.y));
    let v11 = v - v00 - v10 - v01;
    if (v00 != 0) { atomicAdd(&delta[cidx(i.x, i.y) * F + c], v00); }
    if (v10 != 0) { atomicAdd(&delta[cidx(i.x + 1, i.y) * F + c], v10); }
    if (v01 != 0) { atomicAdd(&delta[cidx(i.x, i.y + 1) * F + c], v01); }
    if (v11 != 0) { atomicAdd(&delta[cidx(i.x + 1, i.y + 1) * F + c], v11); }
    return;
  }
  let i = vec2i(round(g));
  atomicAdd(&delta[cidx(i.x, i.y) * F + c], v);
}
// --write-trail D (Physarum-style trails, Jones 2010): a cell's writes land D grid squares behind it along its
// velocity (D < 0: ahead), so a moving cell lays a line instead of a round cloud on its own square. A still cell
// writes on its own square. Off (0) = bit-identical.
override WRITE_TRAIL: f32 = 0.0;
fn flush_trail(g: vec2f, vel: vec2f, c: u32, v: i32) {
  if (v == 0) { return; }
  let sp = length(vel);
  var off = vec2f(0.0);
  if (sp > 1e-6) { off = -vel / sp * WRITE_TRAIL; }
  flush_delta(g + off, c, v);
}

fn pack(rgb: vec3f) -> u32 {
  let c = clamp(rgb, vec3f(0.0), vec3f(1.0)) * 255.0;
  return u32(c.x) | (u32(c.y) << 8u) | (u32(c.z) << 16u) | (255u << 24u);
}

// --- field ------------------------------------------------------------------------
@compute @workgroup_size(64)
fn field_step(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (id >= p.res * p.res) { return; }
  let x = i32(id % p.res);
  let y = i32(id / p.res);
  let wp = (vec2f(f32(x), f32(y)) + 0.5) * p.cell - vec2f(1.0);
  let n0 = cidx(x - 1, y) * F;
  let n1 = cidx(x + 1, y) * F;
  let n2 = cidx(x, y - 1) * F;
  let n3 = cidx(x, y + 1) * F;
  let base = id * F;
  for (var c = 0u; c < F; c++) {
    let v = field[base + c];
    let lap = field[n0 + c] + field[n1 + c] + field[n2 + c] + field[n3 + c] - 4.0 * v;
    var out = v + diff_of(c) * lap - decay_of(c) * v + f32(atomicLoad(&delta[base + c])) * INV_FIX;
    if (SUN_DECAY > 0.0 && c < SUN_CH) { out = v + diff_of(c) * lap - SUN_DECAY * v + f32(atomicLoad(&delta[base + c])) * INV_FIX; }
    if (MINERAL && SKY_SINK > 0.0 && c == MIN_CH && wp.y > 0.0) { out *= 1.0 - SKY_SINK; }
    field_next[base + c] = out;
  }
  // Sunlight: drifting Gaussian sources, each feeding one channel, logistic.
  for (var s = 0u; s < p.n_src; s++) {
    let src = p.src[s];
    let d = wp - src.xy;
    var g = exp(-dot(d, d) / (src.z * src.z));
    if (SUN_ELONG != 1.0) {
      let dv = p.src_dir[s / 2u];
      let u = select(dv.xy, dv.zw, (s & 1u) == 1u);
      let a = dot(d, u);
      let b = d.x * u.y - d.y * u.x;
      g = exp(-(a * a / (SUN_ELONG * SUN_ELONG) + b * b) / (src.z * src.z));
    }
    if (g < 0.01) { continue; }
    let c = p.src_ch[s / 4u][s % 4u];
    let v = field_next[base + c];
    field_next[base + c] = v + src.w * g * max(1.0 - v / p.sun_cap, 0.0);
  }
  if (SEASON_FLIP) { field_next[base + F - 1u] = select(0.0, 0.5, p.season > 0.0); }
  for (var c = 0u; c < F; c++) {
    field_next[base + c] = max(field_next[base + c], 0.0);
  }
  // Last tick's head count per grid cell, so absorption can be shared fairly.
  let cc = p.res * p.res * F + id;
  field_next[cc] = f32(atomicLoad(&delta[cc]));
}

// --- a random particle (initial seeding and continuous spawning) ------------------
fn random_particle(key: u32) -> Particle {
  var pt: Particle;
  pt.pos = vec2f(rnd(key ^ 0x1u), rnd(key ^ 0x2u)) * 1.96 - vec2f(0.98);
  pt.vel = vec2f(0.0);
  pt.energy = p.spawn_e;
  pt.age = 1u;
  pt.alive = 1u;
  pt.colour = 0xff808080u;
  return pt;
}

fn make_random(slot: u32, key: u32) {
  for (var w = 0u; w < GW; w++) { random_word(slot, key, w); }
  for (var j = 0u; j < NL * H; j++) { hidden[slot * NL * H + j] = 0.0; }
  for (var j = 0u; j < ACT; j++) { act[slot * ACT + j] = 0.0; }
  particles[slot] = random_particle(key);
  if (MINERAL) { act[nslot(slot)] = 2.0 * N_DIV; act[nslot(slot) + 1u] = 0.0; }
}

// Genome word w of a random particle (depends only on key and w, so any thread can write it).
fn random_word(slot: u32, key: u32, w: u32) {
  let wscale = p.init_w / sqrt(f32(NIN) * 0.5);
  {
    let k = pcg(key ^ (w * 0x9E3779B9u));
    var a = rnd(k) * 2.0 - 1.0;
    var b = rnd(k ^ 0x5bd1e995u) * 2.0 - 1.0;
    if (w < OFF_W2) {
      a *= wscale; b *= wscale;
    } else if (w < OFF_CHEM) {
      a *= p.init_w * 0.35; b *= p.init_w * 0.35;
    } else if (w < OFF_CHEM + 32u) {
      // energy value and push/pull per channel: uniform in [-1, 1]
      if ((SPAWN_PUSH != 1.0 || SPAWN_SPREAD != 0.0) && w >= OFF_CHEM + 16u) {
        let ks = SPAWN_PUSH * exp2(SPAWN_SPREAD * (rnd(key ^ 0x51ED2701u) * 2.0 - 1.0));
        a *= ks; b *= ks;
      }
      // Newborns can start attracted to the signal channels (push word, signal lanes),
      // so the first signals have someone to move; it is heritable from there.
      if (w >= OFF_CHEM + 16u && p.signals != 0u && p.signal_pull != 0.0) {
        let c0 = (w - OFF_CHEM - 16u) * 2u;
        if (c0 >= F - p.signals) { a = p.signal_pull + a * 0.25; }
        if (c0 + 1u >= F - p.signals) { b = p.signal_pull + b * 0.25; }
      }
    } else if (w < OFF_TRAIT) {
      // absorption rate logits, mostly low: a particle starts by tasting a few channels
      a = a * 2.5 - 1.5; b = b * 2.5 - 1.5;
    } else if (w == OFF_TRAIT) {
      a = a * 2.0;                       // sense range logit
      b = 4.0 + rnd(k ^ 77u) * f32(H - 4u);  // active hidden units, 4..H
    } else if (w == OFF_TRAIT + 1u) {
      a = rnd(k) * 2.0;                  // copy fidelity q (mutation scale 2^-q)
      b = rnd(k ^ 99u);                  // lineage hue
    } else if (w == OFF_TRAIT + 2u) {
      // evolved physics: damping and movement gain, as log2 multipliers (x phys)
    } else if (w == OFF_TRAIT + 3u) {
      b = 0.0;                           // x: cohesion (pull up the head-count gradient)
    } else if (w >= OFF_L2 && w < OFF_T2) {
      a *= p.init_w / sqrt(f32(H)); b *= p.init_w / sqrt(f32(H));   // deeper layers
    } else if (w == OFF_T2) {
      a = rnd(k ^ 31u) * f32(H);         // layer-2 units, 0..H
      b = rnd(k ^ 32u) * 1.5 - 1.0;      // layer-1 recurrence gate: clamp(1 + b, 0, 1)
      if (MLP_START) { a = 0.0; b = -1.2; }
    } else if (w == OFF_T2 + 1u) {
      a = rnd(k ^ 33u) * f32(H);         // layer-3 units, 0..H
      b = rnd(k ^ 34u) * 1.5 - 1.0;      // layer-2 recurrence gate
      if (MLP_START) { a = 0.0; b = -1.2; }
    } else if (w == OFF_T2 + 2u) {
      a = rnd(k ^ 35u) * 1.5 - 1.0;      // layer-3 recurrence gate
      b = rnd(k ^ 36u) * 4.0 - 2.0;      // ageing-rate logit (used with --age-rate)
      if (MLP_START) { a = -1.2; }
    } else if (w >= OFF_BITE) {
      // bite output row: bias starts at -1 +- 1.5, so a few cells bite from the start
      if (w - OFF_BITE == H / 2u) { a = -1.0 + a * 1.5; b = 0.0; }
      else { a *= p.init_w * 2.0; b *= p.init_w * 2.0; }
    } else if (w >= OFF_SENSE) {
      a = a * 2.0; b = b * 2.0;          // per-channel sense range logits, like the global one
    } else if (w >= OFF_ABS) {
      // absorb-gate output rows: wide enough that a random net opens and shuts channels
      // differently and with state (logit sd ~2 from the hidden units); the bias starts
      // at 1.5 +- 1.5 so most channels start mostly open.
      if ((w - OFF_ABS) % L2W == H / 2u) { a = 1.5 + a * 1.5; b = 0.0; }
      else { a *= p.init_w * 2.0; b *= p.init_w * 2.0; }
    } else {
      a = 0.0; b = 0.0;
    }
    gw_set(slot, w, pack2x16float(vec2f(a, b)));
  }
}

@compute @workgroup_size(64)
fn seed_pass(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.init_n || i >= p.n) { return; }
  make_random(i, pcg(i * 0x27D4EB2Fu ^ p.seed * 0x85EBCA6Bu));
}

// One 64-thread workgroup per spawn attempt; the threads share the genome writes.
var<workgroup> s_alive: u32;
@compute @workgroup_size(64)
fn spawn(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) l: u32) {
  let j = wid.x;
  if (j >= p.spawn_n) { return; }
  // Distinct slots within a tick: base + j * stride, stride * spawn_n < n.
  let stride = max(p.n / max(p.spawn_n, 1u), 1u);
  var slot = (pcg(p.tick ^ p.seed * 0x9E3779B9u) + j * stride) % p.n;
  if (SPAWN_RESERVE > 0u) {
    let r = min(SPAWN_RESERVE, p.n);
    slot = p.n - r + (pcg(p.tick ^ p.seed * 0x9E3779B9u) + j * max(r / max(p.spawn_n, 1u), 1u)) % r;
  }
  if (l == 0u) { s_alive = particles[slot].alive; }
  if (workgroupUniformLoad(&s_alive) != 0u && !SPAWN_REPLACE) { return; }
  let key = pcg(p.tick * 0x85EBCA6Bu ^ j * 0xC2B2AE35u ^ p.seed);
  for (var w = l; w < GW; w += 64u) { random_word(slot, key, w); }
  for (var k = l; k < NL * H; k += 64u) { hidden[slot * NL * H + k] = 0.0; }
  for (var k = l; k < ACT; k += 64u) { act[slot * ACT + k] = 0.0; }
  if (l == 0u) {
    particles[slot] = random_particle(key);
    if (CONSERVE) {
      // A spawned cell's energy comes out of the field where it appears (up to half of what is there).
      let gs = vec2i(round(grid_of(particles[slot].pos)));
      let cs = cidx(gs.x, gs.y);
      let nf = F - p.signals;
      var have = 0.0;
      for (var cc = 0u; cc < nf; cc++) { have += max(field[cs * F + cc], 0.0); }
      let e0 = min(p.spawn_e, 0.5 * have);
      particles[slot].energy = e0;
      if (have > 1e-9) {
        for (var cc = 0u; cc < nf; cc++) {
          atomicAdd(&delta[cs * F + cc], fx(-e0 * max(field[cs * F + cc], 0.0) / have));
        }
      }
    }
    if (MINERAL) { act[nslot(slot)] = 2.0 * N_DIV; act[nslot(slot) + 1u] = 0.0; }
    atomicAdd(&stats[3], 1u);
  }
}

fn cat_mult(g: vec2f, c: u32) -> f32 {
  if (CATALYST == 0.0 || p.signals == 0u || c >= F - p.signals) { return 1.0; }
  let e = max(sample(g, F - p.signals + c % p.signals), 0.0);
  return 1.0 + CATALYST * e / (e + CAT_HALF);
}

// --- demand (--crowd-share 2 only): what every cell wants from each channel where it is ---
// Runs before `agents` each tick, with the same position, rates and gates, so the absorbing
// cells all see this tick's full demand (a one-tick lag let a crowd moving into fresh field
// overdraw it many times, and the zero clamp turned that into free energy).
fn kin_tag(i: u32) -> vec2f {
  let h = unpack2x16float(gw(i, OFF_TRAIT + 1u)).y * 6.2831853;
  return vec2f(cos(h), sin(h));
}

@compute @workgroup_size(32)
fn demand(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) l: u32) {
  let i = wid.y * 65535u + wid.x;
  if (i >= p.n) { return; }
  if (particles[i].alive == 0u) { return; }
  let pt = particles[i];
  let c = l;
  let g = grid_of(pt.pos);
  let gi = vec2i(round(g));
  let ci = cidx(gi.x, gi.y);
  let val = sample(g, c);
  let av = unpack2x16float(gw(i, OFF_CHEM + 32u + c / 2u));
  let rate = p.rate_min + (1.0 - p.rate_min) * sigm(select(av.x, av.y, (c & 1u) == 1u));
  var take = min(rate * p.absorb_max * val * cat_mult(g, c) * sun_tax(i, c), val * 0.25);
  if (c >= F - p.signals) { take = 0.0; }
  if (p.absorb_ctl != 0.0) { take *= act[i * ACT + 36u + c] * gate_scale(i); }
  if (FIELD_COMPETE && take > 1e-6) {
    take = min(take, field[ci * F + c] * 0.25);
    // Summed in units of max(have, 1) so a rich square can't overflow the i32 fixed-point sum (it wrapped negative,
    // the share-out check passed, and every cell took a quarter of the square: energy from nothing). Identical when have <= 1.
    atomicAdd(&delta[p.res * p.res * (F + 1u) + ci * F + c], fx(take / max(field[ci * F + c], 1.0)));
  }
  // Merging: would-be receivers bid for their square too (after the donor keys).
  // The bid chance is heritable: MERGE_P * sigm(4 w - 2), w = genome half OFF_TRAIT+3 .y (0 at
  // birth of the random founders, so 12% of MERGE_P), so selection decides whether engulfing pays.
  var mw = 0.0;
  if (MERGE && c == 0u) { mw = sigm(4.0 * unpack2x16float(gw(i, OFF_TRAIT + 3u)).y - 2.0); atomicAdd(&stats[18], u32(mw * 1000.0)); }
  if (MERGE && c == 0u && pt.age > 0u && (hgt_role(i) & 1u) == 1u && rnd(pcg(hgt_role(i) ^ 0x7f4a7c15u)) < MERGE_P * mw) {
    atomicMax(&jobs[HGT_DON + p.res * p.res + ci], ((pcg(hgt_role(i) ^ 0x2545f491u) >> 22u) << 22u) | (i + 1u));
  }
  // Gene swap: the would-be donors of this tick each bid for their square (highest hash wins).
  if ((HGT || MERGE) && c == 0u && pt.age > 0u && (hgt_role(i) & 1u) == 0u) {
    atomicMax(&jobs[HGT_DON + ci], ((pcg(hgt_role(i)) >> 22u) << 22u) | (i + 1u));
  }
  if (KIN_SHARE > 0.0 && c == 0u) {
    let sb = share_slot(i, ci);
    let r = share_rate(i);
    if (SHARE_EVO && !MERGE) { atomicAdd(&stats[18], u32(r / KIN_SHARE * 1000.0)); }
    atomicAdd(&delta[sb], fx(r * max(pt.energy, 0.0)));
    if (MINERAL) { atomicAdd(&delta[sb + 1u], fx(r * max(act[nslot(i)], 0.0))); }
    atomicAdd(&delta[sb + 2u], fx(select(1.0, r, SHARE_PIPE)));
  }
  // Predation: the energy held in each square, and how hard its cells bite.
  if (PREDATION && c == 0u) {
    atomicAdd(&delta[PRED_OFF + ci], fx(max(pt.energy, 0.0)));
    let bite = act[i * ACT + 68u] * BITE_MAX;
    if (bite > 1e-7) { atomicAdd(&delta[PRED_OFF + p.res * p.res + ci], fx(bite)); }
    if (KIN_PRED) {
      let cells = p.res * p.res;
      let u = kin_tag(i);
      let e0 = max(pt.energy, 0.0);
      if (bite > 1e-7) {
        atomicAdd(&delta[PRED_OFF + 2u * cells + ci], fx(bite * u.x));
        atomicAdd(&delta[PRED_OFF + 3u * cells + ci], fx(bite * u.y));
      }
      atomicAdd(&delta[PRED_OFF + 4u * cells + ci], fx(e0 * u.x));
      atomicAdd(&delta[PRED_OFF + 5u * cells + ci], fx(e0 * u.y));
    }
  }
}

// --- agents: absorb, move, think, write, live or die ----------------------------
// One 32-lane workgroup per particle: lane c senses, tastes and writes channel c,
// and computes hidden unit c and output c of the net.
var<workgroup> s_flag: u32;
var<workgroup> s_red: array<vec4f, 32>;
var<workgroup> s_x: array<f32, L1>;
var<workgroup> s_h: array<f32, H>;
var<workgroup> s_r: array<f32, H>;
var<workgroup> s_n2: u32;
var<workgroup> s_n3: u32;
var<workgroup> s_nut: f32;

// One deeper layer: lane c computes unit c from the layer below (s_h) and the layer's
// own previous state (gated). Leaves the layer's output in s_h.
// Ageing (--age-rate): every net weight of a cell has decayed by exp(-rate * age). Scaling all
// of a layer's weights (and bias) scales its sum, so this is one multiply per unit.
var<private> g_dk: f32 = 1.0;
// --fade-once 1: the ageing fade scales the net's outputs once instead of every layer (compounding g^3 left
// old brains near zero, so outputs were their biases: habits). Hidden layers run at full strength.
override FADE_ONCE: bool = false;
// --gate-budget B: limited intake capacity. If a cell's 32 absorb gates add up to more than B, all are scaled down
// so they sum to B: a cell can run only so many channels at full rate, so which ones to open depends on what is
// plentiful where it is. That gives reacting to place a payoff (a fixed diet is optimal without it). 0 = off.
override GATE_BUDGET: f32 = 0.0;
override GATE_AFTER: bool = false;
// --gate-softmax G: absorb gates compete through a softmax (with a 0-logit "shut" option), scaled by G and
// capped at 1 per channel (symmetric with the aim unit vector). 0 = off (independent sigmoids).
override GATE_SOFTMAX: f32 = 0.0;
// --rec-scale R: scales every layer's recurrence gate (0 = pure feedforward MLP, 1 = default/unchanged).
override REC_SCALE: f32 = 1.0;
// --mlp-start 1: random cells spawn as a 1-layer feedforward basic MLP (n2=0, n3=0, g1=g2=g3=0),
// and can add recurrence and deeper layers later by mutation (Fraser: "can add recurrence/layers/params, otherwise a basic MLP").
override MLP_START: bool = false;
// --sun-decay K: separate decay rate for sun channels (c < SUN_CH) so abandoned sun patches empty cleanly
// for sensory switching while cell-emitted channels (c >= SUN_CH) can use slower decay to build persistent domains. 0 = off.
override SUN_DECAY: f32 = 0.0;
// --waste-mode 2 (WASTE_NONSELF): sharp single-channel aim (like --aim-hard 1) restricted to channels the cell
// CANNOT eat (evc <= 0). Prevents self-recycling monoliths while keeping bold, concentrated single-channel domains
// for obligate multi-species symbiosis and membranes.
override WASTE_NONSELF: bool = false;
// --res-layers 1: deeper layers act as residual refinements (s_h[u] = clamp(s_h[u] + 0.5 * hv, -1, 1)),
// so mutating n2/n3 from 0 -> 1+ smoothly refines an evolved L0 policy instead of zeroing out untouched units.
override RES_LAYERS: bool = false;
// --aim-signed 1: sharp dual-channel signed write (deposit 0.5*amt into top aim channel, dig 0.5*amt from lowest
// aim channel, feeding signed wdep into --recoil) so cells actively carve dark moats/basins and seesaw in them.
override AIM_SIGNED: bool = false;
// --field-force-val 1: scale FIELD_FORCE by relative gradient * local value presence so empty noise channels don't jitter.
override FF_VAL: bool = false;
// --div-free 1: race-free compacted free list for division child slots (reclaims every dead slot immediately even at 99.9% cap).
override DIV_FREE: bool = false;
override FREE_OFF: u32 = 0u;
// --poison-leak L (>0): minimum passive exposure to cell-emitted poison/heat channels (evc < 0, c >= SUN_CH) even
// when the NN closes its absorb gate, so organisms emitting heat genuinely burn/repel non-immune competitors and carve
// sharp dark moats while NN softmax gates still freely choose which food channels (evc > 0) and sun channels to eat.
override POISON_LEAK: f32 = 0.0;
fn gate_scale(i: u32) -> f32 {
  if (GATE_BUDGET <= 0.0) { return 1.0; }
  var s = 0.0;
  for (var k = 0u; k < F; k++) { s += act[i * ACT + 36u + k]; }
  return min(1.0, GATE_BUDGET / max(s, 1e-6));
}
fn g_hid() -> f32 { return select(g_dk, 1.0, FADE_ONCE); }

fn deep_layer(i: u32, c: u32, off: u32, n: u32, gate: f32, hbase: u32) {
  for (var t = 0u; t < HU; t++) { let u = c + 32u * t; s_r[u] = hidden[hbase + u] * gate; }
  workgroupBarrier();
  var hv: array<f32, HU>;
  if (COOP) {
    for (var t = 0u; t < HU; t++) { hv[t] = 0.0; }
    for (var u = 0u; u < n; u++) {
      let row = off + u * L2RW;
      var s = 0.0;
      for (var k = c; k < H; k += 32u) {
        let a = unpack2x16float(gw(i, row + k));
        if (k < H / 2u) { s += a.x * s_h[2u * k] + a.y * s_h[2u * k + 1u]; }
        else { let kk = k - H / 2u; s += a.x * s_r[2u * kk] + a.y * s_r[2u * kk + 1u]; }
      }
      s = lane_sum(s) + unpack2x16float(gw(i, row + H)).x;
      if (c == u % 32u) { hv[u / 32u] = tanh(s * g_hid()); }
    }
    for (var t = 0u; t < HU; t++) { hidden[hbase + c + 32u * t] = hv[t]; }
    workgroupBarrier();
    for (var t = 0u; t < HU; t++) {
      let u = c + 32u * t;
      if (RES_LAYERS) { s_h[u] = clamp(s_h[u] + 0.5 * hv[t], -1.0, 1.0); } else { s_h[u] = hv[t]; }
    }
    workgroupBarrier();
    return;
  }
  for (var t = 0u; t < HU; t++) {
    let u = c + 32u * t;
    hv[t] = 0.0;
    if (u < n) {
      let row = off + u * L2RW;
      var s = unpack2x16float(gw(i, row + H)).x;
      for (var k = 0u; k < H / 2u; k++) {
        let a = unpack2x16float(gw(i, row + k));
        let b = unpack2x16float(gw(i, row + H / 2u + k));
        s += a.x * s_h[2u * k] + a.y * s_h[2u * k + 1u] + b.x * s_r[2u * k] + b.y * s_r[2u * k + 1u];
      }
      hv[t] = tanh(s * g_hid());
    }
    hidden[hbase + u] = hv[t];
  }
  workgroupBarrier();
  for (var t = 0u; t < HU; t++) {
    let u = c + 32u * t;
    if (RES_LAYERS) { s_h[u] = clamp(s_h[u] + 0.5 * hv[t], -1.0, 1.0); } else { s_h[u] = hv[t]; }
  }
  workgroupBarrier();
}
var<workgroup> s_o: array<f32, 36>;

fn out_unit(i: u32, q: u32) -> f32 { return out_row(i, OFF_W2 + q * L2W); }

// --coop: one output row, read by all lanes together; every lane gets the result. Call in uniform control flow.
fn coop_row(i: u32, l: u32, row: u32) -> f32 {
  var s = 0.0;
  for (var k = l; k < H / 2u; k += 32u) {
    let wv = unpack2x16float(gw(i, row + k));
    s += wv.x * s_h[2u * k] + wv.y * s_h[2u * k + 1u];
  }
  return (lane_sum(s) + unpack2x16float(gw(i, row + H / 2u)).x) * g_dk;
}

fn out_row(i: u32, row: u32) -> f32 {
  var s = 0.0;
  for (var k = 0u; k < H / 2u; k++) {
    let wv = unpack2x16float(gw(i, row + k));
    s += wv.x * s_h[2u * k] + wv.y * s_h[2u * k + 1u];
  }
  return (s + unpack2x16float(gw(i, row + H / 2u)).x) * g_dk;
}

@compute @workgroup_size(32)
fn agents(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) l: u32) {
  let i = wid.y * 65535u + wid.x;
  if (l == 0u) {
    var a = 0u;
    if (i < p.n) { a = particles[i].alive; }
    s_flag = a;
  }
  if (workgroupUniformLoad(&s_flag) == 0u) { return; }
  var pt = particles[i];
  let c = l;

  let g = grid_of(pt.pos);
  // This lane's field deposits/removals all go to one address (own square, channel c): sum them
  // here and add once at the end (integer sums, so the result is the same as separate atomics).
  var dacc = 0i;
  var wacc = 0i;   // --write-trail: this lane's writes, deposited behind the cell instead of on its square
  let tr0 = unpack2x16float(gw(i, OFF_TRAIT));
  let tr1 = unpack2x16float(gw(i, OFF_TRAIT + 1u));
  let range = 0.5 + sigm(tr0.x) * p.range_max;
  let h_act = u32(clamp(tr0.y, 1.0, f32(H)));
  // Brain v2: deeper layers, only with --brain-layers > 1. Their unit counts and every
  // layer's recurrence gate are inherited and mutate.
  let t2a = unpack2x16float(gw(i, OFF_T2));
  let t2b = unpack2x16float(gw(i, OFF_T2 + 1u));
  let t2c = unpack2x16float(gw(i, OFF_T2 + 2u));
  var m2 = 0u;
  var m3 = 0u;
  if (p.max_layers >= 2u) { m2 = u32(clamp(t2a.x, 0.0, f32(H))); }
  if (p.max_layers >= 3u && m2 > 0u) { m3 = u32(clamp(t2b.x, 0.0, f32(H))); }
  // the layers contain barriers: make the counts provably uniform across the workgroup
  if (l == 0u) { s_n2 = m2; s_n3 = m3; }
  let n2 = workgroupUniformLoad(&s_n2);
  let n3 = workgroupUniformLoad(&s_n3);
  // recurrence gates; a zero genome gives 1, i.e. the v1 brain
  var g1 = 1.0;
  if (p.max_layers >= 2u) { g1 = clamp(1.0 + t2a.y, 0.0, 1.0); }
  var g2 = clamp(1.0 + t2b.y, 0.0, 1.0);
  var g3 = clamp(1.0 + t2c.x, 0.0, 1.0);
  if (REC_SCALE != 1.0) { g1 *= REC_SCALE; g2 *= REC_SCALE; g3 *= REC_SCALE; }
  let units = h_act + n2 + n3;
  // Evolved ageing: rate = age_rate * sigm(logit) per tick; the net fades as exp(-rate * age).
  if (p.age_rate > 0.0) { g_dk = exp(-p.age_rate * sigm(t2c.y) * f32(pt.age)); }

  // Sense channel c: value here, gradient at the evolved range (one per channel with --sense-ch).
  // Sense channel c: value here, gradient at the evolved range.
  let val = sample(g, c);
  var gx = sample(g + vec2f(range, 0.0), c) - sample(g - vec2f(range, 0.0), c);
  var gy = sample(g + vec2f(0.0, range), c) - sample(g - vec2f(0.0, range), c);
  // Relative gradient, with per-tick sensing noise (so one cell alone reads it badly).
  let nk = i * 7919u + c * 104729u + p.tick * 2654435u + p.seed;
  let nzs = vec2f(rnd(nk) + rnd(nk + 1u) - 1.0, rnd(nk + 2u) + rnd(nk + 3u) - 1.0);
  var rgd = vec2f(gx, gy) / (2.0 * range) / (val + p.floor) + nzs * p.sense_noise * 2.45;
  var rr = range;
  // --sense-ch: each channel at its own evolved range. (Overwrites the shared-range values, so
  // runs without it compile to exactly the old arithmetic.)
  if (SENSE_CH) {
    let sw = unpack2x16float(gw(i, OFF_SENSE + c / 2u));
    rr = 0.5 + sigm(select(sw.x, sw.y, (c & 1u) == 1u)) * p.range_max;
    gx = sample(g + vec2f(rr, 0.0), c) - sample(g - vec2f(rr, 0.0), c);
    gy = sample(g + vec2f(0.0, rr), c) - sample(g - vec2f(0.0, rr), c);
    rgd = vec2f(gx, gy) / (2.0 * rr) / (val + p.floor) + nzs * p.sense_noise * 2.45;
  }

  // Particles in the same grid cell split what is there.
  let gi = vec2i(round(g));
  let ci = cidx(gi.x, gi.y);
  var crowd = 1.0;
  if (p.crowd_share == 1u) { crowd = max(field[p.res * p.res * F + ci], 1.0); }
  if (l == 0u) { atomicAdd(&delta[p.res * p.res * F + ci], 1); }

  // Chemistry for channel c: heritable rate, energy value and push/pull.
  let ev = unpack2x16float(gw(i, OFF_CHEM + c / 2u));
  let pv = unpack2x16float(gw(i, OFF_CHEM + 16u + c / 2u));
  let av = unpack2x16float(gw(i, OFF_CHEM + 32u + c / 2u));
  let odd = (c & 1u) == 1u;
  let rate = p.rate_min + (1.0 - p.rate_min) * sigm(select(av.x, av.y, odd));
  // Trade-off: energy values are made zero-mean and unit-length across channels, so
  // eating one channel well means being poisoned a little by the others.
  var evc = clamp(select(ev.x, ev.y, odd), -1.0, 1.0);
  if (p.ev_norm != 0u) {
    s_red[l] = vec4f(evc, evc * evc, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    let mean = s_red[0].x / f32(F);
    let nrm = sqrt(max(s_red[0].y - f32(F) * mean * mean, 1e-6));
    evc = (evc - mean) / nrm;
    workgroupBarrier();
  }
  if (DIET_K > 0u) {
    let food_c = c < F - p.signals;
    s_red[l] = vec4f(select(-1e9, evc, food_c), 0.0, 0.0, 0.0);
    workgroupBarrier();
    var above = 0u;
    for (var k = 0u; k < F; k++) {
      let o = s_red[k].x;
      if (o > evc || (o == evc && k < c)) { above += 1u; }
    }
    workgroupBarrier();
    if (food_c && above >= DIET_K && evc > 0.0) { evc = 0.0; }
  }
  var focus_mult = 1.0;
  if (FOCUS > 0.0) {
    let ep = select(max(evc, 0.0), 0.0, c >= F - p.signals);
    s_red[l] = vec4f(ep * ep, ep * ep * ep * ep, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    let pr = s_red[0].x * s_red[0].x / max(s_red[0].y, 1e-12);
    var kf = FOCUS;
    if (FOCUS_RAMP > 0.0) { kf *= min(f32(p.tick) / FOCUS_RAMP, 1.0); }
    focus_mult = pow(max(pr, 1.0) / FOCUS_REF, -kf);
    // A bonus above 1 would make energy from recycled food (waste, corpses): only sunlight-fed
    // channels may be digested better than normal, and only when --focus-ref > 1.
    if (c >= SUN_CH) { focus_mult = min(focus_mult, 1.0); }
    workgroupBarrier();
  }
  // Poisons can be potent (harm > the energy it took to write them); food cannot.
  if (SEASON_FLIP && (c == 1u || c == 3u)) { evc *= p.season; }
  if (evc < 0.0) { evc *= p.poison_gain; }
  // Signal channels (the last p.signals): sensed and pushed by, never eaten.
  let sig = c >= F - p.signals;
  var take = min(rate * p.absorb_max * val * cat_mult(g, c) * sun_tax(i, c), val * 0.25 / crowd);
  if (sig) { take = 0.0; }
  if (SEASON_FLIP && c == F - 1u) { take = 0.0; }   // the season cue is seen, never eaten
  // Absorb gate: the net's last decision on how much of channel c to take in (0..1).
  // Push comes from absorbing, so it is gated too: the net steers by what it eats.
  let take0 = take;   // before the gate (for --steer-probe)
  var ag = 1.0;
  if (p.absorb_ctl != 0.0) {
    ag = act[i * ACT + 36u + c] * gate_scale(i);
    if (POISON_LEAK > 0.0 && evc < 0.0 && c >= SUN_CH) { ag = max(ag, POISON_LEAK); }
    take *= ag;
  }
  // Field-only competition (--crowd-share 2): no head count. The `demand` pass has already
  // added up what every cell here wants from this channel this tick, so each gets its share of
  // at most half of what the grid cell holds: cells compete only through the field.
  // --absorb-r R: a cell takes from a disc of radius R squares around it (rate on the disc's mean value),
  // shared with the cells on its own square, and the take is removed from each square in proportion to what it
  // holds, so a cell carves a hole R squares wide instead of a one-square dent.
  var ksum = 0.0;
  if (ABSORB_R > 0 && take > 1e-6) {
    var npts = 0.0;
    for (var dy = -ABSORB_R; dy <= ABSORB_R; dy++) {
      for (var dx = -ABSORB_R; dx <= ABSORB_R; dx++) {
        if (dx * dx + dy * dy > ABSORB_R * ABSORB_R + ABSORB_R) { continue; }
        ksum += max(field[cidx(gi.x + dx, gi.y + dy) * F + c], 0.0);
        npts += 1.0;
      }
    }
    // Cap by the head count over the whole disc: neighbours' discs overlap, and capping by the own square's count
    // let them take more than the squares held (negative field: energy from nothing under --conserve).
    var hsum = 0.0;
    for (var dy = -ABSORB_R; dy <= ABSORB_R; dy++) {
      for (var dx = -ABSORB_R; dx <= ABSORB_R; dx++) {
        if (dx * dx + dy * dy > ABSORB_R * ABSORB_R + ABSORB_R) { continue; }
        hsum += field[p.res * p.res * F + cidx(gi.x + dx, gi.y + dy)];
      }
    }
    let kmean = ksum / npts;
    take = min(take / max(val, 1e-9) * kmean, ksum * 0.25 / max(hsum, 1.0));
    // --gate-after 1: the gate scales what the cap allows, instead of the request (when the crowding cap binds, a
    // gated request was capped anyway, so the gate changed nothing and could not be selected).
    if (GATE_AFTER) { take = min(take0 / max(val, 1e-9) * kmean, ksum * 0.25 / max(hsum, 1.0)) * ag; }
  }
  if (FIELD_COMPETE && take > 1e-6 && ABSORB_R == 0) {
    let have = field[ci * F + c];
    take = min(take, have * 0.25);
    let dem = f32(atomicLoad(&delta[p.res * p.res * (F + 1u) + ci * F + c])) * INV_FIX * max(have, 1.0);
    take *= min(1.0, have * 0.5 / max(dem, 1e-9));
  }
  var de = 0.0;
  if (take > 1e-6) {
    if (ABSORB_R > 0 && ksum > 1e-9) {
      for (var dy = -ABSORB_R; dy <= ABSORB_R; dy++) {
        for (var dx = -ABSORB_R; dx <= ABSORB_R; dx++) {
          if (dx * dx + dy * dy > ABSORB_R * ABSORB_R + ABSORB_R) { continue; }
          let q = cidx(gi.x + dx, gi.y + dy);
          let fv = max(field[q * F + c], 0.0);
          if (fv > 0.0) { atomicAdd(&delta[q * F + c], fx(-take * fv / ksum)); }
        }
      }
    } else {
      dacc += fx(-take);
    }
    de = evc * take * p.absorb_eff;
    if (de > 0.0) { de *= focus_mult; }
    if (MINERAL && c == MIN_CH) { de = 0.0; }
    // --satiety H: a full cell gets less from food (poison still hurts in full); the food it takes
    // is used up either way, so eating while full wastes what hungry neighbours could have had.
    if (SATIETY > 0.0 && de > 0.0) {
      let fr = max(pt.energy, 0.0) / (SATIETY * p.div_min);
      de /= 1.0 + fr * fr;
    }
  }
  var nut_in = 0.0;
  if (MINERAL) {
    workgroupBarrier();
    if (c == MIN_CH) { s_nut = select(0.0, take, take > 1e-6); }
    workgroupBarrier();
    nut_in = s_nut;
    workgroupBarrier();
  }
  var nut_sh = 0.0;
  var e_sh = 0.0;
  if (KIN_SHARE > 0.0) {
    let sb = share_slot(i, ci);
    let r = share_rate(i);
    // pool scheme: split evenly by head count; pipe scheme: by openness, scaled by own openness
    let wsum = f32(atomicLoad(&delta[sb + 2u])) * INV_FIX;
    let cnt = select(max(wsum, 1.0), max(wsum, 1e-6) / r, SHARE_PIPE && r > 1e-6);
    e_sh = f32(atomicLoad(&delta[sb])) * INV_FIX / cnt - r * max(pt.energy, 0.0);
    if (MINERAL) { nut_sh = f32(atomicLoad(&delta[sb + 1u])) * INV_FIX / cnt - r * max(act[nslot(i)], 0.0); }
  }
  // push_mode 1: the push scales with what is there to absorb (absolute gradient), so
  // rich field moves a cell hard and an empty one barely at all.
  var pg = rgd;
  if (p.push_mode != 0u) { pg = vec2f(gx, gy) / (2.0 * rr) / p.floor + nzs * p.sense_noise * 2.45; }
  var push = ag * select(pv.x, pv.y, odd) * rate * clamp(pg * p.push_scale * select(1.0, 0.05, p.push_mode != 0u), vec2f(-1.0), vec2f(1.0));
  if (PUSH_ABSORB) {
    // Chemistry push from absorption: the more of channel c a cell takes in, the harder it is
    // pushed (pv > 0) up that channel's gradient or pulled (pv < 0) down it.
    let gl = length(vec2f(gx, gy));
    var dir = vec2f(0.0);
    if (gl > 1e-12) { dir = vec2f(gx, gy) / gl; }
    push = select(pv.x, pv.y, odd) * dir * tanh(take * p.push_scale * 5.0);
    // --push-grad S: the push also scales with how steep the gradient is (relative to the value here), so a
    // near-flat field (noise, a cell's own deposits) no longer gives a full-strength push in a random direction.
    if (PUSH_GRAD > 0.0) { push *= tanh(gl / (2.0 * rr) / (val + p.floor) * PUSH_GRAD); }
  }
  if (FIELD_FORCE != 0.0) {
    let fl = length(vec2f(gx, gy));
    if (fl > 1e-12) {
      if (FF_VAL) {
        let fm = tanh(fl / (2.0 * rr) / (val + p.floor) * 2.0) * tanh(max(val, 0.0) / (p.floor * 2.0));
        push += FIELD_FORCE * select(pv.x, pv.y, odd) * (vec2f(gx, gy) / fl) * fm;
      } else {
        push += FIELD_FORCE * select(pv.x, pv.y, odd) * (vec2f(gx, gy) / fl) * tanh(fl / (2.0 * rr) * p.push_scale);
      }
    }
  }
  // w: food from the first half minus food from the second (only with --balance)
  var dw = 0.0;
  if (BALANCE > 0.0 && de > 0.0) { dw = select(de, -de, c >= F / 2u); }
  s_red[l] = vec4f(push, de, dw);
  workgroupBarrier();
  for (var s = 16u; s > 0u; s = s >> 1u) {
    if (l < s) { s_red[l] += s_red[l + s]; }
    workgroupBarrier();
  }
  let tot = s_red[0];
  // --conserve: what a cell took from the field but did not turn into its own energy (and any energy a
  // poison cost it) is not destroyed: it goes back into the field as waste, along the aim (below).
  var cons_loss = 0.0;
  if (CONSERVE) {
    workgroupBarrier();
    s_red[l] = vec4f(select(0.0, take, take > 1e-6 && !(MINERAL && c == MIN_CH)), 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    cons_loss = max(s_red[0].x - tot.z, 0.0);
    workgroupBarrier();
  }
  var srcv = vec2f(0.0);
  if (SOURCES) {
    workgroupBarrier();
    let pos = max(de, 0.0);
    s_red[l] = vec4f(select(0.0, pos, c < SUN_CH), select(pos, 0.0, c < SUN_CH), 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    srcv = s_red[0].xy;
    workgroupBarrier();
  }
  if (STEER_PROBE) {
    var pf = select(pv.x, pv.y, odd) * rate * clamp(pg * p.push_scale * select(1.0, 0.05, p.push_mode != 0u), vec2f(-1.0), vec2f(1.0));
    if (PUSH_ABSORB) {
      let gl = length(vec2f(gx, gy));
      var dir = vec2f(0.0);
      if (gl > 1e-12) { dir = vec2f(gx, gy) / gl; }
      pf = select(pv.x, pv.y, odd) * dir * tanh(take0 * p.push_scale * 5.0);
    }
    let ang = rnd(i * 7717u + p.tick * 31u + p.seed * 13u) * 6.2831853;
    let u = vec2f(cos(ang), sin(ang));
    workgroupBarrier();
    s_red[l] = vec4f(max(dot(pf, u), 0.0), 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    let best = min(s_red[0].x, 1.0);
    workgroupBarrier();
    if (l == 0u) {
      atomicAdd(&stats[14], u32(min(length(tot.xy), 1.0) * 1000.0));
      atomicAdd(&stats[15], u32(best * 1000.0));
    }
  }
  var acc = tot.xy;
  var gain = tot.z;
  var bal_lost = 0.0;
  if (BALANCE > 0.0) {
    let lost = BALANCE * abs(tot.w);
    bal_lost = lost;
    gain -= lost;
    if (l == 0u) { atomicAdd(&stats[25], u32(clamp(lost, 0.0, 1.0) * 100000.0)); }
  }
  var e = pt.energy + gain + e_sh;
  var prey = 0.0;
  var bitten = 0.0;
  if (PREDATION) {
    // Biters here share up to half of the square's energy (by how hard each bites); every cell
    // here, biters included, loses the same fraction of what it held.
    let pool = f32(atomicLoad(&delta[PRED_OFF + ci])) * INV_FIX;
    let bt = f32(atomicLoad(&delta[PRED_OFF + p.res * p.res + ci])) * INV_FIX;
    if (KIN_PRED) {
      // Only strangers can be eaten: the pool is the square's energy weighted by unlikeness to
      // the biters, and each cell loses in proportion to its own unlikeness.
      let cells = p.res * p.res;
      if (bt > 1e-6) {
        let m = vec2f(f32(atomicLoad(&delta[PRED_OFF + 2u * cells + ci])), f32(atomicLoad(&delta[PRED_OFF + 3u * cells + ci]))) * INV_FIX / bt;
        let eu = vec2f(f32(atomicLoad(&delta[PRED_OFF + 4u * cells + ci])), f32(atomicLoad(&delta[PRED_OFF + 5u * cells + ci]))) * INV_FIX;
        let pk = max(0.5 * (pool - dot(eu, m)), 0.0);
        let vi = clamp(0.5 * (1.0 - dot(kin_tag(i), m)), 0.0, 1.0);
        if (pk > 1e-5) {
          let eaten = min(bt, pk * 0.5);
          let lost = max(pt.energy, 0.0) * vi * eaten / pk;
          let got = act[i * ACT + 68u] * BITE_MAX / bt * eaten * BITE_EFF;
          e += got - lost;
          prey = got;
          bitten = lost;
          if (l == 0u) { atomicAdd(&stats[13], u32(got * 100000.0)); }
        }
      }
      e -= act[i * ACT + 68u] * BITE_MAX * KIN_BITE_COST;
    } else if (pool > 1e-6 && bt > 1e-6) {
      let eaten = min(bt, pool * 0.5);
      let lost = max(pt.energy, 0.0) * eaten / pool;
      let got = act[i * ACT + 68u] * BITE_MAX / bt * eaten * BITE_EFF;
      e += got - lost;
      prey = got;
      bitten = lost;
      if (l == 0u) { atomicAdd(&stats[13], u32(got * 100000.0)); }
    }
  }
  if (SOURCES && l == 0u) {
    let sb = p.n * ACT + i * 4u;
    act[sb] = mix(act[sb], srcv.x, 0.01);
    act[sb + 1u] = mix(act[sb + 1u], srcv.y, 0.01);
    act[sb + 2u] = mix(act[sb + 2u], prey, 0.01);
    act[sb + 3u] = mix(act[sb + 3u], bitten, 0.01);
  }

  // Colour mode 2: colour = chemistry (diet and push response), via fixed random
  // projections, so particles that behave alike look alike.
  var chemc = vec3f(0.5);
  if (p.colour_mode >= 2u) {
    workgroupBarrier();
    let sg = vec3f(f32(pcg(c * 0x9E3779B1u + 1u) & 1u), f32(pcg(c * 0x85EBCA77u + 2u) & 1u), f32(pcg(c * 0xC2B2AE3Du + 3u) & 1u)) * 2.0 - 1.0;
    let pvc = select(pv.x, pv.y, odd);
    s_red[l] = vec4f(sg.x * evc * rate, sg.y * pvc * rate, sg.z * (evc + pvc) * rate, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    // Hue from two projections (similar chemistry, similar hue), full saturation, so no
    // lineage renders black; the third projection shifts lightness a little.
    let pr = s_red[0].xyz;
    let hue = atan2(pr.y, pr.x) + 0.6 * tanh(pr.z);
    chemc = (vec3f(0.5) + 0.5 * vec3f(cos(hue), cos(hue - 2.094), cos(hue + 2.094))) * 0.85 + 0.15;
    workgroupBarrier();
  }
  // Think (staggered: each particle every think_every ticks).
  var think = ((p.tick + i) % max(p.think_every, 1u)) == 0u;
  if (FREEZE_ALL && pt.age >= 4u) { think = false; }
  var wgate = act[i * ACT + 2u];
  var wamt = act[i * ACT + 3u];
  var aim = act[i * ACT + 4u + c];
  var dig_aim = 0.0;
  if (think) {
    s_x[c] = tanh(log(1.0 + val / p.floor) * p.field_scale * 0.125);
    s_x[32u + 2u * c] = tanh(rgd.x * p.field_scale * 0.25);
    s_x[33u + 2u * c] = tanh(rgd.y * p.field_scale * 0.25);
    if (l == 0u) {
      s_x[96] = tanh(e / p.div_min);
      s_x[97] = rnd(i * 9781u + p.tick * 6271u + p.seed) * 2.0 - 1.0;
      s_x[98] = 1.0;
      s_x[99] = tanh(f32(pt.age) / 1000.0);
    }
    for (var t = 0u; t < HU; t++) { let u = c + 32u * t; s_x[NIN + u] = hidden[i * NL * H + u] * g1; }
    workgroupBarrier();
    if (COOP) {
      var hv1: array<f32, HU>;
      for (var t = 0u; t < HU; t++) { hv1[t] = 0.0; }
      let kn = (NIN + h_act + 1u) / 2u;
      for (var u = 0u; u < h_act; u++) {
        let row = u * L1W;
        var s = 0.0;
        for (var k = c; k < kn; k += 32u) {
          let wv = unpack2x16float(gw(i, row + k));
          s += wv.x * s_x[2u * k] + wv.y * s_x[2u * k + 1u];
        }
        s = lane_sum(s);
        if (c == u % 32u) { hv1[u / 32u] = tanh(s * g_hid()); }
      }
      for (var t = 0u; t < HU; t++) { let u = c + 32u * t; hidden[i * NL * H + u] = hv1[t]; s_h[u] = hv1[t]; }
    }
    for (var t = 0u; t < HU && !COOP; t++) {
      let u = c + 32u * t;
      var hv = 0.0;
      if (u < h_act) {
        var s = 0.0;
        let row = u * L1W;
        // inputs past NIN + h_act are recurrent copies of inactive units (always 0): skip them
        let kn = (NIN + h_act + 1u) / 2u;
        for (var k = 0u; k < kn; k++) {
          let wv = unpack2x16float(gw(i, row + k));
          s += wv.x * s_x[2u * k] + wv.y * s_x[2u * k + 1u];
        }
        hv = tanh(s * g_hid());
      }
      hidden[i * NL * H + u] = hv;
      s_h[u] = hv;
    }
    workgroupBarrier();
    if (n2 > 0u) { deep_layer(i, c, OFF_L2, n2, g2, i * NL * H + H); }
    if (n3 > 0u) { deep_layer(i, c, OFF_L3, n3, g3, i * NL * H + 2u * H); }
    // Aim logits (outputs 4-35) are sharpened by aim_gain so a write goes somewhere.
    if (COOP) {
      for (var q = 0u; q < NOUT; q++) {
        let v = coop_row(i, c, OFF_W2 + q * L2W) * select(1.0, p.aim_gain, q >= 4u);
        if (c == q % 32u) { s_o[q] = v; }
      }
    } else {
      s_o[c] = out_unit(i, c) * select(1.0, p.aim_gain, c >= 4u);
      if (c < 4u) { s_o[32u + c] = out_unit(i, 32u + c) * p.aim_gain; }
    }
    workgroupBarrier();
    // Outputs 0-3 are gates; 4-35 are the aim logits (softmax: an L1 unit vector,
    // so a write moves energy without creating it).
    var m = s_o[4];
    for (var k = 1u; k < F; k++) { m = max(m, s_o[4u + k]); }
    var z = 0.0;
    for (var k = 0u; k < F; k++) { z += exp(s_o[4u + k] - m); }
    aim = exp(s_o[4u + c] - m) / z;
    if (p.signals != 0u) {
      // With signal channels the aim is two softmaxes: over the food channels (where
      // waste goes) and over the signal channels (where writes go). Each lane keeps its own.
      var zz = 0.0;
      for (var k = 0u; k < F; k++) {
        if ((k >= F - p.signals) == sig) { zz += exp(s_o[4u + k] - m); }
      }
      aim = exp(s_o[4u + c] - m) / zz;
    }
    // --aim-hard 1: the aim is one channel (argmax of the logits; food channels only when there are signal channels),
    // so everything a cell emits goes into a single chemistry that its lineage can own.
    if (AIM_HARD) {
      var best = 0u; var bv = -1e30;
      for (var k = 0u; k < F; k++) {
        if (p.signals != 0u && k >= F - p.signals) { continue; }
        if (s_o[4u + k] > bv) { bv = s_o[4u + k]; best = k; }
      }
      aim = select(0.0, 1.0, c == best);
    }
    if (WASTE_NONSELF) {
      workgroupBarrier();
      s_red[l] = vec4f(evc, 0.0, 0.0, 0.0);
      workgroupBarrier();
      var best = 0u; var bv = -1e30;
      for (var k = 0u; k < F; k++) {
        if (p.signals != 0u && k >= F - p.signals) { continue; }
        if (s_red[k].x > 0.0) { continue; }
        if (s_o[4u + k] > bv) { bv = s_o[4u + k]; best = k; }
      }
      aim = select(0.0, 1.0, c == best);
      workgroupBarrier();
    }
    if (AIM_SIGNED) {
      var worst = 0u; var wv = 1e30;
      for (var k = 0u; k < F; k++) {
        if (p.signals != 0u && k >= F - p.signals) { continue; }
        if (s_o[4u + k] < wv) { wv = s_o[4u + k]; worst = k; }
      }
      dig_aim = select(0.0, 1.0, c == worst);
    }
    wgate = sigm(s_o[2]);
    wamt = sigm(s_o[3]);
    act[i * ACT + 4u + c] = aim;
    // Ablation (--gate-static): a cell sets its gates in its first ticks, then they freeze, so
    // lineages keep their own gate values but nothing responds to the moment.
    if (p.absorb_ctl != 0.0 && (p.gate_static == 0.0 || pt.age < 4u)) {
      var gq = 0.0;
      if (COOP) {
        for (var q = 0u; q < F; q++) { let v = coop_row(i, c, OFF_ABS + q * L2W); if (c == q) { gq = v; } }
      } else {
        gq = out_row(i, OFF_ABS + c * L2W);
      }
      if (GATE_SOFTMAX > 0.0) {
        workgroupBarrier();
        s_red[l] = vec4f(gq, 0.0, 0.0, 0.0);
        workgroupBarrier();
        var ms = 0.0;
        for (var k = 0u; k < F; k++) { ms = max(ms, s_red[k].x); }
        var zs = exp(-ms);
        for (var k = 0u; k < F; k++) { zs += exp(s_red[k].x - ms); }
        act[i * ACT + 36u + c] = min(1.0, GATE_SOFTMAX * exp(gq - ms) / zs);
        workgroupBarrier();
      } else {
        act[i * ACT + 36u + c] = sigm(gq);
      }
    }
    // Colour mode 4: colour = behaviour (Fraser: "colour = behaviour"), from what the net does
    // now: its 32 absorb gates, centred and projected by fixed random signs onto a hue.
    var behc = vec3f(0.5);
    var intake = 0.0;
    if (p.colour_mode == 4u || p.colour_mode == 5u) {
      if (GATE_SOFTMAX > 0.0 && p.colour_mode == 4u) {
        let hc = f32(pcg(c * 0x632BE5ABu) & 1023u) / 1023.0 * 6.2831853;
        let gv = act[i * ACT + 36u + c];
        workgroupBarrier();
        s_red[l] = vec4f(cos(hc) * gv, sin(hc) * gv, abs(gv), 0.0);
        workgroupBarrier();
        for (var s = 16u; s > 0u; s = s >> 1u) {
          if (l < s) { s_red[l] += s_red[l + s]; }
          workgroupBarrier();
        }
        let pr = s_red[0].xy;
        let hue = atan2(pr.y, pr.x);
        let sat = clamp(length(pr) / max(s_red[0].z, 1e-6), 0.15, 1.0);
        behc = mix(vec3f(0.6), vec3f(0.5) + 0.5 * vec3f(cos(hue), cos(hue - 2.094), cos(hue + 2.094)), sat);
        workgroupBarrier();
      } else {
        let sb = vec2f(f32(pcg(c * 0x27D4EB2Fu + 5u) & 1u), f32(pcg(c * 0x165667B1u + 7u) & 1u)) * 2.0 - 1.0;
        var gv = act[i * ACT + 36u + c] - 0.5;
        // Colour mode 5: colour = what the cell actually took in this tick (its diet in context),
        // so two cells of one lineage look different if one sits where other food arrives.
        if (p.colour_mode == 5u) {
          workgroupBarrier(); s_red[l] = vec4f(take, 0.0, 0.0, 0.0); workgroupBarrier();
          for (var s = 16u; s > 0u; s = s >> 1u) { if (l < s) { s_red[l] += s_red[l + s]; } workgroupBarrier(); }
          gv = take / max(s_red[0].x, 1e-9) - 1.0 / f32(F);
          intake = s_red[0].x;
        }
        workgroupBarrier();
        s_red[l] = vec4f(sb * gv, abs(gv), 0.0);
        workgroupBarrier();
        for (var s = 16u; s > 0u; s = s >> 1u) {
          if (l < s) { s_red[l] += s_red[l + s]; }
          workgroupBarrier();
        }
        let pr = s_red[0].xy;
        let hue = atan2(pr.y, pr.x);
        let sat = clamp(length(pr) / max(s_red[0].z, 1e-6) * 2.5, 0.15, 1.0);
        behc = mix(vec3f(0.6), vec3f(0.5) + 0.5 * vec3f(cos(hue), cos(hue - 2.094), cos(hue + 2.094)), sat);
        workgroupBarrier();
      }
    }
    // Colour mode 6 (Fraser: "projection of genome ... normalised Vs the population"): the whole
    // genome projected by fixed random signs onto 3 axes, then z-scored against the population
    // (mean and sd from earlier ticks, kept by the CPU from stats 19..24).
    var gz = vec3f(0.0);
    if (p.colour_mode == 6u) {
      // The projection only changes when the genome does: computed in a cell's first ticks (and
      // after loading an old checkpoint, or every tick when genes can be swapped), then cached in
      // the spare act slots 69..71.
      var proj = vec3f(act[i * ACT + 69u], act[i * ACT + 70u], act[i * ACT + 71u]);
      if (pt.age <= 1u || HGT || MERGE || all(proj == vec3f(0.0))) {
        var gp = vec3f(0.0);
        for (var w = l; w < GW; w += 32u) {
          let v = unpack2x16float(gw(i, w));
          let h = pcg(w * 0x9E3779B9u + 0x51u);
          let sa = vec3f(f32(h & 1u), f32((h >> 1u) & 1u), f32((h >> 2u) & 1u)) * 2.0 - 1.0;
          let sb = vec3f(f32((h >> 3u) & 1u), f32((h >> 4u) & 1u), f32((h >> 5u) & 1u)) * 2.0 - 1.0;
          gp += sa * v.x + sb * v.y;
        }
        workgroupBarrier();
        s_red[l] = vec4f(gp, 0.0);
        workgroupBarrier();
        for (var s = 16u; s > 0u; s = s >> 1u) {
          if (l < s) { s_red[l] += s_red[l + s]; }
          workgroupBarrier();
        }
        proj = s_red[0].xyz * inverseSqrt(f32(2u * GW));
        workgroupBarrier();
        if (l < 3u) { act[i * ACT + 69u + l] = proj[l]; }
      }
      let d = proj - p.gnorm[0].xyz;
      gz = d * p.gnorm[1].xyz;
      workgroupBarrier();
      if (l == 0u) {
        for (var k = 0u; k < 3u; k++) {
          atomicAdd(&stats[19u + k], bitcast<u32>(i32(round(clamp(d[k], -1000.0, 1000.0) * 256.0))));
          atomicAdd(&stats[22u + k], u32(min(d[k] * d[k] * 256.0, 1.0e6)));
        }
      }
    }
    var bite_c = 0.0;
    if (COOP && PREDATION) { bite_c = sigm(coop_row(i, c, OFF_BITE)); }
    if (l == 0u) {
      act[i * ACT + 0u] = sigm(s_o[0]);             // split gate
      act[i * ACT + 1u] = 0.1 + 0.8 * sigm(s_o[1]); // child's energy share
      if (PREDATION) { act[i * ACT + 68u] = select(sigm(out_row(i, OFF_BITE)), bite_c, COOP); }
      act[i * ACT + 2u] = wgate;
      act[i * ACT + 3u] = wamt;
      // Colour = behaviour: lineage hue, tinted by what it writes.
      var wc = vec3f(0.0);
      var ws = 0.0;
      for (var k = 0u; k < F; k++) {
        let a = exp(s_o[4u + k] - m) / z;
        let hc = f32(pcg(k * 0x632BE5ABu) & 1023u) / 1023.0 * 6.2831853;
        // Behaviour colour weights the aim cubed, so the dominant channel decides.
        let wk = select(a, a * a * a, p.colour_mode != 0u);
        wc += wk * (vec3f(0.5) + 0.5 * vec3f(cos(hc), cos(hc - 2.094), cos(hc + 2.094)));
        ws += wk;
      }
      wc /= max(ws, 1e-9);
      let lh = tr1.y * 6.2831853;
      let lc = vec3f(0.5) + 0.5 * vec3f(cos(lh), cos(lh - 2.094), cos(lh + 2.094));
      let bright = 0.55 + 0.45 * clamp(e / p.div_min, 0.0, 1.0);
      if (p.colour_mode == 7u && SOURCES) {
        // Colour = what the cell does (needs --sources): red = lives by biting, green = by sun, yellow = by what
        // cells wrote or excreted, blue = writing now (enzyme makers). Grey = no income yet.
        let sb = p.n * ACT + i * 4u;
        let inc = max(vec3f(act[sb], act[sb + 1u], act[sb + 2u]), vec3f(0.0));
        let it = inc.x + inc.y + inc.z;
        var ac = vec3f(0.35);
        if (it > 1e-7) { ac = (inc.z * vec3f(1.0, 0.1, 0.1) + inc.x * vec3f(0.15, 0.85, 0.2) + inc.y * vec3f(0.95, 0.85, 0.1)) / it; }
        let wr = select(0.0, clamp(wamt * 4.0, 0.0, 1.0), wgate > 0.5);
        ac = mix(ac, vec3f(0.2, 0.45, 1.0), wr);
        if (MINERAL) { ac = mix(ac, vec3f(0.95, 0.25, 0.95), clamp(act[nslot(i) + 1u] * 500.0 / N_DIV, 0.0, 1.0)); }
        pt.colour = pack(ac * bright);
      } else if (p.colour_mode == 6u) {
        pt.colour = pack(clamp(vec3f(0.5) + gz * 0.25, vec3f(0.0), vec3f(1.0)) * bright);
      } else if (p.colour_mode == 4u || p.colour_mode == 5u) {
        // With predation, biting is behaviour too: hard biters turn red.
        var bc = behc;
        if (PREDATION) { bc = mix(bc, vec3f(1.0, 0.08, 0.08), smoothstep(0.3, 0.9, act[i * ACT + 68u])); }
        // mode 5: brightness = intake this tick (in units of 4x upkeep), not stored energy
        var bb = bright;
        if (p.colour_mode == 5u) { bb = 0.15 + 0.85 * clamp(intake / (4.0 * p.upkeep), 0.0, 1.0); }
        pt.colour = pack(bc * bb);
      } else if (p.colour_mode == 3u) {
        // Chemistry colour, brightness strongly by energy: starving carpet dim, fed groups bright.
        let ef = clamp(e / p.div_min, 0.0, 1.0);
        pt.colour = pack(chemc * (0.06 + 0.94 * ef * ef));
      } else if (p.colour_mode == 2u) {
        pt.colour = pack(chemc * bright);
      } else if (p.colour_mode != 0u) {
        pt.colour = pack(wc * bright);
      } else {
        pt.colour = pack(mix(lc, wc, 0.35 + 0.5 * wgate) * bright);
      }
    }
  }

  // Signed writes (--signed-writes): the aim becomes a signed unit vector (centred log-aim,
  // L1-normalised), so a write can raise some channels and dig others down. Digging takes
  // field away and the energy is lost: a cell pays to make a local basin.
  var sa = 0.0;
  if (p.signed_writes != 0.0) {
    workgroupBarrier();
    let la = log(max(aim, 1e-30));
    s_red[l] = vec4f(la, 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    let sc = la - s_red[0].x / f32(F);
    workgroupBarrier();
    s_red[l] = vec4f(abs(sc), 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    sa = sc / max(s_red[0].x, 1e-9);
    workgroupBarrier();
  }
  // Write: spend energy, deposit it into the field along the aim.
  var wdep = 0.0;   // what lane c wrote this tick (for --recoil)
  if (wgate > 0.5 && p.signed_writes != 0.0 && p.signals == 0u) {
    let amt = min(wamt * p.write_max, max(e, 0.0));
    e -= amt;
    if (sa > 0.0) {
      let dep = sa * amt * p.write_eff;
      if (dep > 1e-6) { if (WRITE_TRAIL != 0.0) { wacc += fx(dep); } else { dacc += fx(dep); } }
    } else {
      let rem = min(-sa * amt, val * 0.5);
      if (rem > 1e-6) {
        dacc += fx(-rem);
        atomicAdd(&stats[12], u32(rem * 100000.0));
      }
    }
    if (l == 0u) { atomicAdd(&stats[6], u32(amt * 100000.0)); }
  } else if (wgate > 0.5 || WRITE_FORCE) {
    if (p.signals != 0u && WRITE_ALL) {
      workgroupBarrier();
      s_red[l] = vec4f(select(aim, 0.0, sig), 0.0, 0.0, 0.0);
      workgroupBarrier();
      for (var s = 16u; s > 0u; s = s >> 1u) {
        if (l < s) { s_red[l] += s_red[l + s]; }
        workgroupBarrier();
      }
      let af = s_red[0].x;
      workgroupBarrier();
      let unit = af + (1.0 - af) * p.signal_cost;
      let amt = min(wamt * p.write_max, max(e, 0.0) / max(unit, 1e-6));
      e -= amt * unit;
      var dep = aim * amt;
      if (!sig) { dep *= p.write_eff; }
      if (MINERAL && c == MIN_CH) { dep = min(aim * amt, max(act[nslot(i)] + nut_in + nut_sh, 0.0)); }
      if (dep > 1e-6) { if (WRITE_TRAIL != 0.0) { wacc += fx(dep); } else { dacc += fx(dep); } wdep = dep; }
      if (l == 0u) { atomicAdd(&stats[6], u32(amt * af * 100000.0)); }
    } else if (p.signals != 0u) {
      // Signals carry information, not energy: writing them costs a small fraction.
      let amt = min(wamt * p.write_max, max(e, 0.0) / max(p.signal_cost, 1e-6));
      e -= amt * p.signal_cost;
      if (sig && aim * amt > 1e-6) { if (WRITE_TRAIL != 0.0) { wacc += fx(aim * amt); } else { dacc += fx(aim * amt); } }
      if (l == 0u) { atomicAdd(&stats[6], u32(amt * 100000.0)); }
    } else if (AIM_SIGNED) {
      var amt = min(wamt * p.write_max, max(e, 0.0));
      if (WRITE_FRAC) { amt = wamt * p.write_max * max(e, 0.0); }
      e -= amt;
      let dep = aim * (0.5 * amt) * p.write_eff;
      if (dep > 1e-6) { if (WRITE_TRAIL != 0.0) { wacc += fx(dep); } else { dacc += fx(dep); } wdep = dep; }
      let rem = min(dig_aim * (0.5 * amt), max(val, 0.0) * 0.5);
      if (rem > 1e-6) { dacc += fx(-rem); wdep -= rem; atomicAdd(&stats[12], u32(rem * 100000.0)); }
      if (l == 0u) { atomicAdd(&stats[6], u32(amt * 100000.0)); }
    } else {
      var amt = min(wamt * p.write_max, max(e, 0.0));
      if (WRITE_FRAC) { amt = wamt * p.write_max * max(e, 0.0); }
      e -= amt;
      var dep = aim * amt * p.write_eff;
      if (MINERAL && c == MIN_CH) { dep = min(aim * amt, max(act[nslot(i)] + nut_in + nut_sh, 0.0)); }
      if (dep > 1e-6) { if (WRITE_TRAIL != 0.0) { wacc += fx(dep); } else { dacc += fx(dep); } wdep = dep; }
      if (l == 0u) { atomicAdd(&stats[6], u32(amt * 100000.0)); }
    }
  }
  if (MINERAL && N_LEAK > 0.0 && c == MIN_CH) {
    let lk = N_LEAK * max(act[nslot(i)] + nut_in + nut_sh - wdep, 0.0);
    if (lk > 1e-7) { dacc += fx(lk); wdep += lk; }
  }
  var nut_out = 0.0;
  if (MINERAL) {
    workgroupBarrier();
    if (c == MIN_CH) { s_nut = wdep; }
    workgroupBarrier();
    nut_out = s_nut;
    workgroupBarrier();
  }
  if (RECOIL) {
    var rp = vec2f(0.0);
    let gl = length(vec2f(gx, gy));
    if (AIM_SIGNED) {
      if (abs(wdep) > 0.0 && gl > 1e-12) {
        rp = -select(pv.x, pv.y, odd) * (vec2f(gx, gy) / gl) * tanh(wdep * p.push_scale * 5.0 * RECOIL_K);
      }
    } else if (wdep > 0.0 && gl > 1e-12) {
      rp = -select(pv.x, pv.y, odd) * (vec2f(gx, gy) / gl) * tanh(wdep * p.push_scale * 5.0 * RECOIL_K);
    }
    workgroupBarrier();
    s_red[l] = vec4f(rp, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    acc += s_red[0].xy;
    workgroupBarrier();
  }
  // Move: only the field moves a particle. (Every lane computes the same
  // motion and energy; lane 0 alone stores them.)
  // Cohesion: a heritable pull up (or push down) the gradient of last tick's head count.
  if (p.cohere != 0.0) {
    let hc0 = p.res * p.res * F;
    let cr = i32(max(p.cohere_r, 1.0));
    let hx = field[hc0 + cidx(gi.x + cr, gi.y)] - field[hc0 + cidx(gi.x - cr, gi.y)];
    let hy = field[hc0 + cidx(gi.x, gi.y + cr)] - field[hc0 + cidx(gi.x, gi.y - cr)];
    let tr3 = unpack2x16float(gw(i, OFF_TRAIT + 3u));
    let k = p.cohere * (p.cohere_bias + clamp(tr3.x, -2.0, 2.0));
    acc += k * clamp(vec2f(hx, hy) / (crowd + 2.0), vec2f(-1.0), vec2f(1.0));
  }
  // Steric repulsion (--steric): a fixed, non-heritable push down the gradient of last tick's head count,
  // averaged over STERIC_R squares, saturating. Gives bodies a packing density and a length scale.
  if (STERIC > 0.0) {
    let hc0 = p.res * p.res * F;
    var sg = vec2f(0.0);
    for (var d = 1; d <= STERIC_R; d++) {
      sg.x += field[hc0 + cidx(gi.x + d, gi.y)] - field[hc0 + cidx(gi.x - d, gi.y)];
      sg.y += field[hc0 + cidx(gi.x, gi.y + d)] - field[hc0 + cidx(gi.x, gi.y - d)];
    }
    sg /= f32(2 * STERIC_R);
    acc -= STERIC * sg / (1.0 + length(sg));
  }
  let al = length(acc);
  if (al > 1.0) { acc /= al; }
  let nz = vec2f(rnd(i * 31u + p.tick * 977u) - 0.5, rnd(i * 57u + p.tick * 1693u + 11u) - 0.5);
  let tr2 = unpack2x16float(gw(i, OFF_TRAIT + 2u));
  let damp = clamp(p.damping * exp2(clamp(tr2.x, -3.0, 3.0) * p.phys), 0.01, 0.95);
  let mg = p.move_gain * exp2(clamp(tr2.y, -3.0, 3.0) * p.phys);
  var v = pt.vel * (1.0 - damp) + acc * mg + nz * p.noise;
  let sp = length(v);
  if (sp > p.max_speed) { v *= p.max_speed / sp; }
  var pos = pt.pos + v * p.cell;
  let lim = 1.0 - p.cell;
  if (pos.x > lim) { pos.x = lim; v.x = -abs(v.x); }
  if (pos.x < -lim) { pos.x = -lim; v.x = abs(v.x); }
  if (pos.y > lim) { pos.y = lim; v.y = -abs(v.y); }
  if (pos.y < -lim) { pos.y = -lim; v.y = abs(v.y); }

  // Living costs: a base rate, more for a bigger brain, more for moving fast.
  var cost = p.upkeep + p.brain_cost * f32(units) + p.move_cost * dot(v, v);
  // --store-leak k: holding energy costs energy (a fraction k of the store per tick, like heat loss), so hoarding
  // has a price. Under --conserve it goes back to the field, where decay is the sink.
  if (STORE_LEAK > 0.0) { cost += STORE_LEAK * max(e, 0.0); }
  e -= cost;
  // Everything spent goes back into the field (a share of it), along the aim:
  // every living cell is a source that others can eat, follow or avoid.
  // waste_mode 1: waste is what the cell cannot use: it goes to the channels that
  // are worst for it (softmax of -energy value), so only other chemistries can eat it.
  var wdir = aim;
  if (sig) { wdir = 0.0; }   // waste and spills are energy: food channels only
  if (p.waste_mode != 0u) {
    workgroupBarrier();
    let wx = select(exp(-p.aim_gain * evc), 0.0, sig);
    s_red[l] = vec4f(wx, 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    wdir = wx / s_red[0].x;
  }
  if (MINERAL && c == MIN_CH) { wdir = 0.0; }
  var waste = wdir * (cost * p.excrete + bal_lost * BAL_PASS);
  if (CONSERVE) { waste = wdir * (cost + bal_lost * BAL_PASS + cons_loss); }
  if (waste > 1e-7) { dacc += fx(waste); }
  pt.age += 1u;
  var old = p.lifespan > 0u && pt.age > p.lifespan;
  if (AGE_DEATH && g_dk < AGE_DEATH_AT) { old = true; }
  // Extrinsic mortality: a fixed per-tick death chance no genome can evolve away (keeps generations turning over).
  if (CULL > 0.0 && rnd(i * 0x632BE5ABu ^ p.tick * 0x9E3779B9u ^ p.seed * 0x7FEB352Du) < CULL) { old = true; }
  if (e <= 0.0 || old) {
    // What a dying cell still holds spills into the field along its aim.
    let spill = wdir * max(e, 0.0) * p.write_eff;
    if (spill > 1e-6) { dacc += fx(spill); }
    if (CORPSE > 0.0 && c == CORPSE_CH) { dacc += fx(CORPSE + max(e, 0.0)); }
    if (MINERAL && c == MIN_CH) { dacc += fx(max(act[nslot(i)] + nut_in + nut_sh - nut_out, 0.0)); }
    flush_delta(g, c, dacc);
    flush_trail(g, pt.vel, c, wacc);
    if (l != 0u) { return; }
    pt.alive = 0u;
    pt.age = 0u;
    pt.energy = 0.0;
    particles[i] = pt;
    atomicAdd(&stats[2], 1u);
    return;
  }
  flush_delta(g, c, dacc);
  flush_trail(g, pt.vel, c, wacc);
  if (l != 0u) { return; }
  if (MINERAL) {
    let ns = nslot(i);
    act[ns] = max(act[ns] + nut_in + nut_sh - nut_out, 0.0);
    act[ns + 1u] = mix(act[ns + 1u], nut_in, 0.01);
  }
  if (NO_ECAP) { pt.energy = e; } else { pt.energy = min(e, p.div_min * 8.0); }
  pt.pos = pos;
  // jitter: turning angle between last tick's velocity and this one (moving cells only)
  let s0 = length(pt.vel);
  let s1 = length(v);
  if (s0 > 0.02 && s1 > 0.02) {
    let ct = clamp(dot(pt.vel, v) / (s0 * s1), -1.0, 1.0);
    atomicAdd(&stats[27], u32(acos(ct) * 572.9578));
    atomicAdd(&stats[28], 1u);
  }
  pt.vel = v;
  particles[i] = pt;

  atomicAdd(&stats[0], 1u);
  atomicAdd(&stats[4], u32(clamp(pt.energy, 0.0, 40.0) * 100.0));
  atomicAdd(&stats[5], units);
  atomicAdd(&stats[7], u32(sp * 100.0));
  atomicAdd(&stats[8], u32(clamp(gain, 0.0, 1.0) * 100000.0));
  atomicAdd(&stats[9], u32(range * 100.0));
  atomicAdd(&stats[10], u32(clamp(tr1.x, 0.0, 8.0) * 100.0));
  atomicAdd(&stats[11], u32(act[i * ACT] * 100.0));
}

// --- divide ---------------------------------------------------------------------
fn mutate(v: f32, key: u32, sigma: f32) -> f32 {
  if (rnd(key) >= p.mut_rate) { return v; }
  let m = rnd(pcg(key)) + rnd(pcg(key ^ 0x1234567u)) - 1.0;
  return clamp(v + m * sigma, -8.0, 8.0);
}

@compute @workgroup_size(64)
fn free_collect(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n) { return; }
  if (particles[i].alive == 0u) {
    if (SPAWN_RESERVE > 0u && i >= p.n - min(SPAWN_RESERVE, p.n)) { return; }
    let idx = atomicAdd(&jobs[FREE_OFF], 1u);
    atomicStore(&jobs[FREE_OFF + 2u + idx], i);
  }
}

@compute @workgroup_size(64)
fn divide(@builtin(global_invocation_id) gid: vec3u) {
  var i = gid.x;
  if (i >= p.n) { return; }
  if (DIV_FREE) {
    let perm = pcg(p.tick ^ (p.seed * 0x9E3779B9u)) % p.n;
    i = (i + perm) % p.n;
  }
  var pt = particles[i];
  // age 0 = dead or born this tick (its genome may be mid-copy).
  if (pt.alive == 0u || pt.age == 0u) { return; }
  if (((p.tick + i) % max(p.think_every, 1u)) != 0u) { return; }
  if (act[i * ACT] < 0.5 || pt.energy < p.div_min) { return; }
  if (MINERAL && act[nslot(i)] < N_DIV) { return; }
  // Space is local: no room to divide where the grid cell is already full.
  if (p.crowd_max > 0.0) {
    let gi = vec2i(round(grid_of(pt.pos)));
    if (field[p.res * p.res * F + cidx(gi.x, gi.y)] >= p.crowd_max) { return; }
  }
  var child: u32;
  var q: f32;
  var e: f32;
  if (DIV_FREE) {
    let tr1 = unpack2x16float(gw(i, OFF_TRAIT + 1u));
    q = clamp(tr1.x, 0.0, 8.0);
    e = pt.energy - p.div_cost - p.fid_cost * q - CORPSE;
    if (e <= 0.0) { return; }
    let fslot = atomicAdd(&jobs[FREE_OFF + 1u], 1u);
    if (fslot >= atomicLoad(&jobs[FREE_OFF])) { return; }
    child = atomicLoad(&jobs[FREE_OFF + 2u + fslot]);
  } else {
    var k = pcg(p.tick ^ (p.seed * 0x9E3779B9u)) % p.n;
    if (k == 0u) { k = 1u; }
    child = (i + k) % p.n;
    if (particles[child].alive != 0u) { return; }
    if (SPAWN_RESERVE > 0u && child >= p.n - min(SPAWN_RESERVE, p.n)) { return; }
    // Copy fidelity: mutation scale 2^-q, and q costs energy at every division.
    let tr1 = unpack2x16float(gw(i, OFF_TRAIT + 1u));
    q = clamp(tr1.x, 0.0, 8.0);
    e = pt.energy - p.div_cost - p.fid_cost * q - CORPSE;
    if (e <= 0.0) { return; }
  }
  // Room in this tick's job list? (16k divisions per tick; beyond that, wait a tick.)
  let jn = atomicAdd(&jobs[0], 1u);
  if (jn >= MAX_JOBS) { return; }
  let share = act[i * ACT + 1u];
  pt.energy = e * (1.0 - share);
  if (CONSERVE) {
    // the cost of dividing (and of copy fidelity) is spent into the field here, spread over the food channels
    let nf = F - p.signals;
    let per = fx((p.div_cost + p.fid_cost * q) / f32(nf));
    let gq = grid_of(pt.pos);
    for (var cc = 0u; cc < nf; cc++) { flush_delta(gq, cc, per); }
  }
  let sigma = p.mut_scale * exp2(-q);

  let r0 = pcg(i * 0x85EBCA6Bu ^ p.tick * 0xC2B2AE35u ^ p.seed);
  let ang = rnd(r0) * 6.2831853;
  var c: Particle;
  c.pos = pt.pos + vec2f(cos(ang), sin(ang)) * p.cell * 0.5;
  c.vel = pt.vel;
  c.energy = e * share;
  if (MINERAL) {
    let nl = act[nslot(i)] - N_DIV;
    act[nslot(i)] = nl * (1.0 - share);
    act[nslot(child)] = nl * share;
    act[nslot(child) + 1u] = act[nslot(i) + 1u];
  }
  c.age = 0u;
  c.alive = 1u;
  c.colour = pt.colour;
  particles[i] = pt;
  particles[child] = c;
  atomicAdd(&stats[1], 1u);
  let jb = 4u + jn * 4u;
  atomicStore(&jobs[jb], i);
  atomicStore(&jobs[jb + 1u], child);
  atomicStore(&jobs[jb + 2u], r0);
  atomicStore(&jobs[jb + 3u], bitcast<u32>(sigma));
}

// Copy (with mutation) the genomes of this tick's divisions: one 256-thread workgroup per job
// (looping if there are more jobs than workgroups), each thread a stride of words.
@compute @workgroup_size(256)
fn divide_copy(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u,
               @builtin(local_invocation_index) l: u32) {
  let n = min(atomicLoad(&jobs[0]), MAX_JOBS);
  for (var j = wid.x; j < n; j += nw.x) {
    let jb = 4u + j * 4u;
    let i = atomicLoad(&jobs[jb]);
    let child = atomicLoad(&jobs[jb + 1u]);
    let r0 = atomicLoad(&jobs[jb + 2u]);
    let sigma = bitcast<f32>(atomicLoad(&jobs[jb + 3u]));
    let mk = pcg(r0 ^ 0x6A09E667u);
    var mac = vec3u(0u);
    if (MACRO_P > 0.0 && rnd(mk) < MACRO_P) {
      let a = pcg(mk ^ 0x3C6EF372u) % N_FOOD;
      mac = vec3u(1u + (pcg(mk ^ 0xBB67AE85u) & 1u), a, (a + 1u + pcg(mk ^ 0xA54FF53Au) % (N_FOOD - 1u)) % N_FOOD);
      if (l == 0u) { atomicAdd(&stats[26], 1u); }
    }
    for (var w = l; w < GW; w += 256u) { copy_word(i, child, r0, sigma, w, mac); }
    if (SOURCES && l < 4u) { act[p.n * ACT + child * 4u + l] = act[p.n * ACT + i * 4u + l]; }
    for (var k = l; k < NL * H; k += 256u) { hidden[child * NL * H + k] = select(0.0, hidden[i * NL * H + k], INHERIT); }
    if (l < ACT) { act[child * ACT + l] = select(act[i * ACT + l], 0.0, l == 0u); }
  }
}

// Gene swap, after this tick's divisions: receivers pick their square's donor and queue a job.
@compute @workgroup_size(64)
fn hgt_pick(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let pt = particles[i];
  if (pt.alive == 0u || pt.age == 0u) { return; }
  let h = hgt_role(i);
  if ((h & 1u) == 0u || rnd(pcg(h ^ 0x5bd1e995u)) >= HGT_P) { return; }
  let gi = vec2i(round(grid_of(pt.pos)));
  let key = atomicLoad(&jobs[HGT_DON + cidx(gi.x, gi.y)]);
  if (key == 0u) { return; }
  let d = (key & 0x3FFFFFu) - 1u;
  if (particles[d].alive == 0u || particles[d].age == 0u) { return; }
  let jn = atomicAdd(&jobs[1], 1u);
  if (jn >= MAX_HGT) { return; }
  let jb = HGT_JOBS + jn * 3u;
  atomicStore(&jobs[jb], i);
  atomicStore(&jobs[jb + 1u], d);
  atomicStore(&jobs[jb + 2u], u32(rnd(pcg(h ^ 0x27d4eb2fu)) * f32(GW - HGT_LEN + 1u)) % (GW - HGT_LEN + 1u));
  atomicAdd(&stats[16], 1u);
}

@compute @workgroup_size(256)
fn hgt_copy(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u,
            @builtin(local_invocation_index) l: u32) {
  let n = min(atomicLoad(&jobs[1]), MAX_HGT);
  for (var j = wid.x; j < n; j += nw.x) {
    let jb = HGT_JOBS + j * 3u;
    let r = atomicLoad(&jobs[jb]);
    let d = atomicLoad(&jobs[jb + 1u]);
    let s0 = atomicLoad(&jobs[jb + 2u]);
    for (var w = l; w < HGT_LEN; w += 256u) { gw_set(r, s0 + w, gw(d, s0 + w)); }
  }
}

// Net layer sizes of a genome: (layer 1, layer 2, layer 3), as the agents kernel reads them.
fn layer_sizes(s: u32) -> vec3u {
  let n1 = u32(clamp(unpack2x16float(gw(s, OFF_TRAIT)).y, 1.0, f32(H)));
  var n2 = 0u;
  var n3 = 0u;
  if (p.max_layers >= 2u) { n2 = u32(clamp(unpack2x16float(gw(s, OFF_T2)).x, 0.0, f32(H))); }
  if (p.max_layers >= 3u && n2 > 0u) { n3 = u32(clamp(unpack2x16float(gw(s, OFF_T2 + 1u)).x, 0.0, f32(H))); }
  return vec3u(n1, n2, n3);
}

// Merging, after this tick's divisions: the square's chosen receiver takes in the square's donor.
@compute @workgroup_size(64)
fn merge_pick(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n) { return; }
  var pt = particles[i];
  if (pt.alive == 0u || pt.age == 0u) { return; }
  let gi = vec2i(round(grid_of(pt.pos)));
  let ci = cidx(gi.x, gi.y);
  let rk = atomicLoad(&jobs[HGT_DON + p.res * p.res + ci]);
  if (rk == 0u || (rk & 0x3FFFFFu) - 1u != i) { return; }
  let dk = atomicLoad(&jobs[HGT_DON + ci]);
  if (dk == 0u) { return; }
  let d = (dk & 0x3FFFFFu) - 1u;
  if (particles[d].alive == 0u || particles[d].age == 0u) { return; }
  let a = layer_sizes(i);
  let b = layer_sizes(d);
  if ((a.y > 0u) != (b.y > 0u) || (a.z > 0u) != (b.z > 0u)) { return; }
  let jn = atomicAdd(&jobs[2], 1u);
  if (jn >= MAX_MRG) { return; }
  atomicStore(&jobs[MRG_JOBS + jn * 2u], i);
  atomicStore(&jobs[MRG_JOBS + jn * 2u + 1u], d);
  pt.energy += max(particles[d].energy, 0.0);
  particles[i] = pt;
  particles[d].alive = 0u;
  atomicAdd(&stats[17], 1u);
}

var<workgroup> s_mn: u32;
var<workgroup> s_nr: vec3u;     // receiver's layer sizes
var<workgroup> s_k: vec3u;      // donor units appended per layer
var<workgroup> s_cd: array<u32, 32>;  // 1 = channel c takes the donor's chemistry

// Receiver half h (0..63) of a row: weight to unit j of a layer where the receiver has n units and
// the donor's k units sit at n..n+k. Receiver rows get 0 from the donor's units.
fn mix_in(rv: f32, dv_at: f32, own: bool, j: u32, n: u32, k: u32) -> f32 {
  if (j >= n && j < n + k) { return select(0.0, dv_at, !own); }
  return select(0.0, rv, own && j < n);
}

@compute @workgroup_size(256)
fn merge_copy(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u,
              @builtin(local_invocation_index) l: u32) {
  if (l == 0u) { s_mn = min(atomicLoad(&jobs[2]), MAX_MRG); }
  let n = workgroupUniformLoad(&s_mn);
  for (var j = wid.x; j < n; j += nw.x) {
    let r = atomicLoad(&jobs[MRG_JOBS + j * 2u]);
    let d = atomicLoad(&jobs[MRG_JOBS + j * 2u + 1u]);
    if (l == 0u) {
      let a = layer_sizes(r);
      let b = layer_sizes(d);
      s_nr = a;
      s_k = min(b, vec3u(H) - a);
    }
    if (l < 32u) {
      let hr = 64u + l;   // rate logit half of channel l
      s_cd[l] = select(0u, 1u, gh(d, hr) > gh(r, hr));
    }
    workgroupBarrier();
    let nr = s_nr;
    let k = s_k;
    // top layer (the one the output rows read)
    var nt = nr.x;
    var kt = k.x;
    if (nr.y > 0u) { nt = nr.y; kt = k.y; }
    if (nr.z > 0u) { nt = nr.z; kt = k.z; }
    for (var w = l; w < GW; w += 256u) {
      let rv = unpack2x16float(gw(r, w));
      var o = rv;
      if (w < OFF_W2) {
        // layer 1 rows: 100 inputs then H recurrent halves
        let u = w / L1W;
        let q = w - u * L1W;
        if (u < nr.x + k.x) {
          let own = u < nr.x;
          let du = u - select(nr.x, 0u, own);
          let dv = unpack2x16float(gw(d, du * L1W + q));
          var res = vec2f(0.0);
          for (var e = 0u; e < 2u; e++) {
            let x = 2u * q + e;
            if (x < NIN) {
              res[e] = select(dv[e], rv[e], own);
            } else {
              let jj = x - NIN;
              var dvj = 0.0;
              if (jj >= nr.x && jj < nr.x + k.x) { dvj = gh(d, 2u * (du * L1W) + NIN + jj - nr.x); }
              res[e] = mix_in(rv[e], dvj, own, jj, nr.x, k.x);
            }
          }
          o = res;
        }
      } else if (w < OFF_CHEM || (w >= OFF_ABS && w < OFF_SENSE) || w >= OFF_BITE) {
        // output rows (split/share/writes/aim, absorb gates, bite): H top-layer weights + bias
        var base = OFF_W2;
        if (w >= OFF_ABS && w < OFF_SENSE) { base = OFF_ABS; }
        if (w >= OFF_BITE) { base = OFF_BITE; }
        let row = (w - base) / L2W;
        let q = w - base - row * L2W;
        let drow = base + row * L2W;
        if (q < H / 2u) {
          var res = vec2f(0.0);
          for (var e = 0u; e < 2u; e++) {
            let jj = 2u * q + e;
            if (jj >= nt && jj < nt + kt) { res[e] = gh(d, 2u * drow + jj - nt); }
            else { res[e] = select(0.0, rv[e], jj < nt); }
          }
          o = res;
        } else if (q == H / 2u) {
          o = vec2f(0.5 * (rv.x + unpack2x16float(gw(d, w)).x), rv.y);
        }
      } else if (w < OFF_TRAIT) {
        // chemistry: per channel, the faster-absorbing partner's (ev, push, rate)
        let dv = unpack2x16float(gw(d, w));
        let h0 = 2u * (w - OFF_CHEM);
        o = vec2f(select(rv.x, dv.x, s_cd[h0 % 32u] == 1u), select(rv.y, dv.y, s_cd[(h0 + 1u) % 32u] == 1u));
      } else if (w == OFF_TRAIT) {
        o = vec2f(rv.x, f32(nr.x + k.x) + 0.5);
      } else if (w >= OFF_L2 && w < OFF_T2) {
        // deeper layers: H halves from the layer below, H recurrent, bias
        var lay = OFF_L2;
        var nb = nr.x;
        var kb = k.x;
        var nl = nr.y;
        var kl = k.y;
        if (w >= OFF_L3) { lay = OFF_L3; nb = nr.y; kb = k.y; nl = nr.z; kl = k.z; }
        let u = (w - lay) / L2RW;
        let q = w - lay - u * L2RW;
        if (nl > 0u && u < nl + kl) {
          let own = u < nl;
          let du = u - select(nl, 0u, own);
          let drow = lay + du * L2RW;
          if (q < H) {
            var res = vec2f(0.0);
            for (var e = 0u; e < 2u; e++) {
              let x = 2u * q + e;
              var jj = x;
              var nn = nb;
              var kk = kb;
              if (x >= H) { jj = x - H; nn = nl; kk = kl; }
              var dvj = 0.0;
              if (jj >= nn && jj < nn + kk) { dvj = gh(d, 2u * drow + select(0u, H, x >= H) + jj - nn); }
              res[e] = mix_in(rv[e], dvj, own, jj, nn, kk);
            }
            o = res;
          } else if (q == H && !own) {
            o = vec2f(unpack2x16float(gw(d, drow + H)).x, rv.y);
          }
        }
      } else if (w == OFF_T2) {
        if (nr.y > 0u) { o = vec2f(f32(nr.y + k.y) + 0.5, rv.y); }
      } else if (w == OFF_T2 + 1u) {
        if (nr.z > 0u) { o = vec2f(f32(nr.z + k.z) + 0.5, rv.y); }
      }
      gw_set(r, w, pack2x16float(o));
    }
    workgroupBarrier();
  }
}

fn swp(c: u32, a: u32, b: u32) -> u32 {
  if (c == a) { return b; }
  if (c == b) { return a; }
  return c;
}

// A big jump (--macro), the parent's word w as the child should start from it. mac.x 1: food channels a and b trade
// places everywhere the genome treats a channel on its own (the brain's value and gradient inputs, the aim rows,
// chemistry, absorb gates, sense ranges), so the lineage keeps its whole way of life on a new food. mac.x 2: channel
// a's chemistry (energy value, push, rate) is redrawn at random.
fn macro_src(i: u32, w: u32, mac: vec3u, key: u32) -> vec2f {
  let v = unpack2x16float(gw(i, w));
  if (mac.x == 0u) { return v; }
  let a = mac.y;
  let b = mac.z;
  if (mac.x == 2u) {
    if (w < OFF_CHEM || w >= OFF_TRAIT) { return v; }
    let blk = (w - OFF_CHEM) / 16u;
    let k = (w - OFF_CHEM) % 16u;
    var o = v;
    for (var e = 0u; e < 2u; e++) {
      if (2u * k + e == a) {
        let r = rnd(pcg(key ^ (e + 7u))) * 2.0 - 1.0;
        o[e] = select(r, r * 3.0, blk == 2u);
      }
    }
    return o;
  }
  if (w < OFF_W2) {
    let u = w / L1W;
    let q = w - u * L1W;
    var o = vec2f(0.0);
    for (var e = 0u; e < 2u; e++) {
      let x = 2u * q + e;
      var xs = x;
      if (x < F) { xs = swp(x, a, b); }
      else if (x < 3u * F) { xs = F + 2u * swp((x - F) / 2u, a, b) + (x - F) % 2u; }
      o[e] = gh(i, 2u * (u * L1W) + xs);
    }
    return o;
  }
  if (w < OFF_CHEM) {
    let row = (w - OFF_W2) / L2W;
    if (row < 4u) { return v; }
    return unpack2x16float(gw(i, OFF_W2 + (4u + swp(row - 4u, a, b)) * L2W + (w - OFF_W2) % L2W));
  }
  if (w < OFF_TRAIT) {
    let base = 2u * (OFF_CHEM + ((w - OFF_CHEM) / 16u) * 16u);
    let k = (w - OFF_CHEM) % 16u;
    return vec2f(gh(i, base + swp(2u * k, a, b)), gh(i, base + swp(2u * k + 1u, a, b)));
  }
  if (w >= OFF_ABS && w < OFF_SENSE) {
    return unpack2x16float(gw(i, OFF_ABS + swp((w - OFF_ABS) / L2W, a, b) * L2W + (w - OFF_ABS) % L2W));
  }
  if (w >= OFF_SENSE && w < OFF_SENSE + 16u) {
    let k = w - OFF_SENSE;
    return vec2f(gh(i, 2u * OFF_SENSE + swp(2u * k, a, b)), gh(i, 2u * OFF_SENSE + swp(2u * k + 1u, a, b)));
  }
  return v;
}

fn copy_word(i: u32, child: u32, r0: u32, sigma: f32, w: u32, mac: vec3u) {
  {
    let kw = pcg(r0 ^ (w * 0x27D4EB2Fu));
    let v = macro_src(i, w, mac, kw);
    var a = mutate(v.x, kw, sigma);
    var b = mutate(v.y, kw ^ 0x68E31DA4u, sigma);
    if (w == OFF_TRAIT) {
      // Brain size: occasionally gain or lose a unit (an architecture mutation).
      let kh = pcg(kw ^ 0xB5297A4Du);
      b = v.y;
      if (rnd(kh) < p.mut_rate * 4.0) { b = clamp(v.y + select(-1.0, 1.0, rnd(pcg(kh)) < 0.5), 1.0, f32(H)); }
    }
    if (w == OFF_T2 || w == OFF_T2 + 1u) {
      // Deeper layers gain or lose a unit at a time, like layer 1.
      let kh = pcg(kw ^ 0x2C1B3C6Du);
      a = v.x;
      if (rnd(kh) < p.mut_rate * 4.0) { a = clamp(v.x + select(-1.0, 1.0, rnd(pcg(kh)) < 0.5), 0.0, f32(H)); }
    }
    if (w == OFF_TRAIT + 1u) {
      // Fidelity mutates at the base scale (else high fidelity would freeze itself).
      a = clamp(mutate(v.x, kw ^ 0x1B873593u, p.mut_scale), 0.0, 8.0);
      b = fract(v.y + (rnd(kw) - 0.5) * 0.02);  // lineage hue drifts slowly
    }
    gw_set(child, w, pack2x16float(vec2f(a, b)));
  }
}
