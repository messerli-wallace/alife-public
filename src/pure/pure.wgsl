// Field-only engine, after Fraser Price's description:
//
//   "Particles never interact directly. Everything goes through the field:
//    they read it, absorb from it, and write back to it."
//
// There is no neighbour list and no pairwise force, so a tick is O(particles +
// grid cells) and the engine scales to millions of cells. Each particle is a
// cell with its own recurrent net (one genome row per slot). The net reads the
// local field vector and a few gradient magnitudes and decides what to absorb,
// what to emit into each chemical channel, how to steer along each channel's
// gradient, and whether to divide. Colour is behaviour: it is the mix of
// channels the cell is emitting.
//
// Channels:
//   0  energy     -- injected by "sunlight" plus moving hot spots; absorbed for
//                    income, and cells may also emit energy into it (sharing).
//   1  density    -- every cell deposits 1 per tick, blurred, not carried over.
//                    Its gradient is the only "contact" force: excluded volume
//                    by way of the field.
//   2..7 signals  -- free chemicals with fixed, different diffusion/decay, i.e.
//                    different length scales. Meaning is whatever evolves.
//
// Determinism: all cross-thread accumulation is fixed-point integer atomics, and
// births use a per-tick rotation `child = (i + k) % n`, a bijection, so no two
// parents race for one slot.

const C: u32 = 8u;
const NI: u32 = 14u;
const NH: u32 = 8u;
const NO: u32 = 16u;
const W1: u32 = 0u;                       // NH x (NI + NH)
const B1: u32 = W1 + NH * (NI + NH);      // 176
const W2: u32 = B1 + NH;                  // 184, NO x NH
const B2: u32 = W2 + NO * NH;             // 312
const G_CLADE: u32 = B2 + NO;             // 328
const GS: u32 = 332u;
const FIX: f32 = 1048576.0;
const INV_FIX: f32 = 1.0 / 1048576.0;

// Output slots.
const O_EMIT: u32 = 0u;    // 6: [0] eat waste (ch2), [1..5] emit ch3..7
const O_TAXIS: u32 = 6u;   // 7: channel 0, then 2..7
const O_ABSORB: u32 = 13u;
const O_SHARE: u32 = 14u;
const O_DIVIDE: u32 = 15u;

struct Params {
  n_max: u32, res: u32, tick: u32, seed: u32,
  world: f32, cell: f32, max_speed: f32, damping: f32,
  pressure: f32, noise: f32, taxis_gain: f32, sun: f32,
  food_max: f32, absorb_max: f32, share_max: f32, emit_max: f32,
  emit_cost: f32, upkeep: f32, move_cost: f32, div_energy: f32,
  lifespan: u32, mut_rate: f32, mut_scale: f32, spot_amp: f32,
  spot_radius: f32, spot_speed: f32, div_cost: f32, min_div_age: u32,
  season: f32, share_eff: f32, waste_frac: f32, tox: f32,
  waste_yield: f32, waste_max: f32, enz_k: f32, enz_base: f32,
  diet_mode: f32, ramp: f32, shade: f32, diet_pow: f32,
  diff: array<vec4f, 2>,
  decay: array<vec4f, 2>,
  scale: array<vec4f, 2>,
  rho_max: f32, crowd_cost: f32, encl_r: f32, cohesion: f32,
  // Genomes live in two buffers (a device caps one binding at ~2 GB): slots
  // below g_split in genomes, the rest in genomes_b.
  g_split: u32, _y1: u32, _y2: u32, _y3: u32,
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
@group(0) @binding(2) var<storage, read_write> genomes: array<f32>;
@group(0) @binding(10) var<storage, read_write> genomes_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> hidden: array<vec4f>;
@group(0) @binding(4) var<storage, read> field: array<f32>;
@group(0) @binding(5) var<storage, read_write> field_next: array<f32>;
@group(0) @binding(6) var<storage, read_write> delta: array<atomic<i32>>;
@group(0) @binding(7) var<storage, read_write> stats: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> gate: array<f32>;
/// Last behaviour vector per slot (6 emits, absorb, share), for analysis.
@group(0) @binding(9) var<storage, read_write> behave: array<vec4f>;

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rnd(v: u32) -> f32 { return f32(pcg(v)) * (1.0 / 4294967296.0); }

fn diff_of(c: u32) -> f32 { return p.diff[c / 4u][c % 4u]; }
fn decay_of(c: u32) -> f32 { return p.decay[c / 4u][c % 4u]; }
fn scale_of(c: u32) -> f32 { return p.scale[c / 4u][c % 4u]; }

fn cidx(x: i32, y: i32) -> u32 {
  let r = i32(p.res);
  return u32(clamp(y, 0, r - 1)) * p.res + u32(clamp(x, 0, r - 1));
}

/// Continuous grid coordinate, cell centres at integers.
fn grid_of(pos: vec2f) -> vec2f {
  return (pos + vec2f(p.world)) / p.cell - vec2f(0.5);
}

fn sample8(g: vec2f) -> array<f32, 8> {
  let i = vec2i(floor(g));
  let f = g - floor(g);
  let a = cidx(i.x, i.y) * C;
  let b = cidx(i.x + 1, i.y) * C;
  let c = cidx(i.x, i.y + 1) * C;
  let d = cidx(i.x + 1, i.y + 1) * C;
  var out: array<f32, 8>;
  for (var k = 0u; k < C; k++) {
    out[k] = mix(mix(field[a + k], field[b + k], f.x), mix(field[c + k], field[d + k], f.x), f.y);
  }
  return out;
}

fn rho_at(g: vec2f) -> f32 {
  let i = vec2i(floor(g));
  let f = g - floor(g);
  return mix(mix(field[cidx(i.x, i.y) * C + 1u], field[cidx(i.x + 1, i.y) * C + 1u], f.x),
             mix(field[cidx(i.x, i.y + 1) * C + 1u], field[cidx(i.x + 1, i.y + 1) * C + 1u], f.x), f.y);
}

fn fx(v: f32) -> i32 { return i32(floor(v * FIX + 0.5)); }

fn splat(g: vec2f, ch: u32, amount: f32) {
  let i = vec2i(floor(g));
  let f = g - floor(g);
  atomicAdd(&delta[cidx(i.x, i.y) * C + ch], fx(amount * (1.0 - f.x) * (1.0 - f.y)));
  atomicAdd(&delta[cidx(i.x + 1, i.y) * C + ch], fx(amount * f.x * (1.0 - f.y)));
  atomicAdd(&delta[cidx(i.x, i.y + 1) * C + ch], fx(amount * (1.0 - f.x) * f.y));
  atomicAdd(&delta[cidx(i.x + 1, i.y + 1) * C + ch], fx(amount * f.x * f.y));
}

fn gread(slot: u32, off: u32) -> f32 {
  if (slot < p.g_split) { return genomes[slot * GS + off]; }
  return genomes_b[(slot - p.g_split) * GS + off];
}

fn gwrite(slot: u32, off: u32, v: f32) {
  if (slot < p.g_split) { genomes[slot * GS + off] = v; } else { genomes_b[(slot - p.g_split) * GS + off] = v; }
}

fn sigm(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

fn pack(rgb: vec3f) -> u32 {
  let c = clamp(rgb, vec3f(0.0), vec3f(1.0)) * 255.0;
  return u32(c.x) | (u32(c.y) << 8u) | (u32(c.z) << 16u) | (255u << 24u);
}

// Emission palette, one hue per signal channel 2..7.
fn hue(k: u32) -> vec3f {
  switch k {
    case 1u: { return vec3f(0.10, 0.90, 1.00); }  // cyan     ch3
    case 2u: { return vec3f(1.00, 0.55, 0.10); }  // orange   ch4
    case 3u: { return vec3f(0.30, 0.40, 1.00); }  // blue     ch5
    case 4u: { return vec3f(1.00, 0.95, 0.25); }  // yellow   ch6
    default: { return vec3f(0.85, 0.85, 0.85); }  // white    ch7
  }
}

// --- field --------------------------------------------------------------------
@compute @workgroup_size(64)
fn field_step(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= p.res * p.res) { return; }
  let r = i32(p.res);
  let x = i32(idx) % r;
  let y = i32(idx) / r;
  let base = idx * C;
  let n0 = cidx(x - 1, y) * C;
  let n1 = cidx(x + 1, y) * C;
  let n2 = cidx(x, y - 1) * C;
  let n3 = cidx(x, y + 1) * C;

  for (var c = 0u; c < C; c++) {
    if (c == 1u) {
      // Density: this tick's deposits, blurred 3x3. Not carried over.
      var s = 0.0;
      for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
          let w = f32((2 - abs(dx)) * (2 - abs(dy)));
          s += w * f32(atomicLoad(&delta[cidx(x + dx, y + dy) * C + 1u]));
        }
      }
      field_next[base + 1u] = s * INV_FIX / 16.0;
      continue;
    }
    let v = field[base + c];
    let lap = field[n0 + c] + field[n1 + c] + field[n2 + c] + field[n3 + c] - 4.0 * v;
    var out = v + diff_of(c) * lap - decay_of(c) * v
            + f32(atomicLoad(&delta[base + c])) * INV_FIX;
    if (c == 0u) {
      // Sunlight: logistic regrowth toward food_max, modulated by a slow season,
      // plus three moving hot spots. A patchy, shifting supply is what makes
      // structure have to hold itself together and move.
      let t = f32(p.tick);
      var sun = p.sun;
      if (p.season > 0.0) {
        sun *= 1.0 + 0.6 * sin(t * 6.2831853 / p.season);
      }
      let wp = (vec2f(f32(x), f32(y)) + 0.5) * p.cell - vec2f(p.world);
      let rad = max(p.spot_radius, 0.01);
      var spot = 0.0;
      for (var k = 0u; k < 3u; k++) {
        let ph = t * p.spot_speed + f32(k) * 2.0944 + f32(p.seed & 7u) * 0.7;
        let centre = vec2f(sin(ph), cos(ph * 1.3)) * p.world * 0.6;
        let dd = dot(wp - centre, wp - centre) / (rad * rad);
        let bump = max(0.0, 1.0 - dd);
        spot += p.spot_amp * bump * bump;
      }
      out += (sun + spot) * max(1.0 - v / p.food_max, 0.0);
    }
    field_next[base + c] = max(out, 0.0);
  }
}

// --- agents: sense, think, act, metabolise -----------------------------------
@compute @workgroup_size(128)
fn agents(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n_max) { return; }
  var pt = particles[i];
  if (pt.alive == 0u) { return; }

  let g = grid_of(pt.pos);
  let f = sample8(g);
  let xp = sample8(g + vec2f(1.0, 0.0));
  let xm = sample8(g - vec2f(1.0, 0.0));
  let yp = sample8(g + vec2f(0.0, 1.0));
  let ym = sample8(g - vec2f(0.0, 1.0));
  var grad: array<vec2f, 8>;
  for (var c = 0u; c < C; c++) {
    grad[c] = vec2f(xp[c] - xm[c], yp[c] - ym[c]) * 0.5;
  }

  // --- senses ---------------------------------------------------------------
  var x: array<f32, 22>;
  for (var c = 0u; c < C; c++) {
    x[c] = tanh(f[c] / scale_of(c));
  }
  x[8] = tanh(pt.energy / p.div_energy);
  // Edge detector: the density gradient relative to density. High on a body's
  // rim, ~0 inside and in open space. This is what lets a cell know *where in
  // the body* it is, which is what positional differentiation needs.
  x[9] = tanh(length(grad[1]) / (f[1] + 0.5));
  x[10] = tanh(length(grad[0]) / (f[0] + 0.1));
  x[11] = tanh(length(grad[2]) / (f[2] + 0.05));
  x[12] = rnd(i * 9781u + p.tick * 6271u + p.seed) * 2.0 - 1.0;
  x[13] = 1.0;
  let h0 = hidden[i * 2u];
  let h1 = hidden[i * 2u + 1u];
  x[14] = h0.x; x[15] = h0.y; x[16] = h0.z; x[17] = h0.w;
  x[18] = h1.x; x[19] = h1.y; x[20] = h1.z; x[21] = h1.w;

  // --- recurrent net ----------------------------------------------------------
  var h: array<f32, 8>;
  for (var j = 0u; j < NH; j++) {
    var s = gread(i, B1 + j);
    let row = W1 + j * (NI + NH);
    for (var k = 0u; k < NI + NH; k++) {
      s += gread(i, row + k) * x[k];
    }
    h[j] = tanh(s);
  }
  hidden[i * 2u] = vec4f(h[0], h[1], h[2], h[3]);
  hidden[i * 2u + 1u] = vec4f(h[4], h[5], h[6], h[7]);
  var o: array<f32, 16>;
  for (var j = 0u; j < NO; j++) {
    var s = gread(i, B2 + j);
    let row = W2 + j * NH;
    for (var k = 0u; k < NH; k++) {
      s += gread(i, row + k) * h[k];
    }
    o[j] = s;
  }

  // --- act on the field -----------------------------------------------------
  var e = pt.energy;
  // Diet: one appetite split between sunlight and waste, with a convex
  // trade-off ((1-d)^2 vs d^2), so specialists beat generalists in their own
  // niche. Whether a cell specialises -- and on which side of a body it ends up
  // -- is what positional differentiation is made of.
  let appetite = sigm(o[O_ABSORB]);
  let diet = select(0.0, sigm(o[O_EMIT]), p.diet_mode > 0.5);
  // Primary production: eat sunlight. Every unit eaten releases waste (ch2)
  // at the eater's position -- a byproduct, free to make, toxic to live in.
  // diet_mode 1: convex split (specialists favoured, but a fitness valley at
  // d = 0); diet_mode 2: linear split, no valley, so selection can walk a cell
  // toward whichever food is richer where it sits.
  let lin = p.diet_mode > 1.5;
  var absorb = appetite * select(1.0, select((1.0 - diet) * (1.0 - diet), 1.0 - diet, lin), p.diet_mode > 0.5);
  var eat_w = select(sigm(o[O_EMIT]), appetite * select(diet * diet, diet, lin), p.diet_mode > 0.5);
  // diet_pow > 0 overrides the split: (1-d)^q vs d^q. q a little above 1 gives
  // a shallow valley -- specialists win, but a cell can still cross it where
  // one food is clearly scarcer, which is what the shading below arranges.
  if (p.diet_pow > 0.0) {
    absorb = appetite * pow(1.0 - diet, p.diet_pow);
    eat_w = appetite * pow(diet, p.diet_pow);
  }
  // Self-shading: light reaching a cell falls off with the crowd around it.
  // A body's rim is lit and its core is dark, so sunlight-eaters belong on the
  // outside and the core is left to whatever can live on the rim's waste.
  // Only a crowded cell that is not on an edge is shaded: lone cells and the
  // rim of a body get full light. x[9] is the edge sense (|grad rho| / rho).
  // Enclosure: of 8 directions 3 grid cells out, how many are crowded. Deep in
  // a body all 8 are, on a straight rim about half, in a small clump or in the
  // open none -- so only a body bigger than ~3 cells has a dark core, and a
  // tight clump can't game it the way a local gradient test can.
  var encl = 0.0;
  var cvec = vec2f(0.0);
  var csum = 0.0;
  // Random rotation per cell and tick, so the 8 fixed directions don't
  // imprint a lattice on bodies.
  let a0 = rnd(i * 7919u + p.tick * 104729u + 3u) * 0.7853982;
  for (var k = 0u; k < 8u; k++) {
    let a = a0 + f32(k) * 0.7853982;
    let dir = vec2f(cos(a), sin(a));
    let r8 = rho_at(g + dir * select(3.0, p.encl_r, p.encl_r > 0.0));
    encl += smoothstep(1.0, 4.0, r8);
    cvec += dir * r8;
    csum += r8;
  }
  encl = encl / 8.0;
  // Redistribute rather than remove: exposed cells gain what enclosed ones
  // lose (open 1+s, rim ~1+s/2, core 1-s). Removing light outright starved
  // whole populations, which live on a thin margin. Food is still capped by
  // the sunlight field, so the bonus cannot cause a boom.
  let light = 1.0 + p.shade * (1.0 - 2.0 * encl * encl);
  // Digestion needs enzyme (ch3), a public good: costly to secrete, it diffuses
  // a couple of cells, so a lone secretor feeds mostly its neighbours and a
  // cluster of secretors feeds itself. enz_base is what a cell gets with none.
  // The world hardens over p.ramp ticks: founders can digest without enzyme,
  // and the need for it rises as the population establishes.
  let base = mix(1.0, p.enz_base, clamp(f32(p.tick) / max(p.ramp, 1.0), 0.0, 1.0));
  let enz = base + (1.0 - base) * f[3] / (f[3] + p.enz_k);
  let take = min(absorb * p.absorb_max * enz * light, f[0] * 0.25);
  e += take;
  splat(g, 0u, -take);
  splat(g, 2u, take * p.waste_frac);

  // Secondary production: waste is food for a cell that chooses to eat it.
  // This is the cross-feeding that can make mixed bodies pay: producers are
  // poisoned by their own waste and eaters starve without producers.
  // (Tried: waste digestion also needing enzyme. It drove cells into ever-
  // tighter clumps to concentrate enzyme, density ~50, then collapse.)
  let wenz = 1.0;
  let wtake = min(eat_w * p.waste_max * wenz, f[2] * 0.25);
  e += wtake * p.waste_yield;
  splat(g, 2u, -wtake);
  e -= p.tox * f[2];
  if (p.rho_max > 0.0) { e -= p.crowd_cost * max(f[1] - p.rho_max, 0.0); }

  let share = sigm(o[O_SHARE]) * p.share_max;
  let give = min(share, max(e - 0.1, 0.0));
  e -= give;
  splat(g, 0u, give * p.share_eff);

  // Colour is behaviour: green = eats sunlight, magenta = eats waste, and the
  // five signal hues for what it emits.
  // Diet ramp: share of intake that is waste, green -> magenta. Then a cyan
  // tint for enzyme secretion, so cooperators and freeloaders read apart.
  let wshare = eat_w / (absorb + eat_w + 1e-4);
  var col = mix(vec3f(0.30, 1.00, 0.25), vec3f(1.00, 0.15, 0.80), smoothstep(0.25, 0.75, wshare));
  let enz_out = sigm(o[O_EMIT + 1u]);
  col = mix(col, vec3f(0.10, 0.85, 1.00), smoothstep(0.35, 0.95, enz_out) * 0.65);
  col *= 1.0 / (absorb * absorb + eat_w * eat_w + 1e-4);
  var tot = absorb * absorb + eat_w * eat_w;
  col *= tot;
  var em: array<f32, 6>;
  em[0] = select(eat_w, diet, p.diet_mode > 0.5);
  for (var k = 1u; k < 6u; k++) {
    let a = sigm(o[O_EMIT + k]);
    em[k] = a;
    let amt = a * p.emit_max;
    e -= amt * p.emit_cost;
    splat(g, 2u + k, amt);
    // Enzyme (k = 1) is already in the base tint; signals add their hue.
    if (k > 1u) {
      col += hue(k) * a * a;
      tot += a * a;
    }
  }
  splat(g, 1u, 1.0);

  // --- move -------------------------------------------------------------------
  // Steering is per-channel chemotaxis on log-gradients (Weber's law), so the
  // response does not depend on absolute concentration. The only mechanical
  // force is pressure: down the density gradient.
  var acc = vec2f(0.0);
  acc += tanh(o[O_TAXIS]) * grad[0] / (f[0] + 0.1);
  for (var k = 0u; k < 6u; k++) {
    acc += tanh(o[O_TAXIS + 1u + k]) * grad[2u + k] / (f[2u + k] + 0.05);
  }
  // Cap the total chemotactic pull at one unit, not one per channel. Log-
  // gradient taxis is scale-free while pressure grows with density, so a
  // clump settles where the two balance; with seven uncapped channels
  // evolution can keep strengthening the pull and ratchet density up until
  // nobody can feed. rho_max > 0 switches the cap on.
  if (p.rho_max > 0.0) {
    let m = length(acc);
    if (m > 1.0) { acc *= 1.0 / m; }
  }
  acc *= p.taxis_gain;
  // Pressure stiffens with crowding: linear up to rho_max, then quadratic, so
  // nothing can pack a body into a point however hard it chases a gradient.
  let stiff = select(1.0, 1.0 + (f[1] / p.rho_max) * (f[1] / p.rho_max), p.rho_max > 0.0);
  acc -= grad[1] * p.pressure * stiff;
  // Cohesion: climb the log-density gradient (scale-free, so it holds a body
  // together at any size), against pressure that stiffens past rho_max.
  // Bodies are then mechanical, not held only by a lethal public good.
  if (p.cohesion > 0.0) {
    // Toward the mass ~encl_r cells out: longer range than pressure (1 cell),
    // so bodies fill in rather than lining up into one-cell strands.
    let cg = cvec / (csum + 1.0);
    let cm = length(cg);
    acc += cg * (p.cohesion / max(cm, 1.0));
  }
  let nz = vec2f(rnd(i * 31u + p.tick * 977u) - 0.5, rnd(i * 57u + p.tick * 1693u + 11u) - 0.5);
  acc += nz * p.noise;
  var v = pt.vel * (1.0 - p.damping) + acc;
  let sp = length(v);
  if (sp > p.max_speed) { v *= p.max_speed / sp; }
  var pos = pt.pos + v * p.cell;
  let lim = p.world - p.cell;
  if (pos.x > lim) { pos.x = lim; v.x = -abs(v.x); }
  if (pos.x < -lim) { pos.x = -lim; v.x = abs(v.x); }
  if (pos.y > lim) { pos.y = lim; v.y = -abs(v.y); }
  if (pos.y < -lim) { pos.y = -lim; v.y = abs(v.y); }

  // --- metabolise --------------------------------------------------------------
  e -= p.upkeep + p.move_cost * dot(v, v);
  pt.age += 1u;
  if (e <= 0.0 || (p.lifespan > 0u && pt.age > p.lifespan)) {
    // Death returns what is left of the body to the energy field.
    splat(g, 0u, max(e, 0.0) * 0.5);
    pt.alive = 0u;
    pt.age = 0u;
    pt.energy = 0.0;
    particles[i] = pt;
    gate[i] = 0.0;
    atomicAdd(&stats[2], 1u);
    return;
  }
  pt.energy = min(e, p.div_energy * 4.0);
  pt.pos = pos;
  pt.vel = v;

  let dim = 0.35 + 0.65 * clamp(sqrt(tot / 6.0) * 1.6, 0.0, 1.0);
  pt.colour = pack(select(vec3f(0.5), col / tot, tot > 1e-4) * dim);
  particles[i] = pt;
  gate[i] = sigm(o[O_DIVIDE]);
  behave[i * 2u] = vec4f(em[0], em[1], em[2], em[3]);
  behave[i * 2u + 1u] = vec4f(em[4], em[5], absorb, sigm(o[O_SHARE]));

  atomicAdd(&stats[0], 1u);
  atomicAdd(&stats[3], u32(pt.energy * 100.0));
  atomicAdd(&stats[4], u32(absorb * 100.0));
  atomicAdd(&stats[5], u32(sigm(o[O_SHARE]) * 100.0));
  atomicAdd(&stats[6], u32(tot / 6.0 * 100.0));
  atomicAdd(&stats[7], u32(gate[i] * 100.0));
  atomicAdd(&stats[8], u32(sp * 100.0));
  atomicAdd(&stats[9], u32(clamp(f[1], 0.0, 1000.0) * 100.0));
  atomicAdd(&stats[10], u32(clamp(light, 0.0, 1.0) * 100.0));
  atomicAdd(&stats[11], u32(clamp(diet, 0.0, 1.0) * 100.0));
}

// --- division ----------------------------------------------------------------
@compute @workgroup_size(128)
fn divide(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n_max) { return; }
  var pt = particles[i];
  // age == 0: dead, or born this pass (a newborn's slot may be written by its
  // parent while this thread reads it; both states read age 0).
  if (pt.alive == 0u || pt.age == 0u) { return; }
  if (gate[i] < 0.5 || pt.energy < p.div_energy || pt.age < p.min_div_age) { return; }
  var k = pcg(p.tick ^ (p.seed * 0x9E3779B9u)) % p.n_max;
  if (k == 0u) { k = 1u; }
  let child = (i + k) % p.n_max;
  if (particles[child].alive != 0u) { return; }

  let e = pt.energy - p.div_cost;
  if (e <= 0.0) { return; }
  pt.energy = e * 0.5;

  let r0 = pcg(i * 0x85EBCA6Bu ^ p.tick * 0xC2B2AE35u ^ p.seed);
  let ang = rnd(r0) * 6.2831853;
  var c: Particle;
  c.pos = pt.pos + vec2f(cos(ang), sin(ang)) * p.cell * 0.5;
  c.vel = pt.vel;
  c.energy = e * 0.5;
  c.age = 0u;
  c.alive = 1u;
  c.colour = pt.colour;

  for (var q = 0u; q < GS; q++) {
    var w = gread(i, q);
    if (q < G_CLADE) {
      let hq = pcg(r0 ^ (q * 0x27D4EB2Fu));
      if (rnd(hq) < p.mut_rate) {
        let m = rnd(pcg(hq)) + rnd(pcg(hq ^ 0x1234567u)) - 1.0;
        w = clamp(w + m * p.mut_scale, -8.0, 8.0);
      }
    }
    gwrite(child, q, w);
  }
  hidden[child * 2u] = vec4f(0.0);
  hidden[child * 2u + 1u] = vec4f(0.0);
  gate[child] = 0.0;
  particles[i] = pt;
  particles[child] = c;
  atomicAdd(&stats[1], 1u);
}
