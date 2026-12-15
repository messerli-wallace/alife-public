// Field sensing: smell the local chemistry, eat, and emit.
//
// The field is a tensor: FIELD_CHANNELS floats per cell, contiguous. Everything
// here is a *sampled* read or a *spread* write, bilinearly across the four cells
// around the particle's position. That matters: with point writes and a one-cell
// stencil the field is aliased to the grid, so an organism has no body-scale
// shape to sense. Sub-cell interpolation gives emitted structure a smooth
// profile, and the sense range below sets the distance over which gradients are
// measured — a trait, not a constant.
//
// Energy income is grazing on the food channel. Deposits and bites go to the
// atomic delta buffer and are applied on the next field step: one tick of
// latency, and the field stays free of atomics.

@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> field: array<f32>;
@group(0) @binding(3) var<storage, read_write> delta: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> accel: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> perception: array<vec4f>;
@group(0) @binding(6) var<storage, read> intent: array<vec4f>;
@group(0) @binding(7) var<storage, read> chem: array<vec4f>;
@group(0) @binding(8) var<storage, read> sense_range: array<f32>;
/// Normalised aim mixture over the three free channels.
@group(0) @binding(9) var<storage, read> aim: array<vec4f>;
/// Stable clade id supplied by the brain/reproduction passes.
@group(0) @binding(12) var<storage, read> clade_id: array<f32>;
@group(0) @binding(10) var<storage, read> chem2: array<vec4f>;
@group(0) @binding(11) var<storage, read_write> chem3: array<vec4f>;

fn at(cell: u32, ch: u32) -> f32 {
  return field[cell * FIELD_CHANNELS + ch];
}

fn cell_of(x: i32, y: i32) -> u32 {
  let r = i32(p.field_res);
  let cx = clamp(x, 0, r - 1);
  let cy = clamp(y, 0, r - 1);
  return u32(cy) * p.field_res + u32(cx);
}

/// Continuous grid coordinate, with cell centres at integers.
fn grid_of(pos: vec2f) -> vec2f {
  return (pos + vec2f(p.world)) * p.field_inv_cell - vec2f(0.5);
}

fn sample_f(pos: vec2f, ch: u32) -> f32 {
  let g = grid_of(pos);
  let i = vec2i(floor(g));
  let f = g - floor(g);
  let a = at(cell_of(i.x, i.y), ch);
  let b = at(cell_of(i.x + 1, i.y), ch);
  let c = at(cell_of(i.x, i.y + 1), ch);
  let d = at(cell_of(i.x + 1, i.y + 1), ch);
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

/// Spread `amount` over the four cells around `pos` (bilinear splat).
fn splat(pos: vec2f, ch: u32, amount: f32) {
  if (abs(amount) < 1e-9) { return; }
  let g = grid_of(pos);
  let i = vec2i(floor(g));
  let f = g - floor(g);
  let w00 = (1.0 - f.x) * (1.0 - f.y);
  let w10 = f.x * (1.0 - f.y);
  let w01 = (1.0 - f.x) * f.y;
  let w11 = f.x * f.y;
  atomicAdd(&delta[cell_of(i.x, i.y) * FIELD_CHANNELS + ch],
            bitcast<u32>(i32(amount * w00 * FIELD_FIXED)));
  atomicAdd(&delta[cell_of(i.x + 1, i.y) * FIELD_CHANNELS + ch],
            bitcast<u32>(i32(amount * w10 * FIELD_FIXED)));
  atomicAdd(&delta[cell_of(i.x, i.y + 1) * FIELD_CHANNELS + ch],
            bitcast<u32>(i32(amount * w01 * FIELD_FIXED)));
  atomicAdd(&delta[cell_of(i.x + 1, i.y + 1) * FIELD_CHANNELS + ch],
            bitcast<u32>(i32(amount * w11 * FIELD_FIXED)));
}

@compute @workgroup_size(256)
fn sense(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= p.max_slots) { return; }
  var pt = particles[idx];
  if (!is_alive(pt)) { return; }

  let pos = pt.pos;
  let food_here = sample_f(pos, CH_FOOD);
  let signal_here = sample_f(pos, CH_SIGNAL);
  let toxin_here = sample_f(pos, CH_TOXIN);
  let fert_here = sample_f(pos, CH_FERT);

  // Chemistry: which colour channel this lineage writes to and reads, and what
  // the field does to it. Both evolved, not properties of the tag.
  let ch = chem[idx];
  let aim_ch = 4u + min(u32(clamp(ch.x, 0.0, 1.0) * f32(N_COLOURS)), N_COLOURS - 1u);
  let chem_e = clamp(ch.y, -1.0, 1.0);
  let chem_v = clamp(ch.z, -1.0, 1.0);
  let colour_here = sample_f(pos, aim_ch);

  // Kin fraction, written by the interaction pass into slot 5.w.
  let kin_frac = perception[idx * PERCEPTION_STRIDE + 5u].w;

  // Lineage-specific density: how rich *this cell's own* aim mixture is, rather
  // than the shared glue channel. Two cells in the same place can therefore
  // experience different densities, which is what makes a body of one lineage
  // outperform a mixed crowd.
  var own_phi = 0.0;
  var settle_gene = 1.0;
  var settled = chem3[idx].w;
  // Clade-indexed phase field: 24 channels from CH_CLADE0, so "inside my
  // territory" is owned by construction rather than approximated.
  let cid = u32(max(clade_id[idx], 0.0)) % N_CLADES;
  let mine = CH_CLADE0 + cid;  if (p.channel_mode > 0.5) {
    own_phi = sample_f(pos, mine);
    settle_gene = clamp(aim[idx].w, 0.0, 1.0);
  }
  // Commitment accumulates while inside your own territory and decays outside:
  // a lineage that stays put compounds its advantage.
  let is_in = p.channel_mode > 0.5 && own_phi > 0.05;
  if (is_in) {
    settled = min(settled + p.dt, 20.0);
  } else {
    settled = max(settled - p.dt, 0.0);
  }
  chem3[idx] = vec4f(chem3[idx].x, chem3[idx].y, chem3[idx].z, settled);

  // Phase field and its interface. φ = +1 inside a domain, −1 outside, so φ = 0
  // is the boundary; −φ∇φ = −½∇(φ²) pulls cells toward it from both sides.
  let phi_here = sample_f(pos, CH_PHASE);

  // Gradient over the lineage's own sense radius, which is a gene.
  let rcells = clamp(sense_range[idx], 1.0, 8.0);
  let d = rcells / p.field_inv_cell;
  let dx = vec2f(d, 0.0);
  let dy = vec2f(0.0, d);
  let inv = 0.5 / d;
  let gx = (sample_f(pos + dx, CH_FOOD) - sample_f(pos - dx, CH_FOOD)) * inv;
  let gy = (sample_f(pos + dy, CH_FOOD) - sample_f(pos - dy, CH_FOOD)) * inv;
  let sgx = (sample_f(pos + dx, CH_SIGNAL) - sample_f(pos - dx, CH_SIGNAL)) * inv;
  let sgy = (sample_f(pos + dy, CH_SIGNAL) - sample_f(pos - dy, CH_SIGNAL)) * inv;
  let tgx = (sample_f(pos + dx, CH_TOXIN) - sample_f(pos - dx, CH_TOXIN)) * inv;
  let tgy = (sample_f(pos + dy, CH_TOXIN) - sample_f(pos - dy, CH_TOXIN)) * inv;
  let cgx = (sample_f(pos + dx, aim_ch) - sample_f(pos - dx, aim_ch)) * inv;
  let cgy = (sample_f(pos + dy, aim_ch) - sample_f(pos - dy, aim_ch)) * inv;
  let pgx = (sample_f(pos + dx, CH_PHASE) - sample_f(pos - dx, CH_PHASE)) * inv;
  let pgy = (sample_f(pos + dy, CH_PHASE) - sample_f(pos - dy, CH_PHASE)) * inv;

  // --- eat ----------------------------------------------------------------
  // Saturating intake: a full cell feeds you at `graze_rate`, an emptying cell
  // proportionally less, so crowding bites.
  let over = max(toxin_here - p.toxin_threshold, 0.0);
  let sick = 1.0 / (1.0 + over * p.toxin_damage * (0.5 + pt.diet));
  let graze = p.graze_rate * (0.75 + 0.5 * pt.diet) * sick;
  let available = food_here;
  let bite = min(available, graze * p.dt * (available / (available + p.half_sat)));
  // The quorum bonus is only granted inside the lineage's own +φ region, and
  // upkeep scales with depth inside it: holding a boundary is what buys the
  // bonus, and an interior costs energy to maintain. A body that cannot hold its
  // edge loses the bonus and starves.
  let inside = p.channel_mode < 0.5 || own_phi > 0.05;
  let bonus = select(
    1.0,
    min(1.0 + p.quorum_gain * signal_here, 4.0)
      * (1.0 + p.settle_bonus * settled * kin_frac),
    inside,
  );
  pt.energy += bite * p.food_energy * bonus;
  if (p.channel_mode > 0.5) {
    // Interior upkeep: cost rises with distance from the interface, so the deep
    // core is expensive and the rim is cheap. (Charging proximity to the
    // interface would do the opposite and push cells inward, deepening the disc.)
    let depth = clamp(abs(own_phi) / 0.6, 0.0, 1.0);
    pt.energy -= p.membrane_cost * depth * depth * p.dt;
    // Identity-aware cost: pay only when you are away from your own field and not
    // among kin. Dispersal is free; living inside another clade's territory is
    // not. (Summing 24 channels per cell is too expensive; the kin fraction is
    // the cheap proxy for "in someone else's house".)
    if (own_phi <= 0.05 && kin_frac < 0.5) {
      pt.energy -= p.outside_cost * (1.0 - kin_frac) * min(settled / 5.0, 1.0) * p.dt;
    }
  }

  splat(pos, CH_FOOD, -bite);

  // Public good: part of the bite goes into the aim channel, where neighbours
  // (and the cell itself) can absorb it again.
  let share = p.colour_share * intent[idx].w * bite;
  if (share > 0.0) {
    splat(pos, aim_ch, share);
  }

  // --- emit ---------------------------------------------------------------
  let loud = p.signal_basal + (1.0 - p.signal_basal) * intent[idx].w;
  let fed = clamp(food_here / p.food_max, 0.0, 1.0);
  let tracked = loud * (1.0 - p.signal_fed + p.signal_fed * fed);
  // Quorum-limited emission: once the local field is rich enough, the cell stops
  // adding to it. Interior cells go quiet, the rim keeps emitting, so the
  // attractant peaks at the boundary — a shell instead of a filled peak.
  let quorum = select(
    1.0,
    max(0.0, 1.0 - colour_here / max(p.emit_quorum, 1e-3)),
    p.emit_quorum > 0.0,
  );
  let emit = p.signal_rate * pt.emit * tracked * quorum * p.dt;
  var emit_ch = select(
    select(CH_SIGNAL, aim_ch, p.colour_gain > 0.0),
    aim_ch,
    p.channel_mode > 0.5,
  );
  // One-field mode: the brain's write goes into the energy channel itself, so a
  // cell can deposit energy that others (or it) can absorb back.
  if (p.energy_emit > 0.5) {
    emit_ch = CH_FOOD;
  }
  if (p.channel_mode > 0.5) {
    // Write into the lineage's own clade channel: a clade seeds and holds its own
    // domain, not a shared mixture.
    splat(pos, mine, emit);
    // No absorbance here: these channels are territory, not food. Eating your
    // own boundary is what made every earlier membrane dissolve.
  } else {
    splat(pos, emit_ch, emit);
  }
  // Contact glue: a short-range attractant that only reaches a cell or two, so
  // it acts like adhesion rather than chemotaxis.
  if (p.glue_rate > 0.0) {
    splat(pos, CH_SIGNAL, p.glue_rate * p.dt);
  }
  // Write the order parameter: a clump pushes its own neighbourhood into the
  // +1 well, which makes the clump a domain with a membrane around it.
  if (p.phase_deposit > 0.0) {
    // Only clumps nucleate a domain, and sparse ground is pushed the other way,
    // so the field stays near zero mean and can phase-separate. Without the
    // negative term the whole arena fills uniformly and there is no interface.
    let seed = clamp(signal_here / p.phase_seed, 0.0, 1.0);
    splat(pos, CH_PHASE, p.phase_deposit * (seed * seed - 0.3) * p.dt);
  }
  // Toxin is the free byproduct: emitted by everyone, and what a dense clump
  // poisons itself with.
  splat(pos, CH_TOXIN, p.toxin_rate * p.dt);
  pt.energy -= pt.emit * intent[idx].w * p.signal_cost * p.dt;

  // Absorb the aim channel. Chemistry decides whether that is food or heat.
  // In channel mode the mixture above already did the absorbing.
  if (p.channel_mode < 0.5) {
    let eaten_here = select(signal_here, colour_here, p.colour_gain > 0.0);
    let uptake = min(eaten_here, eaten_here * p.signal_uptake * p.dt);
    splat(pos, emit_ch, -uptake);
    pt.energy += uptake * p.uptake_gain * chem_e;
  }

  particles[idx] = pt;

  // --- react --------------------------------------------------------------
  let sat = 1.0 / (1.0 + signal_here * p.signal_saturation);
  let csat = 1.0 / (1.0 + colour_here * p.signal_saturation);
  // Flux-limited taxis: attraction fades as the local field fills, and past
  // `taxis_star` it turns into repulsion. Cells then stop on an isocontour
  // around their own emission peak, which is a shell rather than a solid blob.
  let ctaxis = select(
    csat,
    1.0 - colour_here / max(p.taxis_star, 1e-3),
    p.taxis_star > 0.0,
  );
  let social = vec2f(sgx, sgy) * (p.signal_attract * sat)
             + vec2f(cgx, cgy) * (select(
                 p.colour_gain * chem_v * ctaxis,
                 0.0,
                 p.channel_mode > 0.5,
               ))
             - vec2f(tgx, tgy) * p.toxin_repel;
  // Per-channel chemistry force: absorbing a channel also pushes. A cell that
  // eats everything gets buffeted by every gradient, which is the tradeoff that
  // stops "eat it all" being optimal.
  var aim_force = vec2f(0.0);
  if (p.channel_mode > 0.5) {
    // Gradient ascent on the clade's own field: cells occupy the interior of
    // their own territory, and the interface is the boundary to other clades.
    let gx = (sample_f(pos + dx, mine) - sample_f(pos - dx, mine)) * inv;
    let gy = (sample_f(pos + dy, mine) - sample_f(pos - dy, mine)) * inv;
    if (p.ring_phi > 0.0) {
      // Ring: cells settle on the isocontour phi == ring_phi. Where the field is
      // below that they climb the gradient, where it is above they slide back
      // down, so the equilibrium set is a closed curve rather than the peak.
      aim_force = vec2f(gx, gy) * (p.membrane_gain * (p.ring_phi - own_phi));
    } else {
      aim_force = vec2f(gx, gy) * (p.membrane_gain * own_phi);
    }
    // Core pressure, adaptive: it grows with commitment, so an established
    // territory holds a lumen open while a sparse or young clump is left alone
    // (a constant pressure disperses cells faster than they can be replaced).
    // Disabled in ring mode, where the isocontour term already opens the core.
    if (p.ring_phi <= 0.0 && own_phi > 0.3) {
      let adapt = clamp(settled / 10.0, 0.0, 1.0);
      aim_force -= vec2f(gx, gy) * (p.pressure * (own_phi - 0.3) * adapt);
    }
    // Clade boundary: if another clade's field is near while we sit in our own,
    // push back along the negative of *that* field's gradient. Crossing into a
    // neighbour now costs force, not just energy.
    let g4x = (sample_f(pos + dx, 4u) - sample_f(pos - dx, 4u)) * inv;
    let g4y = (sample_f(pos + dy, 4u) - sample_f(pos - dy, 4u)) * inv;
    let others = sample_f(pos, 4u) - own_phi;
    if (own_phi > 0.05 && others > 0.05) {
      aim_force -= vec2f(g4x - gx, g4y - gy) * p.boundary;
    }
  }
  // Crowding pressure: above a density threshold, push *down* the density
  // gradient. Inside a clump the gradient is ~0 and nothing moves; at the rim it
  // points inward, so the pressure pushes outward. That is what turns a diffuse
  // density peak into a shell with a surface.
  let excess = max(colour_here - p.pressure_rho, 0.0);
  let pressure = -vec2f(cgx, cgy) * (p.pressure * excess);
  let membrane = -vec2f(pgx, pgy) * (p.membrane_gain * phi_here);
  // How hard this lineage chases food is evolvable; moving costs energy.
  let youth = clamp(f32(pt.age) / max(p.crawl_ramp, 1.0), 0.0, 1.0);
  let crawl = p.chemotaxis * (2.0 * pt.crawl) * youth;
  // Motility is gated by territory: inside your own +φ region the cell slows
  // sharply (settled interior), outside it stays fast (roaming exterior). That
  // lets one population hold both a mass and the ability to disperse.
  let settle = select(1.0, 1.0 / (1.0 + p.settle_slow * settle_gene), inside);
  accel[idx] += (vec2f(gx, gy) * crawl + social + pressure + membrane + aim_force) * settle;

  perception[idx * PERCEPTION_STRIDE] = vec4f(
    // Field-derived density: how much of this lineage's own channel is here.
    // The neighbour count from the interaction pass is written first, but this
    // overwrites it so a field-only run does not depend on direct contact.
    clamp(colour_here * p.inv_neighbours, 0.0, 4.0),
    0.0,
    0.0,
    0.0,
  );
  perception[idx * PERCEPTION_STRIDE + 2u] = vec4f(
    food_here / p.food_max,
    clamp(gx * d, -1.0, 1.0),
    clamp(gy * d, -1.0, 1.0),
    clamp(toxin_here, 0.0, 1.0),
  );
  // Local energy availability, replacing the neighbour-summed mean that the
  // interaction pass provides. Reproduction compares this with the world mean,
  // so division no longer depends on direct contact.
  let p1o = perception[idx * PERCEPTION_STRIDE + 1u];
  perception[idx * PERCEPTION_STRIDE + 1u] = vec4f(
    p1o.x, p1o.y, p1o.z, pt.energy + food_here * p.food_energy,
  );
  perception[idx * PERCEPTION_STRIDE + 3u] = vec4f(
    clamp(signal_here * 0.5, 0.0, 2.0),
    (fert_here - 1.0) * 2.0,
    pgx,
    pgy,
  );
  // The full tensor, so the brain sees every channel.
  perception[idx * PERCEPTION_STRIDE + 4u] = vec4f(
    sample_f(pos, 4u), sample_f(pos, 5u), sample_f(pos, 6u), sample_f(pos, 7u),
  );
  // One gradient direction, plus the sense radius it was measured over.
  perception[idx * PERCEPTION_STRIDE + 5u] = vec4f(cgx, cgy, rcells / 8.0, kin_frac);
}

