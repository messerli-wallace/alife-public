// Field step: diffusion + decay + regrowth, then fold in last tick's deltas.
//
// The field is a tensor: FIELD_CHANNELS floats per cell, contiguous
// (`cell * FIELD_CHANNELS + channel`). One pass over the grid, ping-ponged
// through a scratch buffer. Diffusion is a 5-point Laplacian with clamped
// (zero-flux) borders, so chemicals do not "leak" out of the arena.
//
// Channel roles are fixed in `config.rs`:
//   0 food, 1 signal, 2 toxin  -- the original chemistry
//   3 fertility                -- habitat quality, never diffuses or decays
//   4..8                       -- free: nothing writes them but a depositor, so
//                                 they exist to be found and used.
//
// Diffusion per channel is what gives the field a length scale: a signal
// spreads about sqrt(D / decay) cells before fading, independent of the
// pairwise interaction radius. That is the whole point of the tensor.
//
// The deltas themselves are accumulated by the particle pass with fixed-point
// atomics — floats have no atomic add, and a per-cell spinlock would be far
// more expensive than the rounding error this costs.

@group(0) @binding(1) var<storage, read> field_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> field_out: array<f32>;
@group(0) @binding(3) var<storage, read> delta: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> population: array<atomic<u32>>;
/// Fixed-point sum of the whole phase field, from the phase_sum pass. Used to
/// project the field back to zero mean.
@group(0) @binding(5) var<storage, read> phase_acc: array<atomic<u32>>;

fn fixed(u: u32) -> f32 {
  return f32(bitcast<i32>(u)) * FIX_INV;
}

/// Diffusion coefficient for a channel, clamped to the 5-point stability bound.
fn diffusion_of(ch: u32) -> f32 {
  if (ch == CH_FOOD) { return clamp(p.diffusion_food * p.dt, 0.0, 0.24); }
  if (ch == CH_SIGNAL) { return clamp(p.diffusion_signal * p.dt, 0.0, 0.24); }
  if (ch == CH_TOXIN) { return clamp(p.diffusion_toxin * p.dt, 0.0, 0.24); }
  return clamp(p.diffusion_extra * p.dt, 0.0, 0.24);
}

fn decay_of(ch: u32) -> f32 {
  if (ch == CH_FOOD) { return p.decay_food * p.dt; }
  if (ch == CH_SIGNAL) { return p.decay_signal * p.dt; }
  if (ch == CH_TOXIN) { return p.decay_toxin * p.dt; }
  return p.decay_extra * p.dt;
}

/// Order parameter at a grid cell.
fn phi_at(x: i32, y: i32, ch: u32) -> f32 {
  let r = i32(p.field_res);
  let cx = clamp(x, 0, r - 1);
  let cy = clamp(y, 0, r - 1);
  return field_in[(u32(cy) * p.field_res + u32(cx)) * FIELD_CHANNELS + ch];
}

/// Chemical potential of the Cahn-Hilliard free energy:
/// μ = Aφ + Bφ³ − κ∇²φ, with a double well (A = −1, B = 1) so the stable
/// phases are φ = ±1 and the interface is φ = 0.
fn mu_at(x: i32, y: i32, ch: u32) -> f32 {
  let v = phi_at(x, y, ch);
  let lap = phi_at(x - 1, y, ch) + phi_at(x + 1, y, ch)
          + phi_at(x, y - 1, ch) + phi_at(x, y + 1, ch) - 4.0 * v;
  return -0.25 * v + v * v * v - 0.6 * lap;
}

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= p.field_cells) { return; }

  let res = i32(p.field_res);
  let x = i32(idx) % res;
  let y = i32(idx) / res;
  let cx = u32(x);
  let cy = u32(y);
  let xm = u32(max(x - 1, 0));
  let xp = u32(min(x + 1, res - 1));
  let ym = u32(max(y - 1, 0));
  let yp = u32(min(y + 1, res - 1));

  let row = cy * p.field_res;
  let nbr = array<u32, 4>(
    row + xm,
    row + xp,
    ym * p.field_res + cx,
    yp * p.field_res + cx,
  );

  let base = idx * FIELD_CHANNELS;
  let nb = array<u32, 4>(
    nbr[0] * FIELD_CHANNELS,
    nbr[1] * FIELD_CHANNELS,
    nbr[2] * FIELD_CHANNELS,
    nbr[3] * FIELD_CHANNELS,
  );

  // Biomass feedback: supply scales with how full the world is. Without it a
  // dense body eats its patch and stops growing before it can close into a
  // shell; with it, density can hold at capacity without anyone starving.
  let fill = f32(atomicLoad(&population[0])) / max(f32(p.max_slots), 1.0);

  for (var ch = 0u; ch < FIELD_CHANNELS; ch++) {
    let c = field_in[base + ch];
    let d = base + ch;

    // Fertility is a map, not a chemical: carried through untouched.
    if (ch == CH_FERT) {
      field_out[d] = c;
      continue;
    }

    // Aggregate channel: channel 4 is the sum of all clade fields, so the sense
    // pass can find "another clade is near" with one sample instead of 24.
    if (ch == 4u) {
      var tot = 0.0;
      for (var k = CH_CLADE0; k < FIELD_CHANNELS; k++) {
        tot += field_in[base + k];
      }
      field_out[d] = max(tot, 0.0);
      continue;
    }

    // Phase field: Cahn-Hilliard. Channels 4..6 are one order parameter per aim
    // channel, so each lineage can have a domain with its own boundary. Not
    // diffusion + decay: this minimises a free energy with two wells, so the
    // field separates into domains whose boundary is a sharp interface.
    if (ch >= CH_CLADE0) {
      let mu_here = mu_at(x, y, ch);
      let lap_mu = mu_at(x - 1, y, ch) + mu_at(x + 1, y, ch)
                 + mu_at(x, y - 1, ch) + mu_at(x, y + 1, ch) - 4.0 * mu_here;
      var out = c + p.ch_mobility * p.dt * (lap_mu - p.ch_lambda * c);
      // Clade decay: relax toward 0 before this tick's deposits, so only
      // regions that keep emitting (the rim, under quorum-limited emission)
      // hold the field up. 0 = off (bitwise identical to before).
      if (p.clade_decay > 0.0) {
        out *= 1.0 - clamp(p.clade_decay * p.dt, 0.0, 1.0);
      }
      out += fixed(atomicLoad(&delta[d]));
      // Per-clade mass conservation with a deadband: remove only the mass that
      // pushes a field's mean outside ±phase_band. A full-mean projection drains
      // every positive domain a little each tick, which is why territories shrank
      // over long runs.
      let mean = f32(bitcast<i32>(atomicLoad(&phase_acc[ch - CH_CLADE0])))
               * (1.0 / PHASE_SUM_SCALE) / max(f32(p.field_cells), 1.0);
      let over = max(abs(mean) - p.phase_band, 0.0);
      let sgn = select(-1.0, 1.0, mean >= 0.0);
      out -= sgn * over * p.phase_mean_rate;
      field_out[d] = clamp(out, -0.6, 0.6);
      continue;
    }

    let lap = (field_in[nb[0] + ch] + field_in[nb[1] + ch]
             + field_in[nb[2] + ch] + field_in[nb[3] + ch]) - 4.0 * c;

    var out = c + diffusion_of(ch) * lap;
    out *= 1.0 - decay_of(ch);

    // Sunlight: food regrows everywhere, at a rate set by the cell's fertility,
    // plus a handful of moving Gaussian sources. A limited, shifting supply is
    // what makes the environment patchy and forces structure to track it —
    // uniformly regrowing food just fills the arena.
    if (ch == CH_FOOD) {
      let cellw = 1.0 / p.field_inv_cell;
      let wp = (vec2f(f32(cx), f32(cy)) + 0.5) * cellw - vec2f(p.world);
      var supply = p.sun_rate * field_in[base + CH_FERT] * (1.0 + p.biomass * fill);
      let rad = max(p.source_radius, 0.05);
      let inv2 = 1.0 / (rad * rad);
      for (var k = 0u; k < 3u; k++) {
        let ph = p.time * p.source_speed + f32(k) * 2.0944
               + f32(p.seed & 1u) * 1.7;
        let centre = vec2f(sin(ph), cos(ph * 1.3)) * p.world * 0.55;
        let dd = dot(wp - centre, wp - centre);
        let bump = max(0.0, 1.0 - dd * inv2);
        supply += p.source_amp * bump * bump;
      }
      out = min(out + supply * p.dt, p.food_max);
    }

    // Deposits and grazing from the previous tick.
    out += fixed(atomicLoad(&delta[d]));
    field_out[d] = max(out, 0.0);
  }
}
