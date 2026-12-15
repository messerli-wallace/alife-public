// Neighbour interaction: pairwise particle-life forces, perception gathering,
// and predation.
//
// This pass is deliberately genome-free (affinity rows are cached in the
// particle itself) so the hot loop never touches the ~1 GB genome pool. It
// writes:
//   * accel[i]        — summed pairwise acceleration
//   * perception[3i]  — aggregate "what do I see" vector for the brain pass
//   * bite[i*2]       — energy stolen this tick
//   * bite[j*2+1]     — energy lost to predators (atomic: many attackers)
//
// Predation acts on *last tick's* attack intent. That one-tick lag is what lets
// it live inside the neighbour loop: the brain already depends on this pass for
// perception, so making it wait for a fresh decision would need a second
// neighbour scan.

@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> cell_start: array<u32>;
@group(0) @binding(3) var<storage, read> cell_items: array<u32>;
@group(0) @binding(4) var<storage, read_write> accel: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> perception: array<vec4f>;
@group(0) @binding(6) var<storage, read> intent: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> bite: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> cell_total: array<u32>;

// Classic particle-life force curve: repulsive core, tunable mid-range, zero
// beyond the radius.
// Particle-life force curve: repulsive core, an attraction band, and then —
// optionally — a repulsive tail. Without the tail, attraction never dies out
// inside the radius, so bodies grow without limit and end as solid discs. With
// it, a body stops at a preferred radius and hollows out: shells and rings.
fn curve(r: f32, a: f32, beta: f32) -> f32 {
  if (r < beta) {
    return r / beta - 1.0;
  }
  if (r < 1.0) {
    let pull = a * (1.0 - abs(2.0 * r - 1.0 - beta) / (1.0 - beta));
    let span = max(1.0 - p.shell_mid, 1e-3);
    let over = max(r - p.shell_mid, 0.0) / span;
    return pull - p.shell_repel * over * over;
  }
  return 0.0;
}

fn safe_dir(v: vec2f) -> vec2f {
  let l = length(v);
  if (l < 1e-8) { return vec2f(0.0, 0.0); }
  return v / l;
}

@compute @workgroup_size(256)
fn interact(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.max_slots) { return; }
  let pt = particles[i];
  if (!is_alive(pt)) {
    accel[i] = vec2f(0.0, 0.0);
    perception[i * PERCEPTION_STRIDE] = vec4f(0.0);
    perception[i * PERCEPTION_STRIDE + 1u] = vec4f(0.0);
    perception[i * PERCEPTION_STRIDE + 2u] = vec4f(0.0);
    perception[i * PERCEPTION_STRIDE + 5u] = vec4f(0.0);
    perception[i * PERCEPTION_STRIDE + 3u] = vec4f(0.0);
    return;
  }

  var acc = vec2f(0.0, 0.0);
  var n = 0.0;
  var d0 = 0.0;
  var d1 = 0.0;
  var d2 = 0.0;
  var d3 = 0.0;
  var align = 0.0;
  // Kin count: neighbours close enough in tag to be the same clade.
  var kin_n = 0.0;
  // Sum of neighbour energy: the *collective* wealth of this body, which is what
  // gates body-level reproduction downstream.
  var e_sum = 0.0;

  // Predation: how hard *this* creature attacks, decided last tick.
  let attack = intent[i].z;
  // Spread the attack budget over the expected neighbour count so a crowd does
  // not multiply the drain; total intake then tracks `predate_rate`, not density.
  let per_neighbour = attack * p.predate_rate * p.dt * p.inv_neighbours;

  let own_dir = safe_dir(pt.vel);

  let c = (pt.pos + vec2f(p.world)) * p.inv_cell;
  let base = vec2i(c);
  let hi = vec2i(i32(p.grid_w) - 1, i32(p.grid_h) - 1);

  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let cc = clamp(base + vec2i(dx, dy), vec2i(0, 0), hi);
      let cell = u32(cc.y) * p.grid_w + u32(cc.x);
      let count = cell_total[cell];
      let cell_base = cell_start[cell];

      for (var k = 0u; k < count; k++) {
        let j = cell_items[cell_base + k];
        if (j == i) { continue; }
        let o = particles[j];
        if (!is_alive(o)) { continue; }

        let d = o.pos - pt.pos;
        let dist = length(d);
        if (dist >= p.radius || dist < 1e-7) { continue; }

        let r = dist / p.radius;
        // Kinship by lineage tag: same clade attracts, strangers repel. This is
        // what keeps a body clonal, which body-level selection needs.
        // Threshold, not a linear ramp: random 32-bit tags sit at Hamming ~16,
        // so a linear kinship would read ~0.5 for every stranger and the force
        // would be neutral between all pairs. Only a few bits of difference count
        // as kin, which gives clades hard edges.
        let bits = f32(countOneBits(pt.tag ^ o.tag));
        let kin = 1.0 - smoothstep(2.0, 9.0, bits);
        let a = p.kin_attract * kin - p.kin_repel * (1.0 - kin);
        acc += (d / dist) * curve(r, a, p.beta);

        n += 1.0;
        switch (o.species) {
          case 0u: { d0 += 1.0; }
          case 1u: { d1 += 1.0; }
          case 2u: { d2 += 1.0; }
          default: { d3 += 1.0; }
        }
        align += dot(safe_dir(o.vel), own_dir);
        if (countOneBits(pt.tag ^ o.tag) <= 2u) {
          kin_n += 1.0;
        }
        e_sum += o.energy;

        // --- predation ----------------------------------------------------
        // Take a share of the neighbour's reserves. Capped at a quarter of what
        // it has *right now* so a single attacker cannot one-shot a victim, and
        // routed through fixed-point atomics because many attackers may target
        // the same slot in the same tick.
        if (per_neighbour > 0.0) {
          let take = min(per_neighbour, max(o.energy, 0.0) * 0.25);
          if (take > 0.0) {
            atomicAdd(&bite[i * 2u], u32(take * p.predate_efficiency * BITE_FIXED));
            atomicAdd(&bite[j * 2u + 1u], u32(take * BITE_FIXED));
          }
        }
      }
    }
  }

  // Normalising by neighbour count makes the tuning density-independent: the
  // population grows and shrinks, but the pairwise force stays comparable to
  // the neural steering instead of swamping it.
  accel[i] = acc / (n + 1.0) * p.force_scale;

  let inv = 1.0 / (n + 1.0);
  perception[i * PERCEPTION_STRIDE] = vec4f(n * p.inv_neighbours, d0 * inv, d1 * inv, align * inv);
  // Kin fraction rides in slot 2's .z (unused elsewhere): the field pass uses it
  // so commitment only compounds inside a clade's own territory.
  let kin_frac = kin_n * inv;
  perception[i * PERCEPTION_STRIDE + 5u] = vec4f(0.0, 0.0, 0.0, kin_frac);
  // .w is unused by the brain (its bias is a literal), so it carries the local
  // mean energy instead.
  perception[i * PERCEPTION_STRIDE + 1u] = vec4f(
    d2 * inv, d3 * inv, clamp(pt.energy * 0.5, 0.0, 2.0) - 1.0,
    (e_sum + pt.energy) * inv);
}





