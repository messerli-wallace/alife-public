// Reproduction with mutation.
//
// An individual above `repro_energy` may split. The child takes half the parent
// energy minus a fixed cost, so dividing is never free. Genomes live in a
// reference-counted pool: a child normally gets a mutated copy in a fresh slot,
// and identical clones share the parent's genome id. That indirection is what
// makes "one genome per individual" affordable at millions of particles — the
// population is mostly clonal, so the pool stays small.

@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> genomes: GENOME_ARRAY;
//@genome
@group(0) @binding(3) var<storage, read_write> genome_refs: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> genome_free: array<u32>;
@group(0) @binding(5) var<storage, read_write> pfree: array<u32>;
@group(0) @binding(6) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> population: array<atomic<u32>>;
// Local neighbourhood state, for body-level reproduction.
@group(0) @binding(8) var<storage, read> perception: array<vec4f>;
/// Division gate from the brain. A particle with a quiet gate does not divide,
/// however rich it is: splitting is a decision the network makes, not a
/// threshold the simulation imposes.
@group(0) @binding(9) var<storage, read> gate: array<f32>;
/// Recurrent state, cleared for the child so a newborn starts with no memory.
@group(0) @binding(10) var<storage, read_write> hidden: array<vec4f>;
/// Cached chemistry; the child gets its own immediately.
@group(0) @binding(11) var<storage, read_write> chem: array<vec4f>;
/// Sense radius, seeded for the child so its first ticks are not blind.
@group(0) @binding(12) var<storage, read_write> sense_range: array<f32>;
@group(0) @binding(13) var<storage, read_write> aim: array<vec4f>;
@group(0) @binding(14) var<storage, read_write> chem2: array<vec4f>;
@group(0) @binding(15) var<storage, read_write> chem3: array<vec4f>;
@group(0) @binding(16) var<storage, read_write> clade_id: array<f32>;
/// Staging buffer for births. `decide` writes the child here; `apply` moves it
/// into `particles`. Splitting the pass is what makes reproduction deterministic:
/// no thread reads a particle that another thread is writing in the same pass.
@group(0) @binding(17) var<storage, read_write> born: array<Particle>;

@compute @workgroup_size(256)
fn decide(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.max_slots) { return; }
  var pt = particles[i];
  if (!is_alive(pt)) { return; }

  // Body-level gate: a particle only divides when its *neighbourhood* is both
  // crowded enough to be a body and collectively rich. This makes the body the
  // unit of selection -- a prosperous loner does not divide, and a body buds
  // only when its members are doing well together, so a lineage that builds
  // well-fed bodies out-reproduces one that does not.
  let local_e = perception[i * PERCEPTION_STRIDE + 1u].w;
  // Scale-free gate: a body reproduces only when it is richer than the world
  // average. An absolute threshold would remove reproduction exactly when a
  // shrinking population needs it most; an average-relative one always lets
  // roughly half qualify, so it cannot trap the world in a death spiral.
  let alive = max(f32(atomicLoad(&population[0])), 1.0);
  let mean_e = f32(atomicLoad(&population[1])) * 0.001 / alive;
  if (local_e < mean_e * p.bud_energy) { return; }
  if (pt.energy < p.repro_energy) { return; }
  // Its own brain has to agree. The gate is a network output, so selection can
  // act on *when* a lineage divides, not just on whether it can afford to.
  if (gate[i] < p.div_gate) { return; }

  // Copy fidelity: the lineage pays energy for a lower error rate, so the
  // mutation rate is a phenotype under selection rather than a constant.
  let fid = clamp(G(pt.genome * GENOME_STRIDE + OFF_FIDELITY), 0.0, 1.0);
  let div_cost = p.repro_cost + p.fidelity_cost * fid;
  if (pt.energy <= div_cost) { return; }
  let mrate = p.mutation_rate * (1.0 - p.fidelity_mutation * fid);
  // Traits mutate at a lower *magnitude* rather than less often: frequent small
  // moves still allow drift and recovery, while high fidelity narrows the step.
  let mfac = 1.0 - p.fidelity_mutation * fid;

  let roll = rand01(pt.seed ^ (p.tick * 0x9E3779B9u) ^ 0xA5A5A5A5u);
  if (roll >= p.repro_rate * p.dt) { return; }

  // --- 1. deterministic child slot ----------------------------------------
  // child = (i + tick) mod slots is a permutation of the slot array, so no two
  // parents can collide and the choice depends only on the slot and the tick.
  // A birth succeeds only if the target slot is empty; the free fraction is
  // recycled every tick because the permutation rotates.
  let child_slot = (i + p.tick) % p.max_slots;
  if (child_slot == i) { return; }
  if (is_alive(particles[child_slot])) { return; }

  // --- 2. genome: one row per slot ----------------------------------------
  // The child slot owns genome row `child_slot`, so there is no pool to contend
  // over. `fresh` stays true: every birth writes a mutated copy of the parent.
  let child_gid = child_slot;
  let fresh = true;

  let rng = hash_u32(pt.seed ^ p.tick ^ 0xC0FFEEu);

  if (fresh) {
    let src = pt.genome * GENOME_STRIDE;
    let dst = child_gid * GENOME_STRIDE;
    for (var g = 0u; g < GENOME_USED; g++) {
      var w = G(src + g);
      if (g != OFF_SPECIES && g != OFF_GAIN && g != OFF_EMIT && g != OFF_DIET && g != OFF_CRAWL && g != OFF_FIDELITY
          && g != OFF_RECUR && g != OFF_SENSE && g != OFF_WIDTH && g != OFF_LAYERS
          && g != OFF_AIM && g != OFF_CHEM_E && g != OFF_CHEM_V && g != OFF_SPLIT && g != OFF_RANGE
          && g != OFF_AIM1 && g != OFF_AIM2 && g != OFF_AIM3
          && g != OFF_CHEM1 && g != OFF_CHEM2 && g != OFF_CHEM3 && g != OFF_SETTLE && g != OFF_CLADE) {
        let h = hash_u32(rng ^ (g * 0x85EBCA6Bu));
        if (rand01(h) < mrate) {
          let mag = rand01(hash_u32(h)) * 2.0 - 1.0;
          w = clamp(w + mag * p.mutation_scale, -6.0, 6.0);
        }
      }
      setG(dst + g, w);
    }
    // Expression genes drift every birth, scaled by copy fidelity: a faithful
    // lineage takes small steps, a sloppy one takes big ones.
    setG(dst + OFF_GAIN, clamp(
      G(src + OFF_GAIN) + (rand01(hash_u32(rng ^ 0x6A1Eu)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      2.0,
    ));
    setG(dst + OFF_EMIT, clamp(
      G(src + OFF_EMIT) + (rand01(hash_u32(rng ^ 0x5187u)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      2.0,
    ));
    setG(dst + OFF_DIET, clamp(
      G(src + OFF_DIET) + (rand01(hash_u32(rng ^ 0x0D1Eu)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      1.0,
    ));
    setG(dst + OFF_CRAWL, clamp(
      G(src + OFF_CRAWL) + (rand01(hash_u32(rng ^ 0xC2A1u)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      1.0,
    ));
    // Architecture genes. Recurrence and the second layer are switches, so their
    // mutations are also magnitude-scaled, and a lineage can drift across the
    // 0.5 threshold in either direction.
    setG(dst + OFF_RECUR, clamp(
      G(src + OFF_RECUR) + (rand01(hash_u32(rng ^ 0x2EC1u)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      1.0,
    ));
    setG(dst + OFF_LAYERS, clamp(
      G(src + OFF_LAYERS) + (rand01(hash_u32(rng ^ 0x1A3Bu)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      1.0,
    ));
    setG(dst + OFF_SENSE, clamp(
      G(src + OFF_SENSE) + (rand01(hash_u32(rng ^ 0x5E45u)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      1.0,
    ));
    setG(dst + OFF_WIDTH, clamp(
      G(src + OFF_WIDTH) + (rand01(hash_u32(rng ^ 0x77D1u)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      1.0,
    ));
    // Chemistry: aim (which channel), energy response, velocity response, and
    // how much of the estate the child gets. All signed where a sign means
    // something (food vs heat, attraction vs repulsion).
    setG(dst + OFF_AIM, clamp(
      G(src + OFF_AIM) + (rand01(hash_u32(rng ^ 0x3A17u)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      0.999,
    ));
    setG(dst + OFF_CHEM_E, clamp(
      G(src + OFF_CHEM_E) + (rand01(hash_u32(rng ^ 0x0C4Du)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      -1.0,
      1.0,
    ));
    setG(dst + OFF_CHEM_V, clamp(
      G(src + OFF_CHEM_V) + (rand01(hash_u32(rng ^ 0x9F31u)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      -1.0,
      1.0,
    ));
    setG(dst + OFF_SPLIT, clamp(
      G(src + OFF_SPLIT) + (rand01(hash_u32(rng ^ 0x5B2Du)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.05,
      0.95,
    ));
    setG(dst + OFF_RANGE, clamp(
      G(src + OFF_RANGE) + (rand01(hash_u32(rng ^ 0x6E29u)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      1.0,
    ));
    // Aim mixture: three weights, normalised in the brain when used.
    setG(dst + OFF_AIM1, clamp(
      G(src + OFF_AIM1) + (rand01(hash_u32(rng ^ 0x1C8Fu)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      1.0,
    ));
    setG(dst + OFF_AIM2, clamp(
      G(src + OFF_AIM2) + (rand01(hash_u32(rng ^ 0x2D71u)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      1.0,
    ));
    setG(dst + OFF_AIM3, clamp(
      G(src + OFF_AIM3) + (rand01(hash_u32(rng ^ 0x3E53u)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      1.0,
    ));
    // Per-channel chemistry, signed: food or poison depending on the channel.
    setG(dst + OFF_CHEM1, clamp(
      G(src + OFF_CHEM1) + (rand01(hash_u32(rng ^ 0x4F37u)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      -1.0,
      1.0,
    ));
    setG(dst + OFF_CHEM2, clamp(
      G(src + OFF_CHEM2) + (rand01(hash_u32(rng ^ 0x6B1Du)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      -1.0,
      1.0,
    ));
    setG(dst + OFF_CHEM3, clamp(
      G(src + OFF_CHEM3) + (rand01(hash_u32(rng ^ 0x7C2Fu)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      -1.0,
      1.0,
    ));
    setG(dst + OFF_SETTLE, clamp(
      G(src + OFF_SETTLE) + (rand01(hash_u32(rng ^ 0x8D41u)) * 2.0 - 1.0) * p.mutation_scale * mfac,
      0.0,
      1.0,
    ));
    // Clade identity is copied verbatim: no mutation, so territories cannot be
    // relabelled by drift.
    setG(dst + OFF_CLADE, G(src + OFF_CLADE));
    // Fidelity drifts rarely: a trait that sets the error rate cannot itself
    // mutate as fast as the errors it controls, or it could never hold a value.
    if (rand01(hash_u32(rng ^ 0x71F1u)) < 0.01) {
      setG(dst + OFF_FIDELITY, clamp(
        G(src + OFF_FIDELITY) + (rand01(hash_u32(rng ^ 0x4C1Fu)) * 2.0 - 1.0) * p.mutation_scale,
        0.0,
        1.0,
      ));
    }
    // Species drifts rarely and only a little, so clades stay recognisable.
    var sp = G(src + OFF_SPECIES);
    if (rand01(hash_u32(rng ^ 0xDEADBEEFu)) < 0.01) {
      sp = clamp(sp + (rand01(hash_u32(rng ^ 0xBEEFu)) * 2.0 - 1.0) * 0.34,
                 0.0, f32(N_SPECIES) - 0.001);
    }
    setG(dst + OFF_SPECIES, sp);
    atomicStore(&genome_refs[child_gid], 1u);
  }

  // --- 3. build the child -------------------------------------------------
  let gbase = child_gid * GENOME_STRIDE;
  let species = u32(clamp(G(gbase + OFF_SPECIES), 0.0, f32(N_SPECIES) - 1.0));

  var child: Particle;
  // Bud direction. A full-random direction re-mixes every generation, so a
  // lineage cannot hold a region. Instead the direction is inherited: the
  // lineage's own tag gives a persistent heading, the membrane tangent bends it
  // along the interface, and a narrow jitter keeps it from being a straight line.
  let tag_ang = f32(pt.tag & 0xFFu) / 255.0 * 6.2831853;
  let ang = rand01(hash_u32(pt.seed ^ 0x11u)) * 6.2831853;
  var base = vec2f(cos(tag_ang), sin(tag_ang));
  let cg = perception[i * PERCEPTION_STRIDE + 5u].xy;
  let cgl = length(cg);
  let pg = perception[i * PERCEPTION_STRIDE + 3u].zw;
  let pgl = length(pg);
  if (pgl > 1e-6) {
    let tangent = vec2f(-pg.y, pg.x) / pgl;
    base = normalize(base * 0.35 + tangent * 0.65);
  } else if (cgl > 1e-6) {
    base = -cg / cgl;
  } else {
    base = vec2f(cos(ang), sin(ang));
  }
  // Narrow jitter (±0.3 rad) rather than a uniform direction.
  let jitter = (rand01(hash_u32(pt.seed ^ 0x77u)) * 2.0 - 1.0) * 0.3;
  let cj = cos(jitter);
  let sj = sin(jitter);
  let dir = vec2f(base.x * cj - base.y * sj, base.x * sj + base.y * cj);
  child.pos = pt.pos + dir * (p.radius * 1.05);
  // Buds start at rest so they accrete onto the parent rather than drifting off.
  child.vel = pt.vel * 0.1;
  // How the estate is split is a trait: a lineage can favour small cheap
  // propagules or big well-provisioned ones.
  let split = clamp(G(gbase + OFF_SPLIT), 0.05, 0.95);
  let estate = pt.energy - div_cost;
  child.energy = estate * split;
  child.genome = child_gid;
  child.seed = hash_u32(pt.seed ^ 0x9E3779B9u ^ p.tick);
  child.flags = FLAG_ALIVE;
  child.species = species;
  child.emit = clamp(G(gbase + OFF_EMIT), 0.0, 2.0);
  child.diet = clamp(G(gbase + OFF_DIET), 0.0, 1.0);
  child.crawl = clamp(G(gbase + OFF_CRAWL), 0.0, 1.0);
  // Lineage tag is inherited almost intact -- one bit of drift in a hundred --
  // so a clade stays kin-recognisable while slowly diverging.
  child.tag = pt.tag;
  if (rand01(hash_u32(rng ^ 0x7A9Fu)) < 0.0005) {
    child.tag = pt.tag ^ (1u << (hash_u32(rng ^ 0x3B1Du) % 32u));
  }
  child.age = 0u;

  pt.energy = estate * (1.0 - split);
  particles[i] = pt;
  // Stage the child. `apply` publishes it in a later pass, so no thread can read
  // a half-written particle.
  born[child_slot] = child;
}

/// Second half of reproduction: publish staged births.
///
/// `decide` may only write its own slot and the staging buffer, so this pass is
/// a single sweep with no read/write hazard: every child it installs was fully
/// computed by the previous dispatch.
@compute @workgroup_size(256)
fn apply(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.max_slots) { return; }
  let child = born[i];
  if (!is_alive(child)) { return; }
  particles[i] = child;
  born[i] = Particle();

  // Per-slot cached state, rebuilt from the child's own genome row.
  let gbase = i * GENOME_STRIDE;
  hidden[i] = vec4f(0.0);
  chem[i] = vec4f(
    G(gbase + OFF_AIM),
    clamp(G(gbase + OFF_CHEM_E), -1.0, 1.0),
    clamp(G(gbase + OFF_CHEM_V), -1.0, 1.0),
    clamp(G(gbase + OFF_SPLIT), 0.05, 0.95),
  );
  sense_range[i] = 1.0 + 7.0 * clamp(G(gbase + OFF_RANGE), 0.0, 1.0);
  aim[i] = vec4f(
    G(gbase + OFF_AIM1),
    G(gbase + OFF_AIM2),
    G(gbase + OFF_AIM3),
    clamp(G(gbase + OFF_SETTLE), 0.0, 1.0),
  );
  chem2[i] = vec4f(
    clamp(G(gbase + OFF_CHEM1), -1.0, 1.0),
    clamp(G(gbase + OFF_CHEM2), -1.0, 1.0),
    clamp(G(gbase + OFF_CHEM3), -1.0, 1.0),
    0.0,
  );
  chem3[i] = vec4f(
    clamp(G(gbase + OFF_CHEM1 + 3), -1.0, 1.0),
    clamp(G(gbase + OFF_CHEM1 + 4), -1.0, 1.0),
    clamp(G(gbase + OFF_CHEM1 + 5), -1.0, 1.0),
    0.0,
  );
  clade_id[i] = G(gbase + OFF_CLADE);
  atomicStore(&genome_refs[i], 1u);
}













