// Neural controller: one small evolvable net per individual, evaluated against
// that individual's genome row in the pool.
//
// The maximum topology is IN -> HIDDEN -> [HIDDEN] -> OUT, but the expressed
// architecture is a phenotype: four genes switch recurrence, mask which field
// channels are senses, mask which hidden units are active, and enable a second
// hidden layer. Unused weights are still charged upkeep, so a larger
// architecture has to earn its keep. That is what makes this open-ended rather
// than parametric — per Fraser, *"otherwise a basic MLP"*.
//
// Recurrence: the first BRAIN_STATE hidden units are stored per particle and fed
// back as inputs on the next tick. State at t is tanh(W·x_t + b) with x_t
// containing h_{t-1}: an RNN with no second weight matrix.
//
// Outputs are decisions, not just a force:
//   .xy  steering intent
//   .z   attack intent  (0..1)
//   .w   emit intent    (0..1) — writes the lineage's colour channel
//   o[4] division gate  (0..1) — reproduce.wgsl will not divide unless it fires

@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> genomes: GENOME_ARRAY;
//@genome
@group(0) @binding(3) var<storage, read> perception: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> intent: array<vec4f>;
/// Recurrent state, carried between ticks.
@group(0) @binding(5) var<storage, read_write> hidden: array<vec4f>;
/// Division gate, read by the reproduction pass.
@group(0) @binding(6) var<storage, read_write> gate: array<f32>;
/// Cached chemistry, also written for newborns by the reproduction pass.
@group(0) @binding(7) var<storage, read_write> chem: array<vec4f>;
/// Sense radius in field cells, cached so the sense pass need not read a genome.
@group(0) @binding(8) var<storage, read_write> sense_range: array<f32>;
/// Aim mixture written by the brain: three weights, normalised by the sense pass.
@group(0) @binding(9) var<storage, read_write> aim: array<vec4f>;
/// Stable clade id, inherited without mutation.
@group(0) @binding(12) var<storage, read_write> clade_id: array<f32>;
/// Per-channel chemistry: (e1, e2, e3, spare). Signed.
@group(0) @binding(10) var<storage, read_write> chem2: array<vec4f>;
/// Per-channel velocity response: (v1, v2, v3, spare).
@group(0) @binding(11) var<storage, read_write> chem3: array<vec4f>;

fn bit(mask: u32, i: u32) -> f32 {
  return f32((mask >> i) & 1u);
}

@compute @workgroup_size(256)
fn think(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.max_slots) { return; }
  let pt = particles[i];
  if (!is_alive(pt)) { return; }

  let base = pt.genome * GENOME_STRIDE;
  let p0 = perception[i * PERCEPTION_STRIDE];
  let p1 = perception[i * PERCEPTION_STRIDE + 1u];
  let p2 = perception[i * PERCEPTION_STRIDE + 2u];
  let p3 = perception[i * PERCEPTION_STRIDE + 3u];
  let p4 = perception[i * PERCEPTION_STRIDE + 4u];
  let p5 = perception[i * PERCEPTION_STRIDE + 5u];
  let st = hidden[i];

  // --- architecture phenotype --------------------------------------------
  let sense = u32(clamp(G(base + OFF_SENSE), 0.0, 1.0) * 255.0);
  let width = u32(clamp(G(base + OFF_WIDTH), 0.0, 1.0) * 4095.0);
  let recurrent = G(base + OFF_RECUR) > 0.5;
  let layered = G(base + OFF_LAYERS) > 0.5;

  // --- sensory vector -----------------------------------------------------
  // Which senses exist is evolvable: a lineage that drops a channel stops
  // paying attention to it, and can stop paying for the weights that used it.
  var x: array<f32, BRAIN_IN>;
  x[0] = pt.pos.x / p.world;
  x[1] = pt.pos.y / p.world;
  x[2] = pt.vel.x / p.max_speed;
  x[3] = pt.vel.y / p.max_speed;
  x[4] = p1.z;              // normalised own energy
  x[5] = p0.x;              // local density
  x[6] = p4.x * bit(sense, 4u);   // colour channel 4
  x[7] = p4.y * bit(sense, 5u);   // colour channel 5
  x[8] = p4.z * bit(sense, 6u);   // colour channel 6
  x[9] = p4.w * bit(sense, 7u);   // colour channel 7
  x[10] = p0.w;             // heading alignment of neighbours
  x[11] = 1.0;              // bias
  x[12] = p2.x * bit(sense, 0u);  // food
  x[13] = p2.y;             // food gradient x (still useful without food sense)
  x[14] = p2.z;             // food gradient y
  x[15] = p2.w * bit(sense, 2u);  // toxin
  x[16] = p3.x * bit(sense, 1u);  // signal
  x[17] = p3.y * bit(sense, 3u);  // fertility
  x[18] = p5.x * select(0.0, 1.0, (sense & 0xF0u) != 0u);  // colour gradient x
  x[19] = p5.y * select(0.0, 1.0, (sense & 0xF0u) != 0u);  // colour gradient y
  let rg = select(0.0, 1.0, recurrent);
  x[20] = st.x * rg;        // recurrent state
  x[21] = st.y * rg;
  x[22] = st.z * rg;
  x[23] = st.w * rg;

  // --- hidden layer -------------------------------------------------------
  var h: array<f32, BRAIN_HIDDEN>;
  for (var j = 0u; j < BRAIN_HIDDEN; j++) {
    if ((width & (1u << j)) == 0u) {
      h[j] = 0.0;
      continue;
    }
    var s = G(base + OFF_B1 + j);
    for (var k = 0u; k < BRAIN_IN; k++) {
      s += G(base + OFF_W1 + j * BRAIN_IN + k) * x[k];
    }
    h[j] = tanh(s);
  }

  // --- optional second hidden layer ---------------------------------------
  if (layered) {
    var h2: array<f32, BRAIN_HIDDEN>;
    for (var j = 0u; j < BRAIN_HIDDEN; j++) {
      var s = G(base + OFF_B3 + j);
      for (var k = 0u; k < BRAIN_HIDDEN; k++) {
        s += G(base + OFF_W3 + j * BRAIN_HIDDEN + k) * h[k];
      }
      h2[j] = tanh(s);
    }
    h = h2;
  }

  // --- output layer -------------------------------------------------------
  var o: array<f32, BRAIN_OUT>;
  for (var j = 0u; j < BRAIN_OUT; j++) {
    var s = G(base + OFF_B2 + j);
    for (var k = 0u; k < BRAIN_HIDDEN; k++) {
      s += G(base + OFF_W2 + j * BRAIN_HIDDEN + k) * h[k];
    }
    o[j] = tanh(s);
  }

  let gain = G(base + OFF_GAIN);
  let force = vec2f(o[0], o[1]) * p.brain_scale * gain;
  let attack = (o[2] + 1.0) * 0.5;
  let emit = (o[3] + 1.0) * 0.5;

  intent[i] = vec4f(force, attack, emit);
  gate[i] = (o[4] + 1.0) * 0.5;
  chem[i] = vec4f(
    G(base + OFF_AIM),
    clamp(G(base + OFF_CHEM_E), -1.0, 1.0),
    clamp(G(base + OFF_CHEM_V), -1.0, 1.0),
    clamp(G(base + OFF_SPLIT), 0.05, 0.95),
  );
  sense_range[i] = 1.0 + 7.0 * clamp(G(base + OFF_RANGE), 0.0, 1.0);
  clade_id[i] = G(base + OFF_CLADE);
  aim[i] = vec4f(
    G(base + OFF_AIM1),
    G(base + OFF_AIM2),
    G(base + OFF_AIM3),
    clamp(G(base + OFF_SETTLE), 0.0, 1.0),
  );
  chem2[i] = vec4f(
    clamp(G(base + OFF_CHEM1), -1.0, 1.0),
    clamp(G(base + OFF_CHEM2), -1.0, 1.0),
    clamp(G(base + OFF_CHEM3), -1.0, 1.0),
    0.0,
  );
  // Preserve the accumulated settle time (w) rather than resetting it.
  let settled = chem3[i].w;
  chem3[i] = vec4f(
    clamp(G(base + OFF_CHEM1 + 3), -1.0, 1.0),
    clamp(G(base + OFF_CHEM1 + 4), -1.0, 1.0),
    clamp(G(base + OFF_CHEM1 + 5), -1.0, 1.0),
    settled,
  );
  hidden[i] = vec4f(h[0], h[1], h[2], h[3]);
}

