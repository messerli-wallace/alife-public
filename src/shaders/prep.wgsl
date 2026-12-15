// Build the render instance list and the indirect draw arguments.
//
// Alive slots are compacted into a dense instance array with an atomic append,
// so the draw call never has to know about dead slots.

@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> instances: array<Instance>;
@group(0) @binding(3) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> indirect: array<u32>;

fn species_color(s: u32) -> vec3f {
  switch s {
    case 0u: { return vec3f(0.30, 0.72, 1.00); }
    case 1u: { return vec3f(1.00, 0.36, 0.62); }
    case 2u: { return vec3f(1.00, 0.78, 0.25); }
    default: { return vec3f(0.42, 1.00, 0.55); }
  }
}

fn pack(rgb: vec3f) -> u32 {
  let c = clamp(rgb, vec3f(0.0), vec3f(1.0)) * 255.0;
  return u32(c.x) | (u32(c.y) << 8u) | (u32(c.z) << 16u) | (255u << 24u);
}

@compute @workgroup_size(256)
fn prepare(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.max_slots) { return; }
  let pt = particles[i];
  if (!is_alive(pt)) { return; }

  let idx = atomicAdd(&counters[COUNTER_DRAW], 1u);
  if (idx >= p.max_slots) { return; }

  // Brighter and slightly larger when well fed: energy reads at a glance.
  let e = clamp(pt.energy, 0.0, 1.5);
  let brightness = 0.35 + 0.65 * min(e, 1.0);
  let size = (0.0045 + 0.0045 * min(e, 1.0)) * p.sprite_scale;

  instances[idx] = Instance(pt.pos, size, pack(species_color(pt.species) * brightness));
}

@compute @workgroup_size(1)
fn finalize() {
  let n = atomicLoad(&counters[COUNTER_DRAW]);
  indirect[0] = 6u;                        // vertex count
  indirect[1] = min(n, p.max_slots);       // instance count
  indirect[2] = 0u;                        // first vertex
  indirect[3] = 0u;                        // first instance
}



