// Integration: acceleration -> velocity -> position, plus world wrapping.
//
// Uses elastic reflection at the boundary rather than toroidal wrap so that
// "stay near the middle" is a real survival skill; wrap the world if you would
// rather have a homogeneous soup.

@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> accel: array<vec2f>;
@group(0) @binding(3) var<storage, read> intent: array<vec4f>;

@compute @workgroup_size(256)
fn integrate(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.max_slots) { return; }
  var pt = particles[i];
  if (!is_alive(pt)) { return; }

  // Pairwise forces are recomputed every tick; the brain's steering is held
  // between evaluations, giving it a slower "neural" time constant.
  var v = pt.vel + (accel[i] + intent[i].xy) * p.dt;
  if (p.damping > 0.0) {
    v = v * (1.0 - p.damping * p.dt);
  }

  let speed = length(v);
  if (speed > p.max_speed) {
    v = v * (p.max_speed / speed);
  }

  var pos = pt.pos + v * p.dt;

  // Elastic reflection keeps the population inside the arena.
  if (pos.x > p.world) { pos.x = p.world; v.x = -abs(v.x); }
  if (pos.x < -p.world) { pos.x = -p.world; v.x = abs(v.x); }
  if (pos.y > p.world) { pos.y = p.world; v.y = -abs(v.y); }
  if (pos.y < -p.world) { pos.y = -p.world; v.y = abs(v.y); }

  pt.pos = pos;
  pt.vel = v;
  particles[i] = pt;
}


