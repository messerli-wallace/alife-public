// Sprite rendering: one instanced quad per particle, additive blending.

struct Camera {
  sx: f32,
  sy: f32,
  exposure: f32,
  world: f32,
  field_res: f32,
  food_max: f32,
  gain: f32,
  theme: f32,   // 0 = additive glow on black, 1 = ink on paper
};

@group(0) @binding(0) var<uniform> cam: Camera;

struct VIn {
  @location(0) pos: vec2f,
  @location(1) size: f32,
  @location(2) color: vec4f,
};

struct VOut {
  @builtin(position) clip: vec4f,
  @location(0) color: vec4f,
  @location(1) uv: vec2f,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, inst: VIn) -> VOut {
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
  );
  let o = corners[vi];
  let w = inst.pos + o * inst.size;

  var out: VOut;
  out.clip = vec4f(w.x * cam.sx, w.y * cam.sy, 0.0, 1.0);
  out.color = inst.color;
  out.uv = o;
  return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4f {
  let d = length(in.uv);
  if (d > 1.0) { discard; }

  if (cam.theme > 0.5) {
    // Ink on paper: a small, hard-edged, saturated dot. No glow falloff — the
    // microscope look, where a particle is a speck rather than a light source.
    let edge = smoothstep(1.0, 0.72, d);
    return vec4f(in.color.rgb * 0.62, edge);
  }

  // Squared falloff reads as a soft point light.
  let a = (1.0 - d * d) * (1.0 - d * d);
  return vec4f(in.color.rgb * a * cam.exposure, 1.0);
}


