// Field visualisation: draws the chemistry behind the particles.
//
// A world-space quad (so it lines up exactly with the particle sprite field
// under the same camera), sampling the grid straight out of its storage buffer.
// Cheap enough to leave on, and it makes trophic structure legible: where food
// has been grazed down, and where waste is accumulating.

struct Camera {
  sx: f32,
  sy: f32,
  exposure: f32,
  world: f32,
  field_res: f32,
  food_max: f32,
  gain: f32,
  theme: f32,
  // Floats per field cell. The tensor is `array<f32>` with this stride, so the
  // renderer has to know where a cell's channels start.
  field_channels: f32,
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> field: array<f32>;

struct VOut {
  @builtin(position) clip: vec4f,
  @location(0) world: vec2f,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
  );
  let w = corners[vi] * cam.world;
  var out: VOut;
  out.clip = vec4f(w.x * cam.sx, w.y * cam.sy, 0.0, 1.0);
  out.world = w;
  return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4f {
  let uv = in.world / cam.world * 0.5 + 0.5;
  let res = i32(cam.field_res);
  let cellv = clamp(vec2i(uv * f32(res)), vec2i(0, 0), vec2i(res - 1, res - 1));
  let cell = u32(cellv.y) * u32(res) + u32(cellv.x);

  let stride = u32(cam.field_channels);
  let base = cell * stride;
  let food = clamp(field[base] / cam.food_max, 0.0, 1.0);
  let toxin = clamp(field[base + 2u], 0.0, 1.0);

  // Food reads as a dim teal underlay. Squared and scaled down so a rich field
  // glows faintly instead of washing the particles out — at equilibrium food is
  // near the cap almost everywhere, and a linear ramp is far too bright.
  var rgb = vec3f(0.04, 0.30, 0.34) * food * food * 0.30;
  rgb += vec3f(0.28, 0.02, 0.03) * toxin * toxin * 0.7;

  return vec4f(rgb * cam.gain, 1.0);
}
