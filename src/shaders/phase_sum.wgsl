// Global means of the clade phase fields (channels CH_CLADE0 .. FIELD_CHANNELS).
//
// Each clade channel is its own Cahn-Hilliard order parameter, so a clade can own
// a domain with its own interface. Cahn-Hilliard conserves mass and the double
// well is unstable at φ = 0, so every field's mean is pinned at zero each tick.
//
// 24 channels are reduced in six vec4 batches: one workgroup tree per batch with
// a barrier between them, which keeps the pass at 24 reads per cell.

@group(0) @binding(1) var<storage, read> field: array<f32>;
@group(0) @binding(2) var<storage, read_write> acc: array<atomic<u32>>;

var<workgroup> part: array<vec4f, 64>;

@compute @workgroup_size(64)
fn sum_phase(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let idx = gid.x;
  let base = idx * FIELD_CHANNELS;
  let in_range = idx < p.field_cells;

  for (var b = 0u; b < N_CLADES / 4u; b++) {
    let ch0 = CH_CLADE0 + b * 4u;
    var v = vec4f(0.0);
    if (in_range) {
      v = vec4f(field[base + ch0], field[base + ch0 + 1u],
                field[base + ch0 + 2u], field[base + ch0 + 3u]);
    }
    part[lid.x] = v;
    workgroupBarrier();

    var stride = 32u;
    loop {
      if (stride == 0u) { break; }
      if (lid.x < stride) {
        part[lid.x] = part[lid.x] + part[lid.x + stride];
      }
      workgroupBarrier();
      stride = stride / 2u;
    }

    if (lid.x == 0u) {
      let s = part[0] * PHASE_SUM_SCALE;
      let a = b * 4u;
      atomicAdd(&acc[a], bitcast<u32>(i32(s.x)));
      atomicAdd(&acc[a + 1u], bitcast<u32>(i32(s.y)));
      atomicAdd(&acc[a + 2u], bitcast<u32>(i32(s.z)));
      atomicAdd(&acc[a + 3u], bitcast<u32>(i32(s.w)));
    }
    workgroupBarrier();
  }
}
