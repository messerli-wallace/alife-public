// Spatial hash: exact counting sort.
//
// An earlier version appended particles into fixed-capacity buckets with
// `atomicAdd` and dropped whatever did not fit. That is not reproducible: when a
// bucket overflows, *which* particles are dropped depends on GPU scheduling, and
// the neighbour sums are order-sensitive, so two runs of the same seed diverge.
//
// This version never drops anyone. `count` tallies per cell, `scan` turns the
// tallies into start offsets (single thread, cheap at any grid the sim uses),
// `place` writes every alive particle into its cell's exact range, and
// `sort_cells` orders each range by slot index. The result is a canonical
// neighbour list, which is the precondition for bitwise-identical reruns.

@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> cell_count: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cell_items: array<u32>;
@group(0) @binding(4) var<storage, read_write> cell_start: array<u32>;
@group(0) @binding(5) var<storage, read_write> cell_total: array<u32>;

fn cell_of(pos: vec2f) -> u32 {
  let c = (pos + vec2f(p.world)) * p.inv_cell;
  let ci = vec2i(c);
  let hi = vec2i(i32(p.grid_w) - 1, i32(p.grid_h) - 1);
  let cl = clamp(ci, vec2i(0, 0), hi);
  return u32(cl.y) * p.grid_w + u32(cl.x);
}

@compute @workgroup_size(256)
fn count(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.max_slots) { return; }
  let pt = particles[i];
  if (!is_alive(pt)) { return; }
  atomicAdd(&cell_count[cell_of(pt.pos)], 1u);
}

/// Prefix sum over cells. Writes `cell_start` / `cell_total` and leaves
/// `cell_count` holding each cell's write cursor, so `place` can append without
/// a second tallier.
@compute @workgroup_size(1)
fn scan() {
  let cells = p.grid_w * p.grid_h;
  var run = 0u;
  for (var c = 0u; c < cells; c++) {
    let n = atomicLoad(&cell_count[c]);
    cell_start[c] = run;
    cell_total[c] = n;
    atomicStore(&cell_count[c], run);
    run += n;
  }
}

// --- parallel prefix sum ---------------------------------------------------
// The single-thread `scan` above walks every hash cell with dependent loads; at
// 150k+ slots that one thread dominated the tick. Same result, three passes:
// `scan_local` scans blocks of SCAN_BLOCK cells, `scan_blocks` scans the block
// sums (few, so one thread is fine), `scan_add` adds the block offset and seeds
// the write cursors. Pure integer arithmetic, so it is exactly the old answer.
@group(0) @binding(6) var<storage, read_write> block_sum: array<u32>;

const SCAN_BLOCK: u32 = 1024u;
var<workgroup> sh: array<u32, 256>;

@compute @workgroup_size(256)
fn scan_local(@builtin(local_invocation_id) lid: vec3u,
              @builtin(workgroup_id) wid: vec3u) {
  let cells = p.grid_w * p.grid_h;
  let t = lid.x;
  let base = wid.x * SCAN_BLOCK + t * 4u;
  var pre: array<u32, 4>;
  var s = 0u;
  for (var k = 0u; k < 4u; k++) {
    let c = base + k;
    pre[k] = s;
    if (c < cells) {
      let n = atomicLoad(&cell_count[c]);
      cell_total[c] = n;
      s += n;
    }
  }
  sh[t] = s;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off = off * 2u) {
    var add = 0u;
    if (t >= off) { add = sh[t - off]; }
    workgroupBarrier();
    sh[t] = sh[t] + add;
    workgroupBarrier();
  }
  let excl = sh[t] - s;
  for (var k = 0u; k < 4u; k++) {
    let c = base + k;
    if (c < cells) { cell_start[c] = excl + pre[k]; }
  }
  if (t == 255u) { block_sum[wid.x] = sh[255]; }
}

@compute @workgroup_size(1)
fn scan_blocks() {
  let cells = p.grid_w * p.grid_h;
  let nb = (cells + SCAN_BLOCK - 1u) / SCAN_BLOCK;
  var run = 0u;
  for (var b = 0u; b < nb; b++) {
    let s = block_sum[b];
    block_sum[b] = run;
    run += s;
  }
}

@compute @workgroup_size(256)
fn scan_add(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  if (c >= p.grid_w * p.grid_h) { return; }
  let st = cell_start[c] + block_sum[c / SCAN_BLOCK];
  cell_start[c] = st;
  atomicStore(&cell_count[c], st);
}

@compute @workgroup_size(256)
fn place(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.max_slots) { return; }
  let pt = particles[i];
  if (!is_alive(pt)) { return; }
  let cell = cell_of(pt.pos);
  let k = atomicAdd(&cell_count[cell], 1u);
  cell_items[k] = i;
}

/// Canonical bucket order: sort each cell's range by slot index.
///
/// Buckets are short (about one neighbour count plus clustering), so insertion
/// sort is the cheapest thing that is exactly ordered.
@compute @workgroup_size(64)
fn sort_cells(@builtin(global_invocation_id) gid: vec3u) {
  let cell = gid.x;
  if (cell >= p.grid_w * p.grid_h) { return; }
  let n = cell_total[cell];
  if (n < 2u) { return; }
  let base = cell_start[cell];
  for (var i = 1u; i < n; i++) {
    let v = cell_items[base + i];
    var j = i;
    loop {
      if (j == 0u) { break; }
      let prev = cell_items[base + j - 1u];
      if (prev <= v) { break; }
      cell_items[base + j] = prev;
      j -= 1u;
    }
    cell_items[base + j] = v;
  }
}
