// Genome pool GC.
//
// Rebuilds the free list out of every slot nobody references. Split into a
// reset dispatch and a strided scan dispatch so the two can never race, and so
// a million-slot pool does not have to be walked by a single thread.
//
// Running on its own dispatch is also what guarantees a slot freed this tick
// cannot be handed out again in the same tick.

@group(0) @binding(1) var<storage, read_write> genome_refs: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> genome_free: array<u32>;
@group(0) @binding(3) var<storage, read_write> counters: array<atomic<u32>>;

@compute @workgroup_size(1)
fn reset() {
  atomicStore(&counters[COUNTER_GFREE], 0u);
}

@compute @workgroup_size(128)
fn scan(@builtin(global_invocation_id) gid: vec3u) {
  let g = gid.x;
  if (g >= p.genome_capacity) { return; }
  if (atomicLoad(&genome_refs[g]) != 0u) { return; }

  let i = atomicAdd(&counters[COUNTER_GFREE], 1u);
  if (i < p.genome_capacity) {
    genome_free[i] = g;
  }
}

