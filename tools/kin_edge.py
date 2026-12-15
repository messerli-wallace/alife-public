"""Edge vs core biting within lineages, from a neural checkpoint (NEUR0005).

Is an edge/core difference in biting one lineage acting differently at its edge (switching),
or different lineages sitting in different places (segregation)?

Edge cells have 3+ of 8 neighbouring grid squares empty, core cells none. Lineage = genome
lineage hue (OFF_TRAIT+1, high f16), binned. Reports the overall edge-core bite gap and the
mean within-lineage gap (each lineage weighted by its cells).

usage: python -I tools/kin_edge.py ckpt.bin [--grid 256] [--bins 64] [--min 30]
"""
import argparse
import numpy as np

GW, ACT, NL, H, F = 5468, 72, 3, 32, 32
OFF_LIN = 2772 + 1
BITE = 68


def load(path):
    raw = np.fromfile(path, dtype=np.uint8)
    assert raw[:8].tobytes() == b"NEUR0005", "not a NEUR0005 checkpoint"
    for hw in (4, 8):  # header words u32 or u64
        hdr = np.frombuffer(raw[8:8 + 4 * hw], dtype=np.uint32 if hw == 4 else np.uint64)
        n, res = int(hdr[0]), int(hdr[1])
        o = 8 + 4 * hw
        parts = np.frombuffer(raw[o:o + n * 32], dtype=np.float32).reshape(n, 8)
        alive = parts[:, 6].view(np.uint32) != 0
        o += n * 32
        o_act = o + n * NL * H * 4
        # the field buffer carries extra planes (delta, predation), so place genomes from the end
        o_gen = raw.size - int(alive.sum()) * GW * 4
        if o_gen >= o_act + n * ACT * 4 + res * res * F * 4:
            act = np.frombuffer(raw[o_act:o_act + n * ACT * 4], dtype=np.float32).reshape(n, ACT)
            gen = np.frombuffer(raw[o_gen:], dtype=np.uint32).reshape(-1, GW)
            lin = (gen[:, OFF_LIN] >> 16).astype(np.uint16).view(np.float16).astype(np.float32)
            return parts[alive, :2], act[alive, BITE], lin % 1.0
    raise SystemExit("could not match the checkpoint layout")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--grid", type=int, default=256)
    ap.add_argument("--bins", type=int, default=64)
    ap.add_argument("--min", type=int, default=30)
    a = ap.parse_args()
    pos, bite, lin = load(a.ckpt)
    lo, hi = pos.min(0), pos.max(0)
    g = a.grid
    ij = np.clip(((pos - lo) / (hi - lo + 1e-9) * g).astype(int), 0, g - 1)
    occ = np.zeros((g + 2, g + 2), bool)
    occ[ij[:, 0] + 1, ij[:, 1] + 1] = True
    empty = np.zeros((g, g), int)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                empty += ~occ[1 + dx:g + 1 + dx, 1 + dy:g + 1 + dy]
    ne = empty[ij[:, 0], ij[:, 1]]
    edge, core = ne >= 3, ne == 0
    print(f"{a.ckpt}: {len(bite)} cells, edge {edge.sum()}, core {core.sum()}, mean bite {bite.mean():.3f}")
    print(f"  overall bite edge {bite[edge].mean():.3f} core {bite[core].mean():.3f} gap {bite[edge].mean() - bite[core].mean():+.3f}")
    lb = np.minimum((lin * a.bins).astype(int), a.bins - 1)
    rows, wsum, gsum = [], 0, 0.0
    for b in range(a.bins):
        m = lb == b
        e, c = m & edge, m & core
        if e.sum() >= a.min and c.sum() >= a.min:
            gap = bite[e].mean() - bite[c].mean()
            w = e.sum() + c.sum()
            rows.append((w, b, bite[e].mean(), bite[c].mean(), gap, e.sum() / w))
            wsum += w
            gsum += w * gap
    rows.sort(reverse=True)
    print(f"  lineages with {a.min}+ edge and core cells: {len(rows)}, covering {wsum} cells")
    if wsum:
        print(f"  within-lineage gap (weighted) {gsum / wsum:+.3f}")
    for w, b, be, bc, gap, ef in rows[:10]:
        print(f"    hue bin {b:2d}: {w:6d} cells, edge share {ef:.2f}, bite edge {be:.3f} core {bc:.3f} gap {gap:+.3f}")
    # Segregation part: how much of the overall gap is explained by which lineages sit at the edge
    lm = np.array([bite[lb == b].mean() if (lb == b).any() else 0 for b in range(a.bins)])
    seg = lm[lb[edge]].mean() - lm[lb[core]].mean()
    print(f"  between-lineage part (lineage mean bite, edge vs core cells) {seg:+.3f}")


if __name__ == "__main__":
    main()
