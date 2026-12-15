"""Shuffle test: does a cell's behaviour follow the cell (habit) or the place (reaction)?

    python -I tools/shuffle_test.py prep  A.bin B.bin [--seed 1]   # B = A with live cells' positions permuted
    (run the engine: same args as A's run + --load B.bin --ticks 300 --save C.bin)
    python -I tools/shuffle_test.py score A.bin C.bin

Behaviour = the 32 absorb gates the net sets (act[36:68], what colour mode 4 shows). For every cell alive in A and
still alive (same slot, aged by the gap) in C, compare its gates in C with (a) its own gates in A (habit) and (b) the
gates in A of the cell that sat nearest its new spot (place). Gates are centred on the population mean first.
Reports the mean correlation for each; place >> 0 means nets react to where they are.
Control: score A against a run loaded from A itself (unshuffled). Moved cells changing more than unmoved ones (lower
habit r) means behaviour responds to surroundings; equal means the changes are internal (time, energy, noise).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import knockout as K  # noqa: E402

ACT, NL = 72, 3


def act_of(ck):
    o = ck.hl + ck.n * 32 + ck.n * NL * ck.h * 4
    return np.frombuffer(ck.raw[o:o + ck.n * ACT * 4].tobytes(), dtype=np.float32).reshape(ck.n, ACT)


def corr_rows(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "score"])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    A = K.Ckpt(a.a)
    if a.mode == "prep":
        raw = A.raw.copy()
        parts = A.parts.copy()
        idx = A.alive
        perm = np.random.default_rng(a.seed).permutation(len(idx))
        parts[idx, 0:2] = A.parts[idx[perm], 0:2]
        parts[idx, 2:4] = 0.0
        raw[A.hl:A.hl + A.n * 32] = np.frombuffer(parts.astype(np.float32).tobytes(), dtype=np.uint8)
        raw.tofile(a.b)
        print(f"wrote {a.b}: {len(idx)} live cells moved to random live cells' spots")
        return
    C = K.Ckpt(a.b)
    ga, gc = act_of(A)[:, 36:68], act_of(C)[:, 36:68]
    agea = A.parts[:, 5].view(np.uint32).astype(np.int64)
    agec = C.parts[:, 5].view(np.uint32).astype(np.int64)
    both = np.intersect1d(A.alive, C.alive)
    same = both[agec[both] >= agea[both] + 100]
    mu = ga[A.alive].mean(0)
    # who sat nearest each survivor's current spot in A
    pa = A.parts[A.alive, :2]
    g = 256
    cellof = lambda p: (np.clip(((p + 1) / 2 * g).astype(int), 0, g - 1) * [1, g]).sum(1)
    order = np.argsort(cellof(pa))
    keys = cellof(pa)[order]
    pc = C.parts[same, :2]
    kc = cellof(pc)
    j = np.clip(np.searchsorted(keys, kc), 0, len(keys) - 1)
    hit = keys[j] == kc
    resident = A.alive[order[j]]
    s = same[hit]
    own = corr_rows(gc[s] - mu, ga[s] - mu)
    plc = corr_rows(gc[s] - mu, ga[resident[hit]] - mu)
    rnd = corr_rows(gc[s] - mu, ga[np.random.default_rng(0).choice(A.alive, len(s))] - mu)
    print(f"{a.b}: {len(same)} cells survived the gap ({hit.sum()} with an old resident on their new square)")
    print(f"  behaviour now vs own before (habit)       r = {own.mean():+.3f}")
    print(f"  behaviour now vs old resident's (place)   r = {plc.mean():+.3f}")
    print(f"  behaviour now vs a random cell's (chance) r = {rnd.mean():+.3f}")


if __name__ == "__main__":
    main()
