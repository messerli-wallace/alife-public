"""Per-cell view of a neural checkpoint: who moves, how big their brains are, how old, how strongly they push.

    python tools/cells.py run.bin [run2.bin ...] [--layers 3]

For each checkpoint: the speed spread, then the cells split into speed bands (still < 0.02, slow, fast = the top
10%), with each band's share, brain units in use, age, energy and push strength (mean |push/pull gene| x rate).
In --spawn-push worlds newcomers start with weak push genes, so push strength separates the fresh random soup from
lineages that evolved. Reads NEUR0005 (width 32) and NEUR0006 (any width) checkpoints.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import knockout as K  # noqa: E402


def halves(words):
    h = np.empty((words.shape[0], words.shape[1] * 2), np.float32)
    h[:, 0::2] = (words & 0xFFFF).astype(np.uint16).view(np.float16)
    h[:, 1::2] = (words >> 16).astype(np.uint16).view(np.float16)
    return h


def offsets(h):
    l1w, l2w, l2rw = (100 + h) // 2, h // 2 + 1, h + 1
    off_chem = h * l1w + 36 * l2w
    off_trait = off_chem + 48
    off_l2 = off_trait + 4
    off_t2 = off_l2 + 2 * h * l2rw
    return off_chem, off_trait, off_t2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--layers", type=int, default=3, help="--brain-layers of the run (max layers)")
    ap.add_argument("--reserve", type=int, default=0, help="--spawn-reserve of the run: report the soup band and life apart")
    a = ap.parse_args()
    for path in a.ckpt:
        ck = K.Ckpt(path)
        h = ck.h
        off_chem, off_trait, off_t2 = offsets(h)
        parts = ck.parts[ck.alive]
        gen = ck.gen
        v = np.hypot(parts[:, 2], parts[:, 3])
        energy = parts[:, 4]
        age = parts[:, 5].view(np.uint32).astype(np.float64)
        tr0 = halves(gen[:, off_trait:off_trait + 1])
        t2 = halves(gen[:, off_t2:off_t2 + 2])
        h_act = np.clip(tr0[:, 1], 1, h).astype(int)
        m2 = np.clip(t2[:, 0], 0, h).astype(int) if a.layers >= 2 else 0 * h_act
        m3 = np.where(m2 > 0, np.clip(t2[:, 2], 0, h).astype(int), 0) if a.layers >= 3 else 0 * h_act
        units = h_act + m2 + m3
        ch = halves(gen[:, off_chem:off_chem + 48])
        push = np.clip(ch[:, 32:64], -2, 2)
        rate = 1.0 / (1.0 + np.exp(-ch[:, 64:96]))
        pstr = np.abs(push * rate).mean(axis=1)
        q = np.percentile(v, [10, 50, 90, 99])
        print(f"== {os.path.basename(path)}  n {len(v)}  width {h}  speed p10/50/90/99 "
              + " ".join(f"{x:.3f}" for x in q))
        fast_cut = q[2]
        bands = [("still <0.02", v < 0.02), ("slow", (v >= 0.02) & (v < fast_cut)), ("fast top10%", v >= fast_cut)]
        if a.reserve > 0:
            band = ck.alive >= ck.n - a.reserve
            bands += [("soup band", band), ("life", ~band), ("life fast", ~band & (v >= fast_cut)), ("band fast", band & (v >= fast_cut))]
        print(f"  {'band':12s} {'share':>6s} {'units':>6s} {'age':>7s} {'E':>6s} {'push':>6s} {'speed':>6s}")
        for name, m in bands:
            if m.sum() == 0:
                continue
            print(f"  {name:12s} {m.mean():6.1%} {units[m].mean():6.1f} {np.median(age[m]):7.0f} "
                  f"{energy[m].mean():6.2f} {pstr[m].mean():6.3f} {v[m].mean():6.3f}")
        # spatial clumping of the fast cells: share of fast cells whose 8 nearest grid neighbours are also fast
        pos = parts[:, :2]
        g = 64
        gi = np.clip(((pos + 1) / 2 * g).astype(int), 0, g - 1)
        cnt = np.zeros((g, g)); fcnt = np.zeros((g, g))
        np.add.at(cnt, (gi[:, 0], gi[:, 1]), 1)
        np.add.at(fcnt, (gi[:, 0], gi[:, 1]), v >= fast_cut)
        frac = np.divide(fcnt, cnt, out=np.zeros_like(fcnt), where=cnt > 0)
        occ = cnt > 0
        print(f"  fast cells per grid square: mean {frac[occ].mean():.2f}, squares >50% fast {np.mean(frac[occ] > 0.5):.1%}"
              f" (random mixing would give ~0.10 / ~0%)")
        print(f"  corr(speed, units) {np.corrcoef(v, units)[0, 1]:+.2f}   corr(speed, push) {np.corrcoef(v, pstr)[0, 1]:+.2f}"
              f"   corr(speed, age) {np.corrcoef(v, age)[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
