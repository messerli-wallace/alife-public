"""Does one lineage behave differently in different places? (reaction measured within a lineage)

    python -I tools/lineage_place.py run-A.bin [more.bin ...] [--bins 64] [--regions 6] [--min 40]

Lineage = genome lineage hue (OFF_TRAIT+1, high f16), binned. Behaviour = the 32 absorb gates (act[36:68]).
For each lineage with enough cells, the world is cut into regions x regions squares, and the share of the lineage's
gate variance that lies between its regions is measured (an eta^2). The same is computed with the lineage's
positions shuffled (null: what grouping by region gives by chance). place share >> null means same-lineage cells
set their gates by where they are: behaviour reacts to place. Reported weighted by lineage size.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import knockout as K  # noqa: E402
import shuffle_test as S  # noqa: E402
from cells import halves, offsets  # noqa: E402


def eta2(g, lab):
    mu = g.mean(0)
    tot = ((g - mu) ** 2).sum()
    if tot <= 0:
        return 0.0
    btw = 0.0
    for r in np.unique(lab):
        m = lab == r
        btw += m.sum() * ((g[m].mean(0) - mu) ** 2).sum()
    return btw / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--bins", type=int, default=64)
    ap.add_argument("--regions", type=int, default=6)
    ap.add_argument("--min", type=int, default=40)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for path in a.ckpt:
        ck = K.Ckpt(path)
        _, off_trait, _ = offsets(ck.h)
        h = halves(ck.gen[:, off_trait + 1:off_trait + 2])
        lin = (h[:, 1].astype(np.float32) % 1.0)
        lb = np.minimum((lin * a.bins).astype(int), a.bins - 1)
        g = S.act_of(ck)[ck.alive, 36:68]
        pos = ck.parts[ck.alive, :2]
        reg = (np.clip(((pos + 1) / 2 * a.regions).astype(int), 0, a.regions - 1) * [1, a.regions]).sum(1)
        w = e = en = 0.0
        nl = 0
        for b in range(a.bins):
            m = lb == b
            if m.sum() < a.min or len(np.unique(reg[m])) < 2:
                continue
            gm, rm = g[m], reg[m]
            e += m.sum() * eta2(gm, rm)
            en += m.sum() * eta2(gm, rng.permutation(rm))
            w += m.sum()
            nl += 1
        if w:
            print(f"{path}: {nl} lineages over 2+ regions ({int(w)} cells): place share of gate variance "
                  f"{e / w:.3f}, null {en / w:.3f}")
        else:
            print(f"{path}: no lineage spans 2+ regions with {a.min}+ cells")


if __name__ == "__main__":
    main()
