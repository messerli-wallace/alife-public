"""Dependence knockout (Blaise: symbiogenesis = parts that need each other).

From a neural checkpoint (NEUR0005), find bodies shared by two chemistry types A and B, remove
every A cell from those bodies, and see whether B then does worse than in controls where the same
number of random cells is removed from the same bodies. B worse than control = B depends on A
(symbiosis); B better = A was a competitor.

  prep:    python -I tools/knockout.py prep run.bin outdir [--pair-rank 0] [--reps 2]
           writes outdir/ko-A.bin, ko-B.bin (reciprocal), ctl-0.bin, ctl-1.bin ... and meta.npz
  measure: python -I tools/knockout.py measure outdir a.bin [b.bin ...]
           counts A and B cells in the shared bodies' region for each checkpoint

Run each prepared checkpoint with the original arguments plus --load X --ticks T --save Y, then
measure the Y files. Types = chemistry (ev*rate, push*rate; same features as the types line),
leader clustering at radius T/2 then centroid linkage to T = 1.
"""
import argparse
import os
import numpy as np

GW, ACT, NL, H, F = 5468, 72, 3, 32, 32  # v5 (brain width 32)
OFF_CHEM = 2724
T = 1.0


def layout(h):
    """(genome words, OFF_CHEM) for brain width h, as in neural.wgsl / Lay::new."""
    l1w, l2w, l2rw = (100 + h) // 2, h // 2 + 1, h + 1
    off_chem = h * l1w + 36 * l2w
    off_t2 = off_chem + 48 + 4 + 2 * h * l2rw
    return off_t2 + 3 + F * l2w + 16 + l2w, off_chem


class Ckpt:
    def __init__(self, path):
        raw = np.fromfile(path, dtype=np.uint8)
        magic = raw[:8].tobytes()
        assert magic in (b"NEUR0005", b"NEUR0006"), "not a NEUR0005/6 checkpoint"
        # v6: one more header word, the brain width
        self.hl = 28 if magic == b"NEUR0006" else 24
        hdr = np.frombuffer(raw[8:self.hl], dtype=np.uint32)
        self.n, self.res = int(hdr[0]), int(hdr[1])
        self.h = int(hdr[4]) if self.hl == 28 else H
        self.gw, self.off_chem = layout(self.h)
        self.raw = raw
        hl = self.hl
        self.parts = np.frombuffer(raw[hl:hl + self.n * 32], dtype=np.float32).reshape(self.n, 8).copy()
        self.alive = np.where(self.parts[:, 6].view(np.uint32) != 0)[0]
        self.o_gen = raw.size - len(self.alive) * self.gw * 4
        self.gen = np.frombuffer(raw[self.o_gen:], dtype=np.uint32).reshape(-1, self.gw)  # rows = alive slots in order

    def pos(self):
        return self.parts[self.alive, :2]

    def chem(self):
        w = self.gen[:, self.off_chem:self.off_chem + 48]
        h = np.empty((w.shape[0], 96), np.float32)
        h[:, 0::2] = (w & 0xFFFF).astype(np.uint16).view(np.float16)
        h[:, 1::2] = (w >> 16).astype(np.uint16).view(np.float16)
        ev = np.clip(h[:, :32], -1, 1)
        rate = 1.0 / (1.0 + np.exp(-h[:, 64:96]))
        push = np.clip(h[:, 32:64], -2, 2)
        return np.c_[ev * rate, push * rate]

    def write(self, path, kill_rows):
        """Copy with the cells at genome rows kill_rows removed (alive 0, genome dropped)."""
        parts = self.parts.copy()
        slots = self.alive[kill_rows]
        parts[slots, 4] = 0.0
        parts[slots, 5] = 0.0
        parts[slots, 6] = 0.0
        keep = np.ones(len(self.alive), bool)
        keep[kill_rows] = False
        with open(path, "wb") as f:
            f.write(self.raw[:self.hl].tobytes())
            f.write(parts.tobytes())
            f.write(self.raw[self.hl + self.n * 32:self.o_gen].tobytes())
            f.write(self.gen[keep].tobytes())


def cluster(fs, rng, sample=4000):
    idx = rng.choice(len(fs), min(sample, len(fs)), replace=False)
    cen, cnt = [], []
    for f in fs[idx]:
        if cen:
            d = np.linalg.norm(np.array(cen) - f, axis=1)
            k = int(d.argmin())
            if d[k] < 0.5 * T:
                cnt[k] += 1
                cen[k] += (f - cen[k]) / cnt[k]
                continue
        cen.append(f.copy())
        cnt.append(1)
    cen = [np.array(c) for c in cen]
    w = list(map(float, cnt))
    while len(cen) > 1:
        c = np.array(cen)
        d = np.linalg.norm(c[:, None] - c[None], axis=2)
        np.fill_diagonal(d, np.inf)
        a, b = np.unravel_index(d.argmin(), d.shape)
        if d[a, b] >= T:
            break
        cen[a] = (cen[a] * w[a] + cen[b] * w[b]) / (w[a] + w[b])
        w[a] += w[b]
        del cen[b], w[b]
    return np.array(cen)


def assign(fs, cen):
    out = np.empty(len(fs), int)
    for s in range(0, len(fs), 20000):
        d = np.linalg.norm(fs[s:s + 20000, None] - cen[None], axis=2)
        k = d.argmin(1)
        out[s:s + 20000] = np.where(d[np.arange(len(k)), k] < T, k, -1)
    return out


G = 256  # body grid (world [-1, 1] at world_scale 1)


def grid_of(pos, res=G):
    return np.clip(((pos + 1.0) * 0.5 * res).astype(int), 0, res - 1)


def bodies(gi, res):
    """8-connected components of occupied squares (no scipy)."""
    occ = np.zeros((res, res), bool)
    occ[gi[:, 0], gi[:, 1]] = True
    lab = np.zeros((res, res), int)
    nb = 0
    for x0, y0 in zip(*np.nonzero(occ)):
        if lab[x0, y0]:
            continue
        nb += 1
        lab[x0, y0] = nb
        st = [(x0, y0)]
        while st:
            x, y = st.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    u, v = x + dx, y + dy
                    if 0 <= u < res and 0 <= v < res and occ[u, v] and not lab[u, v]:
                        lab[u, v] = nb
                        st.append((u, v))
    return lab, nb


def dilate(m, it):
    m = m.copy()
    for _ in range(it):
        p = np.pad(m, 1)
        m = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[:-2, :-2] | p[2:, 2:] | p[:-2, 2:] | p[2:, :-2]
    return m


def prep(a):
    rng = np.random.default_rng(a.seed)
    ck = Ckpt(a.ckpt)
    pos = ck.pos()
    print(f"{a.ckpt}: {len(pos)} cells, res {ck.res}, pos range {pos.min(0)} .. {pos.max(0)}")
    fs = ck.chem()
    cen = cluster(fs, rng)
    ty = assign(fs, cen)
    gi = grid_of(pos)
    lab, nb = bodies(gi, G)
    cb = lab[gi[:, 0], gi[:, 1]]
    nt = len(cen)
    share = np.bincount(ty[ty >= 0], minlength=nt) / len(ty)
    print(f"  {nt} chemistry types; shares {np.round(np.sort(share)[::-1][:8], 3)}; {nb} bodies")
    if a.whole:
        # world-wide: remove the biggest type (ko-A) or the second (ko-B) everywhere; controls remove as many
        # random cells from the whole world
        order = np.argsort(-share)
        A, B = int(order[0]), int(order[1])
        os.makedirs(a.outdir, exist_ok=True)
        np.savez(os.path.join(a.outdir, "meta.npz"), cen=cen, A=A, B=B, region=np.ones((G, G), bool))
        for name, t in (("ko-A", A), ("ko-B", B)):
            kill = np.where(ty == t)[0]
            ck.write(os.path.join(a.outdir, f"{name}.bin"), kill)
            print(f"  {name}: removed type {t} world-wide ({len(kill)} cells)")
        nk = (ty == A).sum()
        for r in range(a.reps):
            ck.write(os.path.join(a.outdir, f"ctl-{r}.bin"), rng.choice(len(ty), nk, replace=False))
            print(f"  ctl-{r}: removed {nk} random cells world-wide")
        return
    # shared bodies: >= min_body cells, two types each >= 10%
    pairs = {}
    for b in range(1, nb + 1):
        m = cb == b
        if m.sum() < a.min_body:
            continue
        c = np.bincount(ty[m & (ty >= 0)], minlength=nt) / m.sum()
        big = np.where(c >= 0.10)[0]
        for i in big:
            for j in big:
                if i < j:
                    pairs.setdefault((i, j), []).append(b)
    if not pairs:
        raise SystemExit("no body shared by two types (>=10% each)")
    rank = sorted(pairs, key=lambda p: -sum(min(((cb == b) & (ty == p[0])).sum(), ((cb == b) & (ty == p[1])).sum()) for b in pairs[p]))
    A, B = rank[min(a.pair_rank, len(rank) - 1)]
    bl = pairs[(A, B)]
    inb = np.isin(cb, bl)
    print(f"  pair {A}+{B}: {len(bl)} shared bodies, {inb.sum()} cells (A {(inb & (ty == A)).sum()}, B {(inb & (ty == B)).sum()}); {len(rank)} candidate pairs")
    os.makedirs(a.outdir, exist_ok=True)
    region = np.isin(lab, bl)
    np.savez(os.path.join(a.outdir, "meta.npz"), cen=cen, A=A, B=B, region=region)
    for name, kill in (("ko-A", np.where(inb & (ty == A))[0]), ("ko-B", np.where(inb & (ty == B))[0])):
        ck.write(os.path.join(a.outdir, f"{name}.bin"), kill)
        print(f"  {name}: removed {len(kill)}")
    pool = np.where(inb)[0]
    nk = (inb & (ty == A)).sum()
    for r in range(a.reps):
        kill = rng.choice(pool, nk, replace=False)
        ck.write(os.path.join(a.outdir, f"ctl-{r}.bin"), kill)
        print(f"  ctl-{r}: removed {nk} random cells from the shared bodies")


def measure(a):
    meta = np.load(os.path.join(a.outdir, "meta.npz"))
    cen, A, B, region = meta["cen"], int(meta["A"]), int(meta["B"]), meta["region"]
    near = dilate(region, a.dilate)
    for p in a.ckpts:
        ck = Ckpt(p)
        ty = assign(ck.chem(), cen)
        gi = grid_of(ck.pos())
        inr = near[gi[:, 0], gi[:, 1]]
        nA, nB = (inr & (ty == A)).sum(), (inr & (ty == B)).sum()
        e = ck.parts[ck.alive, 4]
        eA = e[ty == A].mean() if (ty == A).any() else float("nan")
        eB = e[ty == B].mean() if (ty == B).any() else float("nan")
        eO = e[(ty != A) & (ty != B)].mean()
        # structure: share of each type's cells sitting in bodies of >= min_body cells, and mean body size per cell
        lab, nb = bodies(gi, G)
        bl = lab[gi[:, 0], gi[:, 1]]
        size = np.bincount(bl, minlength=nb + 1)
        big = size[bl] >= a.min_body
        bA = big[ty == A].mean() if (ty == A).any() else float("nan")
        bB = big[ty == B].mean() if (ty == B).any() else float("nan")
        sA = size[bl][ty == A].mean() if (ty == A).any() else float("nan")
        sB = size[bl][ty == B].mean() if (ty == B).any() else float("nan")
        print(f"{os.path.basename(p):28s} region cells {inr.sum():6d}  A {nA:6d}  B {nB:6d}  other {(inr & (ty != A) & (ty != B)).sum():6d}  | world A {(ty == A).sum()} B {(ty == B).sum()} total {len(ty)}  | E A {eA:.3f} B {eB:.3f} other {eO:.3f}  | in big bodies A {bA:.0%} B {bB:.0%} all {big.mean():.0%}  body size A {sA:.0f} B {sB:.0f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("ckpt")
    p.add_argument("outdir")
    p.add_argument("--pair-rank", type=int, default=0)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-body", type=int, default=100)
    p.add_argument("--whole", action="store_true", help="remove the two biggest types world-wide")
    m = sub.add_parser("measure")
    m.add_argument("outdir")
    m.add_argument("ckpts", nargs="+")
    m.add_argument("--dilate", type=int, default=3)
    m.add_argument("--min-body", type=int, default=100)
    a = ap.parse_args()
    prep(a) if a.cmd == "prep" else measure(a)


if __name__ == "__main__":
    main()
