"""Blaise Agüera y Arcas's "high-order entropy" of a neural-engine checkpoint's genomes.

From "Computational Life" (Agüera y Arcas et al. 2024, arXiv 2406.19108): the Shannon entropy of a
string's symbols minus its compressed size per symbol (a stand-in for Kolmogorov complexity).
- Random noise scores about 0.
- A population of copies of one structured genome scores about its symbol entropy.
In their soups a sudden rise marks the takeover by self-replicators.

Here the string is the living cells' genomes: each f16 weight is rounded to one byte (1/16 steps,
clamped to +-8). A sample of cells is concatenated in slot order, so neighbouring slots carry no
spatial meaning. Also prints the symbol entropy and compressed bits per byte, so changes can be told
apart (more structure, or less variety).

  python -I tools/complexity.py run.bin [--sample 2000] [--seed 0]
"""
import argparse
import lzma
import math
import random
import struct
import sys

import numpy as np

GW = 5468          # genome words (2 f16 each), current version (NEUR0005)
PART = 32          # bytes per particle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    raw = open(a.bin, "rb").read()
    if raw[:8] != b"NEUR0005":
        sys.exit(f"{a.bin}: not a NEUR0005 checkpoint ({raw[:8]!r})")
    n, res, tick, per = struct.unpack_from("<4I", raw, 8)
    parts = np.frombuffer(raw, dtype=np.uint32, count=n * 8, offset=24).reshape(n, 8)
    alive = int((parts[:, 6] != 0).sum())
    # the genomes of the living cells are the last bytes of the file, in slot order
    g = np.frombuffer(raw, dtype=np.float16, count=alive * GW * 2, offset=len(raw) - alive * GW * 4)
    g = g.reshape(alive, GW * 2)
    idx = sorted(random.Random(a.seed).sample(range(alive), min(a.sample, alive)))
    q = np.clip(np.round(np.nan_to_num(g[idx].astype(np.float32)) * 16), -128, 127).astype(np.int8)
    b = q.tobytes()
    counts = np.bincount(np.frombuffer(b, dtype=np.uint8), minlength=256)
    pr = counts[counts > 0] / len(b)
    shannon = float(-(pr * np.log2(pr)).sum())
    comp = len(lzma.compress(b, preset=9 | lzma.PRESET_EXTREME)) * 8 / len(b)
    print(f"{a.bin}: tick {tick}  alive {alive}  sample {len(idx)}  symbol entropy {shannon:.3f} b/B  "
          f"compressed {comp:.3f} b/B  high-order entropy {shannon - comp:.3f}")


if __name__ == "__main__":
    main()
