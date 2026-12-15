"""Push the body-forming family from the universe search toward fish: self-propelled bodies.

Each candidate runs like a universe-search world (30k ticks, 256²). Then its final state is
reloaded with the food sources frozen (--sun-speed 0) for --frozen ticks. Bodies that still move
as one after that are moving on their own, not trailing the food.

  --score body (default): per body, see body_score(); --score count: comets + 0.5 * swimmers
  (the count score was gamed by crowding: winners filled to capacity)
  bodies = groups of 30 or more cells; swimmer = moves coherently (pol > 0.5); comet = also elongated
  a world needs a largest group of 200 or more, so dust can't win

Parents come from the top 4 so far (initially the family w0006, w0015, w0024, w0028 from
runs/search/state.json). Each child mutates its parent with sigma 0.08 in normalised space.

  python tools/motile_search.py --n 30
"""
import argparse, json, random, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from universe_search import FIXED, TICKS, EXE, mutate  # noqa: E402

OUT = ROOT / "runs" / "search-motile"
N_MAX = 80000  # --particles in FIXED
FAMILY = ["w0000", "w0006", "w0015", "w0024", "w0028"]  # w0000 = hand-found fish settings
GRP = re.compile(r"groups (\d+)  mean (\d+)  largest (\d+)  in-groups (\d+)%  pol ([\d.]+)  swimmers (\d+)  comets (\d+)")


def groups(log):
    g = GRP.findall(log)
    if not g:
        return None
    d = dict(zip(["n", "mean", "largest", "in_groups", "pol", "swimmers", "comets"], map(float, g[-1])))
    pops = re.findall(r"pop +(\d+)", log)
    d["pop"] = float(pops[-1]) if pops else 0.0
    return d


def body_score(g):
    """Per body, so crowding can't win: the share of bodies that are moving comets, times
    body size, open space and a minimum comet count. 0..100."""
    if not g or g["n"] == 0:
        return 0.0
    frac = g["comets"] / g["n"]
    size = min(1.0, g["mean"] / 60.0)
    space = min(1.0, max(0.0, (0.75 - g["pop"] / N_MAX) / 0.35))
    enough = min(1.0, g["comets"] / 20.0)
    return round(100.0 * frac * size * space * enough, 2)


def run(p, wid, seed, frozen):
    d = OUT / wid
    d.mkdir(parents=True, exist_ok=True)
    save = (d / "end.bin").as_posix()
    flags = []
    for k, v in p.items():
        flags += [f"--{k}", str(v)]
    a1 = FIXED.split() + flags + ["--seed", str(seed), "--ticks", str(TICKS), "--save", save,
                                  "--snap", (d / "f-{t}.png").as_posix()]
    r1 = subprocess.run([str(EXE)] + a1, capture_output=True, text=True, cwd=ROOT)
    a2 = FIXED.split() + flags + ["--sun-speed", "0", "--load", save, "--ticks", str(frozen)]
    r2 = subprocess.run([str(EXE)] + a2, capture_output=True, text=True, cwd=ROOT)
    (d / "log.txt").write_text(r1.stdout + "\n=== frozen\n" + r2.stdout + r2.stderr, encoding="utf-8")
    Path(save).unlink(missing_ok=True)
    for f in d.glob("f-*.png"):  # keep only the final zoomed frame
        if not f.name.startswith(f"f-{TICKS}-zoom"):
            f.unlink()
    return groups(r1.stdout), groups(r2.stdout)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--frozen", type=int, default=6000)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--score", choices=["body", "count"], default="body")
    a = ap.parse_args()
    OUT = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    sf = OUT / "state.json"
    s = json.loads(sf.read_text()) if sf.exists() else {"worlds": []}
    if not s["worlds"]:
        base = json.loads((ROOT / "runs" / "search" / "state.json").read_text())["worlds"]
        for wid in FAMILY:
            w = next(x for x in base if x["id"] == wid)
            s["worlds"].append({"id": wid, "params": w["params"], "score": None, "parent": "family"})
    done = sum(1 for w in s["worlds"] if w["id"].startswith("m"))
    for i in range(done, done + a.n):
        # unscored family members are run first so they get a baseline score
        todo = next((w for w in s["worlds"] if w["score"] is None), None)
        if todo:
            p, parent, wid = todo["params"], "family", todo["id"]
        else:
            top = sorted(s["worlds"], key=lambda w: w["score"], reverse=True)[:4]
            par = random.choice(top)
            p, parent, wid = mutate(par["params"], 0.08), par["id"], f"m{i:03d}"
        t0 = time.time()
        g1, g2 = run(p, wid, 1000 + (int(wid[1:]) if wid[0] == "w" else 5000 + i), a.frozen)
        ok = g1 and g2 and g1["largest"] >= 200
        if not ok:
            score = 0.0
        elif a.score == "count":
            score = g2["comets"] + 0.5 * g2["swimmers"]
        else:
            score = body_score(g2)
        rec = {"id": wid, "params": p, "parent": parent, "score": score, "live": g1, "frozen": g2,
               "secs": round(time.time() - t0)}
        if todo:
            s["worlds"][s["worlds"].index(todo)] = rec
        else:
            s["worlds"].append(rec)
        sf.write_text(json.dumps(s, indent=1))
        print(f"{wid} <- {parent:>6} {rec['secs']:>4}s  live swim {g1 and int(g1['swimmers'])} "
              f"comets {g1 and int(g1['comets'])} largest {g1 and int(g1['largest'])} | frozen swim "
              f"{g2 and int(g2['swimmers'])} comets {g2 and int(g2['comets'])}  score {score:.1f}", flush=True)
        if todo:
            continue


if __name__ == "__main__":
    main()
