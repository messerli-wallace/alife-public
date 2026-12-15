"""ASAL-style search over `alife neural` universes (Kumar et al. 2024, arXiv 2412.17799).

Each candidate is a set of environment flags (food sources, field diffusion/decay, absorption,
aim, physics range, ...). The heritable cell rules are fixed. A candidate is run as a small world,
its snapshot frames are embedded with CLIP, and it is scored against niches built from
Fraser's own frames (research/fraser/targets/*.png) plus text prompts:

  fish, cell, tissue, colonies, foam  - target similarity (ASAL "supervised target"),
                                        relative to the other niches so palette/style cancel out
  novel                               - ASAL "illumination": distance to every other world
  every niche also gets a small ASAL "open-endedness" bonus (frames keep changing over time)

Search is MAP-Elites: one elite per niche; new worlds are mutations of a random elite
(Gaussian, sigma 0.1 in normalised parameter space, as in ASAL's GA).

  python tools/universe_search.py --hours 8                # run / resume
  python tools/universe_search.py --sheet                  # just redraw runs/search/elites.jpg
"""
import argparse, json, math, os, random, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "target-exp3" / "release" / "alife.exe"
OUT = ROOT / "runs" / "search"
TARGETS = ROOT / "research" / "fraser" / "targets"

FIXED = ("neural --particles 80000 --n-init 20000 --res 256 --colour-mode 2 --spawn-n 4 "
         "--spawn-e 0.5 --report-every 1000 --snap-zoom 2")
TICKS = 30000

# name, lo, hi, log-scale
PARAMS = [
    ("n-src", 2, 48, True), ("sun-radius", 0.015, 0.12, True), ("sun-speed", 0.0, 0.012, False),
    ("sun-amp", 0.05, 0.6, True), ("absorb-max", 0.02, 0.2, True), ("diff-min", 0.01, 0.1, True),
    ("diff-max", 0.1, 0.24, False), ("decay-min", 0.0001, 0.002, True), ("decay-max", 0.002, 0.03, True),
    ("aim-gain", 1.0, 10.0, True), ("excrete", 0.3, 0.95, False), ("phys", 0.0, 2.0, False),
    ("div-min", 0.5, 2.0, True), ("div-cost", 0.05, 0.3, True), ("lifespan", 400, 3000, True),
    ("upkeep", 0.002, 0.008, True), ("write-max", 0.001, 0.02, True), ("waste-mode", 0, 1, False),
]
INTS = {"n-src", "lifespan", "waste-mode"}

# hand-found worlds from TODO.md step 45b, as seeds
SEEDS = [
    {"n-src": 24, "sun-radius": 0.035, "sun-speed": 0.008, "sun-amp": 0.3, "absorb-max": 0.05, "diff-min": 0.05,
     "diff-max": 0.24, "decay-min": 0.0005, "decay-max": 0.01, "aim-gain": 6, "excrete": 0.9, "phys": 1.5,
     "div-min": 0.8, "div-cost": 0.1, "lifespan": 1000, "upkeep": 0.004, "write-max": 0.005, "waste-mode": 0},  # fish
    {"n-src": 48, "sun-radius": 0.035, "sun-speed": 0.003, "sun-amp": 0.2, "absorb-max": 0.05, "diff-min": 0.05,
     "diff-max": 0.24, "decay-min": 0.0005, "decay-max": 0.01, "aim-gain": 6, "excrete": 0.9, "phys": 1.5,
     "div-min": 0.8, "div-cost": 0.1, "lifespan": 1000, "upkeep": 0.004, "write-max": 0.005, "waste-mode": 0},  # kk
]

# --profile fraser: his rules (--fraser 1), turnover by evolved ageing death, predation ("or eat each
# other"), and colour = behaviour (--colour-mode 4), as in his Dec 7 replies. Seeds are the best
# hand-run figure worlds (TODO.md "Figure test").
FRASER_EXE = ROOT / "target-exp12" / "release" / "alife.exe"
FRASER_FIXED = ("neural --particles 80000 --n-init 20000 --res 128 --colour-mode 4 --spawn-n 4 --spawn-e 0.5 "
                "--report-every 1000 --snap-zoom 2 --brain-layers 3 --brain-cost 0 --fraser 1")
FRASER_PARAMS = [
    ("n-src", 4, 48, True), ("sun-radius", 0.03, 0.3, True), ("sun-speed", 0.0, 0.01, False),
    ("sun-amp", 0.08, 0.6, True), ("absorb-max", 0.02, 0.2, True), ("diff-min", 0.001, 0.08, True),
    ("diff-max", 0.08, 0.24, False), ("decay-min", 0.0001, 0.002, True), ("decay-max", 0.002, 0.03, True),
    ("phys", 0.0, 2.0, False), ("div-min", 0.5, 2.0, True), ("div-cost", 0.03, 0.3, True),
    ("upkeep", 0.002, 0.008, True), ("excrete", 0.0, 0.9, False), ("mut-rate", 0.01, 0.2, True),
    ("age-death", 0.01, 0.2, True), ("predation", 0.0005, 0.03, True), ("poison-gain", 1.0, 5.0, True),
]
_LXBA = {"n-src": 19, "sun-radius": 0.15, "sun-speed": 0.003, "sun-amp": 0.246, "absorb-max": 0.068588,
         "diff-min": 0.001, "diff-max": 0.107378, "decay-min": 0.000591, "decay-max": 0.006345, "phys": 0.45575,
         "div-min": 0.84828, "div-cost": 0.072206, "upkeep": 0.003735, "excrete": 0.6, "mut-rate": 0.03,
         "age-death": 0.05, "predation": 0.005, "poison-gain": 1.0}
FRASER_SEEDS = [_LXBA, {**_LXBA, "predation": 0.01}, {**_LXBA, "predation": 0.0005, "sun-radius": 0.3}]

NICHES = {
    "fish": (["fish_magenta", "fish_comet", "comet_sparse"],
             ["a swimming fish-shaped microorganism with a tail on a dark background",
              "a comet-shaped swarm of particles moving through space"]),
    "cell": (["cell_membrane", "cells_budding", "cells_in_carpet", "dec10_cell", "ring_body"],
             ["a single biological cell with a membrane and a nucleus under a microscope",
              "a dividing cell budding into two"]),
    "tissue": (["tissue_light", "cells_tiled_light"],
               ["plant tissue made of many packed cells under a microscope",
                "a sheet of epithelial cells"]),
    "colonies": (["colonies_dots", "petri_mix", "dec10_confetti"],
                 ["bacterial colonies growing in a petri dish", "many small colonies of microbes"]),
    "foam": (["dec10_foam", "spiral"],
             ["a slime mold network spreading", "a foam of bubbles and membranes"]),
}
NOVEL = "novel"


def norm(p):  # params -> [0,1]^d
    out = []
    for name, lo, hi, lg in PARAMS:
        v = p[name]
        out.append((math.log(max(v, 1e-9)) - math.log(lo)) / (math.log(hi) - math.log(lo)) if lg else (v - lo) / (hi - lo))
    return out


def denorm(x):
    p = {}
    for (name, lo, hi, lg), u in zip(PARAMS, x):
        u = min(max(u, 0.0), 1.0)
        v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) if lg else lo + u * (hi - lo)
        p[name] = int(round(v)) if name in INTS else round(v, 6)
    p["decay-max"] = max(p["decay-max"], p["decay-min"] * 2)
    p["diff-max"] = max(p["diff-max"], p["diff-min"])
    return p


def mutate(p, sigma=0.1):
    return denorm([u + random.gauss(0, sigma) for u in norm(p)])


# --- CLIP ---------------------------------------------------------------------------------

class Clip:
    def __init__(self):
        import torch, open_clip
        from PIL import Image, ImageOps
        self.torch, self.Image, self.ImageOps = torch, Image, ImageOps
        torch.set_num_threads(max(1, os.cpu_count() // 2))
        self.model, _, self.pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        self.model.eval()
        self.tok = open_clip.get_tokenizer("ViT-B-32")

    def load(self, path, hud=True):
        im = self.Image.open(path).convert("RGB")
        w, h = im.size
        if hud:  # drop the HUD text strip at the top
            im = im.crop((0, int(h * 0.04), w, h))
        # grayscale + autocontrast: compare structure, not our hue palette vs his
        g = self.ImageOps.autocontrast(self.ImageOps.grayscale(im), cutoff=1)
        return g.convert("RGB")

    def img(self, images):
        with self.torch.no_grad():
            x = self.torch.stack([self.pre(i) for i in images])
            z = self.model.encode_image(x)
            return (z / z.norm(dim=-1, keepdim=True)).tolist()

    def txt(self, prompts):
        with self.torch.no_grad():
            z = self.model.encode_text(self.tok(prompts))
            return (z / z.norm(dim=-1, keepdim=True)).tolist()


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


# --- one world ----------------------------------------------------------------------------

def run_world(p, wid, seed):
    d = OUT / "worlds" / wid
    d.mkdir(parents=True, exist_ok=True)
    args = FIXED.split() + ["--seed", str(seed), "--ticks", str(TICKS), "--snap", str(d / "f-{t}.png").replace("\\", "/")]
    for k, v in p.items():
        args += [f"--{k}", str(v)]
    t0 = time.time()
    r = subprocess.run([str(EXE)] + args, capture_output=True, text=True, cwd=ROOT, timeout=1800)
    log = r.stdout
    (d / "log.txt").write_text(log + r.stderr, encoding="utf-8")
    pops = [int(m) for m in re.findall(r"pop +(\d+)", log)]
    grp = re.findall(r"groups (\d+)  mean (\d+)  largest (\d+)  in-groups (\d+)%  pol ([\d.]+)  swimmers (\d+)  comets (\d+)", log)
    last = [float(x) for x in grp[-1]] if grp else [0] * 7
    frames = sorted(d.glob("f-*.png"), key=lambda f: int(re.search(r"f-(\d+)", f.name).group(1)))
    return {"dir": str(d), "secs": round(time.time() - t0), "pop": pops[-1] if pops else 0,
            "groups": dict(zip(["n", "mean", "largest", "in_groups", "pol", "swimmers", "comets"], last)),
            "full": [str(f) for f in frames if "zoom" not in f.name],
            "zoom": [str(f) for f in frames if "zoom" in f.name], "ok": r.returncode == 0}


def score(clip, w, T, P, archive_z):
    """T: niche -> list of target embeddings, P: niche -> list of prompt embeddings."""
    if not w["ok"] or w["pop"] < 500 or not w["full"]:
        return None, None
    late = w["full"][len(w["full"]) // 2:] + w["zoom"][len(w["zoom"]) // 2:]
    Z = clip.img([clip.load(f) for f in late])
    Zt = clip.img([clip.load(f) for f in w["full"]])  # time series for open-endedness
    # ASAL open-endedness: mean over t of max_{t'<t} sim, lower = more novel over time
    oe_sim = mean([max(dot(Zt[t], Zt[s]) for s in range(t)) for t in range(1, len(Zt))]) if len(Zt) > 1 else 1.0
    oe = 1.0 - oe_sim
    img = {n: max(mean([dot(z, t) for t in T[n]]) for z in Z) for n in NICHES}
    base = mean(list(img.values()))
    names = list(NICHES)
    # zero-shot text: softmax over niches of the best prompt per niche, averaged over frames
    txt = {n: 0.0 for n in names}
    for z in Z:
        logits = [100 * max(dot(z, q) for q in P[n]) for n in names]
        m = max(logits)
        e = [math.exp(l - m) for l in logits]
        for n, v in zip(names, e):
            txt[n] += v / sum(e) / len(Z)
    fit = {n: round(10 * (img[n] - base) + txt[n] + 0.5 * oe, 4) for n in names}
    fit["fish"] = round(fit["fish"] + min(0.5, 0.01 * w["groups"]["comets"]), 4)
    zf = mean_vec(Z)
    # too few worlds to judge novelty fairly: the first ones would win the niche for free
    nn = max((dot(zf, a) for a in archive_z), default=1.0) if len(archive_z) >= 16 else 1.0
    fit[NOVEL] = round(1.0 - nn + 0.5 * oe, 4)
    info = {"img": {k: round(v, 4) for k, v in img.items()}, "txt": {k: round(v, 3) for k, v in txt.items()},
            "oe": round(oe, 4)}
    return fit, (zf, info)


def mean_vec(Z):
    v = [sum(c) / len(Z) for c in zip(*Z)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


# --- archive ------------------------------------------------------------------------------

def load_state():
    f = OUT / "state.json"
    if f.exists():
        return json.loads(f.read_text())
    return {"worlds": [], "elites": {}, "next": 0}


def save_state(s):
    (OUT / "state.json").write_text(json.dumps(s, indent=1))


def keep_elite_frames(s):
    keep = {e["id"] for e in s["elites"].values()}
    wd = OUT / "worlds"
    for d in wd.iterdir() if wd.exists() else []:
        if d.name not in keep:
            shutil.rmtree(d, ignore_errors=True)


def sheet(s):
    from PIL import Image, ImageDraw
    tiles = []
    for n in list(NICHES) + [NOVEL]:
        e = s["elites"].get(n)
        if not e:
            continue
        w = next(x for x in s["worlds"] if x["id"] == e["id"])
        frames = (w["zoom"] or w["full"])
        if not frames or not Path(frames[-1]).exists():
            continue
        im = Image.open(frames[-1]).convert("RGB").resize((360, 360))
        ImageDraw.Draw(im).text((6, 340), f"{n}  {e['id']}  fit {e['fit']:.2f}", fill=(255, 255, 0))
        tiles.append(im)
    if not tiles:
        return
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (360 * cols, 360 * rows))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * 360, (i // cols) * 360))
    out.save(OUT / "elites.jpg", quality=85)


def main():
    global TICKS, OUT, EXE, FIXED, PARAMS, SEEDS, INTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["old", "fraser"], default="old")
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--init", type=int, default=24, help="random worlds before mutating elites")
    ap.add_argument("--max", type=int, default=100000)
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--ticks", type=int, default=TICKS)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    TICKS, OUT = a.ticks, Path(a.out)
    if a.profile == "fraser":
        EXE, FIXED, PARAMS, SEEDS, INTS = FRASER_EXE, FRASER_FIXED, FRASER_PARAMS, FRASER_SEEDS, {"n-src"}
    OUT.mkdir(parents=True, exist_ok=True)
    s = load_state()
    if a.sheet:
        sheet(s)
        return
    clip = Clip()
    T = {n: clip.img([clip.load(TARGETS / f"{t}.png") for t in ts]) for n, (ts, _) in NICHES.items()}
    P = {n: clip.txt(ps) for n, (_, ps) in NICHES.items()}
    archive_z = [w["z"] for w in s["worlds"] if w.get("z")]
    end = time.time() + a.hours * 3600
    while time.time() < end and s["next"] < a.max:
        i = s["next"]
        if i < len(SEEDS):
            p, parent = SEEDS[i], "seed"
        elif i < a.init or not s["elites"]:
            p, parent = denorm([random.random() for _ in PARAMS]), "random"
        else:
            niche = random.choice(list(s["elites"]))
            parent = s["elites"][niche]["id"]
            p = mutate(next(w for w in s["worlds"] if w["id"] == parent)["params"])
        wid = f"w{i:04d}"
        w = run_world(p, wid, seed=1000 + i)
        fit, extra = score(clip, w, T, P, archive_z)
        rec = {"id": wid, "parent": parent, "params": p, **{k: w[k] for k in ("pop", "groups", "full", "zoom", "secs")},
               "fit": fit}
        won = []
        if fit:
            zf, info = extra
            rec.update(info)
            rec["z"] = zf
            archive_z.append(zf)
            for n, f in fit.items():
                if n not in s["elites"] or f > s["elites"][n]["fit"]:
                    s["elites"][n] = {"id": wid, "fit": f}
                    won.append(n)
        s["worlds"].append(rec)
        s["next"] = i + 1
        keep_elite_frames(s)
        save_state(s)
        if won:
            sheet(s)
        best = max(fit, key=fit.get) if fit else "-"
        print(f"{wid} {parent:>6} {w['secs']:>4}s pop {w['pop']:>6} comets {int(w['groups']['comets']):>3} "
              f"best {best} {fit[best] if fit else 0:.2f}  elite in: {','.join(won) or '-'}", flush=True)


if __name__ == "__main__":
    main()
