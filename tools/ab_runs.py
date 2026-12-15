"""A/B runs: one base world from a search state, several flag variants, several seeds.
Prints the time series of brain size (hid) and body stats, and saves a summary JSON.

  python tools/ab_runs.py --world m011 --state runs/search-motile2/state.json \
      --variant cost5e-5="--brain-cost 0.00005" --variant cost5e-6="--brain-cost 0.000005" \
      --variant free="--brain-cost 0" --seeds 2 --ticks 60000 --out runs/ab/brain-cost
"""
import argparse, json, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from universe_search import FIXED  # noqa: E402

TICK = re.compile(r"tick +(\d+)\s+pop +(\d+).*?E ([\d.]+).*?hid +([\d.]+)\s+range +([\d.]+)")
WRITE = re.compile(r"tick +\d+\s.*?write ([\d.]+)")
WRITERS = re.compile(r"writers (\d+)%")
TYPES = re.compile(r"types: chem (\d+) \(eff ([\d.]+)\)  kinds (\d+) \(eff ([\d.]+)\)")
GRP = re.compile(r"groups (\d+)  mean (\d+)  largest (\d+)  in-groups (\d+)%  pol ([\d.]+)  swimmers (\d+)  comets (\d+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--variant", action="append", required=True, help='name="extra flags"')
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed-start", type=int, default=1, help="first seed (replays/videos are made for this one)")
    ap.add_argument("--ticks", type=int, default=60000)
    ap.add_argument("--exe", default=str(ROOT / "target-exp5" / "release" / "alife.exe"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=3, help="runs at once")
    ap.add_argument("--replay", action="store_true", help="also record a whole-run replay (seed 1 only)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w = next(x for x in json.loads(Path(a.state).read_text())["worlds"] if x["id"] == a.world)
    base = []
    for k, v in w["params"].items():
        base += [f"--{k}", str(v)]
    jobs = []
    for spec in a.variant:
        name, extra = spec.split("=", 1)
        for s in range(a.seed_start, a.seed_start + a.seeds):
            jobs.append((name, extra, s))

    def one(name, extra, s):
        args = FIXED.split() + base + extra.split() + ["--seed", str(s), "--ticks", str(a.ticks)]
        tag = f"{a.world}-{name}-s{s}"
        if a.replay and s == a.seed_start:
            (ROOT / "runs" / "replay").mkdir(parents=True, exist_ok=True)
            # six bursts of real-time motion (100 frames, 10 ticks apart), one at the end of
            # each sixth of the run, so both movement and evolution show
            args += ["--replay", str(ROOT / "runs" / "replay" / f"{tag}.alr"), "--replay-during", "1",
                     "--replay-bursts", "6", "--frames", "100", "--frame-every", "10"]
            (ROOT / "runs" / "replay" / f"{tag}.json").write_text(json.dumps(
                {"label": f"{name} ({extra})", "base world": a.world, "seed": s, "params": w["params"]}, indent=1))
        t0 = time.time()
        r = subprocess.run([a.exe] + args, capture_output=True, text=True, cwd=ROOT)
        (out / f"{tag}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        ticks = [(int(t), int(p), float(e), float(h), float(rg)) for t, p, e, h, rg in TICK.findall(r.stdout)]
        g = GRP.findall(r.stdout)
        last = dict(zip(["n", "mean", "largest", "in_groups", "pol", "swimmers", "comets"], map(float, g[-1]))) if g else {}
        hid = [h for *_, h, _ in ticks]
        every = max(1, len(hid) // 6)   # six samples across the run
        writes = [float(x) for x in WRITE.findall(r.stdout)]
        writers = [int(x) for x in WRITERS.findall(r.stdout)]
        # creature kinds (bodies grouped by the chemistry types they are made of), every 5 reports
        kinds = [int(k) for _, _, k, _ in TYPES.findall(r.stdout)]
        chem = [int(c) for c, _, _, _ in TYPES.findall(r.stdout)]
        row = {"kinds_series": kinds, "chem_types_series": chem,"variant": name, "seed": s, "secs": round(time.time() - t0),
               "hid_series": [round(x, 1) for x in hid[every - 1::every]], "hid_end": hid[-1] if hid else None,
               "write_series": [round(x * 1e4, 1) for x in writes[every - 1::every]],
               "writers_series": writers, "pop_end": ticks[-1][1] if ticks else 0, "groups": last}
        if a.replay and s == a.seed_start:
            # the video site's copies: whole world, and a 4x camera on one body
            alr = ROOT / "runs" / "replay" / f"{tag}.alr"
            vid = ROOT / "runs" / "neural" / "log"
            for z, suffix, what in ((1, "", "whole world"), (4, "-zoom", "4x on one body")):
                subprocess.run([sys.executable, str(ROOT / "tools" / "replay_to_video.py"), str(alr),
                                str(vid / f"{tag}{suffix}.mp4"), "--zoom", str(z), "--fps", "15",
                                "--label", f"{name}: {extra} · {what}"], cwd=ROOT, capture_output=True)
        print(f"{tag:<28} {row['secs']:>4}s  hid {row['hid_series']}  write(1e-4) {row['write_series']}  "
              f"writers% {writers[-4:]}  kinds {kinds[::max(1, len(kinds) // 6)]}  pop {row['pop_end']}  bodies {int(last.get('n', 0))} "
              f"mean {int(last.get('mean', 0))} comets {int(last.get('comets', 0))}", flush=True)
        return row

    # several runs at once share the GPU (about 1.35x total throughput for 3 small worlds)
    with ThreadPoolExecutor(max_workers=a.parallel) as pool:
        summary = list(pool.map(lambda j: one(*j), jobs))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
