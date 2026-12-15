"""Re-run chosen worlds from runs/search/state.json (same params and seed) and film them.

  python tools/film_worlds.py w0006 w0028 --zoom 3 --follow w0024
"""
import argparse, json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "tools"))
from universe_search import FIXED, TICKS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ids", nargs="+")
ap.add_argument("--exe", default=str(ROOT / "target-exp4" / "release" / "alife.exe"))
ap.add_argument("--zoom", default="3")
ap.add_argument("--follow", nargs="*", default=[])
ap.add_argument("--ticks", type=int, default=TICKS)
ap.add_argument("--state", default=str(ROOT / "runs" / "search" / "state.json"))
ap.add_argument("--replay", action="store_true", help="write runs/replay/<id>.alr for tools/replay.html instead of a video")
ap.add_argument("--label", default="", help="short description shown in the replay site's list")
ap.add_argument("--frames", default="450")
ap.add_argument("--frame-every", default="4")
a = ap.parse_args()
s = json.loads(Path(a.state).read_text())
log = ROOT / "runs" / "neural" / "log"
log.mkdir(parents=True, exist_ok=True)
for wid in a.ids:
    w = next(x for x in s["worlds"] if x["id"] == wid)
    seed = 1000 + int(wid[1:]) if wid[0] == "w" else 6000 + int(wid[1:])  # motile_search mutants: m###
    args = FIXED.split() + ["--seed", str(seed), "--ticks", str(a.ticks), "--frames", a.frames, "--frame-every", a.frame_every]
    if a.replay:
        (ROOT / "runs" / "replay").mkdir(parents=True, exist_ok=True)
        args += ["--replay", str(ROOT / "runs" / "replay" / f"{wid}.alr")]
        meta = {"label": a.label or "", "search": Path(a.state).parent.name, "parent": w.get("parent"),
                "score": w.get("score", w.get("fit")), "seed": seed, "ticks before recording": a.ticks,
                "frames": f"{a.frames} × {a.frame_every} ticks", "params": w["params"]}
        (ROOT / "runs" / "replay" / f"{wid}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    else:
        args += ["--video", str(log / f"search-{wid}.mp4"), "--size", "720", "--crf", "30",
                 "--zoom", a.zoom, "--follow", "1" if wid in a.follow else "0"]
    for k, v in w["params"].items():
        args += [f"--{k}", str(v)]
    r = subprocess.run([a.exe] + args, capture_output=True, text=True, cwd=ROOT)
    print(wid, "ok" if r.returncode == 0 else r.stderr[-400:], flush=True)
