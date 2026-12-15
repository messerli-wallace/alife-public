"""Run alife arms in checkpointed chunks, so a long run survives a Colab disconnect.

    python tools/colab/run_chunked.py --arms ARMS.txt --out /content/drive/MyDrive/alife-runs \
        [--total 150000] [--chunk 10000] [--parallel 4] [--exe target/release/alife] [--render]

ARMS.txt: one run per line, `name|args|label`. Args starting with `neural` are a full recipe and run as is;
otherwise they are added after tools/batch/dense.txt and soup2-base.txt, exactly like tools/batch/soup2.ps1
(later flags win). Blank lines and lines starting with # are skipped.
GPU memory: about 22 KB of genome per particle slot, so a 140k run needs ~3.5 GB and 280k ~7 GB. Keep the
runs that go at once (--parallel) within the GPU: T4 (15 GB) 1-2 small, L4 (22 GB) 3, A100 (40/80 GB) more.

Each run lives in OUT/<name>/: log.txt (all chunks' output), progress.json, the latest checkpoint ck.bin, and one
replay per chunk (r<tick>.alr). A chunk is `--load ck.bin --ticks CHUNK --save ck.bin` (the engine counts --ticks
from the loaded tick), so re-running this script after a disconnect resumes every run from its last finished chunk.
With --render, each run's last replay is rendered to OUT/<name>/<name>.mp4 (needs target/release/render).
"""
import argparse
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
LOCK = threading.Lock()


def say(msg):
    with LOCK:
        print(msg, flush=True)


def base_args():
    b = ROOT / "tools" / "batch"
    return (b / "dense.txt").read_text().split() + (b / "soup2-base.txt").read_text().split()


def run_arm(arm, a):
    name, args, label = arm
    d = Path(a.out) / name
    d.mkdir(parents=True, exist_ok=True)
    prog_f = d / "progress.json"
    prog = json.loads(prog_f.read_text()) if prog_f.exists() else {"ticks": 0, "label": label, "args": args}
    ck = d / "ck.bin"
    while prog["ticks"] < a.total:
        n = min(a.chunk, a.total - prog["ticks"])
        end = prog["ticks"] + n
        tmp = d / "ck.new.bin"
        words = args.split()
        # a full recipe (`neural ...`, as in TODO.md) runs as is; anything else goes after the dense/soup2 base
        cmd = [a.exe] + (words if words[:1] == ["neural"] else base_args() + words) + [
            "--ticks", str(n), "--save", str(tmp)]
        if end >= a.total:           # replay (~700 MB: the last 600 frames) only for the final chunk
            cmd += ["--replay", str(d / f"r{end:07d}.alr")]
        if prog["ticks"] > 0:
            cmd += ["--load", str(ck)]
        say(f"[{name}] ticks {prog['ticks']} -> {end}")
        with open(d / "log.txt", "a") as log:
            log.write(f"\n=== chunk {prog['ticks']} -> {end}\n")
            log.flush()
            r = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode != 0 or not tmp.exists():
            say(f"[{name}] chunk failed (exit {r.returncode}); see {d / 'log.txt'}")
            return name, False
        os.replace(tmp, ck)          # the checkpoint only advances once a chunk has finished
        prog["ticks"] = end
        prog_f.write_text(json.dumps(prog))
        tick_lines = [l for l in (d / "log.txt").read_text(errors="replace").splitlines() if l.startswith("tick")]
        if tick_lines:
            say(f"[{name}] {tick_lines[-1][:110]}")
    if a.render:
        alrs = sorted(d.glob("r*.alr"))
        mp4 = d / f"{name}.mp4"
        render = ROOT / "target" / "release" / "render"
        if alrs and render.exists() and not mp4.exists():
            subprocess.run([str(render), str(alrs[-1]), str(mp4), "--dots", "voronoi", "--size", "1080", "--zoom", "1",
                            "--fps", "30", "--field-gain", "0.25", "--label", f"{name}: {label}"], cwd=ROOT)
            say(f"[{name}] video {mp4}")
    return name, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--total", type=int, default=150000)
    ap.add_argument("--chunk", type=int, default=10000)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--exe", default=str(ROOT / "target" / "release" / "alife"))
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    arms = []
    for line in Path(a.arms).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split("|")
        arms.append((p[0], p[1] if len(p) > 1 else "", p[2] if len(p) > 2 else p[0]))
    say(f"{len(arms)} runs, {a.total} ticks each in chunks of {a.chunk}, {a.parallel} at a time -> {a.out}")
    with ThreadPoolExecutor(a.parallel) as ex:
        res = list(ex.map(lambda arm: run_arm(arm, a), arms))
    bad = [n for n, ok in res if not ok]
    say("all done" if not bad else f"failed: {', '.join(bad)} (re-run to retry)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
