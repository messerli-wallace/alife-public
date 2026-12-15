"""Motion statistics from a video (Fraser's footage or our renders), measured the same way for both.

For sampled pairs of consecutive frames: dense optical flow (Farneback) on the grey image; occupied pixels are
those brighter than the background; reports the share of occupied area that is moving (flow above a threshold,
in pixels per frame, scaled to a 720-px frame), and flow percentiles. Only uses frame pixels, so it works on
Voronoi renders and on dot renders alike.

usage: python tools/motion_stats.py VIDEO [VIDEO ...] [--pairs 40] [--move 0.5] [--skip-top 40]
"""
import argparse
import sys

import cv2
import numpy as np


def stats(path, pairs, move, skip_top):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if n < 3:
        return None
    idx = np.linspace(n * 0.05, n * 0.95 - 2, pairs).astype(int)
    moving, occ_share, p50, p90 = [], [], [], []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok1, a = cap.read()
        ok2, b = cap.read()
        if not (ok1 and ok2):
            continue
        h, w = a.shape[:2]
        sc = 720.0 / max(h, w)
        a = cv2.resize(a, (int(w * sc), int(h * sc)))
        b = cv2.resize(b, (int(w * sc), int(h * sc)))
        a, b = a[skip_top:], b[skip_top:]  # drop the HUD / caption strip
        ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        if np.array_equal(ga, gb):
            continue  # duplicated frame (timelapse padding)
        flow = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.hypot(flow[..., 0], flow[..., 1])
        bg = np.percentile(ga, 20)
        occ = ga > bg + 25
        if occ.sum() < 500:
            continue
        m = mag[occ]
        moving.append(float((m > move).mean()))
        occ_share.append(float(occ.mean()))
        p50.append(float(np.percentile(m, 50)))
        p90.append(float(np.percentile(m, 90)))
    cap.release()
    if not moving:
        return None
    return dict(frames=n, fps=fps, pairs=len(moving), moving=np.median(moving), occ=np.median(occ_share),
                p50=np.median(p50), p90=np.median(p90))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--pairs", type=int, default=40)
    ap.add_argument("--move", type=float, default=0.5, help="px/frame (at 720 px) counted as moving")
    ap.add_argument("--skip-top", type=int, default=40)
    a = ap.parse_args()
    print(f"{'video':60s} {'moving':>7s} {'occ':>5s} {'p50':>5s} {'p90':>5s} pairs")
    for v in a.videos:
        s = stats(v, a.pairs, a.move, a.skip_top)
        if s is None:
            print(f"{v[-60:]:60s} (no usable frames)")
            continue
        print(f"{v[-60:]:60s} {s['moving']*100:6.0f}% {s['occ']*100:4.0f}% {s['p50']:5.2f} {s['p90']:5.2f} {s['pairs']}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
