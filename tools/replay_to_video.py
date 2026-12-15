"""Render a replay (.alr) to an mp4 on the CPU, without re-running the simulation.

  python tools/replay_to_video.py runs/replay/x.alr out.mp4            # whole world
  python tools/replay_to_video.py runs/replay/x.alr out.mp4 --zoom 4   # follow the densest body

The zoomed camera moves on a damped spring and ignores small target wobble, so it never jerks.
Dots are drawn about one field cell across, as in the replay site's default.
"""
import argparse, struct, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FFMPEG = r"ffmpeg"
try:
    FONT = ImageFont.truetype("arial.ttf", 20)
except OSError:
    FONT = ImageFont.load_default()


def frames(path):
    buf = Path(path).read_bytes()
    assert buf[:4] == b"ALR1", "not an .alr replay"
    _, res, cell_r, fres = struct.unpack_from("<IIfI", buf, 4)
    o = 20
    fb = fres * fres * 3
    while o + 8 <= len(buf):
        tick, n = struct.unpack_from("<II", buf, o)
        fo, po = o + 8, o + 8 + fb
        end = po + n * 8
        if end > len(buf):
            break
        field = np.frombuffer(buf, np.uint8, fb, fo).reshape(fres, fres, 3)
        p = np.frombuffer(buf, np.uint8, n * 8, po).reshape(n, 8)
        xy = p[:, :4].copy().view(np.uint16).reshape(n, 2).astype(np.float32) / 65535.0 * 2 - 1
        yield res, tick, field, xy, p[:, 4:7]
        o = end


def disc(r):
    k = int(np.ceil(r))
    return [(dx, dy) for dy in range(-k, k + 1) for dx in range(-k, k + 1) if dx * dx + dy * dy <= r * r + 0.25]


RUST = Path(__file__).resolve().parent.parent / "target" / "release" / "render.exe"


def main():
    # The Rust port (src/bin/render.rs, `cargo build --release --bin render`) is ~30x faster: use it when built.
    import sys
    if RUST.exists() and "--debug" not in sys.argv and "--python" not in sys.argv:
        sys.exit(subprocess.call([str(RUST)] + sys.argv[1:]))
    if "--python" in sys.argv:
        sys.argv.remove("--python")
    ap = argparse.ArgumentParser()
    ap.add_argument("alr")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=720)
    ap.add_argument("--zoom", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--crf", type=int, default=30)
    ap.add_argument("--debug", action="store_true", help="print the camera path")
    ap.add_argument("--label", help="caption for the video site (written to <out>.json)")
    ap.add_argument("--field-gain", type=float, default=1.0,
                    help="brighten the chemistry field (scaled to its 99.5th percentile, then x gain)")
    ap.add_argument("--dots", choices=["full", "small", "none"], default="full",
                    help="cell dots: full size, one pixel, or hidden (chemistry only)")
    a = ap.parse_args()
    S = a.size
    ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{S}x{S}",
                           "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(a.crf), a.out],
                          stdin=subprocess.PIPE)
    cx = cy = 0.0
    tx = ty = 0.0
    vx = vy = 0.0
    first = True
    prev, gap = None, None
    for res, tick, field, xy, col in frames(a.alr):
        if prev is not None:
            d = tick - prev
            if gap is None or d < gap:
                gap = d
            if d > 4 * gap:
                first = True   # a jump to the next burst: cut, don't glide
        prev = tick
        z = a.zoom
        half = 1.0 / z
        if z > 1:
            # target: the densest 1/16-of-the-view patch, smoothed by a spring (as in the engine's record())
            h, xe, ye = np.histogram2d(xy[:, 0], xy[:, 1], bins=int(16 * z), range=[[-1, 1], [-1, 1]])
            kern = np.ones(8) / 8.0   # box blur, so a body (not one dense pixel) wins
            h = np.apply_along_axis(lambda v: np.convolve(v, kern, "same"), 0, h)
            h = np.apply_along_axis(lambda v: np.convolve(v, kern, "same"), 1, h)
            if not first:
                # within a burst, follow the body already in view: only look near the camera
                xc = (xe[:-1] + xe[1:]) / 2
                yc = (ye[:-1] + ye[1:]) / 2
                near = (np.abs(xc[:, None] - cx) < 0.5 * half) & (np.abs(yc[None, :] - cy) < 0.5 * half)
                h = np.where(near, h, -1)
            ix, iy = np.unravel_index(np.argmax(h), h.shape)
            lim = 1 - half
            nx, ny = float(np.clip((xe[ix] + xe[ix + 1]) / 2, -lim, lim)), float(np.clip((ye[iy] + ye[iy + 1]) / 2, -lim, lim))
            if first:
                cx, cy, tx, ty, first = nx, ny, nx, ny, False
            elif np.hypot(nx - tx, ny - ty) > 0.1 * 2 * half:
                tx, ty = nx, ny   # only re-aim when the best body is clearly elsewhere
            k, d, vmax = 0.02, 0.28, 0.02 * 2 * half
            vx = vx * (1 - d) + (tx - cx) * k
            vy = vy * (1 - d) + (ty - cy) * k
            sp = np.hypot(vx, vy)
            if sp > vmax:
                vx, vy = vx * vmax / sp, vy * vmax / sp
            cx = float(np.clip(cx + vx, -lim, lim))   # momentum must not carry the view off the world
            cy = float(np.clip(cy + vy, -lim, lim))
            if a.debug:
                print(f"{tick} cam {cx:+.3f} {cy:+.3f} step {np.hypot(vx, vy) / (2 * half):.4f} of view")
        # background: the field, cropped to the view and scaled up smoothly
        fres = field.shape[0]
        x0, y0 = (cx - half + 1) / 2 * fres, (cy - half + 1) / 2 * fres
        w = fres / z
        if a.field_gain != 1.0:
            f = field.astype(np.float32)
            top = max(np.percentile(f, 99.5), 1.0)
            field = np.clip(f / top * 255.0 * a.field_gain, 0, 255).astype(np.uint8)
        bg = Image.fromarray(field).resize((S, S), Image.BILINEAR, box=(x0, y0, x0 + w, y0 + w))
        img = np.asarray(bg).copy()
        # dots
        px = ((xy[:, 0] - (cx - half)) / (2 * half) * S).astype(np.int32)
        py = ((xy[:, 1] - (cy - half)) / (2 * half) * S).astype(np.int32)
        r = max(0.8, 0.5 * S / res * z)
        if a.dots == "small":
            r = 0.4
        # cull to the view first: at zoom z only ~1/z^2 of the cells can land in it, and the disc loop below
        # makes one full pass per stamp offset (r^2 of them), so this is most of the work at high zoom
        k = int(np.ceil(r)) + 1
        v = (px >= -k) & (px < S + k) & (py >= -k) & (py < S + k)
        px, py, cv = px[v], py[v], col[v]
        if a.dots != "none" and len(px):
            # every stamp of every visible cell in one scatter, into a flat RGBA-packed buffer (one u32 per pixel),
            # cells in order so a later cell covers an earlier one
            off = np.array(disc(r), np.int32)
            X = (px[:, None] + off[None, :, 0]).ravel()
            Y = (py[:, None] + off[None, :, 1]).ravel()
            pk = (cv[:, 0].astype(np.uint32) | (cv[:, 1].astype(np.uint32) << 8) | (cv[:, 2].astype(np.uint32) << 16))
            pk = np.repeat(pk, len(off))
            m = (X >= 0) & (X < S) & (Y >= 0) & (Y < S)
            flat = Y[m] * S + X[m]
            # keep the last write per pixel (np assignment with repeats is order-unspecified)
            last = np.unique(flat[::-1], return_index=True)[1]
            sel = len(flat) - 1 - last
            ii, vv = flat[sel], pk[m][sel]
            f2 = img.reshape(-1, 3)
            f2[ii, 0] = vv & 255
            f2[ii, 1] = (vv >> 8) & 255
            f2[ii, 2] = (vv >> 16) & 255
        im = Image.fromarray(img)
        ImageDraw.Draw(im).text((10, 8), f"tick {tick:,}" + (f"   {z:g}x" if z > 1 else ""),
                                fill=(230, 230, 230), font=FONT)
        ff.stdin.write(im.tobytes())
    ff.stdin.close()
    ff.wait()
    if a.label:
        import json
        Path(a.out).with_suffix(".json").write_text(json.dumps({"label": a.label, "replay": Path(a.alr).name}), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
