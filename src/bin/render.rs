//! Fast replay renderer: .alr -> mp4 (the Rust port of tools/replay_to_video.py; same camera, dots and options).
//!
//!     render <in.alr> <out.mp4> [--size 720] [--zoom 1] [--fps 20] [--crf 30] [--label TEXT]
//!            [--field-gain 1] [--dots full|small|none] [--dot-scale 1] [--threads N] [--preset medium]
//!
//! The camera path is computed in order (it is a spring that follows the densest body); the frames are then drawn
//! on all cores and piped to ffmpeg as raw RGB.
use std::io::Write;
use std::process::{Command, Stdio};

#[cfg(windows)]
const FFMPEG: &str = r"ffmpeg";
#[cfg(not(windows))]
const FFMPEG: &str = "ffmpeg";

struct Frame {
    tick: u32,
    n: usize,
    fo: usize, // field bytes offset
    po: usize, // particle bytes offset
}

fn u32_at(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }

fn disc(r: f32) -> Vec<(i32, i32)> {
    let k = r.ceil() as i32;
    let mut v = Vec::new();
    for dy in -k..=k {
        for dx in -k..=k {
            if (dx * dx + dy * dy) as f32 <= r * r + 0.25 { v.push((dx, dy)); }
        }
    }
    v
}

// 5x7 bitmap glyphs for the caption ("tick 12,345   4x"), drawn at scale 2.
fn glyph(ch: char) -> Option<[u8; 7]> {
    Some(match ch {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        't' => [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        ' ' => [0; 7],
        _ => return None,
    })
}

fn draw_text(img: &mut [u8], s: usize, x0: usize, y0: usize, text: &str) {
    let sc = 2;
    let mut x = x0;
    for ch in text.chars() {
        if let Some(g) = glyph(ch) {
            for (row, bits) in g.iter().enumerate() {
                for col in 0..5 {
                    if bits & (0x10 >> col) != 0 {
                        for oy in 0..sc {
                            for ox in 0..sc {
                                let (px, py) = (x + col * sc + ox, y0 + row * sc + oy);
                                if px < s && py < s {
                                    let o = (py * s + px) * 3;
                                    img[o..o + 3].copy_from_slice(&[230, 230, 230]);
                                }
                            }
                        }
                    }
                }
            }
        }
        x += 6 * sc;
    }
}

fn commas(n: u32) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 { out.push(','); }
        out.push(c);
    }
    out
}

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) { o.push_str(&format!("\\u{:04x}", u)); }
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

struct Opts { size: usize, zoom: f64, fps: u32, crf: u32, label: Option<String>, gain: f32, dots: String, dot_scale: f32, threads: usize, preset: String }

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut pos = Vec::new();
    let mut o = Opts { size: 720, zoom: 1.0, fps: 20, crf: 30, label: None, gain: 1.0, dots: "full".into(), dot_scale: 1.0,
        threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8), preset: "medium".into() };
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if let Some(k) = a.strip_prefix("--") {
            let v = args.get(i + 1).cloned().unwrap_or_default();
            match k {
                "size" => o.size = v.parse()?,
                "zoom" => o.zoom = v.parse()?,
                "fps" => o.fps = v.parse()?,
                "crf" => o.crf = v.parse()?,
                "label" => o.label = Some(v),
                "field-gain" => o.gain = v.parse()?,
                "dots" => o.dots = v,
                "dot-scale" => o.dot_scale = v.parse()?,
                "threads" => o.threads = v.parse()?,
                "preset" => o.preset = v,
                _ => anyhow::bail!("unknown option --{k}"),
            }
            i += 2;
        } else {
            pos.push(a.clone());
            i += 1;
        }
    }
    anyhow::ensure!(pos.len() == 2, "usage: render <in.alr> <out.mp4> [options]");
    let (inp, out) = (&pos[0], &pos[1]);
    let buf = std::fs::read(inp)?;
    anyhow::ensure!(&buf[..4] == b"ALR1", "not an .alr replay");
    let res = u32_at(&buf, 8) as f64;
    let fres = u32_at(&buf, 16) as usize;
    let fb = fres * fres * 3;
    let mut frames = Vec::new();
    let mut off = 20;
    while off + 8 <= buf.len() {
        let (tick, n) = (u32_at(&buf, off), u32_at(&buf, off + 4) as usize);
        let (fo, po) = (off + 8, off + 8 + fb);
        let end = po + n * 8;
        if end > buf.len() { break; }
        frames.push(Frame { tick, n, fo, po });
        off = end;
    }
    let xy = |f: &Frame, k: usize| -> (f32, f32) {
        let b = f.po + k * 8;
        let x = u16::from_le_bytes([buf[b], buf[b + 1]]) as f32 / 65535.0 * 2.0 - 1.0;
        let y = u16::from_le_bytes([buf[b + 2], buf[b + 3]]) as f32 / 65535.0 * 2.0 - 1.0;
        (x, y)
    };

    // Camera path (sequential spring; same rules as the Python renderer).
    let z = o.zoom;
    let half = 1.0 / z;
    let mut cams = Vec::with_capacity(frames.len());
    let (mut cx, mut cy, mut tx, mut ty, mut vx, mut vy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut first = true;
    let (mut prev, mut gap): (Option<u32>, Option<u32>) = (None, None);
    for f in &frames {
        if let Some(p) = prev {
            let d = f.tick.wrapping_sub(p);
            if gap.map_or(true, |g| d < g) { gap = Some(d); }
            if d > 4 * gap.unwrap() { first = true; }
        }
        prev = Some(f.tick);
        if z > 1.0 {
            let nb = (16.0 * z) as usize;
            let mut h = vec![0f64; nb * nb];
            for k in 0..f.n {
                let (x, y) = xy(f, k);
                let bx = (((x as f64 + 1.0) / 2.0 * nb as f64) as usize).min(nb - 1);
                let by = (((y as f64 + 1.0) / 2.0 * nb as f64) as usize).min(nb - 1);
                h[bx * nb + by] += 1.0;
            }
            // box blur of 8 along each axis (np.convolve 'same': out[i] = mean v[i-4 ..= i+3])
            let blur = |h: &Vec<f64>, along_x: bool| -> Vec<f64> {
                let mut o2 = vec![0f64; nb * nb];
                for a in 0..nb {
                    for b in 0..nb {
                        let mut s = 0.0;
                        for t in (b as i64 - 4)..=(b as i64 + 3) {
                            if t >= 0 && (t as usize) < nb {
                                s += if along_x { h[t as usize * nb + a] } else { h[a * nb + t as usize] };
                            }
                        }
                        if along_x { o2[b * nb + a] = s / 8.0; } else { o2[a * nb + b] = s / 8.0; }
                    }
                }
                o2
            };
            let h = blur(&blur(&h, true), false);
            let edge = |j: usize| -1.0 + 2.0 * j as f64 / nb as f64;
            let mut best = (f64::NEG_INFINITY, 0usize, 0usize);
            for ix in 0..nb {
                for iy in 0..nb {
                    let mut v = h[ix * nb + iy];
                    if !first {
                        let xc = (edge(ix) + edge(ix + 1)) / 2.0;
                        let yc = (edge(iy) + edge(iy + 1)) / 2.0;
                        if !((xc - cx).abs() < 0.5 * half && (yc - cy).abs() < 0.5 * half) { v = -1.0; }
                    }
                    if v > best.0 { best = (v, ix, iy); }
                }
            }
            let lim = 1.0 - half;
            let nx = ((edge(best.1) + edge(best.1 + 1)) / 2.0).clamp(-lim, lim);
            let ny = ((edge(best.2) + edge(best.2 + 1)) / 2.0).clamp(-lim, lim);
            if first {
                (cx, cy, tx, ty, first) = (nx, ny, nx, ny, false);
            } else if (nx - tx).hypot(ny - ty) > 0.1 * 2.0 * half {
                (tx, ty) = (nx, ny);
            }
            let (k, d, vmax) = (0.02, 0.28, 0.02 * 2.0 * half);
            vx = vx * (1.0 - d) + (tx - cx) * k;
            vy = vy * (1.0 - d) + (ty - cy) * k;
            let sp = vx.hypot(vy);
            if sp > vmax { vx *= vmax / sp; vy *= vmax / sp; }
            cx = (cx + vx).clamp(-lim, lim);
            cy = (cy + vy).clamp(-lim, lim);
        }
        cams.push((cx, cy));
    }

    let s = o.size;
    let mut r = (0.5 * s as f64 / res * z).max(0.8) as f32;
    if o.dots == "small" { r = 0.4; }
    r = (r * o.dot_scale).max(0.4);
    let voronoi = o.dots == "voronoi";
    let vr = (r * 1.35).max(1.2);
    let stamp = if o.dots == "none" { Vec::new() } else if voronoi { disc(vr) } else { disc(r) };
    let kpad = if voronoi { vr.ceil() as i32 + 1 } else { r.ceil() as i32 + 1 };

    let render = |fi: usize| -> Vec<u8> {
        let f = &frames[fi];
        let (cx, cy) = cams[fi];
        let field = &buf[f.fo..f.fo + fb];
        let mut gain_scale = 1.0f32;
        if o.gain != 1.0 {
            let mut v: Vec<u8> = field.to_vec();
            v.sort_unstable();
            // numpy percentile 99.5 (linear)
            let pos = 0.995 * (v.len() - 1) as f64;
            let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
            let top = (v[lo] as f64 + (v[hi] as f64 - v[lo] as f64) * (pos - lo as f64)).max(1.0);
            gain_scale = (255.0 * o.gain as f64 / top) as f32;
        }
        let fval = |x: usize, y: usize, c: usize| -> f32 {
            let v = field[(y * fres + x) * 3 + c] as f32;
            if o.gain != 1.0 { (v * gain_scale / 255.0).clamp(0.0, 1.0) * 255.0 } else { v }
        };
        let mut img = vec![0u8; s * s * 3];
        // background: the field cropped to the view, bilinear
        let x0 = (cx - half + 1.0) / 2.0 * fres as f64;
        let y0 = (cy - half + 1.0) / 2.0 * fres as f64;
        let w = fres as f64 / z;
        for py in 0..s {
            let sy = (y0 + (py as f64 + 0.5) * w / s as f64 - 0.5).clamp(0.0, (fres - 1) as f64);
            let (ya, ty2) = (sy.floor() as usize, (sy - sy.floor()) as f32);
            let yb = (ya + 1).min(fres - 1);
            for px in 0..s {
                let sx = (x0 + (px as f64 + 0.5) * w / s as f64 - 0.5).clamp(0.0, (fres - 1) as f64);
                let (xa, tx2) = (sx.floor() as usize, (sx - sx.floor()) as f32);
                let xb = (xa + 1).min(fres - 1);
                for c in 0..3 {
                    let a = fval(xa, ya, c) * (1.0 - tx2) + fval(xb, ya, c) * tx2;
                    let b = fval(xa, yb, c) * (1.0 - tx2) + fval(xb, yb, c) * tx2;
                    img[(py * s + px) * 3 + c] = (a * (1.0 - ty2) + b * ty2).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        // dots or bounded Voronoi cells (--dots voronoi)
        if voronoi {
            let (left, top) = (cx - half, cy - half);
            let sc = s as f64 / (2.0 * half);
            let vr2 = vr * vr;
            let mut d1 = vec![vr2 + 1.0f32; s * s];
            let mut d2 = vec![vr2 + 1.0f32; s * s];
            let mut vc = vec![[0u8; 3]; s * s];
            for k in 0..f.n {
                let (x, y) = xy(f, k);
                let fx = (x as f64 - left) * sc;
                let fy = (y as f64 - top) * sc;
                let px = fx.round() as i32;
                let py = fy.round() as i32;
                if px < -kpad || py < -kpad || px >= s as i32 + kpad || py >= s as i32 + kpad { continue; }
                let b = f.po + k * 8 + 4;
                let col = [buf[b], buf[b + 1], buf[b + 2]];
                for &(dx, dy) in &stamp {
                    let (X, Y) = (px + dx, py + dy);
                    if X >= 0 && Y >= 0 && (X as usize) < s && (Y as usize) < s {
                        let rx = X as f32 + 0.5 - fx as f32;
                        let ry = Y as f32 + 0.5 - fy as f32;
                        let dist2 = rx * rx + ry * ry;
                        if dist2 > vr2 { continue; }
                        let idx = Y as usize * s + X as usize;
                        if dist2 < d1[idx] {
                            d2[idx] = d1[idx];
                            d1[idx] = dist2;
                            vc[idx] = col;
                        } else if dist2 < d2[idx] {
                            d2[idx] = dist2;
                        }
                    }
                }
            }
            for idx in 0..s * s {
                if d1[idx] <= vr2 {
                    let r1 = d1[idx].sqrt();
                    let r2 = d2[idx].sqrt();
                    let seam = 0.5 * (r2 - r1);
                    let outer = vr - r1;
                    let edge = seam.min(outer);
                    let sw = (vr * 0.28).clamp(0.45, 1.35);
                    let aa = (vr * 0.22).clamp(0.40, 1.20);
                    let shade = (0.30 + 0.70 * (edge / sw).clamp(0.0, 1.0)) as f32;
                    let alpha = (outer / aa).clamp(0.0, 1.0);
                    let o2 = idx * 3;
                    for c in 0..3 {
                        let cell_v = vc[idx][c] as f32 * shade;
                        let bg_v = img[o2 + c] as f32;
                        img[o2 + c] = (bg_v * (1.0 - alpha) + cell_v * alpha).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        } else if !stamp.is_empty() {
            let (left, top) = (cx - half, cy - half);
            for k in 0..f.n {
                let (x, y) = xy(f, k);
                let px = ((x as f64 - left) / (2.0 * half) * s as f64) as i32;
                let py = ((y as f64 - top) / (2.0 * half) * s as f64) as i32;
                if px < -kpad || py < -kpad || px >= s as i32 + kpad || py >= s as i32 + kpad { continue; }
                let b = f.po + k * 8 + 4;
                let col = [buf[b], buf[b + 1], buf[b + 2]];
                for &(dx, dy) in &stamp {
                    let (X, Y) = (px + dx, py + dy);
                    if X >= 0 && Y >= 0 && (X as usize) < s && (Y as usize) < s {
                        let o2 = (Y as usize * s + X as usize) * 3;
                        img[o2..o2 + 3].copy_from_slice(&col);
                    }
                }
            }
        }
        let cap = format!("tick {}", commas(f.tick)) + &if z > 1.0 { format!("   {}x", z) } else { String::new() };
        draw_text(&mut img, s, 10, 10, &cap);
        img
    };

    let mut ff = Command::new(FFMPEG)
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{s}x{s}"),
            "-r", &o.fps.to_string(), "-i", "-", "-c:v", "libx264", "-preset", &o.preset, "-pix_fmt", "yuv420p",
            "-crf", &o.crf.to_string(), out])
        .stdin(Stdio::piped())
        .spawn()?;
    let mut stdin = ff.stdin.take().unwrap();
    let batch = o.threads.max(1) * 2;
    let mut fi = 0;
    while fi < frames.len() {
        let hi = (fi + batch).min(frames.len());
        let imgs: Vec<Vec<u8>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (fi..hi).map(|j| sc.spawn(move || render(j))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for im in imgs { stdin.write_all(&im)?; }
        fi = hi;
    }
    drop(stdin);
    anyhow::ensure!(ff.wait()?.success(), "ffmpeg failed");
    if let Some(l) = &o.label {
        let name = std::path::Path::new(inp).file_name().unwrap().to_string_lossy().to_string();
        let js = format!("{{\"label\": {}, \"replay\": {}}}", json_str(l), json_str(&name));
        std::fs::write(std::path::Path::new(out).with_extension("json"), js)?;
    }
    println!("wrote {out}");
    Ok(())
}
