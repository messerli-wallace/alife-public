//! Video capture: render the simulation offscreen and pipe raw frames into
//! ffmpeg.
//!
//! Nothing here is demo-specific — it is a general recorder, so any run can be
//! turned into a clip. Frames are read back once per video frame and a small
//! bitmap-font HUD is burned in on the CPU, which keeps the numbers honest
//! without a text-rendering dependency.

use crate::cli::Args;
use crate::config::SimConfig;
use crate::gpu::{Backend, Gpu};
use crate::render::{Camera, Raster};
use crate::sim::Sim;
use anyhow::{Context, Result, bail};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

/// 5x7 bitmap font, one byte per column, LSB = top row. Covers the HUD alphabet.
const FONT: &[(char, [u8; 5])] = &[
    (' ', [0, 0, 0, 0, 0]),
    ('0', [0x3E, 0x51, 0x49, 0x45, 0x3E]),
    ('1', [0x00, 0x42, 0x7F, 0x40, 0x00]),
    ('2', [0x42, 0x61, 0x51, 0x49, 0x46]),
    ('3', [0x21, 0x41, 0x45, 0x4B, 0x31]),
    ('4', [0x18, 0x14, 0x12, 0x7F, 0x10]),
    ('5', [0x27, 0x45, 0x45, 0x45, 0x39]),
    ('6', [0x3C, 0x4A, 0x49, 0x49, 0x30]),
    ('7', [0x01, 0x71, 0x09, 0x05, 0x03]),
    ('8', [0x36, 0x49, 0x49, 0x49, 0x36]),
    ('9', [0x06, 0x49, 0x49, 0x29, 0x1E]),
    ('A', [0x7E, 0x11, 0x11, 0x11, 0x7E]),
    ('B', [0x7F, 0x49, 0x49, 0x49, 0x36]),
    ('C', [0x3E, 0x41, 0x41, 0x41, 0x22]),
    ('D', [0x7F, 0x41, 0x41, 0x22, 0x1C]),
    ('E', [0x7F, 0x49, 0x49, 0x49, 0x41]),
    ('F', [0x7F, 0x09, 0x09, 0x09, 0x01]),
    ('G', [0x3E, 0x41, 0x49, 0x49, 0x7A]),
    ('H', [0x7F, 0x08, 0x08, 0x08, 0x7F]),
    ('I', [0x00, 0x41, 0x7F, 0x41, 0x00]),
    ('J', [0x20, 0x40, 0x41, 0x3F, 0x01]),
    ('K', [0x7F, 0x08, 0x14, 0x22, 0x41]),
    ('L', [0x7F, 0x40, 0x40, 0x40, 0x40]),
    ('M', [0x7F, 0x02, 0x0C, 0x02, 0x7F]),
    ('N', [0x7F, 0x04, 0x08, 0x10, 0x7F]),
    ('O', [0x3E, 0x41, 0x41, 0x41, 0x3E]),
    ('P', [0x7F, 0x09, 0x09, 0x09, 0x06]),
    ('Q', [0x3E, 0x41, 0x51, 0x21, 0x5E]),
    ('R', [0x7F, 0x09, 0x19, 0x29, 0x46]),
    ('S', [0x46, 0x49, 0x49, 0x49, 0x31]),
    ('T', [0x01, 0x01, 0x7F, 0x01, 0x01]),
    ('U', [0x3F, 0x40, 0x40, 0x40, 0x3F]),
    ('V', [0x1F, 0x20, 0x40, 0x20, 0x1F]),
    ('W', [0x3F, 0x40, 0x38, 0x40, 0x3F]),
    ('X', [0x63, 0x14, 0x08, 0x14, 0x63]),
    ('Y', [0x07, 0x08, 0x70, 0x08, 0x07]),
    ('Z', [0x61, 0x51, 0x49, 0x45, 0x43]),
    ('.', [0x00, 0x60, 0x60, 0x00, 0x00]),
    (',', [0x00, 0x50, 0x30, 0x00, 0x00]),
    (':', [0x00, 0x36, 0x36, 0x00, 0x00]),
    ('-', [0x08, 0x08, 0x08, 0x08, 0x08]),
    ('+', [0x08, 0x08, 0x3E, 0x08, 0x08]),
    ('/', [0x20, 0x10, 0x08, 0x04, 0x02]),
    ('%', [0x62, 0x64, 0x08, 0x13, 0x23]),
    ('(', [0x00, 0x1C, 0x22, 0x41, 0x00]),
    (')', [0x00, 0x41, 0x22, 0x1C, 0x00]),
    ('#', [0x14, 0x7F, 0x14, 0x7F, 0x14]),
];

fn glyph(c: char) -> [u8; 5] {
    let up = c.to_ascii_uppercase();
    FONT.iter()
        .find(|(k, _)| *k == up)
        .map(|(_, v)| *v)
        .unwrap_or([0x7F, 0x41, 0x41, 0x41, 0x7F])
}

/// Draw `text` into an RGBA buffer. `scale` multiplies the 5x7 cell.
pub(crate) fn text(
    buf: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    scale: usize,
    text: &str,
    rgb: [u8; 3],
    alpha: f32,
) {
    let a = alpha.clamp(0.0, 1.0);
    let mut cx = x;
    for ch in text.chars() {
        if ch == '\n' {
            cx = x;
            continue;
        }
        let cols = glyph(ch);
        for (col, bits) in cols.iter().enumerate() {
            for row in 0..7 {
                if bits & (1 << row) == 0 {
                    continue;
                }
                for sy in 0..scale {
                    for sx in 0..scale {
                        let px = cx + col * scale + sx;
                        let py = y + row * scale + sy;
                        if px >= width || py >= height {
                            continue;
                        }
                        let o = (py * width + px) * 4;
                        for c in 0..3 {
                            let dst = buf[o + c] as f32;
                            buf[o + c] = (dst * (1.0 - a) + rgb[c] as f32 * a) as u8;
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

fn line(v: f32) -> String {
    format!("{v:.2}")
}

/// Darken a rectangle so overlaid text stays readable whatever is behind it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn panel(
    buf: &mut [u8],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    rgb: [u8; 3],
    alpha: f32,
) {
    let a = alpha.clamp(0.0, 1.0);
    for y in y0..y1.min(height) {
        for x in x0..x1.min(width) {
            let o = (y * width + x) * 4;
            for c in 0..3 {
                buf[o + c] = (buf[o + c] as f32 * (1.0 - a) + rgb[c] as f32 * a) as u8;
            }
        }
    }
}

pub(crate) fn ffmpeg_cmd() -> String {
    for candidate in [
        "ffmpeg".to_string(),
        r"ffmpeg".to_string(),
    ] {
        if Command::new(&candidate)
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return candidate;
        }
    }
    "ffmpeg".to_string()
}

/// Ticks to advance per video frame. One tick per frame at 60 fps is exactly
/// real time (dt = 1/60), so the clip plays at 1x throughout.
fn ticks_for(_f: usize, _frames: usize) -> u32 {
    1
}

pub fn run(cfg: SimConfig, args: &Args) -> Result<()> {
    let out = args
        .video
        .clone()
        .context("--video expects an output path")?;
    let (width, height) = args.video_size.unwrap_or((1600, 900));
    let fps = args.video_fps.unwrap_or(60.0);
    let frames = args.frames.unwrap_or(900) as usize;

    let gpu = Gpu::new(Backend::parse(args.backend.as_deref().unwrap_or("auto"))?)?;
    let mut sim = Sim::new(&gpu, cfg.clone());
    // Cached HUD field means, refreshed occasionally (per-frame readbacks leak
    // staging buffers and eventually lose the device).
    let mut hud_field = (0.0f32, 0.0f32, 0.0f32);
    if let Some(path) = &args.load {
        sim.load_state(path)?;
        println!("loaded {path}");
    }

    // Let the ecosystem settle before the camera rolls, so the clip shows a
    // living equilibrium rather than the initial transient.
    let warmup = args.warmup.unwrap_or(0);
    if warmup > 0 {
        println!("warming up for {warmup} ticks...");
        for _ in 0..warmup {
            sim.tick();
        }
    }

    // --- offscreen target ---------------------------------------------------
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("video"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: crate::capture::FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

    let camera = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("video-camera"),
        size: std::mem::size_of::<Camera>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let raster = Raster::new(&gpu.device, crate::capture::FORMAT, camera, sim.field_buffer(), cfg.light);
    raster.update(&gpu.queue, width, height, &cfg);

    let unpadded = width as usize * 4;
    let padded = unpadded.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("video-readback"),
        size: padded as u64 * height as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // --- ffmpeg -------------------------------------------------------------
    let ff = ffmpeg_cmd();
    println!("encoding with {ff}");
    let mut child = Command::new(&ff)
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            &format!("{width}x{height}"),
            "-framerate",
            &format!("{fps}"),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            out.as_str(),
        ])
        .stdin(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to start {ff}"))?;
    let mut sink = child.stdin.take().context("ffmpeg stdin unavailable")?;

    let mut frame_buf = vec![0u8; unpadded * height as usize];
    let mut stats = crate::sim::Stats::default();
    let (mut attack, mut emit) = (0.5f32, 0.5f32);
    let mut diet = 0.5f32;
    let mut crawl = 0.5f32;

    for f in 0..frames {
        let ticks = ticks_for(f, frames);
        for _ in 0..ticks {
            sim.tick();
        }
        if f % 6 == 0 {
            if let Some(s) = sim.read_stats() {
                stats = s;
            }
            let (_force, a, e, d, cr) = sim.read_intent_means();
            attack = a;
            emit = e;
            diet = d;
            crawl = cr;
        }

        // --- render -------------------------------------------------------
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("video-frame"),
            });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("video"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(raster.clear()),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            raster.record(&mut pass, &sim);
        }
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded as u32),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit([enc.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = gpu.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().context("frame readback failed")??;
        {
            let data = slice.get_mapped_range()?;
            for row in 0..height as usize {
                let src = row * padded;
                frame_buf[row * unpadded..(row + 1) * unpadded]
                    .copy_from_slice(&data[src..src + unpadded]);
            }
        }
        readback.unmap();

        // --- HUD ----------------------------------------------------------
        let t = f as f32 / frames.max(1) as f32;
        if f % 30 == 0 {
            hud_field = sim.read_field_means();
        }
        let (food, signal, toxin) = hud_field;
        let s = 3;
        let cell = 6 * s; // glyph advance in pixels
        let pad = 30;

        let lines = [
            ("TICK", format!("{}", sim.params.tick)),
            ("POP", format!("{}", stats.alive)),
            ("FOOD", line(food)),
            ("TOXIN", line(toxin)),
            ("SIGNAL", line(signal)),
            ("ATTACK", line(attack)),
            ("EMIT", line(emit)),
            ("DIET", line(diet)),
            ("CRAWL", line(crawl)),
        ];

        // Panel spans the widest line plus the title block.
        let panel_w = (pad * 2 + 8 * cell).min(width as usize);
        let panel_h = (pad * 2 + 3 * s + 8 + lines.len() * 9 * s + s * 6).min(height as usize);
        panel(&mut frame_buf, width as usize, height as usize, 0, 0, panel_w, panel_h,
              [4, 7, 14], 0.62);

        text(&mut frame_buf, width as usize, height as usize, pad, pad, s,
             "ALIFE", [190, 240, 255], 0.97);
        text(&mut frame_buf, width as usize, height as usize, pad, pad + 8 * s, s * 2 / 3,
             "NEURAL CONTROLLERS", [110, 160, 195], 0.9);

        let y0 = pad + 20 * s;
        for (i, (label, value)) in lines.iter().enumerate() {
            let y = y0 + i * 9 * s;
            text(&mut frame_buf, width as usize, height as usize, pad, y, s,
                 label, [120, 165, 190], 0.95);
            text(&mut frame_buf, width as usize, height as usize, pad + 7 * cell, y, s,
                 value, [225, 235, 240], 0.95);
        }

        // Clade composition bar: four species, proportional widths.
        let total: u32 = stats.species.iter().sum::<u32>().max(1);
        let bar_h = 16;
        let bar_y = height as usize - pad - bar_h;
        let bar_w = (width as usize).saturating_sub(pad * 2);
        panel(&mut frame_buf, width as usize, height as usize, pad, bar_y - 6,
              pad + bar_w, bar_y + bar_h + 4, [4, 7, 14], 0.55);
        let colors: [[u8; 3]; 4] = [
            [77, 184, 255],
            [255, 92, 158],
            [255, 199, 64],
            [107, 255, 140],
        ];
        let mut x = pad;
        for (i, count) in stats.species.iter().enumerate() {
            let seg = (bar_w as f32 * (*count as f32 / total as f32)) as usize;
            for dy in 0..bar_h {
                for dx in 0..seg.min((width as usize).saturating_sub(x)) {
                    let o = ((bar_y + dy) * width as usize + x + dx) * 4;
                    if o + 3 < frame_buf.len() {
                        frame_buf[o] = (frame_buf[o] as f32 * 0.2 + colors[i][0] as f32 * 0.8) as u8;
                        frame_buf[o + 1] =
                            (frame_buf[o + 1] as f32 * 0.2 + colors[i][1] as f32 * 0.8) as u8;
                        frame_buf[o + 2] =
                            (frame_buf[o + 2] as f32 * 0.2 + colors[i][2] as f32 * 0.8) as u8;
                    }
                }
            }
            x += seg;
        }

        // Title card fades out over the first second and a half.
        if t < 0.06 {
            let a = 1.0 - t / 0.06;
            let big = 10;
            let tw = 5 * 6 * big;
            text(&mut frame_buf, width as usize, height as usize,
                 (width as usize).saturating_sub(tw) / 2,
                 height as usize / 2 - 5 * big,
                 big, "ALIFE", [220, 245, 255], a);
        }

        sink.write_all(&frame_buf)?;
        if f % 30 == 0 {
            println!("frame {f}/{frames}  tick {}  pop {}", sim.params.tick, stats.alive);
        }
    }

    drop(sink);
    let status = child.wait()?;
    if !status.success() {
        bail!("ffmpeg exited with {status}");
    }
    println!("wrote {}", Path::new(&out).display());
    Ok(())
}



