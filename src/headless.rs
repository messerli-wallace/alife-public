//! Headless driver: the same simulation, no window.
//!
//! This is the entry point the T4 boxes will use for long unattended runs.
//! It must never depend on a surface, which is why `sim` and `render` are
//! separate modules.

use crate::cli::Args;
use crate::config::SimConfig;
use crate::gpu::{Backend, Gpu};
use crate::sim::spawn::Particle;
use crate::sim::{FLAG_ALIVE, Sim};
use anyhow::Result;
use std::collections::HashMap;
use std::time::Instant;

/// Per-body statistics from a snapshot.
///
/// Bodies are connected components of the interaction graph (union-find over
/// neighbours within `radius`). F_ST is the share of trait variance that sits
/// *between* bodies rather than within them: high F_ST means bodies are coherent
/// units with distinct ways of life, which is what "colony became an organism"
/// would look like numerically.
struct BodyStats {
    bodies: usize,
    mean_size: f32,
    max_size: usize,
    mean_gyration: f32,
    /// Size-weighted hollowness of bodies with >= 20 members: ~1 filled disc,
    /// >1.5 a shell.
    shell: f32,
    /// Median share of a large body's particles lying inside 30% of its radius.
    /// A filled disc of uniform density gives ~9%; a hollow lumen gives ~0%.
    inner_frac: f32,
    /// Bodies (>= 50 members) whose inner 30% holds under 3% of the particles.
    hollow_bodies: usize,
    /// Share of total emit variance that is *between* bodies (0..1). High means
    /// bodies differ from each other more than cells differ within a body.
    eta_emit: f32,
    eta_crawl: f32,
    /// Moran's I of emit / crawl among neighbours within 2 radii. Positive means
    /// like-valued cells cluster spatially inside a body — the signature of
    /// internal specialisation (patches of emitters, patches of crawlers).
    moran_emit: f32,
    moran_crawl: f32,
    /// Radial density profile of large bodies in Mahalanobis radius, eight bins
    /// from d = 0 to d = 2, normalised so a uniform filled ellipse reads 1.0 in
    /// every bin. A core-heavy body falls from >1, an annulus peaks in the middle.
    radial: [f32; 8],
    fst_crawl: f32,
    fst_diet: f32,
}

fn analyse_bodies(cfg: &SimConfig, ps: &[Particle]) -> Option<BodyStats> {
    let alive: Vec<&Particle> = ps
        .iter()
        .filter(|p| p.flags & FLAG_ALIVE != 0)
        .collect();
    let n = alive.len();
    if n < 2 {
        return None;
    }

    let cell = cfg.radius.max(1e-6);
    let key = |p: &Particle| -> (i32, i32) {
        (
            ((p.pos[0] + cfg.world_half) / cell).floor() as i32,
            ((p.pos[1] + cfg.world_half) / cell).floor() as i32,
        )
    };
    let mut buckets: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (i, p) in alive.iter().enumerate() {
        buckets.entry(key(p)).or_default().push(i);
    }

    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut Vec<usize>, mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let r2 = cell * cell;
    for i in 0..n {
        let (cx, cy) = key(alive[i]);
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(list) = buckets.get(&(cx + dx, cy + dy)) {
                    for &j in list {
                        if j <= i {
                            continue;
                        }
                        let d = alive[j].pos[0] - alive[i].pos[0];
                        let e = alive[j].pos[1] - alive[i].pos[1];
                        if d * d + e * e < r2 {
                            let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                            if a != b {
                                parent[a] = b;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let root = find(&mut parent, i);
        groups.entry(root).or_default().push(i);
    }

    // Global trait stats.
    let mean = |f: fn(&Particle) -> f32| alive.iter().map(|p| f(p) as f64).sum::<f64>() / n as f64;
    let mc = mean(|p| p.crawl);
    let md = mean(|p| p.diet);
    let vt = |f: fn(&Particle) -> f32, m: f64| {
        alive
            .iter()
            .map(|p| {
                let d = f(p) as f64 - m;
                d * d
            })
            .sum::<f64>()
            / n as f64
    };
    let vc_total = vt(|p| p.crawl, mc);
    let vd_total = vt(|p| p.diet, md);
    let me = mean(|p| p.emit);
    let ve_total = vt(|p| p.emit, me);

    let mut within_c = 0.0f64;
    let mut within_d = 0.0f64;
    let mut between_e = 0.0f64;
    let mut between_c = 0.0f64;
    let mut inner_fracs: Vec<f64> = Vec::new();
    let mut hollow = 0usize;
    // Radial density profile: share of a body in each Mahalanobis shell, averaged
    // over bodies with >= 50 members.
    let mut radial = [0.0f64; 8];
    let mut radial_bodies = 0.0f64;
    // Largest body, for the cross-section print.
    let mut largest: Option<&Vec<usize>> = None;
    let mut sizes = Vec::with_capacity(groups.len());
    let mut gyr = 0.0f64;
    let (mut shell_sum, mut shell_n) = (0.0f64, 0.0f64);
    for members in groups.values() {
        let k = members.len() as f64;
        let (mut cx, mut cy, mut cc, mut cd) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut ce = 0.0f64;
        for &i in members {
            cx += alive[i].pos[0] as f64;
            cy += alive[i].pos[1] as f64;
            cc += alive[i].crawl as f64;
            cd += alive[i].diet as f64;
            ce += alive[i].emit as f64;
        }
        cx /= k;
        cy /= k;
        let (bc, bd) = (cc / k, cd / k);
        let be = ce / k;
        let mut r = 0.0f64;
        for &i in members {
            let dx = alive[i].pos[0] as f64 - cx;
            let dy = alive[i].pos[1] as f64 - cy;
            r += dx * dx + dy * dy;
            let dc = alive[i].crawl as f64 - bc;
            let dd = alive[i].diet as f64 - bd;
            within_c += dc * dc;
            within_d += dd * dd;
        }
        gyr += (r / k).sqrt() * k; // size-weighted
        // Hollowness: a filled disc of k particles has r_g ~ 0.5*sqrt(k)*radius;
        // a ring at radius R has r_g ~ R. Ratio ~1 = disc, >1.5 = shell.
        if members.len() >= 20 {
            let rg = (r / k).sqrt();
            shell_sum += rg / (0.5 * (k).sqrt() * cfg.radius as f64);
            shell_n += 1.0;
        }
        // Lumen test, elongation-invariant: Mahalanobis radius (using the body's
        // own covariance) removes the bias that made a filament look hollow. A
        // uniform filled ellipse puts ~9% of its particles inside 30% of its
        // maximum Mahalanobis radius; an empty core puts ~0%.
        if members.len() >= 50 {
            let (mut sxx, mut sxy, mut syy) = (0.0f64, 0.0f64, 0.0f64);
            for &i in members {
                let dx = alive[i].pos[0] as f64 - cx;
                let dy = alive[i].pos[1] as f64 - cy;
                sxx += dx * dx;
                sxy += dx * dy;
                syy += dy * dy;
            }
            sxx /= k;
            sxy /= k;
            syy /= k;
            let det = sxx * syy - sxy * sxy;
            if det > 1e-18 {
                let inv = 1.0 / det;
                let mut inner = 0.0f64;
                let mut bins = [0.0f64; 8];
                let mut dmax = 0.0f64;
                for &i in members {
                    let dx = alive[i].pos[0] as f64 - cx;
                    let dy = alive[i].pos[1] as f64 - cy;
                    // Mahalanobis distance squared.
                    let d2 = (syy * dx * dx - 2.0 * sxy * dx * dy + sxx * dy * dy) * inv;
                    let d = d2.sqrt();
                    if d < 0.6 {
                        inner += 1.0;
                    }
                    dmax = dmax.max(d);
                    // Eight equal-width shells from d = 0 to d = 2.
                    let b = ((d * 4.0) as usize).min(7);
                    bins[b] += 1.0;
                }
                for b in 0..8 {
                    radial[b] += bins[b] / k;
                }
                radial_bodies += 1.0;
                let _ = dmax;
                let frac = inner / k;
                inner_fracs.push(frac);
                if frac < 0.05 {
                    hollow += 1;
                }
            }
        }
        // Division of labour: variance of body means is the "between" part.
        between_e += k * (be - me) * (be - me);
        between_c += k * (bc - mc) * (bc - mc);
        sizes.push(members.len());
        if largest.map(|m| m.len()).unwrap_or(0) < members.len() {
            largest = Some(members);
        }
    }
    within_c /= n as f64;
    within_d /= n as f64;

    let fst = |within: f64, total: f64| {
        if total <= 1e-12 {
            0.0
        } else {
            ((total - within) / total).clamp(0.0, 1.0) as f32
        }
    };

    inner_fracs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let inner_median = inner_fracs.get(inner_fracs.len() / 2).copied().unwrap_or(0.0);

    // Normalise the radial profile: for a uniform filled ellipse the share in
    // shell [a,b) is (b^2 - a^2) / 4, because Mahalanobis radius is 2r/R on a
    // whitened disc. Dividing by that makes a filled body read 1.0 everywhere.
    let mut radial_norm = [0.0f32; 8];
    if radial_bodies > 0.0 {
        for b in 0..8 {
            let a = (b as f64) * 0.25;
            let e = ((b + 1) as f64) * 0.25;
            let expected = (e * e - a * a) / 4.0;
            radial_norm[b] = (radial[b] / radial_bodies / expected) as f32;
        }
    }

    // Spatial autocorrelation (Moran's I) within 2 radii, over all alive cells.
    let cell = (cfg.radius * 2.0).max(1e-6);
    let mut hash: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (i, p) in alive.iter().enumerate() {
        let key = ((p.pos[0] / cell).floor() as i32, (p.pos[1] / cell).floor() as i32);
        hash.entry(key).or_default().push(i);
    }
    let mut num_e = 0.0f64;
    let mut num_c = 0.0f64;
    let mut wsum = 0.0f64;
    for (i, p) in alive.iter().enumerate() {
        let cx = (p.pos[0] / cell).floor() as i32;
        let cy = (p.pos[1] / cell).floor() as i32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(list) = hash.get(&(cx + dx, cy + dy)) {
                    for &j in list {
                        if i == j {
                            continue;
                        }
                        let q = alive[j];
                        let ddx = p.pos[0] - q.pos[0];
                        let ddy = p.pos[1] - q.pos[1];
                        if ddx * ddx + ddy * ddy > cell * cell {
                            continue;
                        }
                        num_e += (p.emit as f64 - me) * (q.emit as f64 - me);
                        num_c += (p.crawl as f64 - mc) * (q.crawl as f64 - mc);
                        wsum += 1.0;
                    }
                }
            }
        }
    }
    let moran = |num: f64, var: f64| {
        if wsum <= 0.0 || var <= 1e-12 {
            0.0
        } else {
            ((n as f64 / wsum) * (num / (n as f64 * var))) as f32
        }
    };
    let moran_emit = moran(num_e, ve_total);
    let moran_crawl = moran(num_c, vc_total);

    if let Some(big) = largest {
        if big.len() >= 50 {
            let (mut bx0, mut bx1, mut by0, mut by1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
            for &i in big.iter() {
                let p = alive[i];
                bx0 = bx0.min(p.pos[0]);
                bx1 = bx1.max(p.pos[0]);
                by0 = by0.min(p.pos[1]);
                by1 = by1.max(p.pos[1]);
            }
            let (cols, rows) = (40usize, 18usize);
            let w = (bx1 - bx0).max(1e-9);
            let h = (by1 - by0).max(1e-9);
            let mut grid = vec![0u32; cols * rows];
            for &i in big.iter() {
                let p = alive[i];
                let cx = (((p.pos[0] - bx0) / w) * (cols - 1) as f32) as usize;
                let cy = (((p.pos[1] - by0) / h) * (rows - 1) as f32) as usize;
                grid[cy.min(rows - 1) * cols + cx.min(cols - 1)] += 1;
            }
            println!("cross-section of largest body ({} particles):", big.len());
            for r in (0..rows).rev() {
                let line: String = (0..cols)
                    .map(|c| match grid[r * cols + c] {
                        0 => ' ',
                        1 => '.',
                        2..=3 => '-',
                        4..=7 => '+',
                        _ => '#',
                    })
                    .collect();
                println!("  |{line}|");
            }
        }
    }

    Some(BodyStats {
        bodies: sizes.len(),
        mean_size: n as f32 / sizes.len().max(1) as f32,
        max_size: sizes.iter().copied().max().unwrap_or(0),
        mean_gyration: (gyr / n as f64) as f32,
        shell: if shell_n > 0.0 {
            (shell_sum / shell_n) as f32
        } else {
            0.0
        },
        inner_frac: inner_median as f32,
        hollow_bodies: hollow,
        eta_emit: if ve_total > 1e-12 {
            (between_e / (n as f64 * ve_total)).clamp(0.0, 1.0) as f32
        } else {
            0.0
        },
        eta_crawl: if vc_total > 1e-12 {
            (between_c / (n as f64 * vc_total)).clamp(0.0, 1.0) as f32
        } else {
            0.0
        },
        moran_emit,
        moran_crawl,
        radial: radial_norm,
        fst_crawl: fst(within_c, vc_total),
        fst_diet: fst(within_d, vd_total),
    })
}

/// Kinship-clustered structure: group by lineage tag, then measure how far each
/// clade is spread out. This separates "is this connected blob one family" (no)
/// from "does a family hold together as a body" (the actual question).
struct CladeStats {
    clades: usize,
    median_size: f32,
    /// Median clade radius of gyration, normalised by the world half-extent.
    median_spread: f32,
    /// Share of particles belonging to a clade tighter than a quarter of the world.
    compact_share: f32,
}

fn analyse_clades(cfg: &SimConfig, ps: &[Particle]) -> Option<CladeStats> {
    #[derive(Default, Clone, Copy)]
    struct Acc {
        n: f64,
        sx: f64,
        sy: f64,
    }
    let mut groups: HashMap<u32, Acc> = HashMap::new();
    for p in ps.iter().filter(|p| p.flags & FLAG_ALIVE != 0) {
        let e = groups.entry(p.tag).or_default();
        e.n += 1.0;
        e.sx += p.pos[0] as f64;
        e.sy += p.pos[1] as f64;
    }
    if groups.is_empty() {
        return None;
    }

    // Second pass for variance around each clade's centroid.
    let centroids: HashMap<u32, [f64; 2]> = groups
        .iter()
        .map(|(t, a)| (*t, [a.sx / a.n, a.sy / a.n]))
        .collect();
    let mut var: HashMap<u32, f64> = HashMap::new();
    for p in ps.iter().filter(|p| p.flags & FLAG_ALIVE != 0) {
        let c = centroids[&p.tag];
        let dx = p.pos[0] as f64 - c[0];
        let dy = p.pos[1] as f64 - c[1];
        *var.entry(p.tag).or_insert(0.0) += dx * dx + dy * dy;
    }

    let world = cfg.world_half.max(1e-6) as f64;
    let mut sizes: Vec<f64> = Vec::new();
    let mut spreads: Vec<f64> = Vec::new();
    let mut compact_particles = 0.0f64;
    let mut total = 0.0f64;
    for (t, a) in &groups {
        let r = (var.get(t).copied().unwrap_or(0.0) / a.n).sqrt() / world;
        sizes.push(a.n);
        spreads.push(r);
        total += a.n;
        if r < 0.25 {
            compact_particles += a.n;
        }
    }
    sizes.sort_by(|a, b| a.partial_cmp(b).unwrap());
    spreads.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = |v: &[f64]| v.get(v.len() / 2).copied().unwrap_or(0.0);

    Some(CladeStats {
        clades: groups.len(),
        median_size: med(&sizes) as f32,
        median_spread: med(&spreads) as f32,
        compact_share: if total > 0.0 {
            (compact_particles / total) as f32
        } else {
            0.0
        },
    })
}

pub fn run(cfg: SimConfig, args: &Args) -> Result<()> {
    let backend = Backend::parse(args.backend.as_deref().unwrap_or("auto"))?;
    let gpu = Gpu::new(backend)?;

    log::info!(
        "headless: {} slots, {} genomes, grid {}x{}",
        cfg.max_particles,
        cfg.genome_capacity,
        cfg.grid_dim(),
        cfg.grid_dim()
    );

    let mut sim = Sim::new(&gpu, cfg.clone());
    if let Some(path) = &args.load {
        match sim.load_state(path) {
            Ok(()) => println!("loaded {path}"),
            Err(e) => return Err(anyhow::anyhow!("load failed: {e}")),
        }
    }
    let frames = args.frames.unwrap_or(2000);
    let every = args.stats_every.unwrap_or(60).max(1);
    // Body analysis walks the whole population on the CPU, so sample it far less
    // often than the cheap counters -- otherwise it floods the log and dominates
    // the runtime.
    let body_every = (every * 20).max(1000);

    let start = Instant::now();
    for i in 0..frames {
        for _ in 0..cfg.substeps.max(1) {
            sim.tick();
        }
        if let Some(every_save) = args.save_every {
            if (i + 1) % every_save.max(1) as u64 == 0 {
                let dir = args.save_dir.clone().unwrap_or_else(|| ".".to_string());
                let _ = std::fs::create_dir_all(&dir);
                let path = format!("{dir}/state-{:08}.bin", i + 1);
                match sim.save_state(&path) {
                    Ok(()) => println!("saved {path}"),
                    Err(e) => eprintln!("save failed: {e}"),
                }
            }
        }
        if (i + 1) % every == 0 {
            if let Some(s) = sim.read_stats() {
                let (food, signal, toxin) = sim.read_field_means();
                let (_force, attack, emit, _diet, _crawl) = sim.read_intent_means();
                // Body structure: sampled far less often than the counters.
                if (i + 1) % body_every == 0 {
                    let snap = sim.read_particles();
                    if let Some(cl) = analyse_clades(&cfg, &snap) {
                        println!(
                            "  clades {}  median size {:.0}  median spread {:.2}  compact {:.0}%",
                            cl.clades, cl.median_size, cl.median_spread, cl.compact_share * 100.0
                        );
                    }
                    if let Some(b) = analyse_bodies(&cfg, &snap) {
                        println!(
                            "  bodies {}  mean size {:.1}  largest {}  Fst(crawl) {:.2}  Fst(diet) {:.2}",
                            b.bodies, b.mean_size, b.max_size, b.fst_crawl, b.fst_diet
                        );
                    }
                }
                let elapsed = start.elapsed().as_secs_f64();
                let tps = (i + 1) as f64 / elapsed;
                println!(
                    "tick {:>7}  pop {:>8}  born {:>7}  died {:>7}  E {:.3}  \
                     food {:.2} tox {:.3} sig {:.3}  atk {:.2} emit {:.2}  div {:.2}  {:.0} ticks/s",
                    i + 1,
                    s.alive,
                    s.births,
                    s.deaths,
                    s.mean_energy,
                    food,
                    toxin,
                    signal,
                    attack,
                    emit,
                    s.diversity(),
                    tps
                );
            }
        }
    }

    // Sanity report: are the particles actually moving?
    let parts = sim.read_particles();

    if let Some(b) = analyse_bodies(&cfg, &parts) {
        println!(
            "bodies: {}  mean size {:.1}  largest {}  mean radius {:.4}  shell {:.2}  \
             Fst(crawl) {:.2}  Fst(diet) {:.2}",
            b.bodies,
            b.mean_size,
            b.max_size,
            b.mean_gyration,
            b.shell,
            b.fst_crawl,
            b.fst_diet
        );
        println!(
            "morph: bodies {}  mean {:.1}  largest {}  Fst(crawl) {:.2}  inner30 {:.1}%  hollow {}  eta(emit) {:.2}  eta(crawl) {:.2}  moran(emit) {:+.2}  moran(crawl) {:+.2}  cell_max {}/{}",
            b.bodies,
            b.mean_size,
            b.max_size,
            b.fst_crawl,
            b.inner_frac * 100.0,
            b.hollow_bodies,
            b.eta_emit,
            b.eta_crawl,
            b.moran_emit,
            b.moran_crawl,
            sim.read_cell_max(),
            sim.cfg.cell_capacity
        );
        println!(
            "radial  {:.2} {:.2} {:.2} {:.2}  {:.2} {:.2} {:.2} {:.2}   (1.0 = uniform ellipse, core-heavy falls from left, ring peaks mid)",
            b.radial[0],
            b.radial[1],
            b.radial[2],
            b.radial[3],
            b.radial[4],
            b.radial[5],
            b.radial[6],
            b.radial[7]
        );
    }

    let gates = sim.read_gate();
    // Fidelity is a gene, not a Particle field, so read the pool (small pools
    // only; read_genomes returns empty above 64 MB).
    let genomes = sim.read_genomes();
    let alive: Vec<_> = parts
        .iter()
        .filter(|p| (p.flags & crate::sim::FLAG_ALIVE) != 0)
        .collect();
    if !alive.is_empty() {
        let (mut sx, mut sy, mut ss) = (0.0f64, 0.0f64, 0.0f64);
        let (mut emit, mut crawl, mut crawl2) = (0.0f64, 0.0f64, 0.0f64);
        let mut distinct = std::collections::HashSet::new();
        for p in &alive {
            sx += p.pos[0] as f64;
            sy += p.pos[1] as f64;
            ss += (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1]) as f64;
            emit += p.emit as f64;
            crawl += p.crawl as f64;
            crawl2 += (p.crawl * p.crawl) as f64;
            distinct.insert(p.genome);
        }
        let n = alive.len() as f64;
        // Division gate: how open is it on average, and what share of cells is
        // above the threshold? A gate that evolves shut is a real outcome.
        let (mut gsum, mut gfire, mut gn) = (0.0f64, 0.0f64, 0.0f64);
        let (mut fsum, mut fn_) = (0.0f64, 0.0f64);
        for (i, p) in parts.iter().enumerate() {
            if p.flags & crate::sim::FLAG_ALIVE == 0 {
                continue;
            }
            if let Some(g) = gates.get(i) {
                gsum += *g as f64;
                gn += 1.0;
                if *g >= cfg.div_gate {
                    gfire += 1.0;
                }
            }
            let gi = p.genome as usize * crate::config::GENOME_STRIDE
                + crate::config::OFF_FIDELITY;
            if let Some(f) = genomes.get(gi) {
                fsum += *f as f64;
                fn_ += 1.0;
            }
        }
        println!(
            "final: pop {} centroid ({:.3}, {:.3}) mean |v| {:.4} distinct genomes {} \
             mean emit {:.3} crawl {:.3} sd(crawl) {:.3} gate {:.3} firing {:.0}% fid {:.2}",
            alive.len(),
            sx / n,
            sy / n,
            (ss / n).sqrt(),
            distinct.len(),
            emit / n,
            crawl / n,
            (crawl2 / n - (crawl / n) * (crawl / n)).max(0.0).sqrt(),
            if gn > 0.0 { gsum / gn } else { 0.0 },
            if gn > 0.0 { 100.0 * gfire / gn } else { 0.0 },
            if fn_ > 0.0 { fsum / fn_ } else { 0.0 }
        );

        // Architecture census: what the population actually expresses now.
        if !genomes.is_empty() && fn_ > 0.0 {
            let (mut rec, mut senses, mut widths, mut layered, mut m) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let (mut ce, mut cv, mut aims) = (0.0f64, 0.0f64, 0.0f64);
            let mut ranges = 0.0f64;
            for p in parts.iter().filter(|p| p.flags & crate::sim::FLAG_ALIVE != 0) {
                let b = p.genome as usize * crate::config::GENOME_STRIDE;
                let g = |off: usize| genomes.get(b + off).copied().unwrap_or(0.0);
                if g(crate::config::OFF_RECUR) > 0.5 {
                    rec += 1.0;
                }
                if g(crate::config::OFF_LAYERS) > 0.5 {
                    layered += 1.0;
                }
                let sc = (g(crate::config::OFF_SENSE).clamp(0.0, 1.0) * 255.0) as u32;
                let wc = (g(crate::config::OFF_WIDTH).clamp(0.0, 1.0) * 4095.0) as u32;
                senses += sc.count_ones() as f64;
                widths += wc.count_ones() as f64;
                ce += g(crate::config::OFF_CHEM_E) as f64;
                cv += g(crate::config::OFF_CHEM_V) as f64;
                aims += g(crate::config::OFF_AIM) as f64;
                ranges += 1.0 + 7.0 * (g(crate::config::OFF_RANGE) as f64).clamp(0.0, 1.0);
                m += 1.0;
            }
            println!(
                "arch: recurrence {:.0}%  senses {:.1}/8  width {:.1}/12  two-layer {:.0}%",
                100.0 * rec / m,
                senses / m,
                widths / m,
                100.0 * layered / m
            );
            println!(
                "chem: energy {:+.2}  velocity {:+.2}  aim {:.2}  range {:.1} cells",
                ce / m,
                cv / m,
                aims / m,
                ranges / m
            );
        }

        // Clade phase fields: CH_CLADE0 .. FIELD_CHANNELS.
        let field = sim.read_field_raw();
        let res = sim.cfg.field_grid().0 as usize;
        let stride = crate::config::FIELD_CHANNELS as usize;
        if field.len() >= res * res * stride {
            let lo = crate::config::CH_CLADE0 as usize;
            let (mut psum, mut pmax, mut pmin) = (0.0f64, f32::MIN, f32::MAX);
            let mut in_domain = 0usize;
            for c in 0..res * res {
                for ch in lo..stride {
                    let v = field[c * stride + ch];
                    psum += v as f64;
                    pmax = pmax.max(v);
                    pmin = pmin.min(v);
                    if v > 0.1 {
                        in_domain += 1;
                    }
                }
            }
            let n = (res * res) as f64 * (stride - lo) as f64;
            println!(
                "clades: mean {:.4}  min {:.4}  max {:.4}  in_domain {:.1}%",
                psum / n,
                pmin,
                pmax,
                100.0 * in_domain as f64 / n
            );
        }
        if false {
            for ch in 4..7usize {
                let (mut psum, mut pmax, mut pmin) = (0.0f64, f32::MIN, f32::MAX);
                for c in 0..res * res {
                    let v = field[c * stride + ch];
                    psum += v as f64;
                    pmax = pmax.max(v);
                    pmin = pmin.min(v);
                }
                println!(
                    "phase{}: mean {:.4}  min {:.4}  max {:.4}",
                    ch,
                    psum / (res * res) as f64,
                    pmin,
                    pmax
                );
            }
        }

        // Are creatures actually sitting on the good ground? Fertility is the
        // 4th channel of the field. `bias` is occupancy-weighted fertility minus
        // the global mean: positive means habitat selection has evolved.
        let field = sim.read_field_raw();
        let res = sim.cfg.field_grid().0 as usize;
        let stride = crate::config::FIELD_CHANNELS as usize;
        let (ch_toxin,) = (crate::config::CH_TOXIN as usize,);
        let ch_fert = crate::config::CH_FERT as usize;
        if field.len() >= res * res * stride && res > 0 {
            let mut fert_sum = 0.0f64;
            for c in 0..res * res {
                fert_sum += field[c * stride + ch_fert] as f64;
            }
            let fert_mean = fert_sum / (res * res) as f64;

            let mut occ = 0.0f64;
            for p in &alive {
                let cx = (((p.pos[0] + sim.cfg.world_half) / (2.0 * sim.cfg.world_half))
                    * res as f32)
                    .clamp(0.0, (res - 1) as f32) as usize;
                let cy = (((p.pos[1] + sim.cfg.world_half) / (2.0 * sim.cfg.world_half))
                    * res as f32)
                    .clamp(0.0, (res - 1) as f32) as usize;
                occ += field[(cy * res + cx) * stride + ch_fert] as f64;
            }
            let occ_mean = occ / n;
            println!(
                "habitat: mean fertility {:.3}  occupied {:.3}  bias {:+.3}",
                fert_mean,
                occ_mean,
                occ_mean - fert_mean
            );

            // Clumping: what share of the population sits in the densest 5% of
            // occupied cells? Uniform dispersal gives ~5%; real aggregation is
            // 3-10x that.
            let mut counts = vec![0u32; res * res];
            for p in &alive {
                let cx = (((p.pos[0] + sim.cfg.world_half) / (2.0 * sim.cfg.world_half))
                    * res as f32)
                    .clamp(0.0, (res - 1) as f32) as usize;
                let cy = (((p.pos[1] + sim.cfg.world_half) / (2.0 * sim.cfg.world_half))
                    * res as f32)
                    .clamp(0.0, (res - 1) as f32) as usize;
                counts[cy * res + cx] += 1;
            }
            let mut occupied: Vec<u32> = counts.iter().copied().filter(|c| *c > 0).collect();
            occupied.sort_unstable_by(|a, b| b.cmp(a));
            let top = (occupied.len() / 20).max(1);
            let in_top: u64 = occupied.iter().take(top).map(|c| *c as u64).sum();
            println!(
                "clumping: {:.1}% of particles in the densest {:.0}% of cells \
                 (uniform would be {:.1}%)",
                100.0 * in_top as f64 / n,
                100.0 * top as f64 / res as f64 / res as f64,
                100.0 * top as f64 / res as f64 / res as f64
            );

            // Diet specialisation: does foraging strategy track the local toxin
            // it has to live in? That is the agent doing the selecting.
            let (mut hot_diet, mut hot_n, mut cool_diet, mut cool_n) = (0.0f64, 0.0, 0.0f64, 0.0);
            let mut diet_total = 0.0f64;
            let mut hot_toxin = 0.0f64;
            let mut cool_toxin = 0.0f64;
            for p in &alive {
                let cx = (((p.pos[0] + sim.cfg.world_half) / (2.0 * sim.cfg.world_half))
                    * res as f32)
                    .clamp(0.0, (res - 1) as f32) as usize;
                let cy = (((p.pos[1] + sim.cfg.world_half) / (2.0 * sim.cfg.world_half))
                    * res as f32)
                    .clamp(0.0, (res - 1) as f32) as usize;
                let tox = field[(cy * res + cx) * stride + ch_toxin] as f64;
                diet_total += p.diet as f64;
                // Split at the mean toxin the population actually experiences.
                if tox >= 0.12 {
                    hot_diet += p.diet as f64;
                    hot_toxin += tox;
                    hot_n += 1.0;
                } else {
                    cool_diet += p.diet as f64;
                    cool_toxin += tox;
                    cool_n += 1.0;
                }
            }
            if hot_n > 0.0 && cool_n > 0.0 {
                println!(
                    "diet: mean {:.3}  in hot ground {:.3} (tox {:.3}, n={})  \
                     in cool ground {:.3} (tox {:.3}, n={})  split {:+.3}",
                    diet_total / n,
                    hot_diet / hot_n,
                    hot_toxin / hot_n,
                    hot_n as u32,
                    cool_diet / cool_n,
                    cool_toxin / cool_n,
                    cool_n as u32,
                    hot_diet / hot_n - cool_diet / cool_n
                );
            }
        }
    } else {
        println!("final: population extinct");
    }

    println!("ran {frames} ticks in {:.1}s", start.elapsed().as_secs_f64());

    if let Some(out) = &args.render_out {
        let (w, h) = args.render_size.unwrap_or((1600, 900));
        let path = std::path::Path::new(out);
        crate::capture::save_png(&gpu, &sim, w, h, path)?;
        println!("wrote {}", path.display());
    }

    Ok(())
}









