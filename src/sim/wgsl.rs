//! WGSL prelude generation.
//!
//! Constants and the `Params` struct are emitted from the Rust definitions in
//! `config`, so a layout change is a single-place edit and shaders can never
//! silently disagree with the host.

use crate::config::*;
use std::fmt::Write as _;

pub fn prelude(f16: bool, cell_cap: u32) -> String {
    let mut s = String::with_capacity(4096);
    s.push_str("// AUTO-GENERATED from src/config.rs — do not edit.\n");
    if f16 {
        s.push_str("enable f16;\n");
    }

    macro_rules! c {
        ($name:literal, $val:expr) => {
            let _ = writeln!(s, "const {}: u32 = {}u;", $name, $val);
        };
    }
    c!("N_SPECIES", N_SPECIES);
    c!("GENOME_STRIDE", GENOME_STRIDE);
    c!("GENOME_USED", GENOME_USED);
    c!("BRAIN_IN", BRAIN_IN);
    c!("BRAIN_HIDDEN", BRAIN_HIDDEN);
    c!("BRAIN_OUT", BRAIN_OUT);
    c!("OFF_SPECIES", OFF_SPECIES);
    c!("OFF_GAIN", OFF_GAIN);
    c!("OFF_EMIT", OFF_EMIT);
    c!("OFF_DIET", OFF_DIET);
    c!("OFF_CRAWL", OFF_CRAWL);
    c!("OFF_FIDELITY", OFF_FIDELITY);
    c!("OFF_RECUR", OFF_RECUR);
    c!("OFF_SENSE", OFF_SENSE);
    c!("OFF_WIDTH", OFF_WIDTH);
    c!("OFF_LAYERS", OFF_LAYERS);
    c!("OFF_AIM", OFF_AIM);
    c!("OFF_AIM1", OFF_AIM1);
    c!("OFF_AIM2", OFF_AIM2);
    c!("OFF_AIM3", OFF_AIM3);
    c!("OFF_CHEM1", OFF_CHEM1);
    c!("OFF_CHEM2", OFF_CHEM2);
    c!("OFF_CHEM3", OFF_CHEM3);
    c!("OFF_SETTLE", OFF_SETTLE);
    c!("OFF_CLADE", OFF_CLADE);
    c!("OFF_CHEM_E", OFF_CHEM_E);
    c!("OFF_CHEM_V", OFF_CHEM_V);
    c!("OFF_SPLIT", OFF_SPLIT);
    c!("OFF_RANGE", OFF_RANGE);
    c!("OFF_W1", OFF_W1);
    c!("OFF_B1", OFF_B1);
    c!("OFF_W2", OFF_W2);
    c!("OFF_B2", OFF_B2);
    c!("OFF_W3", OFF_W3);
    c!("OFF_B3", OFF_B3);
    let _ = writeln!(s, "const CELL_CAP: u32 = {}u;", cell_cap);
    c!("COUNTER_PFREE", crate::sim::COUNTER_PFREE);
    c!("COUNTER_GFREE", crate::sim::COUNTER_GFREE);
    c!("COUNTER_DRAW", crate::sim::COUNTER_DRAW);
    c!("STAT_BIRTHS", crate::sim::STAT_BIRTHS);
    c!("STAT_DEATHS", crate::sim::STAT_DEATHS);
    c!("STAT_ENERGY", crate::sim::STAT_ENERGY);
    c!("STAT_ALIVE", crate::sim::STAT_ALIVE);
    c!("STAT_SPECIES", crate::sim::STAT_SPECIES);
    c!("FLAG_ALIVE", crate::sim::FLAG_ALIVE);
    c!("INVALID_SLOT", crate::sim::INVALID_SLOT);
    c!("PERCEPTION_STRIDE", PERCEPTION_STRIDE);
    c!("CH_FOOD", CH_FOOD);
    c!("CH_SIGNAL", CH_SIGNAL);
    c!("CH_TOXIN", CH_TOXIN);
    c!("CH_FERT", CH_FERT);
    c!("CH_PHASE", CH_PHASE);
    c!("CH_CLADE0", CH_CLADE0);
    c!("N_CLADES", N_CLADES);
    let _ = writeln!(s, "const PHASE_SUM_SCALE: f32 = {:?};", PHASE_SUM_SCALE);
    c!("N_COLOURS", N_COLOURS);
    c!("FIELD_CHANNELS", FIELD_CHANNELS);

    let _ = writeln!(s, "const FIELD_FIXED: f32 = {:?};", FIELD_FIXED);
    let _ = writeln!(s, "const FIX_INV: f32 = {:?};", 1.0 / FIELD_FIXED);
    let _ = writeln!(s, "const BITE_FIXED: f32 = {:?};", BITE_FIXED);
    let _ = writeln!(s, "const BITE_INV: f32 = {:?};", 1.0 / BITE_FIXED);

    s.push_str("\nstruct Params {\n");
    for (name, ty) in PARAM_FIELDS {
        let _ = writeln!(s, "  {name}: {ty},");
    }
    s.push_str("  attract: array<vec4f, 4>,\n");
    s.push_str("};\n");

    s.push_str(SHARED);
    s
}

/// Genome accessors, injected into the shaders that touch the pool.
///
/// Everything else reads genome values through `G()`/`setG()`, so switching the
/// storage type is a one-place change and the hot loops stay identical.
pub fn genome_accessors(f16: bool, writable: bool) -> &'static str {
    match (f16, writable) {
        (true, true) => {
            r#"
fn G(i: u32) -> f32 { return f32(genomes[i]); }
fn setG(i: u32, v: f32) { genomes[i] = f16(v); }
"#
        }
        (false, true) => {
            r#"
fn G(i: u32) -> f32 { return genomes[i]; }
fn setG(i: u32, v: f32) { genomes[i] = v; }
"#
        }
        (true, false) => {
            r#"
fn G(i: u32) -> f32 { return f32(genomes[i]); }
"#
        }
        (false, false) => {
            r#"
fn G(i: u32) -> f32 { return genomes[i]; }
"#
        }
    }
}

/// Code shared by every pass: the data layouts, RNG and small utilities.
const SHARED: &str = r#"
@group(0) @binding(0) var<uniform> p: Params;

struct Particle {
  pos: vec2f,
  vel: vec2f,
  tag: u32,                 // lineage tag: kinship = popcount(tag_a ^ tag_b)
  energy: f32,
  genome: u32,
  seed: u32,
  flags: u32,
  species: u32,
  emit: f32,                // signal emission rate (evolved)
  diet: f32,                // foraging tradeoff: fast-and-fragile .. slow-and-tough
  crawl: f32,               // how hard this lineage chases food (evolved)
  age: u32,                 // ticks lived; drives ageing death
};

struct Instance {
  pos: vec2f,
  size: f32,
  color: u32,      // packed RGBA8, matches the vertex attribute format
};

fn hash_u32(x: u32) -> u32 {
  var h = x;
  h ^= h >> 16u;
  h *= 0x7feb352du;
  h ^= h >> 15u;
  h *= 0x846ca68bu;
  h ^= h >> 16u;
  return h;
}

fn rand01(seed: u32) -> f32 {
  return f32(hash_u32(seed)) * (1.0 / 4294967296.0);
}

fn is_alive(p: Particle) -> bool {
  return (p.flags & FLAG_ALIVE) != 0u;
}

/// Field cell containing `pos`, clamped to the grid.
fn field_cell(pos: vec2f) -> u32 {
  let res = i32(p.field_res);
  let c = (pos + vec2f(p.world)) * p.field_inv_cell;
  let v = clamp(vec2i(c), vec2i(0, 0), vec2i(res - 1, res - 1));
  return u32(v.y) * p.field_res + u32(v.x);
}
"#;





