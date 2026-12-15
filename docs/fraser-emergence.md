# How Fraser Price's sim gets emergent evolution: his statements, tested

Source for his statements: his X posts and replies, Nov 7 – Dec 10 2026 (summarised in
`research/fraser/spec.md`). Source for the evidence: `alife neural` runs logged in TODO.md
(step 45b), videos in `runs/neural/log/`.

Each row is something he said his sim does, what we built to match it, and what happened
when that ingredient was removed or changed (the control). Run names refer to TODO.md.

| His statement | Our implementation | Evidence (run → control) |
|---|---|---|
| "Particles never interact directly. Everything goes through the field." | Field G×G×32; particles only read, absorb from and write to it. No forces between particles (the `--cohere` experiments were the exception, and are not needed) | Fish, cells and mold all appear with cohesion off (`fish`, `long`, `ll`) |
| "Sunlight from random, shifting Gaussian sources" | `--n-src`, `--sun-radius`, `--sun-speed` | Even sun gives only carpets/rosettes/territories (u, y-even, w, x, aa, cc, ee). Shifting patchy sources give bodies (p, q, y, kk). **Faster shifting selects for motile bodies**: `fish` (speed 0.008) keeps 33/63 swimmers 16k ticks after the sources are frozen; `long` (speed 0.003) keeps 5–7 |
| "Chemistry: absorbing each channel adds/removes energy and pushes/pulls velocity; a trade-off, nothing eats everything" | Per-channel heritable energy value, rate and push/pull; motion comes only from this | Networks shrink to ~1 hidden unit over 400k ticks while bodies persist (`long`): behaviour lives in the chemistry, as he says ("motion comes from chemistry") |
| "Outputs: split gate + child energy share; write gate + aim (F-dim unit vector) + energy spent" | Same outputs; spent energy returns to the field along the aim (excretion) | **Aim must be sharp**: a softmax over 32 logits was near-uniform (aim-peak 0.05) and nothing coupled; `--aim-gain 6` gave lineage-marked deposits and the first layered bodies (run i onwards). Voluntary writing stays ~0% because excretion already deposits along the aim for free |
| "Copy fidelity bought with energy; evolved aging; continuous random spawning" | `fid`, `--lifespan`, `--spawn-n` | Fidelity falls over long runs (0.8 → 0.05) as lineages settle |
| "Evolved physics per particle within broad ranges" | `--phys`: heritable damping and movement gain | Gives layered bodies (core wrapped in rings, run y vs s/t) |
| Scale: 400k → 3M particles on a 1k² field | `--particles 1000000 --res 1024` | At 1024² blobs become cages, foams, compartments and mold networks (big, kk, rr, xx); at 512² × 300k the same settings make compact blobs |
| "Selection for persistence only… removing heredity/selection removes the emergence" | No fitness function; division with mutation | Bodies only become distinct single-lineage cells after many generations (`long`: ~75k ticks), not in short runs |
| "Cells create local basins in the field and seesaw in them, which helps them not die" | — | Bodies sit in dark halos they deplete (`fish`, kk2) and orbit/rock around partner bodies with food frozen (`fish-frozen`) |
| "I didn't code the multicellular fish; they emerge because they help their cells persist" | — | Fish appear only when food shifts fast enough that keeping up with it decides survival (`fish`, `uu` vs `long`, `vv`) |

## What it takes, in short

1. **Moving, patchy energy.** Without it, there is nothing for a body to be *for*; with it, cells
   that end up near kin on the same source persist together, and fast-shifting sources select
   for groups that keep moving.
2. **Deposits that carry lineage identity** (a sharp aim). This is what lets lineages sort into
   rims, layers and compartments and wrap around partner lineages.
3. **Scale and time.** Structure needs ~10⁵–10⁶ particles and 10⁵ ticks of selection.

## What did not matter (controls)

- Direct cohesion between particles: when free to evolve it goes negative in every setting
  (mm, yy, cs0); fish and cells appear without it.
- Fair food-splitting between particles in the same grid cell (cs0).
- Noisy sensing, a forced energy trade-off, crowd caps, his density (~3 per grid cell, `dense`).

## Limits

Built from his public description, not his code. Where his description is silent (how
absorption is shared within a grid cell, how push is scaled), the controls above show those
choices do not decide whether fish, cells and mold appear.
