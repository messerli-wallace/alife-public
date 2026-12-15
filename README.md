# alife

GPU-accelerated artificial life: particles with individual neural controllers,
a chemistry field they eat from and excrete into, replication with mutation, and
death. No fitness function — whatever survives, survives.

Runs on AMD through Vulkan/wgpu on Windows today; the same crate is
headless-capable, which is what the T4 boxes will use.

## What actually runs right now

* **1M particles at ~180 ticks/s** (≈5.5 ms/tick) on a Radeon AI PRO R9700, with
  the field layer on. That is ~3× the headroom needed for 60 fps.
* Every particle carries its own genome (a 24→12→[12]→5 **recurrent** controller
  with an evolvable architecture) held in a reference-counted genome pool; at 1M
  particles ~280k distinct genomes are live.
* **The brain outputs a decision vector, not just a force**: steering, attack,
  signal emission, and a **division gate**. Decisions cost energy, so selection
  has something to act on besides drift.
* **An eight-channel field tensor**: food, signal, toxin, fertility, and four
  colour channels a lineage can emit into and follow.
* **Predation**: an attacker drains energy from neighbours in range, paying a
  per-second cost and keeping only part of what it takes.
* **Ageing**: a hard lifespan, so turnover does not depend on how comfortable
  the ecology is — see the note on generation times below.
* **Foraging strategy is a gene** (`diet`): fast-and-greedy eats more but is
  crippled by toxin above a threshold in crowded water; slow-and-tough eats less
  but ignores it. Selection responds strongly (0.5 → 0.90) — see the note below
  on why it does not yet spatially specialise.
* Reproduction splits energy with the child and mutates a fresh genome copy.
* Coherent particle-life structure from a shared 4×4 affinity matrix; the brain
  steers on top of it, and its strength is itself an evolvable gene.

## Build / run

```powershell
cargo run --release                              # window, 1M slots
cargo run --release -- --particles 120000        # faster iteration
cargo run --release -- --headless --frames 3000  # no window, prints stats
cargo run --release -- --headless --frames 3000 --render-out shot.png
cargo run --release -- --hidden --frames 60      # window self-test

## Running at 4M

The arena is sized by slot count, so a 4M run needs a founder population to
match: `--particles 4000000 --pop-fill 0.3` (1.2 M founders). Even then the
opening cohorts overshoot carrying capacity and die back to ~15 k within a few
thousand ticks; recovery from there is exponential, and it takes about a
**16 000-tick warmup to reach ~1.4 M alive** (~90 s of simulation at ~200
ticks/s). The recorded 4M clip uses exactly that.

Note: the step-5 architecture raised per-parameter upkeep enough that the old
field-only `sun 0.45` economy now overshoots and collapses; `sun 0.25` still
sustains a lower-density world.
cargo test                                       # shader parse + validate
```

`--help` lists every flag. The ones that matter: `--particles`, `--neighbours`,
`--sun-rate`, `--graze-rate`, `--force-scale`, `--brain-scale`,
`--brain-interval`, `--mutation-rate`, `--seed`.

## Architecture

```
src/
  config.rs        every tunable + the GPU parameter block (single source of truth)
  gpu.rs           device/queue acquisition, buffer helpers
  cli.rs           argument parsing
  sim/
    mod.rs         buffer layout, pass wiring, tick order, stats readback
    spawn.rs       CPU-side genomes, initial population, initial field
    wgsl.rs        generates the WGSL prelude (constants + Params) from Rust
    shaders/
      field_step.wgsl   diffusion + decay + sunlight, fold in last tick's deltas
      field_sense.wgsl  smell the grid, graze, excrete, follow the gradient
      hash.wgsl         bucket live particles into a spatial grid
      interaction.wgsl  pairwise particle-life forces + perception gathering
      brain.wgsl        per-individual MLP -> steering force
      integrate.wgsl    velocity/position + boundary reflection
      life.wgsl         upkeep and death
      reproduce.wgsl    birth, mutation, genome allocation
      gc.wgsl           rebuild the genome free list from refcounts
      prep.wgsl         compact render instances + indirect draw args
  render.rs        window, surface, sprite + field pipelines, camera
  capture.rs       offscreen render -> PNG (headless verification, T4 frames)
  headless.rs      windowless driver
```

Three separations are deliberate:

1. **Physics vs. brain.** `interaction` is genome-free (affinity rows are cached
   in the particle), so the hot neighbour loop never touches the ~1 GB genome
   pool. `brain` runs on its own slower clock (`--brain-interval`).
2. **Sim vs. presentation.** `sim` knows nothing about surfaces. `render` and
   `capture` both call the same `Raster::record`.
3. **Rust vs. shader constants.** `sim/wgsl.rs` emits the WGSL `Params` struct
   and all layout constants from the Rust definitions, and `config.rs` asserts
   the byte layout, so a mismatch cannot silently ship. `tests/shaders.rs`
   parses and validates every module with naga.

### Tick order (load-bearing)

```
field_step → copy → clear deltas
  → hash → interact → sense → think → integrate → metabolise → reproduce → [gc] → prep
```

Deaths run before births so freed slots are available in the same tick. GC runs
on its own dispatch so a genome freed this tick can never be handed out again
this tick. Field deposits and grazing are written to an atomic delta buffer and
applied on the next field step: one tick of latency nobody can see, and the
field grid itself stays free of atomics.

### The field tensor

The grid is `array<f32>` with stride `FIELD_CHANNELS` (8), indexed
`cell * FIELD_CHANNELS + channel` — not a `vec4f` array. Channels 0–3 are the
original chemistry (food, signal, toxin, fertility). Channels 4–7 are free:
nothing writes them yet, and they exist so a particle can deposit a signal that
its neighbours read. Each channel has its own diffusion and decay, so a
channel's spread is `sqrt(D/decay)` cells — a length scale set by the medium,
not by the interaction radius.

`tests/field_tensor.rs` is the acceptance test: poke `1.0` into channel 5 of one
cell, run 300 ticks, and check that all four neighbours see it while an unrelated
corner stays exactly zero.

### Field-only mode

`--force-scale 0` removes the pairwise force entirely; motion then comes only
from field gradients. Two things were needed to stop it collapsing:

- **`--signal-uptake F`** — cells absorb their own attractant. A pure
  Keller–Segel attractant collapses above a critical mass; consumption makes the
  signal's penetration depth `sqrt(D/(decay + n·uptake))` shorter the denser the
  clump, so the centre hollows and the gradient holds a shell open.
- **`--colour-gain F`** — each lineage emits into and is attracted to its **own**
  colour channel (4..7, chosen by `tag & 3`). With a shared attractant every
  clump attracts every other and they merge.

With both, a field-only world is stable (pop ~3k at sun 0.25) and forms separate
bodies: 395 components, mean size 8, largest 192, F_ST(crawl) 0.15. At the default
sun 0.9 the same world percolates into one connected component — 5 particles per
field cell means mean spacing is below the 0.012 interaction radius, so density,
not cohesion, is the limit on body size.

### The controller (recurrent, with a division gate)

24 inputs → 12 hidden → [12] → 5 outputs, all evolved. Inputs are body and motion
(position, velocity, energy, density, alignment), the **full eight-channel field
vector**, one gradient direction (the particle's own colour), and four
**recurrent** inputs — the first four hidden units from the previous tick, stored
per slot in a `hidden` buffer. So the hidden layer is `tanh(W·x_t + b)` with
`x_t` containing `h_{t-1}`: an RNN with no second weight matrix.

#### Architecture is a phenotype

Four genes decide which of that maximum network is actually expressed:
`recur` switches the feedback inputs, `sense` is an 8-bit mask over the field
channels, `width` is a 12-bit mask over hidden units, and `layers` enables an
optional second hidden layer. Unused weights still pay upkeep, so a bigger
architecture has to earn its keep. Measured at 40k ticks, both worlds start at
recurrence 100% / senses 8 / width 12 / two-layer 0%:

| world | recurrence | senses | width | two-layer |
|---|---|---|---|---|
| sun 0.9 | 49% | 5.4/8 | 10.7/12 | 3% |
| field-only sun 0.25 | 87% | 4.9/8 | 8.3/12 | 4% |

Different ecologies select different architectures from the same starting point —
which is the point of the step.

Outputs are steering (2), attack, emit, and a **division gate**. Reproduction
requires the gate to exceed `--div-gate` (default 0.5) *as well as* the energy and
body-level checks, so splitting is a decision selection can act on rather than a
threshold the simulation imposes. `--div-gate 2.0` makes the gate never fire: the
population then ages out to a couple of hundred instead of growing to 10k, which
is how the gate is tested. On the field-only world it evolves open — mean 0.66,
75% firing — and on the default world it sits near 0.53.

### Copy fidelity

Every genome carries a `fidelity` gene in `[0, 1]`. Dividing costs
`repro_cost + fidelity_cost × fidelity` extra energy, and mutations shrink with
fidelity: weight mutations get rarer, trait mutations get smaller. The gene
itself drifts on only 1% of births, because a trait that sets the error rate
cannot mutate as fast as the errors it controls.

Measured with `--mutation-rate 0.3 --fidelity-init 1.0 --fidelity-cost 0`:
`--fidelity-mutation 0.9` gives `sd(crawl) 0.043`, `0.0` gives `0.219` — a 5×
narrowing of the trait distribution for the lineages that pay. The defaults are
mild (`fidelity_cost 0.05`, `fidelity_mutation 0.5`, init 0.5); at `0.25 / 0.9`
the extra division cost throttles births and the default ecology dies out.

### The genome pool

Each creature's genome lives in a pool slot, referenced by `genome_id`. A
mutated child gets a fresh slot; clones share the parent's id and bump a
refcount. GC rebuilds the free list from zero-refcount slots. This is what makes
"a neural net per individual" affordable at a million particles — the population
is mostly clonal, so distinct genomes stay below the population size.

Memory: one genome slot is 2.3 KB of f32 (`GENOME_STRIDE = 576` floats, 1.15 KB
when f16). The pool is sized one slot per particle by default, so 1M particles
⇒ ~1.2 GB of f16 genomes. Override with `--genomes`.

### Why the chemistry is a global table, not per-genome

The 4×4 affinity matrix is shared by everyone. Giving each individual its own
random matrix was the first thing I tried, and it produced uniform noise: random
per-individual matrices average out, so nothing can phase-separate. Classic
particle life works because everyone shares one asymmetric matrix. Evolution acts
on the brain, not on the world's chemistry.

## Video capture

`--video out.mp4` renders a clip instead of a window: frames are drawn offscreen,
read back, given a live HUD, and piped straight into ffmpeg as raw RGBA. No
intermediate PNG sequence, no text-rendering dependency (the HUD font is a 5×7
bitmap table).

```powershell
alife --video demo.mp4 --particles 40000 --frames 900 --seed 7
alife --video demo.mp4 --video-size 1280x720 --video-fps 30
```

`--frames` is the number of *video* frames; the tick rate ramps from 2 to 13
ticks per frame, so a 15 s clip covers ~5000 simulation ticks as a time-lapse.

## Signals: what actually happened

Signal is wired end to end: emitted per individual at a genome-scaled rate,
diffused on the grid, sensed by the brain as input 16, and paid for in energy.
Emission is a gene (`OFF_EMIT`, range 0–2), so the population can evolve to talk
or to shut up.

At the default cost it shuts up — emission decays from 1.0 to ~0.66 over 12k
ticks, because a solution that pays for a signal nobody benefits from is a bad
one. Making signal cheap reverses it, which is the check that the trait is
genuinely under selection:

| `--signal-cost` | mean emit after 12 000 ticks |
| --- | --- |
| 0.005 | 0.98 |
| 0.05 (default) | 0.66 |
| 0.20 | 0.08 |

So the machinery is causal and tunable, not decorative. Pushing signalling to be
*useful* needs a reason for receivers to benefit — e.g. a brain that can exploit
signal for coordination, or signals that mark food. That is the next experiment,
not a tuning fix.

## Predation, decisions and ageing

The brain had one output — a steering nudge — on top of pairwise physics that
already produces structure unaided. Most of its weights were therefore free to
drift. It now emits a **decision vector**:

| output | meaning | cost |
| --- | --- | --- |
| `.xy` | steering | free |
| `.z` | attack intent (0–1) | `--attack-cost` per second |
| `.w` | emit intent (0–1) | `--signal-cost` per unit |

Attack drains energy from neighbours inside the interaction radius, keeps
`predate_efficiency` of it, and is capped at a quarter of the victim's current
reserves so one attacker cannot one-shot another. The drain is spread over the
expected neighbour count, so a crowd does not multiply it — total intake tracks
`--predate-rate`, not density. Decisions are read on the *next* tick, which lets
predation fold into the existing neighbour scan instead of adding a second
O(N·k) pass.

This is enough to make behaviour heritable and costed, and it shows up:

```
tick   1200:  pop 11.2k   attack 0.41   emit 0.41   species [4-way]
tick  16528:  pop 13.7k   attack 0.25   emit 0.29   species [green + amber]
tick  33744:  pop  9.1k   attack 0.13   emit 0.28   species [green monoculture]
```

Predation is selected *down* at the default settings: attacking costs more than
the 45 %-efficient theft returns. Ramp `--predate-rate` and it becomes viable.
Either way the trait now responds, which is the point.

### Ageing is what makes evolution fast enough to watch

A comfortable ecology turns over slowly, and that is not a tuning problem. At
steady state births must equal deaths, and deaths are rare when food is plentiful
— so the birth rate is throttled by the death rate, no matter how low you set
`--repro-energy`. Measured turnover at the default settings was 0.045 %/tick,
about 2.5 generations per 6000-tick run: nothing can evolve in that.

A hard lifespan (`--lifespan`, default 900 ticks) decouples turnover from the
food supply and forces reproduction before death. That lifts turnover to
~0.19 %/tick at `--lifespan 420`, roughly 4× faster generations. It is also
straightforwardly how most of these systems get their evolutionary clock.

## Niches: heterogeneous habitat

Fertility rides in the chemistry grid's unused 4th channel, so the habitat map
costs no extra buffer and no extra bind group (the interaction pass is already at
the 8-storage-buffer limit). It is laid down once from 4 octaves of value noise,
never diffuses, and only scales how fast food regrows. The brain gained an 18th
input for it, so a lineage can evolve to prefer good ground.

`--fertility` sets the contrast: 0 is a uniform pasture, 1 spans nearly-barren to
twice-as-fertile.

What actually happened, measured over 30k ticks at 50k slots:

| | population | occupancy bias | diversity |
| --- | --- | --- | --- |
| uniform | 14.7k | — | 3.08 |
| gentle patches (0.45) | 17.4k | +0.009 | 2.90 |
| hard patches (0.95) | 16.1k | **+0.055** | 2.30 |

Occupancy bias is occupancy-weighted fertility minus the global mean: positive
means creatures are concentrating on good ground. Hard patches raise it ~6× and
raise carrying capacity, so habitat selection does emerge.

But **niches did not increase clade diversity**, and the reason is structural:
all four clades forage identically. Species identity only changes *who attracts
whom* in the affinity matrix — there is no gene for "how I make a living". A
niche rewards a different strategy, not a different social network. The next step
is a diet/tolerance gene (grazing rate vs toxin tolerance, say) so that rich,
crowded patches and poor, quiet ones reward different specialists.

## The diet gene, and where it stalls

`diet` ∈ [0, 1] is a single heritable scalar that trades foraging speed against
toxin tolerance:

```
graze_rate *= 0.75 + 0.5 * diet                       // 0.75x .. 1.25x
toxin above a threshold cuts intake by 1/(1 + over * toxin_damage * (0.5 + diet))
```

The first version had the sign inverted — `(1.5 - diet)` meant high diet was both
faster *and* more tolerant, i.e. strictly dominant, and diet converged to 0.93
with no spatial pattern. Once corrected, selection still runs to ~0.90 in every
configuration tested, for a clear reason: the marginal gain from eating faster
(+0.22 energy/s per unit diet) exceeds the marginal cost of toxin (+0.15/s), so
greed wins everywhere.

Measured over 30 000 ticks at 50 000 slots, splitting the population by local
toxin, the spatial split is ~±0.003 — noise. The mechanism is wired and under
selection, but a *globally produced* toxin smears out to a uniform concentration,
so there is no spatial gradient for diet to track. To get partitioning you need a
resource only some creatures can use, or territory defence — not a chemical
everybody makes.

## Scale: the genome pool is the wall, not the particles

Particles are cheap (64 B each). The genome pool is not: one slot is
`GENOME_STRIDE` floats, and Vulkan caps a single buffer at 2 GiB. In f32 that is
**1.68 M distinct genomes**; above it the buffer fails to create and the sim runs
empty (which is exactly how 2M and 4M "died" the first time I tried them).

Two fixes:

1. **f16 genome storage.** Weights are read through `G()`/`setG()` accessors
   generated into the two shaders that touch the pool, so the element type is a
   one-place switch. Halves the pool (3.35 M genomes) *and* halves the cold read
   that dominates the brain pass. Gated on `Features::SHADER_F16` with an f32
   fallback, and `cargo test` compiles both variants.
2. **256-wide workgroups everywhere.** Vulkan allows at most 65535 workgroups per
   dimension, so 64-wide groups capped the sim at ~4.2 M particles regardless of
   memory. At 256 the ceiling is ~16.7 M.

`Sim::new` still clamps the pool to the device's real `max_buffer_size` and logs
it, so oversubscription degrades to cloning instead of dying.

Measured on a Radeon AI PRO R9700 (32 GB), f16 pool:

| slots | alive | ticks/s |
| --- | --- | --- |
| 1 M | ~600 k | ~180 |
| 2 M | 168 k → growing | 297 |
| 4 M | 336 k → growing | 146 |
| 6 M | 301 k → growing | 70–91 |

The sub-million figures for 2M+ are still recovering from the initial die-off
(`--lifespan 700` kills the seeded cohort), so they are not equilibrium numbers.

## Morphology: why you get texture instead of organisms

Three measured facts, all of which bound what this system can produce:

1. **Blob size in particles tracks the neighbour count.** A coherent clump is a
   few interaction radii across, so it holds roughly `c · k` particles. At k = 22
   that is ~60–90 particles no matter how many total particles you run.
2. **Blob size on screen is `blob_particles / total_particles`.** So *fewer*
   particles means *bigger* organisms. The same physics at 6 000 particles reads
   as discrete bodies; at 1 M it is fine texture. This is the cheapest lever there
   is, and it is why the organism clip runs at 6 000 slots.
3. **Raising k to grow blobs collapses the ecology.** k = 150 / 400 does produce
   genuine rounded droplets with dense cores — the best-looking structures in the
   project — but the population crashes from 30 000 to a few hundred and ends up
   pinned against the walls. A clump strong enough to hold together exhausts the
   one cell it sits on; food is local, so a big blob starves itself.

Getting high-k to be sustainable first required making the energetics
density-invariant: food regrows **per cell**, and cells per unit area scale as
1/radius², so per-capita supply falls as 1/k. Sunlight and the toxin threshold are
now both scaled by `neighbours / 22`. Without that, any k ≠ 22 silently starved.

What is still missing for true organisms:

* **Group-level reproduction.** Right now individuals divide. A clump that splits
  as a unit (inherit, mutate, disperse) is what makes discrete organisms with
  identity and heredity.
* **Membrane / boundary differentiation.** Nothing in the genome knows "I am on
  the edge of a body". A brain that reacts to low local density could form one.
* **Locomotion.** A blob that migrates to fresh food would stop starving its own
  patch — and that is exactly the mould behaviour the system is reaching for.

## Field forces: the chemistry now pushes

The grid used to only *ring up* graded resources; nothing in it produced a force.
It now generates three, so the fields shape bodies instead of just feeding them:

| channel | gradient | effect |
| --- | --- | --- |
| food | up | forage (`--chemotaxis`) |
| signal | up | aggregate (`--signal-attract`) |
| toxin | down | flee (`toxin_repel`) |

Two details make aggregation stable rather than catastrophic:

* **Basal emission** (`--signal-basal`). Emission was a brain decision, and
  selection had driven it to ~0.2 — leaving almost no attractant to follow. A
  fraction is now emitted unconditionally, as a free byproduct of being alive.
  Charging for it killed the population (a constant 0.05/s tax is a quarter of
  upkeep), so only the deliberate part is paid for.
* **Receptor saturation**. Attraction scales as `1 / (1 + signal · sat)`, because
  an unbounded "climb the attractant" force collapses everything onto one point.

Measured at 12 000 slots, 6 000 ticks: `--signal-attract 0` gives clumping of
10.8 % of particles in the densest 5 % of cells (uniform would be 4.9 %);
at the default 2.0 it is 17.9 % against a 2.7 % uniform baseline — 6.6×.

The cost is population: tight bodies exhaust the patch they sit on, so stronger
attraction means fewer, denser organisms (2 737 vs 3 767 alive). That trade is the
same one that caps `--neighbours`, and for the same reason — nothing yet moves a
body to fresh ground.

### Locomotion

Two attempts at making bodies *move*, with very different results.

**Emission tracking local food** (`--signal-fed`): the fed edge of a body should
out-signal its depleted edge and drag the mass toward fresh ground. It works, but
weakly — clumping only went 10.9 % → 12.0 % — and the reason is clear in
hindsight: inside a body food is *uniformly* depleted, so there is no persistent
gradient across it to translate along. The asymmetry only exists at the boundary.

**Food chemotaxis strength** (`--chemotaxis`) is the real lever. It was never
exposed until now, and raising it from 0.5 to 1.5 does both things at once:

| `--chemotaxis` | clumping | mean speed |
| --- | --- | --- |
| 0.5 | 12.0 % | 0.017 |
| 1.5 (default) | **20.4 %** | **0.057** |
| 3.0 | 20.5 % | 0.073 |

Bodies chase food, stay together while doing it, and the clumping is *higher* at
the same time — which is the first time this project has improved structure and
population together. At 6 000 ticks on 12 000 slots the result reads as colonies
of distinct rounded bodies with voids between them.

### Crawl strength is now a gene

`crawl` ∈ [0,1] scales how hard a lineage follows the food gradient (0 = drifter,
1 = committed crawler), stored on the particle like `diet` so the hot loop needs no
genome read. Moving already costs energy through `move_cost`, so speed and economy
are traded against each other.

It is heritable and it moves — but *down* at the default settings: mean crawl
falls 0.50 → 0.31 over 12 000 ticks, because food regrows where you already stand,
so sitting still is the winning strategy.

That is not a dead end, it is a switch, and the switch is food renewal:

| `--sun-rate` (renewal) | mean crawl after 12k ticks |
| --- | --- |
| 0.90 (fast) | 0.31 |
| 0.45 | 0.70 |
| 0.25 (slow) | 0.86 |

Crawling is selected for exactly when standing still exhausts your patch, and
selected away when it does not. That is the first clean demonstration in this
project of an ecological parameter changing which behaviour evolves.

## Watching Fraser's run, and what it took to get rings

I scrubbed through [@fraserpricee's post](https://x.com/fraserpricee/status/2129988397209104788)
frame by frame. Its overlay reads **`pop=3,000,033 63.8/64 steps/s  1748px  zoom 3.8x`** —
three million particles, sixty-four steps per second, and a population pinned at
*exactly* capacity, which is the first big structural difference from this project.

Morphology, as observed:

* **Hollow annuli.** Bodies are rings — a coloured shell with an empty centre —
  not solid blobs. At one zoom the whole arena is a packed mosaic of them.
* **Species-stratified shells.** A body is a magenta core inside a green rim (or
  the reverse), i.e. a membrane of a different lineage.
* **Two-phase coexistence.** Distinct condensed bodies plus a dilute gas of
  loose particles filling the gaps between them.

Reproducing the rings here took two changes *together*:

```
alife --headless --particles 12000 --pop-fill 1.0 --beta 0.7 \
      --lifespan 700 --fertility 0.95 --seed 7
```

* `--beta 0.7` — a much larger hard core (the repulsive radius is 70 % of the
  interaction radius instead of 30 %), so particles pile into a *shell* at a
  preferred radius instead of collapsing to a solid centre.
* `--pop-fill 1.0` — seed the arena at capacity so every birth needs a death.
  A pinned population is constant competition; a half-empty world is not.

Neither works alone. `beta 0.7` on a 30 %-seeded world just fragments into loose
particles. And the regime is sensitive: when I changed both of those *as defaults*
and re-ran, the different seeding produced a completely different trajectory and a
dense mush — same flags, different starting population, different world.

## Matching the look of Fraser's run

Its overlay reads **`pop=3,000,033 · 63.8/64 steps/s · 1748px · zoom 3.8x`**. Three
million particles, sixty-four steps a second, and a population pinned at *exactly*
capacity every frame.

What it looks like, frame by frame:

* **Hollow annuli.** Bodies are rings — a coloured shell around an empty centre.
  At one zoom the arena is a packed mosaic of them.
* **Species-stratified shells** — a magenta core inside a green rim. That shell is
  what makes them read as cells rather than blobs.
* **Two-phase coexistence** — condensed bodies plus a dilute gas filling the gaps.
* **Presentation:** pale paper background, small hard saturated specks, no glow.
  Not a nebula.

What closes the gap here:

| change | effect |
| --- | --- |
| `--theme light` | cream paper, small alpha-blended specks, no field wash — the single biggest visual difference |
| `--pop-fill 1.0` | seed at capacity so every birth needs a death |
| `--beta 0.7` | hard core at 70 % of the interaction radius → particles shell at a preferred radius → **rings** |
| `--sun-rate 5` | raises carrying capacity so the arena actually fills |

Rings need `--beta 0.7` **and** a pinned population; neither alone works.

### The remaining gap, and why

At his density ours turns into space-filling **sheets** and one lineage wins,
where his stay as separate **rings** with several colours coexisting. The reason
is structural, not cosmetic:

* **His run has no food economy.** Nothing starves, so 3M particles sit at full
  capacity indefinitely. Ours is carrying-capacity limited: a dense body eats its
  patch, and bodies stop growing before a ring can close.
* **Ours has one shared resource.** Gause's law then applies — the best competitor
  takes the arena. His colours coexist because they are not competing for anything.

To get his morphology at his density we would have to either relax starvation
(supply food proportional to live population) or give each lineage a distinct
resource. Both are real design changes, not tuning.

### The trick that actually closed the gap: zoom

His bodies look large because the **camera is magnified 3.8×** onto a sub-region of
a much larger world. Mine always fitted the entire arena, so bodies were always
small and the frame always sparse. `--zoom 3.5` changes what fills the screen
without touching any physics.

Two more levers, both needed:

* `--matrix self` — self-attraction (`A[i][i] = 1`) with cross-repulsion
  (`A[i][j] = -0.85`) instead of a random matrix. A random matrix is net
  attractive, so at high density *every* body merges into one connected sheet and
  the best competitor takes the arena. Cross-repulsion keeps lineages apart and
  gives coexistence for free — magenta and green end up as separate territories
  with a clean boundary instead of a monoculture.
* `--sun-rate 4` — enough supply that the population actually sits at capacity.

Ten thousand ticks, then zoomed:

```
alife --particles 40000 --pop-fill 1.0 --beta 0.7 --sun-rate 4 \
      --matrix self --theme light --zoom 3.5 --lifespan 700 --fertility 0.95
```

That gives dense coloured bodies interleaved with voids at microscope scale —
a tissue mosaic rather than a nebula. Still not his rings: rings need bodies that
can grow large without starving, which needs the energy economy to stop binding
(see above).

### A repulsive tail: why bodies were always solid

Attraction that never dies out inside the radius means a body can never stop
growing — it becomes a solid disc. `--shell` adds a **repulsive tail** beyond
`shell_mid` (default 0.7 of the radius), so a body reaches a preferred radius and
has to hollow out. That is the mechanism behind shells and rings.

Measured effect at 40 000 particles, 9 000 ticks, zoomed 3.5×:

| setting | clumping | look |
| --- | --- | --- |
| `--shell 0` | 22.9 % | solid sheets, one lineage wins |
| `--shell 1.0` | 23.7 % | loose filigree, three lineages interwoven |

It made structures *looser and more intricate* rather than closing them into
rings: the tail stops growth but the cross-repulsion from `--matrix self` keeps
tearing the shells open. Rings need a shell that is cohesive against itself and
repulsive only at long range, which means the tail has to be gentler than the
attraction band and the body has to be large — and bodies only get large when they
stop starving.

## Dials that matter more than the rest

**`--neighbours`** (default 22) sets expected neighbours inside the interaction
radius — compute cost scales linearly with it, and it fixes the physical scale of
emergent structure. The arena is scaled from it, so density is identical at any
particle count: 1M particles looks like 200k rendered smaller, not like a
different simulation.

**`--sun-rate`** vs **`--graze-rate`** sets where the population equilibrates.
Supply is `cells × sun`, demand is `population × graze`; the saturating intake
curve is what turns crowding into starvation when demand exceeds supply.

**`--brain-scale`** is the *maximum* neural influence. Each individual also
carries a `gain` gene in `[0, 2]` scaling its own brain, so selection can
amplify or mute the controller rather than you having to guess.

## Known limitations / next steps

* **Genome locality.** `brain` reads a cold ~1 KB per particle per evaluation.
  As distinct genomes grow this leaves L2 and throughput decays. Fix: sort
  particles by genome id so a workgroup shares one genome. Biggest remaining win.
* **Fixed genome size**, so there is no selection pressure on brain size (the
  per-parameter metabolic cost is constant). Variable-size genomes need chunked
  storage or compression.
* **Grazing is not exclusive within a tick.** Many particles read the same cell
  before any of them is charged for it; the saturating intake curve hides most of
  it, but dense clumps over-graze slightly.
* **Spatial hash overflow** past `CELL_CAP = 64` per cell is dropped, not resized.
* **The windowed path is untested on this machine.** Offscreen capture exercises
  the whole render pipeline including the field pass; surface acquire/present has
  not run, because a hidden window never receives redraw events.

## Roadmap

| phase | focus |
|---|---|
| 1 ✅ | GPU particle system, per-individual MLP, energy, birth/mutation/death, particle-life structure |
| 2 ✅ | Chemistry field: diffusion, grazing, excretion, chemotaxis, trophic self-regulation |
| 3 | Scale: genome-sorted dispatch, f16 genomes, counting-sort hash, 4M+ |
| 4 | Long runs: checkpointing, lineage tracking, population statistics over time |
| 5 | CUDA backend for the T4 boxes behind the same pass interface |
