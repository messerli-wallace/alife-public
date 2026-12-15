# How Fraser Price's engine actually works

Collected from his own replies on X (Dec 2026), verbatim where quoted. This is the
reference design; the current Rust build does **not** match it yet.

## The substrate

> "Particles live at continuous positions over a 'field tensor': a GxG grid where
> each cell holds an F-dim vector (here 1k×1k×32)."

> "Particles never interact directly. Everything goes through the field: they read
> it, absorb from it, and write back to it."

So: a 1 M-cell grid, **32 channels per cell**, and *no pairwise forces at all*.
1k×1k×32 floats is only ~128 MB — cheap, because the structure lives in the field,
not in the particles.

## The cell

> "each dot is a randomly mutated replicating cellular 'agent' which acts via
> energy fields; no energy means death."

> "3 million cells, each has an evolved **RNN brain (~20k avg params, ~60B total)**."

> "they live in an energy field, spawn randomly, can divide with random mutation and
> die if they run out of energy, so its just basic selection for persistence."

> "they spawn randomly, and each cell has a division output gate which determines
> when to split."

> "the architecture itself can also mutate (can add recurrence/layers/params,
> otherwise a basic MLP). so do the 'senses' (i.e. NN inputs)."

> "there's also the ability to pay for 'copy fidelity' with energy; i.e. you need to
> spend energy to have less random mutation on division."

## The loop

> "dynamics are all field-based; they live on an energy field and the NN dictates
> how they absorb from/emit to the field (NN outputs)"

> "1. energy field injection (i.e. sunlight)"

> "absorb to + or - energy depending on the cell"

> "field injection is random and can be seasonal/other sampled ranges + configs"

> "colour = behaviour; different cells diffuse/interact and rapidly form persistent
> symbiotic structure."

> "they can emit/absorb energy and can create local basins which they can seesaw in"

## What emerges, and why

> "i didnt code the multicellular 'fish'; they simply emerge because they help their
> cells persist."

> "the bigger organisms are pluricellular... they bud/split off and recombine but
> that's closer to colonial behaviour"

> "i do see 'cell membranes' and self-similar division."

> "i dont see this when i disable heredity, its caused by selection"

> "there is no 'end' or 'telos' or fitness function... open-ended environment, death
> and random mutation... the emergent behaviour/adaptation to the env is implicit
> natural selection."

## Consequences for this repo

Four things here are structurally different from what is built:

1. **No pairwise interaction.** Every force in the current sim comes from the
   neighbour loop. His cells have none — all coupling is via the field. That is why
   body size here is welded to the neighbour count and why high density merges
   everything into one sheet: pairwise attraction has no length scale, a diffusing
   field does.
2. **32 channels, not 4.** The field is a communication substrate, not just food +
   waste. Colour = behaviour because colour *is* the field signature.
3. **RNN, not MLP.** Recurrence gives memory; memory is what makes behaviour rather
   than reflex.
4. **Division is a network output**, not an energy threshold with a random roll.
   That is what makes splitting a decision an agent can be selected on.

## Rebuild order (highest value first)

1. Field tensor: N channels (start at 8), particles read/absorb/emit per channel.
2. Kill `interaction.wgsl`'s pairwise force; drive motion from field gradients.
3. Brain: inputs = local field vector + gradient; outputs = per-channel emit +
   division gate. Recurrent state per particle.
4. Division gate replaces the energy threshold; copy-fidelity costs energy.
5. Then mutation of architecture (recurrence/layers/senses) — the thing that makes
   it open-ended rather than just parametric.

## How he picks universes (Dec 10 2026 thread)

> "Clips are taken from an automated search over 'universes' (i.e. environment physics)…"

These are the universes that score highest on diverse, open-ended evolution, or that best
match a multimodal-embedding query: a prompt such as "a petri dish", or a target image or
video. He calls it "heavily inspired by" Sakana AI's **ASAL** (Kumar et al. 2024,
arXiv 2412.17799), with newer embedding and search methods. Agent-guided search is next.

So the world parameters (sources, diffusion, decay, absorption ranges, and so on) are found by
search, not by hand. The heritable cell rules above stay fixed. See `HANDOFF.md` §0 for the
ASAL objectives and our state.
