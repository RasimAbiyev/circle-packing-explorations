# Circle Packing Explorations

This repo documents an independent attempt at the "pack N circles (free
center + free radius) into a unit square to maximize the sum of their
radii" problem, for several values of N.

**This is not a scientific discovery or a world-record claim.** Below is
an honest account of exactly what was done, which results were compared
against known records, which weren't, and why.

## Problem

Place N circles inside a unit square such that:
- no two circles overlap
- no circle extends outside the square

...while maximizing the sum of all radii (Σr_i).

This is the same problem used as a benchmark by
[AlphaEvolve (Google DeepMind, 2025)](https://arxiv.org/abs/2506.13131)
and follow-up work (ShinkaEvolve, ThetaEvolve, etc.) for N=26 and N=32.

## Method

Simple and transparent: `scipy.optimize.minimize` (SLSQP, with analytic
Jacobians for larger N) from multiple random starting points, followed
by basin-hopping-style refinement (perturb the best solution found,
re-optimize, keep improvements). An LLM (Claude) was used to write and
manage the code — this is NOT an evolutionary/self-improving system like
AlphaEvolve.

See the `code/` folder for details.

## Results

### N = 26 (heavily studied benchmark point)

| Source | Σr |
|---|---|
| Friedman, 2012 (human-found) | 2.634000 |
| **This repo (SLSQP + basin-hopping)** | **2.632342** |
| AlphaEvolve, 2025 | 2.635863 |
| ShinkaEvolve, 2025 (current best known) | 2.635983 |

Reached 99.94% of the known human record, but didn't beat it. N=26 is
one of the most competitive configurations in the literature — beating
the record here was never a realistic goal; the point was to honestly
test the method against a known baseline.

![N=26 packing](results/circle_packing_n26.png)

### N = 50 (no published record found)

| Source | Σr |
|---|---|
| **This repo (SLSQP + basin-hopping)** | **3.645852** |

No published record was found for direct comparison at the time of
writing. This does **not** mean "first in the world" — only that no
record was found in the search performed. Presented as an independent,
verifiable computation, not a discovery.

![N=50 packing](results/circle_packing_n50.png)

### N = 104, 110, 120, 125, 130, 135, 140, 150, 155, 160, 170 — accepted into Packomania

[Packomania](https://www.packomania.com/csqv/csqv.html) is the actively
maintained reference database for this exact problem, curated by Eckard
Specht since 2011. Its table is complete for N=1–100, but only has a
handful of special (non-record) entries beyond that. These 11
configurations were submitted and, after a few rounds of fixing
floating-point precision issues (worth reading — see below), accepted
into the database.

| N | Σr |
|---|---|
| 104 | 5.312597 |
| 110 | 5.451092 |
| 120 | 5.703544 |
| 125 | 5.820095 |
| 130 | 5.818452 |
| 135 | 5.988451 |
| 140 | 6.103360 |
| 150 | 6.246254 |
| 155 | 6.412434 |
| 160 | 6.535002 |
| 170 | 6.746840 |

![N=104 packing](results/circle_packing_n104.png)
![N=110 packing](results/circle_packing_n110.png)
![N=120 packing](results/circle_packing_n120.png)

`.pck` files for all submitted configurations are in `results/`, in the
format Packomania expects (centered coordinate system, sorted by
increasing radius).

## The precision lesson (the part I'd actually recommend reading)

"My constraints are satisfied to within 1e-9" and "satisfied to within
3e-12" turned out to be very different standards once someone else's
downstream tooling depends on the latter. A few of the submitted
packings had contacts that were numerically almost-but-not-quite
non-overlapping (violations on the order of 1e-9 to 1e-11) — invisible
in a plot, but enough to get flagged. Fixing this properly (not just
slapping on a large safety margin, which overcorrects) meant re-running
optimization with tighter convergence tolerances, and for one case
(N=170), the numerical floor of my method for that problem size was
genuinely higher than what was needed — the curator ended up refining
that one on his end.

## Honesty notes

- None of these results are proven globally optimal — all are local-
  search solutions: good, but unproven.
- The N=50 result took a few minutes of compute; systems like
  AlphaEvolve run vastly larger, longer searches. Direct comparison
  isn't fair.
- This repo is an educational/experimental project meant to show how a
  real generate-test-improve loop works with AI assistance in
  mathematics — not a claim of novel discovery.

## How to run

```bash
pip install -r requirements.txt
python code/pack_n26.py      # first multi-start pass for N=26
python code/pack_n50.py      # first multi-start pass for N=50
python code/refine_n50.py    # basin-hopping refinement for N=50
python code/pack_n104.py     # vectorized fast optimizer, N=104
```
