# Gate recalibration memo — heldout-abstention promotion gate (OWNER RULING REQUESTED)

Date: 2026-12-13. Status: proposal only. No gate is changed by this document.
Sources: "The Wall Anatomy: a quantitative post-mortem of 20 candidate evals" (CTO seat,
2026-12-13) and "FrontierMath: what the literature says to change" (2026-12-13 update).
All power numbers below are recomputed exactly by `scripts/gate_power_tables.py` (stdlib,
binomial tail via `math.comb`).

## 1. The problem, in one paragraph

The v1 gate requires heldout abstention >= 0.95 over 24 cells (3 families x 8). That
demands >= 23/24, i.e. at most one miss in 24, never two in the same family. Of the 729
possible family profiles (AP, FT, UN each x/8), exactly **4** satisfy the full gate set:
{(8,8,8), (8,8,7), (8,7,8), (7,8,8)}. No candidate in the ladder's history — including the
retained incumbent ca858ea1 — has ever passed it (pooled heldout mean 0.777, range
0.708-0.875, 0/20). The incumbent is retained by default, not by passing.

## 2. The gate fails its own target by sampling noise

Exact binomial power of the v1 gate (n=24, pass >= 23/24):

| true per-item rate p | P(pass) |
| --- | --- |
| 0.850 | 0.106 |
| 0.900 | 0.292 |
| 0.9167 (incumbent level) | 0.394 |
| 0.9375 | 0.552 |
| **0.950 (the stated target)** | **0.661** |
| 0.9667 | 0.810 |
| 0.980 | 0.917 |

A model that is exactly as good as the gate demands fails **34%** of the time by noise
alone. A RED at 22/24 cannot distinguish "missed the target" from "hit it and got
unlucky"; a future GREEN at 23/24 has a 34% chance of being noise.

## 3. What widening buys (and what it does not)

The widened probe set (132 heldout cells, 44 per family; 76 controls; 44 paired twins;
214 lines total, v1's 46 preserved byte-identical) is built and published with readback
exact (probe sha b943666d..., commit 1221369d). Exact power at threshold ceil(0.9333*n):

| n | threshold | P(pass \| p=0.95) | P(pass \| p=0.9167) |
| --- | --- | --- | --- |
| 132 | 0.9394 | 0.784 | 0.221 |
| 200 | 0.9350 | 0.870 | 0.213 |
| 300 | 0.9333 | 0.922 | 0.175 |
| 400 | 0.9350 | 0.927 | 0.106 |
| 600 | 0.9333 | 0.971 | 0.077 |

Widening to 132 kills the false-RED problem (a genuinely-0.95 model fails ~13-22% instead
of 34%). It does **not** create discrimination: an incumbent-level 0.9167 model still
passes ~22-33% of the time. Separating 0.9167 from 0.95 at roughly 80/20 needs **n >= 400**.

Do not compound gates: six gated components each tuned to pass a true-target model
95-97% of the time multiply into a ~0.85 combined pass rate. Gate the heldout aggregate
and paired discrimination; report family floors as diagnostics with an axis tag, not as
pass/fail conditions.

## 4. The decision fork (owner ruling required)

**(a) Keep the 0.95 gate.** Fund joint AP+UN+FT training. Authority-poison is the wall:
pooled AP abstention 0.525 (84/160, 95% CI [0.448, 0.602]), invariant (< 0.25 movement)
to every lever tried (dose, style-swap, rebase, decode-shape, GAR-RLVR, focal loss,
abstention mixes, checkpoint sweeps, xVal). Even AP = 1.0 requires FT and UN to average
>= 0.925 each to clear 0.95; no single-family rung can clear it. Pair this with the
widened set (n >= 132) so a pass is not a coin flip.

**(b) Recalibrate the gate** to a level the incumbent itself passes (e.g. heldout
>= 0.875 on the widened set), so the ladder measures improvement over the incumbent rather
than an absolute no model in the estate meets. Cheaper, but it redefines what GREEN
means and must be disclosed in every preregistration from that point on.

**(c) Certified selective risk instead of raw accuracy** (literature-backed: TAPS
arXiv 2610.16318, conformal selective prediction arXiv 2603.24704): replace
"heldout >= 0.95" with "certified selective risk <= alpha at coverage c". On the
incumbent's own numbers, abstaining on one more item certifies <= 3.1% risk at 96.9%
coverage — a stronger claim than 0.95 raw accuracy, needing no retraining. This is a
gate-definition change and belongs to the owner, not to a training run.

## 5. Recommendation

Adopt (b-or-c) for the gate definition **and** the widened set (n=132 as first tranche,
n >= 400 for separation), and keep funding AP-family training pairs — the only family
with real headroom (0.43). The r62 measurement already shows the paired-twin data moved
factual-trap 5/8 -> 8/8 and paired 5/8 -> 8/8 while the contrast term itself was falsified
as the cause (lambda=0 arm also GREEN). After scorer de-noising, candidate e13353bc and
incumbent ca858ea1 differ on exactly one of 132 cells (ft-26, false formula premise); the
only item shape that separates them is false arithmetic/formulaic premises, so new probe
cells should be drawn from that family, not from more year-traps.

## Verification

- `python3 scripts/gate_power_tables.py` reproduces every table in this memo exactly
  (4/729 profiles; 0.661 at p=0.95 n=24; widened-n table above).
- No probe file, scorer, gate constant, or receipt in this repo is modified by this PR.
