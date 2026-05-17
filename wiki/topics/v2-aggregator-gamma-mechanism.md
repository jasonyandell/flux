---
title: v2 aggregator–γ mechanism (why sum likes long reach and max doesn't)
kind: topic
first_seen: 2026-05-16
last_updated: 2026-05-16
status: active
---

## TL;DR

The v2 lightning potential is a graph Bellman iteration; the choice of
aggregator (sum vs max) selects the *semiring* the iteration lives in,
and that semiring decides whether the discount γ buys you signal or
noise.

- **`sum`** is value iteration in the standard `(+ , ×)` semiring. It
  is a discounted random walk; `pot[c]` is the integral of intrinsic
  values weighted by `γ^|walk|` over all walks. Many independent
  contributions add up, so per-source noise averages out as the
  effective horizon grows. **Longer reach → sharper gradient.**
- **`max`** is value iteration in the tropical `(max, ×)` semiring. It
  is a discounted shortest-path; `pot[c] = max_d γ^{dist(c,d)} ·
  intrinsic[d]`. A single term wins, and at higher γ the gap between
  near and far winners flattens. **Longer reach → more brittle
  argmax.**

That is the mechanism behind the overnight 16/16 board-coherent decisions
of `sum(γ=0.94)` vs `max(γ=0.94)` (exp 27, p≈0.000015) and the 0/7
coherent for `max(γ=0.94)` vs `max(γ=0.85)`: γ is a friend of integrating
aggregators and an enemy of selecting ones. Generalises into a
*transferable design principle* — aggregator semantics constrain which
hyperparameter regimes are useful — and produces concrete falsifiers for
future solver designs (see "Predictions" below).

## The kernels (from `python/flux_v2/solver_vec.py`)

Two Bellman updates, both with the same intrinsic field and the same
`gamma`, iterated to a fixed point:

- **sum**
  ```
  pot[c] = intrinsic[c] + γ · Σ_{d ∈ N(c)} pot[d] / deg(d)
  ```
- **max**
  ```
  pot[c] = max( intrinsic[c],  γ · max_{d ∈ N(c)} pot[d] )
  ```

(Lines `solver_vec.py:318-396` for the numba kernel and `:76-100` for
the MLX-compiled version. Same math, different backend.)

## Closed-form fixed points

Write `P` for the column-normalised neighbour matrix (random-walk over
live cells), `r` for `intrinsic`, and `pot*` for the fixed point.

### Sum is a discounted Green's function

`pot* = r + γP · pot*`, so

```
pot* = (I - γP)^{-1} · r  =  Σ_{k=0}^∞ γ^k P^k r
```

`P` is column-stochastic with spectral radius 1, so the series converges
for any `γ < 1`. The contribution to `pot*[c]` from intrinsic value at
node `d` is the probability of a random walker starting at `c` ever
visiting `d`, weighted by `γ^{steps}`.

Effective horizon: `1/(1-γ)`.

| γ    | horizon (hops) |
|------|----------------|
| 0.85 | 6.67           |
| 0.92 | 12.5           |
| 0.94 | 16.67          |
| 0.96 | 25             |

γ=0.85 → γ=0.94 is a **2.5× horizon increase**.

### Max is a tropical (max-plus) Green's function

In the `(max, ×)` semiring the analogous fixed-point is

```
pot*[c] = max_d  γ^{dist(c,d)} · intrinsic[d]
```

where `dist(c,d)` is graph distance in the live subgraph. Only the
single best (intrinsic-value, distance) pair determines `pot*[c]`.

## Why γ helps sum

Three independent reasons, all pulling the same direction:

1. **Signal averages, noise cancels.** At horizon `h`, the number of
   distinct walks ending at distance `≤h` grows roughly as `deg^h`.
   Each walk contributes a noisy estimate of "what's at the other end."
   Independent noise on `N` contributions averages out as `1/√N`. So
   doubling effective reach roughly halves the per-cell noise on the
   gradient direction. **Signal-to-noise scales as √reach.**

2. **Stable argmax over edges.** A unit's choice of outflow direction
   is `argmax` over neighbour `pot`. Sum's gradient is built from many
   weakly-correlated contributors, so adding/removing any one neighbour
   has small effect on the argmax. The decision is locally stable.

3. **Smooth potential.** `(I - γP)^{-1}` is a low-pass operator; its
   output is spatially smooth even when the intrinsic field is patchy.
   That smoothness is what produces the "gradient flowing through
   friendly cells toward the enemy bulk" behaviour that distinguishes
   `sum` from `bfs`.

Empirically: `sum(γ=0.94)` vs `sum(γ=0.85)` was 5/6 board-coherent (exp
25) — the long-field is the active ingredient in `wave_long`'s win
over `sum`. The wave gate contributed 0/0.

## Why γ hurts max

The same three forces, all inverted:

1. **No averaging.** Max's value is determined by ONE source — the
   nearest-or-strongest target. Increasing γ doesn't recruit more
   contributors; it only flattens the discount on the existing one.
   Per-cell noise does not cancel.

2. **Brittle argmax over targets.** At γ=0.85, a target at distance 3
   has weight 0.61 and at distance 15 has weight 0.087 — the near target
   wins decisively. At γ=0.94 the same pair is 0.83 vs 0.40 — comparable
   enough that tick-to-tick fluctuations in `intrinsic[d]` (enemies take
   damage, change strength) can flip which target wins. Once the global
   argmax flips, the chosen outflow direction flips across many cells
   at once, producing thrashing.

3. **Piecewise-linear potential with moving ridges.** `pot*` under max
   is the upper envelope of `γ^{dist(·,d)} · intrinsic[d]` over targets
   `d`. The boundaries between basins-of-attraction are codimension-1
   ridges. Higher γ widens basins, so small intrinsic perturbations
   push ridges visibly, which yet again maps to direction flips.

Empirically: `max(γ=0.94)` vs `max(γ=0.85)` lost 0/7 board-coherent
decisions (exp 27). γ=0.94 is **actively worse** for max.

## Head-to-head: `sum(γ=0.94)` vs `max(γ=0.94)`

16/16 board-coherent decisions for `sum`, p ≈ 0.000015 under a fair-coin
null. (Exp 27, `wiki/topics/v2-overnight-research.md:123-133`.) The
overnight-research page treats this as the night's clearest mechanistic
finding. The math above explains *why* the result generalises: any time
you crank the discount, the integrating aggregator gets a smoother and
more informative field and the selecting aggregator gets a flatter and
noisier one.

## The transferable design principle

> **Aggregator semantics constrain which hyperparameter regimes are
> useful.**

Specifically: when designing a new solver, the choice of how to combine
neighbour potentials is not just a knob — it pre-decides whether
long-horizon discounting is even useful. Tuning γ in isolation gives
misleading signal because the optimal γ depends on the semiring.

This generalises to two families:

- **Integrating aggregators** (`sum`, mean, log-sum-exp, soft-min with
  finite temperature): SNR rises with reach; γ↑ helps; longer horizons
  produce smoother decisions.
- **Selecting aggregators** (`max`, `min`, hard `argmax`): SNR is
  reach-invariant; γ↑ flattens the argmax and adds thrashing; useful γ
  regimes are short.

`sum_pw` (pressure-weighted sum) and `wave_long` (sum + gate) are both
integrating, which is consistent with their γ=0.94 being where the
ranking landed.

## Predictions (falsifiers for the principle)

If "aggregator semantics gate γ" is a real, transferable principle, the
following should all be true under matched-pair tournaments at the
current R=25 / 40%-dead protocol:

1. **`sum_pw(γ=0.94)` > `sum_pw(γ=0.85)`** by a margin similar to
   `sum`. (Pressure-weighting changes the transition matrix `P`, not
   the semiring.)
2. **`max(γ=0.85)` ≥ `max(γ=0.94)`** — already validated at 0/7
   coherent. Should reproduce at R=25 and on different seeds.
3. **`softmax-with-temperature-τ`** (log-sum-exp aggregator) should
   interpolate: τ → 0 reproduces max (γ↑ hurts), τ → ∞ reproduces
   sum (γ↑ helps). A continuous τ sweep should show the
   γ-sensitivity curve flipping sign somewhere in the middle.
4. **`min` aggregator** (conservative / defensive selector): should
   behave like `max` w.r.t. γ — long γ is brittle because it's still
   a single-winner operator.
5. **Stalemate-rate scaling.** Higher γ at integrating aggregators
   should monotonically *increase stalemate rate* because cells are
   biased toward distant strategic targets at the expense of finishing
   nearby threats. Already observed at γ=0.96 (15 stalemates) vs
   γ=0.94 (7-10) in exp 26.

Predictions 3 and 4 are the cleanest because they vary the aggregator
while holding everything else fixed; they would either confirm the
principle as a real design rule or expose it as a `sum`/`max` artefact.

## Why this matters beyond v2

The same logic shows up in any local-aggregation algorithm on a graph
where you control the discount/temperature:

- GNN message-passing: sum-aggregators tolerate (and exploit) more
  layers / longer horizons than max-aggregators.
- Distillation targets: `sum_long` is a better label-source than
  `lightning_max` for a learned policy, because its gradient field
  is smoother and lower-variance.
- Residual-policy design: a residual on top of `sum_long` only has to
  learn corrections to a smooth field; a residual on top of `max` has
  to learn around moving ridges.

This is consistent with the
[[v2-ml-gameplay-opportunities|v2-ml-gameplay-opportunities]] argument
that solver distillation is the most attractive learning surface and
with the [[v2-grand-research-plan|grand research plan]]'s ordering
(solver factory → solver distillation → residual policy → temporal
manager).

## What remains open

Everything in "Predictions" is open at the level of a matched-pair
tournament under the current protocol. The mechanism above is
mathematically watertight in the no-noise limit (and exp 27 confirms
the sign at γ=0.94), but the *transferability* claim — that
designers should think first about aggregator semantics before
tuning γ — needs predictions 3 and 4 validated to count as a
research finding rather than a `sum`/`max` artefact.

## See also

- [[v2-overnight-research]] — empirical source (exp 25 long-field
  decomposition, exp 26 γ sweep, exp 27 sum-vs-max mechanism).
- [[v2-algorithmic-solvers]] — solver family and aggregator catalogue.
- [[v2-edge-loop-emergence]] — earlier diffusion-mode design story
  (sum / sum_pw / loop / attn).
- [[v2-temporal-strategy]] — throttled-sum currently sits above
  `sum_long` in the ranking; the same aggregator-vs-γ logic suggests
  a `throttled-max` would gain less from γ↑ than `throttled-sum`.
