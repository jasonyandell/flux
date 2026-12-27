---
title: v2 wave gate is temporal-null — why sum_long wins and the gate doesn't, why throttle is different
kind: topic
first_seen: 2026-05-16
last_updated: 2026-12-27
status: active
---

## December replay

The May hypothesis below overstates the evidence. At R=20 the gate lost
0–15 on 308 boards against the ungated long field. At the shorter horizon
it went 0–5, inconclusive. Zero decisive pairs in May could not establish
invariance. The December replay also overturned the supposed seat-bias
floor. See [[../questions/open|open questions]] for the current comparison.

## May hypothesis

The wave gate (the 60%-MAX strength threshold in `sum_wave` /
`wave_long`) is a **temporal** modulation of when a cell fires. It
contributed 0/0 board-coherent matched-pair decisions vs vanilla
`sum` in exp 25 — measurably null. The long-range field (γ=0.94 in
`sum_long`) and the per-cell outflow cap (in `lightning_sum_
throttled`) are **spatial** modulations and both produce real,
statistically significant wins: `sum_long` won 5/6 coherent vs sum,
`throttled-sum` won 9/9 vs sum at p≈0.004.

The mechanism is the same one that makes `sum` benefit from γ↑ and
makes `max` not (see
[[v2-aggregator-gamma-mechanism|v2-aggregator-gamma-mechanism]]):
**sum-aggregated potential fields are integrative — they smooth over
time and space.** A per-cell timing change has no surviving signal
downstream because the integrand absorbs the phase shift. A per-cell
spatial change (different neighbours contribute, or different outflows
fire) does survive, because the integrand is a different sum.

This page makes the prediction explicit, walks the kernel math, and
names the cheap experiments that would either replicate the null-at-
larger-boards observation or surface an emergent temporal effect at
scale.

## The three modulations on top of `sum`

`lightning_sum` is the baseline (`sum` aggregation, γ=0.85, all
"productive" outflows fired). Three modifications have been studied:

| modulation             | axis        | how it changes the per-cell decision                         | exp 25-27 vs sum            |
|------------------------|-------------|--------------------------------------------------------------|-----------------------------|
| `sum_long`             | **spatial** | γ↑ from 0.85 to 0.94 — widens the integration kernel from ~6.67 to ~16.67 hops | **5/6 coherent (83%)** |
| `lightning_sum_throttled` | **spatial** | caps `desired` slots to top-N by `pot[d]` (default 1 of 6) — changes which outflow fires | **9/9 coherent (100%)**, p≈0.004 |
| `sum_wave` / `wave_long` gate | **temporal** | per-cell threshold: `desired` zeroed when `strength < 0.6 · MAX` | **0/0 coherent — null**     |

That table is the whole story: exactly the *temporal* modulation is
null. The two *spatial* modulations both win. This is not a
coincidence; it's what an integrative aggregator does.

## The wave gate, from the kernel

`_wave_gate` in `python/flux_v2/solver_vec.py:1235`:

```python
def _wave_gate(state, seat, wave_frac, attack, relay, gate_attack):
    is_mine = state.owner == seat
    below = (state.strength < wave_frac * MAX_STRENGTH) & is_mine
    if gate_attack:
        desired_fired = attack | relay
        desired_gated = np.zeros_like(attack)
    else:
        desired_fired = attack | relay
        desired_gated = attack
    return np.where(below[:, None], desired_gated, desired_fired)
```

`wave_frac = 0.6`. The gate zeroes a cell's `desired` outflows when
strength is below 60% of `MAX_STRENGTH`. The underlying `pot` field is
unchanged; only the actuation mask flips.

Strategically: a cell that just took damage (or just got captured)
must climb back above 60% MAX before it can fire. Under v2 fluid
physics, that climb takes O(10s) of ticks for a mid-strength cell, a
small fraction of a typical game length (thousands of ticks). So the
gate is a *delay*, not a *suppression*: total flux output over the game
window is roughly the same, just emitted at different times.

## Why temporal-only is null under sum aggregation

The `lightning_solver_actions` pipeline produces `pot` via the `sum`
Bellman fixed point:

```
pot* = (I − γP)^{-1} · intrinsic
```

The per-cell outflow decision is `argmax_k pot[neighbour(c, k)]`. Then
the wave gate zeroes `desired[c, *]` if `strength[c] < 0.6 · MAX`.

What does the *downstream* cell see? The downstream cell's own `pot`
depends on its own intrinsic + γ × (sum over neighbours of their pot).
Two things matter:

1. **`pot` is computed from `intrinsic`, not from upstream firing.**
   The Bellman iteration only reads `owner`, `strength`, and (for
   `sum_pw`) `edge_pressure`. Whether a particular upstream cell
   fires this tick does not enter `pot` directly. The gate touches the
   actuation mask only, not the field.
2. **Downstream cells aggregate inflow over time.** Under fluid
   physics (`EDGE_ALPHA < 1`), `edge_pressure[d, k]` is a time-
   integrated quantity. A delay of 10 ticks in when an upstream cell
   fires shows up as a phase shift in `edge_pressure`, which smooths
   into the same long-run average. The downstream cell's strength
   integrates `edge_pressure` again. By the time the signal reaches a
   strategic decision (cells per AI-tick or kills per game), the
   timing has been integrated twice. The phase shift is gone.

Concretely: if cell `A` would have fired at tick `t` without the gate
and fires at tick `t + δ` because of the gate, neighbour `B` receives
the same flux `Φ` either way; the only difference is a `δ`-tick lag in
when `B`'s strength rises. Both cells' `argmax_k pot[*]` decisions are
driven by `pot` (state-shape-dependent, time-smooth) and by relative
inflow rates (time-smooth in the fluid limit). They produce the same
strategic outflow choices.

## Why spatial *is* different

Compare to `sum_long` and `throttled-sum`:

- **`sum_long`** moves γ from 0.85 to 0.94, widening
  `(I − γP)^{-1}`'s effective horizon from 6.67 to 16.67 hops. Now
  the cell's `pot` integrates over *different cells* — more distant
  enemy cells contribute discounted intrinsic mass. The argmax-k
  decision changes whenever the relative ordering of `pot[neighbour]`
  flips. This produces a different actuation pattern *per-tick*, not
  a delayed version of the same pattern. The downstream signal is
  measurably different by construction.

- **`throttled-sum`** caps `desired` slots to top-N by `pot[d]`. The
  cell goes from firing all 4-6 productive outflows to firing only
  the best one. Per-edge throughput rises (no spill across 4 slots
  competing for the same source budget), waste falls, and the spatial
  distribution of `edge_pressure` is now concentrated on the
  highest-`pot` edge. Different cells receive different inflow
  amounts than before. Downstream `argmax-k` decisions change.

Both are spatial: which edges carry pressure, and which neighbour
contributions enter the Bellman fixed point. Neither is recoverable
by integrating over time.

## Connection to the aggregator–γ mechanism

[[v2-aggregator-gamma-mechanism|v2-aggregator-gamma-mechanism]] argues
that `sum` produces smooth potential fields (SNR ∝ √reach) because it
integrates many independent contributions. The same argument applies
to integration over *time*: if you delay any single contribution by
`δ` ticks, the time-averaged sum is unchanged. So temporal
modulations on individual cells get washed out by the time-
integrating aggregator on the downstream side.

The deeper principle:

> **Integrative aggregators are invariant to per-source temporal
> phase shifts. They are *not* invariant to changes in which sources
> contribute.**

Predictions follow naturally:

1. **Any pure timing modulation of `sum` will be null** at matched-
   pair scale. The gate is one such modulation; others (random
   firing-tick jitter, periodic firing schedules) should also produce
   0/0 coherent. This is a falsifiable family-claim, not just a
   single-mechanism observation.
2. **Temporal modulation paired with `max` aggregation should be
   *measurable*** (positively or negatively): max picks a single
   instant's argmax, so phase shifts move which neighbour wins. This
   is consistent with `max_wave`'s reported strong gating effect
   ("max_wave 8-2, dramatic gating effect" in the watch-list at
   `wiki/topics/v2-overnight-research.md:156`).
3. **Throttle is structurally different from gate**, even though
   both look like "constrain output." Throttle is spatial; gate is
   temporal. Conflating them when designing learnable policies is a
   bug.

## What this means for the question as written

`open.md` asks "is the gate doing anything, or is `sum_long` the
simpler win?" Exp 25's answer was empirical (0/0 vs 5/6); this page
adds the mechanism (temporal-null follows from integrative
aggregation) and a *family-level* prediction (any timing-only
modulation of sum should be null). The remaining open item — replicate
at larger boards (R=25+) and across more seeds — should still be
done, but the mechanism predicts the replication will reproduce the
null:

- **R=25 prediction.** Same null. The board is bigger but cells still
  receive integrated inflow; if anything, longer paths smooth phase
  shifts more.
- **Seed variation prediction.** Same null on every seed. The gate's
  effect on any individual game is small; board variation dominates. Coherent decisions stay at 0.
- **Larger fraction of contested cells** (high dead-cell %, dense
  fronts) — slightly more "below-threshold" cells, slightly stronger
  gate effect, but still washed out by sum aggregation. Predicted
  coherent decisions: bounded by the rate at which the gate's per-
  cell delays correlate to produce a global pulse, which is zero under
  uncorrelated reset timings.

The only way to *break* the prediction is to add a *correlating*
mechanism — e.g., synchronized global firing on a clock, not a per-
cell strength threshold. That changes the aggregator's input
distribution by adding a global mode, and IS spatial in disguise (the
mode shifts which cells contribute together). `lightning_pulse` was
exactly this and lost 0-19 vs sum
(`wiki/topics/v2-overnight-research.md:143-146`), confirming that
synchronized global timing is *bad* for sum; the relevant case is
local, uncorrelated timing being null, which the gate exhibits.

## Predictions, in falsifier form

1. **`sum_wave` vs `sum` at R=25 P=12 40%-dead** (the standard
   matched-pair protocol from
   [[v2-overnight-research|v2-overnight-research]]'s methodology
   section), with seat-rotation: ≤1 coherent decision per 20 matched
   pairs. Null at the noise floor.
2. **`max_wave` vs `max` at the same protocol**: ≥3 coherent
   decisions per 20 matched pairs in *some* direction (gate matters
   because max picks one term). Sign is open — the watch-list note
   suggests `max_wave > max` at R=20.
3. **`sum` with a random-jitter ±5-tick firing-time perturbation
   per cell**: ≤1 coherent decision per 20 matched pairs vs vanilla
   `sum`. Pure timing noise is null.
4. **`sum` with a synchronized global "fire-only-on-even-ticks"
   schedule**: large effect, sign predicted negative (a global mode
   is bad for sum, per the `lightning_pulse` precedent).

Predictions 3 and 4 isolate "temporal modulation alone" from "any
modulation that ends up changing which cells contribute together."
They are the cleanest test of the family-claim that integrative
aggregation is invariant to per-source temporal phase but not to
correlated timing changes.

## What remains open

The empirical replication itself (predictions 1-4) — none have been
run. The original sample size for the 0/0 finding was small (exp 25 had
6 board-coherent decisions total), so the matched-pair n needs to
go up before "null" is a confident claim. At R=25 report decisive pairs and uncertainty, since even 20 pairs may yield few decisions.

A second open thread: does the gate matter for **learned** policies?
A policy that conditions its firing decision on cell strength (the
natural thing to learn) might recover gate-like behaviour as a
side effect of distilling from `sum_long`. If it does, the gate is
"redundant once you have the long-field"; if it doesn't, the gate
is "structurally invisible to integrative aggregation, full stop."
This connects to
[[v2-ppo-vs-solver-gap|v2-ppo-vs-solver-gap]]'s edge-voting
distillation surface — the right experiment is to distill from
`sum_long` and check whether the learned policy spontaneously gates,
gates on a different threshold, or never gates.

## See also

- [[v2-overnight-research|v2-overnight-research]] — exp 25
  decomposition (gate-only 0/0; long-field 5/6), exp 27 mechanism, and
  the matched-pair protocol.
- [[v2-aggregator-gamma-mechanism|v2-aggregator-gamma-mechanism]] —
  the closed-form reason `sum` is smooth and `max` is brittle. The
  temporal-invariance argument is a direct extension of the spatial-
  averaging argument there.
- [[v2-temporal-strategy|v2-temporal-strategy]] —
  `lightning_sum_throttled` (the *spatial* cap that's currently the
  ranking-topper). Confirms that the right way to add structure on
  top of `sum` is spatial, not temporal.
- [[v2-algorithmic-solvers|v2-algorithmic-solvers]] — solver family
  including the `*_wave` variants whose nullness this page explains.
