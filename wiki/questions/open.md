---
title: Open questions
kind: question
first_seen: bootstrap
last_updated: 2026-12-26
status: active
---

## Open (v2 frontier)

### Can a learned policy beat `lightning_sum` / `wave_long` under big-bag rules? (sub-bullets ranked 2026-05-16; empirical answer still open)

As of 2026-05-15 it has not. See
[[../topics/v2-ppo-vs-solver-gap|v2-ppo-vs-solver-gap]] for the
diagnosis — five mechanisms behind the gap (action surface
mismatch, receptive-field mismatch with the solver's 16-hop horizon,
reward-shape sensitivity around a shallow operating point, decision-
horizon mismatch with terminal reward, symmetric self-play
aggression attractor) — and the resulting ranking of the three open
sub-bullets:

1. **Edge-voting policy with sum aggregation +
   `lightning_sum_long` distillation + curriculum** — highest
   leverage. Addresses mechanisms 1, 2, 4 simultaneously. The
   `[[../topics/v2-edge-voting-policy|v2-edge-voting-policy]]` spec
   already names the surface; the aggregator choice should be sum or
   mean, not attention or max, per
   [[../topics/v2-aggregator-gamma-mechanism|v2-aggregator-gamma-mechanism]].
2. **Curriculum (`bfs` → `lightning` → `lightning_sum`)** — medium
   leverage. Addresses mechanism 5 by replacing symmetric self-play
   with a fixed-opponent ladder; sidesteps the SET-spam attractor.
3. **More PPO capacity (HIDDEN=64)** — low / negative leverage.
   Empirically collapsed into SET-everything in <5 iters across two
   runs. Capacity on top of a wrong action surface is anti-helpful.

The fair-bar empirical test is matched-pair big-bag vs
`lightning_sum` (γ=0.85), not against the current ranking-topper
`lightning_sum_throttled` (which is a temporal-layer property and
needs a slow-recurrent manager on top of the spatial head — see
[[../topics/v2-temporal-strategy|v2-temporal-strategy]]).

### Is `wave_long`'s gating doing anything, or is `sum_long` the simpler win? (mechanism resolved 2026-05-16; R=20 replayed 2026-12-26; R=25+ open)

`sum_long` is the simpler and better player at R=20 (replayed 2026-12-26). On
top of γ=0.94 the gate is a handicap: it goes 0–15 against the same view
without it, of 308 boards. Alone it goes 0–5 against plain `sum`, too few to
say. The long view does the work: 65–14 of 924. Larger boards (R=25+) are open.

**Mechanism resolved — null is predicted, not coincidental.** The wave
gate is a *temporal* modulation (per-cell threshold on strength) while
`sum_long` (γ↑) and `lightning_sum_throttled` are *spatial*
modulations (kernel width / output cap). `sum` aggregation is
integrative over both space and time, so per-cell temporal phase
shifts wash out downstream; per-cell spatial changes (different
neighbours contribute, or different outflows fire) survive. See
[[../topics/v2-wave-gate-temporal-null|v2-wave-gate-temporal-null]]
for the kernel-level walk-through and a family-claim:

> Integrative aggregators are invariant to per-source temporal phase
> shifts. They are *not* invariant to changes in which sources
> contribute.

This predicts a null replication at R=25 and explains the asymmetric
empirical record:
- `sum_wave` vs `sum`: 0/0 coherent (temporal, null).
- `sum_long` vs `sum`: 5/6 coherent (spatial — wider kernel).
- `throttled-sum` vs `sum`: 9/9 coherent at p≈0.004 (spatial — fewer
  outflows, different per-edge throughput; see
  [[../topics/v2-temporal-strategy|v2-temporal-strategy]]).
- `max_wave` vs `max`: measurable effect (gate matters because max
  picks one term — temporal invariance does not hold).

**Open: replication and one orthogonality test.** Predictions 1-4 in
[[../topics/v2-wave-gate-temporal-null|v2-wave-gate-temporal-null]]
enumerate the falsifiers — `sum_wave` vs `sum` at R=25 with ≥20
matched pairs, `max_wave` vs `max` at the same protocol, a pure
random-jitter perturbation on `sum`, and a synchronized "fire-on-even-
ticks" schedule. Predictions 3 and 4 are the cleanest because they
isolate per-source timing noise from correlated global timing.

### Why does γ=0.94 help `sum` and hurt `max`? (mechanism resolved 2026-05-16; transferability open)

Both halves held up on 2026-12-26: γ=0.94 against γ=0.85 wins 65–14 of 924
boards for `sum` and 1–48 of 308 for `max`.

**Mechanism resolved.**
[[../topics/v2-aggregator-gamma-mechanism|v2-aggregator-gamma-mechanism]]
writes out the kernel math: `sum` is value iteration in the standard
`(+ , ×)` semiring (a discounted random-walk Green's function, smooth,
SNR ∝ √reach) and `max` is value iteration in the tropical `(max, ×)`
semiring (a discounted shortest-path with a single-winner argmax that
becomes brittle as γ flattens the near/far discount gap). γ↑ recruits
more contributors for `sum` (signal averages, noise cancels) while it
only flattens the single existing term for `max` (no averaging, basin
boundaries shift, direction thrashes). The closed-form fixed points
make the asymmetry algebraic, not empirical luck.

**Open: transferability of the design principle.** The generalisation
"aggregator semantics constrain which γ regimes are useful" produces
falsifiers that have not yet been run:

- `sum_pw(γ=0.94)` > `sum_pw(γ=0.85)` by a similar margin to `sum`
  (pressure-weighting changes `P`, not the semiring).
- A `softmax-with-temperature-τ` aggregator's γ-sensitivity should
  flip sign as τ moves from max-like to sum-like.
- A `min` aggregator should behave like `max` w.r.t. γ — long γ is
  brittle because it's still a single-winner operator.
- Higher γ at integrating aggregators should monotonically increase
  stalemate rate (already directionally visible at γ=0.96 in exp 26).

The softmax-temperature and min predictions are the cleanest — they
vary the aggregator while holding everything else fixed.

### Is the regen-flow ruleset materially better for emergence? (structural analysis 2026-05-16; empirical answer still open)

**Structural analysis published.** See
[[../topics/regen-flow-vs-transfer-flow|regen-flow-vs-transfer-flow]]
for the side-by-side mechanics, loop / defence / big-cell economics
under each ruleset, and four named predictions:

1. regen-flow PPO learns chain behaviour faster than transfer-flow
   PPO under matched compute + reward shape (passthrough relays make
   "send into a sending neighbour" a one-step credit-assignment
   problem).
2. transfer-flow tournaments stalemate less and finish faster at
   equal board size (attack bonus burns indecision; symmetric damage
   rewards stand-off).
3. regen-flow friendly loops persist for hundreds of ticks;
   transfer-flow loops dissolve within tens of ticks.
4. `lightning_sum` is a better fit for regen-flow than for
   transfer-flow under matched-pair big-bag; `bfs` and
   `lightning_max` are relatively stronger under transfer-flow.

Prediction 4 is the actionable one for the v2 PPO programme: if it
holds, regen-flow is the better PPO training surface. The page also
enumerates the three cheap experiments (PPO learning-curve A/B,
algorithmic-solver tournament across rulesets, solver-vocabulary
diff) needed to decide the question.

**Empirical answer still open** — none of those experiments have run
yet. The `--ruleset` flag in `train_ppo.py`, both step paths, and
ruleset-tagged replays already exist; the blocker is tournament
runs, not code.

## Closed / answered

### Dumb AI stalemates against itself (v1, answered)

`npm run sim` of dumb-vs-dumb produced 100% draws at the tick limit on
the 1000-cell hex board, and the four "weakest-local-neighbor" AIs in
[[../decisions/ai-zoo|ai-zoo]] all stalemate against each other for the
same reason — the contested center is never the weakest neighbor and
attacks bypass the choke. Mitigated by
[[../decisions/stasis-detection|stasis-detection]] (browser ends wedged
sessions) and answered by
[[../topics/neuroevolution|neuroevolution]] (Tier 5 MLX champions
*sometimes* beat the zoo, reproducibly enough to call it validated).
The deeper structural issue — that the v1 transfer-flow rules conflate
"I'm attacking" with "I'm taking damage" — is what v2's edge-pressure
state ([[../decisions/v2-edge-pressure-state|v2-edge-pressure-state]])
fixes.
