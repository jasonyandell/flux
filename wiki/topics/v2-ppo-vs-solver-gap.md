---
title: v2 PPO vs solver gap — why learned policies haven't beaten lightning_sum, and what's likeliest to change that
kind: topic
first_seen: 2026-05-16
last_updated: 2026-05-16
status: active
---

## TL;DR

As of 2026-05-16 no learned policy has beaten `lightning_sum` /
`lightning_sum_long` / `lightning_wave_long` on the v2 ruleset under
matched-pair big-bag conditions. PPO + GCN topped out at a working
operating point (`v2-killer-tuned`, R≈970, dominance≈0.90, action-mix
stable, total_edge_pressure crossing the random baseline) but never
matched solver win rates head-to-head; PPO with the `lightning_attn`
attention head was abandoned after losing decisively (see
[[v2-overnight-research|v2-overnight-research]]).

This page diagnoses **why** that gap exists rather than retelling the
runs. Five mechanisms below; the picture they paint is consistent:
**the action surface and the receptive field are the bottleneck, not
the learning algorithm or the reward shape.** The reward stack landed
at a workable operating point in `v2-killer-tuned`; further tuning of
those coefficients is low-leverage. Architecture is the high-leverage
move.

Ranking of the three sub-bullets in
[[../questions/open|questions/open]]'s Q1, with evidence:

1. **Edge-voting policy** ([[v2-edge-voting-policy|v2-edge-voting-policy]])
   — **highest-leverage open move**, because it changes the action
   surface to match the physical primitive (an edge intent) and pairs
   naturally with auxiliary edge-type pretraining + solver distillation.
2. **Curriculum (`bfs` → `lightning` → `lightning_sum`)** — medium
   leverage. Sidesteps the self-play symmetric-aggression attractor.
   Easy to implement; harder to know when to advance the curriculum.
3. **More PPO capacity (HIDDEN=64)** — low / negative leverage.
   Empirically collapsed into SET-everything in <5 iters across two
   runs (`v2-bigger-hidden64`, `v2-h64-ent01`). The 32-dim hidden + 3-
   layer GCN is the right capacity envelope for the *current* action
   surface; capacity won't help until the surface itself changes.

The "wrong surface, not wrong algorithm" framing matches the
[[v2-aggregator-gamma-mechanism|aggregator-γ mechanism]] result:
`lightning_sum`'s win-engine is a 16-hop discounted random-walk Green's
function, and a 3-layer GCN sees 3 hops. Catching up by stretching the
GCN is a losing race; what works instead is **distilling the field**
into a representation the policy can refine with residual updates
([[v2-ml-gameplay-opportunities|v2-ml-gameplay-opportunities]]).

## What "beat" means here

For this page, "PPO beats `lightning_sum`" means a matched-pair
tournament under the
[[v2-overnight-research|v2-overnight-research]] protocol (R≥20, P≥6,
40%-dead, seat-rotated, ≥30 games per cell) shows the learned policy
winning a board-coherent majority of decisions vs `lightning_sum`
(γ=0.85) — and ideally vs `lightning_sum_long` (γ=0.94). This is
strictly harder than "the policy improves at training-time reward"
and is the missing rung; many runs cleared the training-reward rung
without ever being tested against a solver under tournament conditions.

The only PPO direction that *was* directly tested against a solver in
tournament is `lightning_attn`'s attention-headed PPO, and it lost
decisively (see overnight-research exp 19+).

## Five mechanisms behind the gap

### 1. Action surface mismatch

The current PPO actions are node-centric: per cell, choose one of 13
options (`Set 0..5`, `Clear 0..5`, `No-op`). The physical primitive
is per-edge intent, not per-cell action. Two structural costs:

- **Stateful interaction.** `Set 3` means "open slot 3" — its effect
  depends on whether the slot is already open. The policy has to
  encode the cell's current outflow mask to choose well.
  `lightning_sum` works directly with outflow targets and re-decides
  every AI tick, paying no recursion-on-state cost.
- **One action per cell per tick.** A v2 AI tick gives the policy
  exactly one action per cell. Real flow strategies often want to
  flip several edges at once on a key cell (close one outflow while
  opening another in a different direction). Multiple AI ticks per
  decision = inefficient.

The proposed
[[v2-edge-voting-policy|edge-voting policy]] addresses both: per-edge
logits, visibility-normalized aggregation, multi-edge updates per AI
tick. The spec already names this as the missing architectural piece.

### 2. Receptive-field mismatch with the win-engine

`lightning_sum_long` has effective horizon `1/(1−γ) = 16.67` hops
(see [[v2-aggregator-gamma-mechanism|v2-aggregator-gamma-mechanism]]
§ "Closed-form fixed points"). A 3-layer GCN sees a 3-hop
neighbourhood. **The policy's input field is at most 3 hops; the
solver's decision field is 16+ hops.**

This is not fixable by stacking GCN layers — empirically `v2-deeper-
3hop` (2→3 layers) was a real unlock but further stacking would suffer
the usual over-smoothing problem. The clean fix is **distillation**:
let the policy *consume* `lightning_sum_long`'s pot field as a feature,
then learn local refinements. The `--model edge` path's auxiliary
pretraining surface (`pretrain_v2_edge_aux.py`) is wired for exactly
this.

### 3. Reward-shape sensitivity has been characterised, and the working
   operating point is shallow

`v2-killer-tuned` (`kill_pressure_coef=0.3`, `waste_coef=0.005`,
`entropy_coef=0.003`, `power_coef=0.20`, `power_damage_coef=0.1`,
`capture_coef=2.0`, `win_bonus=500`) is the best-published recipe and
it works — but the recipe is brittle:

- `kill_pressure_coef=1.0` (`v2-killer-attributed`): collapses to
  set-spam in 47 iters.
- `entropy_coef=0.01` with the same other coefs (`v2-action-driven`):
  freezes the policy.
- Symmetric `kill_pressure` instead of attributed (`v2-killer-
  instinct-3`): state-value signal, EV absorbs the bump, entropy
  stuck.
- `power_held_coef * cells_owned` (`v2-composite-power-2`):
  state-only term, same EV-absorption failure.
- Dropping `waste_coef` to 0 (`v2-no-waste`): policy goes aggressive
  but loses the dead-end discriminator.

The pattern: every reward term must be **action-conditioned and
balanced against entropy_coef × log(13) ≈ 0.0077**. Below the
balance, learning freezes; above it, learning over-rotates. The
operating point exists but is one-or-two-coefs-wide. This is the
shape of a reward stack near a local optimum, not an underexplored
one. Further reward tuning is low-leverage; the high-leverage move is
to make the surface less brittle (action-conditioned by construction
via per-edge intent + distillation targets).

### 4. Decision-horizon mismatch

`gamma=0.99` over a 2000-AI-tick game gives effective horizon ~100 AI
ticks; the terminal `win_bonus=500` arrives at tick 0 with weight
`500 × 0.99^400 ≈ 9` (and ≈ `1e-9` at the start of single-tick-cadence
3000-tick games). The policy almost never sees terminal reward;
everything it optimises is the per-tick proxy stack. This is the
*same* discounting problem that
[[v2-aggregator-gamma-mechanism|aggregator-γ mechanism]] analyses for
the solver, but inverted: the solver wants γ↑ for reach; the policy
wants γ→1 to see terminal reward but pays a variance cost.

The two options are well-known:
- **Per-tick proxy that correlates with winning.** Done — `power_coef
  + kill_pressure_coef + capture_coef` is exactly this. The proxy is
  imperfect (`v2-stacked-actions` iter 158: won-game R < iter 157
  stalemate R), so the policy chases proxies, not victory.
- **Distillation against a teacher policy** whose action distribution
  encodes winning, so the policy doesn't have to back-propagate
  terminal reward at all. This pairs cleanly with mechanism 2.

### 5. Symmetric self-play creates an aggression attractor

With 12 seats running the same policy, any reward term that pulls
toward aggression is multiplied: if every seat plays aggressively,
all seats die fast, `kill_pressure → 0`, the policy is stuck at low
R. Observed twice: `v2-killer-attributed` (kill_pressure_coef=1.0
crashed dominance 0.81 → 0.27 in 30 iters as all seats spam SET) and
`v2-bigger-hidden64` (HIDDEN=64 with same regularization commits to
SET-everything almost immediately).

This is structural, not reward-shape: any *strong* positive on
aggression in symmetric self-play has the same fate. The fixes are
either (a) asymmetric opponents (curriculum vs `bfs`/`lightning` —
sub-bullet 2 in Q1) so the policy's aggression actually pays off
because the opponent doesn't match it, or (b) league play with snap-
shotted past policies as a non-mirrored opponent pool. Both are
implementable.

## Ranking the three open sub-bullets

### Sub-bullet 1: Edge-voting policy

**Mechanism it addresses:** 1 (surface), 2 (with auxiliary
pretraining as the distillation surface), 4 (channels expose
intermediate productive steps that GAE can credit).

**Implementation status:** foundations in `python/flux_v2/edge_features.py`,
`edge_flow.py`, and `--model edge` in `train_v2.py`. Full per-edge
voting head not landed; this is the next implementation step the spec
itself names ([[v2-edge-voting-policy|v2-edge-voting-policy]] § "First
Implementation Slice", item 4).

**Risk:** edge-voting introduces an aggregation step over per-edge
votes; the spec asks "sum, mean, attention, or max?" — and the
[[v2-aggregator-gamma-mechanism|aggregator-γ mechanism]] result
suggests **sum or mean**, not max or attention. The attention-headed
PPO already failed at the head level; choosing the same aggregator
inside edge-voting would repeat that failure mode.

**Predicted outcome if shipped with sum aggregation + auxiliary
pretraining + `lightning_sum_long` distillation:** matched-pair win
against `lightning_sum` (γ=0.85) plausible; against
`lightning_sum_long` (γ=0.94) marginal; against `lightning_sum_
throttled` (the current ranking-topper, see
[[v2-temporal-strategy|v2-temporal-strategy]]) unlikely without a
slow manager (throttle is a temporal-layer property, not spatial).
The fair target is `lightning_sum` (γ=0.85), not the top solver.

### Sub-bullet 2: Curriculum

**Mechanism it addresses:** 5 (symmetric self-play attractor). Also
indirectly 3 — training against a weaker fixed opponent gives the
reward stack a clearer signal because the opponent doesn't co-
adapt.

**Implementation status:** none. Would need to add per-seat opponent
selection in `train_v2.py` (currently all seats share the policy
under `--self-play`).

**Risk:** curriculum scheduling — when to advance from `bfs` to
`lightning` to `lightning_sum`. Too early and the policy isn't ready;
too late and it overfits the weaker opponent. A standard fix is
"advance when the current cell's win rate clears 60% over the last K
games." Cheap to wire.

**Predicted outcome:** robust improvement *to the point where the
policy can play the game competently*. Beating `lightning_sum` in
matched-pair big-bag is a stricter bar; curriculum alone, without
edge-voting + distillation, likely doesn't clear it because the
surface and receptive-field bottlenecks (mechanisms 1 and 2) remain.

### Sub-bullet 3: More PPO capacity (HIDDEN=64)

**Mechanism it addresses:** none of the five clearly. The 3-hop
receptive field doesn't change; the action surface doesn't change;
the reward shape doesn't change. Capacity adds expressive power for
the *existing* mapping (input features → 13 per-cell logits), but
the bottleneck is upstream of that mapping.

**Implementation status:** trivial — single `HIDDEN` constant.

**Risk:** empirically tested twice and collapsed into SET-everything
both times (`v2-bigger-hidden64` at `entropy_coef=0.003`, `v2-h64-
ent01` at `0.01`). The collapse mechanism is: bigger logit head =
faster commitment to any attractor in the loss landscape; with the
current symmetric self-play, that attractor is SET-spam.

**Predicted outcome:** another collapse unless paired with edge-
voting (sub-bullet 1) *and* curriculum (sub-bullet 2). Capacity on
top of a wrong surface is anti-helpful.

## Highest-leverage next move

Given the analysis, the path with the best expected return is:

1. **Land the full edge-voting head** behind `--model edge` (sub-
   bullet 1, sum aggregation).
2. **Auxiliary-pretrain** the head against `lightning_sum_long`'s
   `pot` field on the same boards (distillation surface from
   mechanism 2 + 4).
3. **Curriculum** against `bfs` → `lightning` → `lightning_sum` to
   sidestep mechanism 5, advancing on a sliding win-rate gate.
4. **Hold capacity at HIDDEN=32** until the above are landed; revisit
   capacity only when the surface is fixed.
5. **Keep the `v2-killer-tuned` reward stack** unchanged. It's the
   working operating point; the leverage is elsewhere.

This is *not* a guaranteed win — even with all four moves, beating
`lightning_sum` (γ=0.85) in matched-pair big-bag is a hypothesis to
test, not a foregone conclusion. But it's the move where every
mechanism in the analysis points the same way.

## What's open

- Whether sum aggregation in the edge-voting head reproduces the
  γ-helps-sum result inside the policy (i.e., is the edge-voting
  head's "look further" knob even meaningful with a 3-hop GCN
  upstream?).
- Whether `lightning_sum_throttled` (currently the ranking-topper
  per [[v2-temporal-strategy|v2-temporal-strategy]]) can be the
  distillation target instead of `lightning_sum_long`, and what that
  changes — throttle is a temporal property, so it would force a
  slow-recurrent layer into the policy.
- Whether league play (snapshotted past policies as opponents) is a
  better fix for the symmetric-aggression attractor than curriculum
  against algorithmic solvers. Open question already in
  [[../todo|todo.md]].

## See also

- [[v2-edge-voting-policy|v2-edge-voting-policy]] — the spec for the
  proposed surface.
- [[v2-aggregator-gamma-mechanism|v2-aggregator-gamma-mechanism]] —
  why solvers have a 16-hop horizon advantage and why aggregator
  choice matters.
- [[v2-ml-gameplay-opportunities|v2-ml-gameplay-opportunities]] — the
  general "solvers as teachers" framing.
- [[v2-training-runs|v2-training-runs]] — empirical history of every
  reward-shape and capacity intervention referenced above.
- [[v2-overnight-research|v2-overnight-research]] — solver ranking
  and matched-pair protocol.
- [[v2-temporal-strategy|v2-temporal-strategy]] — throttled-sum and
  the slow-manager framing.
