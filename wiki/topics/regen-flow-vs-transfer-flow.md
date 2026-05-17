---
title: regen-flow vs transfer-flow — emergence and learning-surface predictions
kind: topic
first_seen: 2026-05-16
last_updated: 2026-05-16
status: active
---

## TL;DR

Both v1 rulesets are continuous-flow models on the same `(strength,
flows)` state shape, but they sit at opposite ends of three axes:

| Axis                           | transfer-flow                                | regen-flow                                                            |
|--------------------------------|----------------------------------------------|-----------------------------------------------------------------------|
| Cost of sending                | sender bleeds at `TRANSFER_PER_SEC` per flow | sender forfeits its regen; strength only changes via inbound          |
| Combat asymmetry               | `(1 + ATTACK_BONUS) = 1.5×` on enemy targets | symmetric — attacker and defender pay the same per unit of damage     |
| Chain reinforcement            | regen-only at idle; loops are a wash         | passthrough — a sending cell relays last tick's friendly inflow as outflow next tick |

The combination decides what emergence is *cheap* and *legible*:

- **transfer-flow** rewards short, asymmetric bursts (attack-bonus
  pays your tax) and punishes long loops (every member bleeds, regen
  alone barely keeps up). Most legible emergent behaviour is "frontline
  attrition" — capture the boundary cell, push by one hop, repeat.
- **regen-flow** rewards stable structure (engagement only costs
  forgone regen, not active drain) and explicitly amplifies loops
  (passthrough recycles upstream support back into the chain) but
  punishes pure defence (symmetric damage means defenders attrit at the
  same rate as attackers under fire). Most legible emergent behaviour
  is "build a relay chain to a frontline projector."

Both rulesets keep `O(nodes + flows)` step cost, both keep the v1 GNN
input shape (regen-flow widens it from 4 → 5 channels for the dead-cell
mask), and both pass through the same training/replay pipeline. So
swapping rulesets is a low-cost A/B; the open question is which
A/B produces a faster, less PPO-resistant learning curve, not which is
"better" in some absolute sense.

## What this page is, and isn't

This page is wiki-research-only — no head-to-head matches were run for
this entry. It states the structural differences exactly, names the
emergent behaviours each ruleset can and cannot cheaply produce, and
enumerates the cheap experiments that would actually decide the open
question.

It does **not** speak to flux v2 edge-pressure, which lives in
[[../decisions/v2-edge-pressure-state|v2-edge-pressure-state]] and is a
*different abstraction* (persistent half-edges as first-class state, not
toggleable per-tick flows). regen-flow and transfer-flow are both v1
rulesets that share state shape with v2's predecessor; v2's edge-
pressure model is downstream of both and was motivated by failures of
*both* at producing learnable multi-step structure.

## Rule statements

### transfer-flow (the legacy ruleset)

Per cell `c` per tick (`python/flux/step.py:90-110`, constants
`python/flux/state.py:54-58`):

```
strength_c ← strength_c + REGEN_PER_SEC · dt                  (owned only)
for each active flow (c → d):
    k = TRANSFER_PER_SEC · dt
    strength_c -= k
    if owner(d) == owner(c):  strength_d += k
    else:                      strength_d -= k · (1 + ATTACK_BONUS)
```

with `REGEN_PER_SEC = 1.1`, `TRANSFER_PER_SEC = 3.0`, `ATTACK_BONUS =
0.5`. The asymmetric `1.5×` on enemy destinations is the
[[../decisions/attack-bonus|attack-bonus]] decision; it exists because
without it two equally-strong neighbours firing at each other drain at
the same rate as one of them firing alone and neither can break the
tie.

Sender always bleeds at `TRANSFER_PER_SEC · dt = 3·dt` per active flow,
defender absorbs `1.5 · 3 · dt = 4.5·dt`. With regen at `1.1·dt`,
neither side is sustainable mid-fight without external support.

### regen-flow (the parallel ruleset)

Per cell `c` per tick (`python/flux/step_regen.py`, structurally
mirrored in `src/game/step_regen.ts`):

```
support_in = Σ friendly inflows;  attack_in = Σ enemy inflows
if K == 0 (idle):
    strength_c ← strength_c + regen(s) · dt + support_in − attack_in
else (K ≥ 1 active outflows):
    output_capacity = regen(s) + passthrough_carry_c
    per_edge_out    = min(output_capacity, MAX_OUTPUT_PER_SEC) / K · dt
    strength_c ← strength_c − attack_in
    passthrough_carry_c, next_tick ← support_in  # only while sending
```

with `regen(s) = REGEN_BASE_PER_SEC · (1 + REGEN_SLOPE · (s − 1)) =
0.5 · (1 + 2·(s−1))` (linear in strength). Damage to enemy destinations
is symmetric: `flux` delivered subtracts that exact amount from enemy
strength, no `1.5×` bonus. Capture flips ownership at `s < 0` and
resets to `CAPTURE_STRENGTH = 1.0` — any overshoot is wasted.

Two structural moves compared to transfer-flow:

1. **Sender pays no health cost.** Strength only changes via inbound
   friendly support (banked when idle, forwarded when sending) and
   inbound enemy attacks (always subtracted). The cost of sending is
   *opportunity cost*: forfeited regen.
2. **Passthrough relays.** A sending cell forwards last tick's
   friendly inflow as part of this tick's outflow (`output_capacity =
   regen(s) + passthrough_carry`). A chain of sending cells turns into
   a transparent relay, capped only by `MAX_OUTPUT_PER_SEC = 100` per
   outflow.

## Where the rulesets diverge structurally

### Loop economics

- **transfer-flow loop, equal-strength members.** Each member sends `k =
  3·dt`, receives `k = 3·dt` from the upstream neighbour, regens
  `1.1·dt`. Net per-tick: `−3 + 3 + 1.1 = +1.1·dt` per member. Same as
  idle. **Loops are a wash.** Heterogeneous loops (big → small) push
  some strength downstream but always at the cost of `−3·dt` on the
  donor, which the donor's regen `+1.1·dt` cannot offset.
- **regen-flow loop, equal-strength members.** Each member forfeits
  `regen(s)` as growth term, receives `support_in = regen(s)` from
  upstream (modulo passthrough lag), `K = 1` so per-edge output is
  `regen(s) · dt`. Strength delta: 0. **Equal-strength loops are also a
  wash, but at zero cost** (no bleed). A loop with a *single*
  larger member pumps `regen(s_big) > regen(s_small)` into the smaller
  neighbour and the chain compounds — every downstream member relays
  what arrived plus its own regen, all the way to the projecting
  frontline.

The qualitative consequence is the one regen-flow was designed to
unlock: **stable, positive-sum cooperation between unequal cells**.
Transfer-flow can't produce that without a separate `loop-bonus`
([[../decisions/loop-bonus|loop-bonus]], retired) because the
attacker's bleed dominates the friendly transfer.

### Defence economics

- **transfer-flow, two cells exchanging fire.** Both lose `3·dt`
  (own outflow) and absorb `4.5·dt` (enemy inflow with bonus), net
  per-tick `−6.5·dt`. Regen `+1.1·dt` is dwarfed. Resolution comes
  fast — front-line stalemates burn out within tens of ticks.
- **regen-flow, two cells exchanging fire.** Each loses `regen(s) ·
  dt` as forgone growth and absorbs the enemy's actual output
  `regen(s_enemy) · dt` (symmetric, no bonus). With equal strengths
  the net is `−regen(s) · dt` per cell — a tenth the burn rate of
  transfer-flow at `s=1`, a much higher rate at `s=10`. Strong
  attackers attrit defenders fast, but the rate is *governed by the
  attacker's strength*, not a multiplicative bonus.

Consequence: **regen-flow makes defence valid only if backed by
support.** A defender without support is in the same arithmetic
position as the attacker, but the attacker chose the timing.
"Bunker → relay" is the only stable defensive shape, which is exactly
why the passthrough relay was added.

### Big-cell behaviour

- **transfer-flow.** Strength caps at `MAX_STRENGTH = 100`. A maxed
  cell that's idle stops regenerating — pure inventory. A maxed
  attacker still bleeds at `3·dt` per outflow.
- **regen-flow.** Strength caps at 100 but `regen(s)` keeps growing
  with `s`, so the maxed cell wastes its potential growth unless
  it's relaying. The `idle_capped_coef` term in the reward (0.02)
  exists exactly to nudge the policy off this waste path. A maxed
  attacker projects up to `regen(100) · dt = 99.5·dt` per tick into
  outflows — orders of magnitude more force than the transfer-flow
  cell's `3·dt`.

Consequence: regen-flow makes "build a big idle cell as an accumulator,
then engage in bursts" a real strategy. Transfer-flow does not — a big
cell's only advantage is durability, not throughput.

## What "legible emergence" means and how to read it

The open question asks which ruleset "produces more legible emergent
behavior." Operational definitions, in increasing strictness:

1. **Visually identifiable.** A human watching the replay can name the
   behaviour ("relay chain", "frontline attrition", "snipe weak").
2. **Causally attributable.** Removing the mechanic from the ruleset
   makes the behaviour fail to emerge. This rules out incidental
   patterns from board geometry.
3. **Learnable from gradient.** A PPO + GNN policy with a generic
   reward (no behaviour-specific shaping) finds and reproduces the
   behaviour reliably.
4. **Transferable.** The same policy class learns analogous behaviours
   under both rulesets after retraining.

The pages we have only carry evidence for level 1, and only under
hand-written/algorithmic solvers. The cheapest path to a real answer
is:

## Cheap experiments (none have been run)

### A. PPO learning curves under matched compute

Train identical GNN policies with identical hyper-parameters,
`--ruleset transfer` vs `--ruleset regen-flow`, on a matched board
configuration (e.g. R=5, P=3, 8 games, 3000 ticks). Compare:

- `mean_total_R` trajectory across iters — does one ruleset reach a
  higher plateau, and how fast?
- Entropy collapse rate — does one ruleset commit the policy faster?
- `cells_sending / cells_owned` over training — regen-flow's reward
  pushes this up; transfer-flow has no equivalent term. Confounded
  unless rewards are normalised.

Existing run `ppo-regen-r5-p3` is the regen-flow side; a
transfer-flow run with the same shape needs to be paired with it.
Reward shape is *not* matched (transfer-flow has cell-delta only;
regen-flow has the four-term reward), which is the main confound to
control.

### B. Algorithmic-solver tournament across rulesets

Run the same `lightning_sum`, `lightning_max`, `bfs` solvers under
both rulesets at R=25, P=12, 40%-dead, matched-pair protocol.
Behaviours to flag:

- Stalemate rate. Hypothesis: regen-flow stalemates more (defence
  decouples from attack), transfer-flow resolves faster (attack
  bonus burns the stalemate).
- Game length. Hypothesis: regen-flow games are longer at the same
  board size.
- Loop-formation rate (`#friendly cycles in active flow graph` per
  tick). Hypothesis: regen-flow loops persist; transfer-flow loops
  dissolve within tens of ticks.

This isolates the ruleset effect from the policy class — same solver,
two rulesets — and avoids the reward-confound from experiment A.

### C. Solver vocabulary diff

Replay 10 matched seeds under each ruleset with `lightning_sum_long`
and a fixed seat assignment. Annotate the strategic vocabulary
(migrate / spread / flank / chase / corner — same taxonomy as
[[../topics/v2-temporal-strategy|v2-temporal-strategy]]) per game.
Open prediction: regen-flow exhibits more *migrate* and *spread*
(supported by passthrough relays) and fewer *chase* (no attack bonus
to chase down a weak target with). Transfer-flow exhibits the
inverse.

Without these annotations the "which is more emergent" question is
unanswerable; with even a 20-game per-cell annotation the question
becomes a counting argument.

## Predictions

If the structural analysis above is right, the matched experiments
should show:

1. **regen-flow PPO learns chain behaviour faster than transfer-flow
   PPO under matched compute and matched reward shape.** The
   passthrough relay makes "send into a sending neighbour" a
   one-step credit-assignment problem; transfer-flow makes it a
   multi-step capture-reward attribution problem.
2. **transfer-flow tournaments stalemate less and finish faster at
   equal board size.** Attack bonus burns indecision; symmetric
   damage rewards stand-off.
3. **regen-flow loops persist for hundreds of ticks; transfer-flow
   loops dissolve within tens of ticks.** Loop economics above.
4. **`lightning_sum` is a better fit for regen-flow than for
   transfer-flow under matched-pair big-bag**, because `sum`'s
   smooth long-range gradient pairs naturally with passthrough
   relays. `bfs` and `lightning_max` should be relatively stronger
   under transfer-flow, where shortest-path-to-weak-target maps to
   attack-bonus-amplified attrition.

Prediction 4 is the most actionable for the v2 PPO programme: if it
holds, **regen-flow is a better PPO training surface** than
transfer-flow, because the strongest existing solver (`lightning_sum`)
is more *legible* to a learner under that ruleset. That would close
the open question — but only experiment B can decide it.

## What remains open

Every prediction above. The question is fundamentally empirical and
the structural analysis here just disciplines the experiments. The
implementation surface for all three experiments is in place
(`--ruleset` flag in `train_ppo.py`, both step paths exist, replay
metadata carries the ruleset tag). The blocker is matched-pair
tournament runs, not code.

The other unresolved item is whether *v2 edge-pressure rules* should
be the third axis in this comparison. They probably should — v2 is
the current frontier and its persistence model is a different answer
to the same "loops dissolve under v1" problem that regen-flow's
passthrough relays address. A future extension of this page would add
a fourth column for v2 and ask: are passthrough and edge-pressure
*substitutes* (do they unlock the same emergent behaviours by
different mechanisms) or *complements* (does a regen-flow + edge-
pressure hybrid produce richer emergence than either alone)?

## See also

- [[../decisions/regen-flow-rules|regen-flow-rules]] — full ruleset
  spec and reward shaping.
- [[../decisions/continuous-flow-model|continuous-flow-model]] +
  [[../decisions/attack-bonus|attack-bonus]] — transfer-flow ruleset.
- [[../decisions/v2-edge-pressure-state|v2-edge-pressure-state]] — v2's
  different answer to "loops dissolve."
- [[../topics/v2-temporal-strategy|v2-temporal-strategy]] — strategic
  vocabulary (migrate/spread/flank/chase/corner) that the experiment
  C annotation would use.
- [[../topics/v2-ml-gameplay-opportunities|v2-ml-gameplay-opportunities]] —
  the learning-surface argument that prediction 4 plugs into.
