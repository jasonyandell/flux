---
title: v2 champion lab — autonomous campaign board
kind: topic
first_seen: 2026-06-13
last_updated: 2026-12-28
status: active
---

## Fresh zero-pressure test (2026-12-28)

At 5ed2ab5, freeze `evolve_r1_rank` and a copy with only `rank_press`
set to zero. Use the same six-seat world and 3,000-tick limit as below.
Zero plays even seats then odd seats. For each radius R use 200 consecutive
seeds starting at 3540000 + 1000R. The runner checks all 600 are distinct
and disjoint from the 32 screening seeds, 12 replay seeds and 600 clear-first
seeds (NumPy default_rng seeded with 20260613 + 777777 + 101R).

| Radius | Wins | Losses | Timeouts | WW | LL | WL or LW | Any timeout |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7 | 181 | 185 | 34 | 1 | 4 | 171 | 24 |
| 12 | 191 | 195 | 14 | 2 | 3 | 184 | 11 |
| 20 | 196 | 190 | 14 | 2 | 1 | 186 | 11 |
| All | 568 | 570 | 62 | 5 | 8 | 541 | 46 |

**Keep the parent.** The exploratory 8–3 lead reversed on fresh boards.
Across 1,200 games, 16 boards timed out twice, 17 paired a win with a
timeout and 13 paired a loss with a timeout. The exact two-sided sign
test conditions on the 13 sweeps, excluding splits and incomplete pairs.
Under equal sweep odds, 2 × Pr[Binomial(13, ½) ≤ 5] = 0.5810546875.
There is little evidence for changing the weight.

From `python/` with the project venv active:

```bash
~/code/mk5-main/scripts/cpu-slot --threads 8 --timeout 3600 -- env PYTHONPATH=. python -m scripts.confirm_zero
```

## Exploratory results · Flow-preserving switches (2026-12-28)

On R7 seeds 32000–32031, alternating seat groups on each board, zero and
+0.25 each scored 31/32/1 W/L/T against `evolve_r1_rank`. +0.50 scored
29/32/3. I froze zero before holdout, breaking the tie by distance from
the parent's negative coefficient. Zero removes the penalty for pressure
on an existing edge. Only positive values reward keeping it.

The other candidate kept the parent genome. With at least two slots open
it clears a stale slot before opening a missing one. With one open it sets
the missing slot first. This still permits two-way splits and ordinary
cleanup when no replacement is desired.

Same EVAL_WORLD sample as the clear-first test, 200 boards per radius,
six seats, 22% dead, five ticks per decision, two seat assignments per board.
Sweeps count WW / LL from the candidate's side.

| Candidate | R7 W/L/T (sweeps) | R12 | R20 | Total |
|---|---|---|---|---|
| Conditional clear | 185/189/26 (1/3) | 183/200/17 (1/8) | 191/192/17 (0/0) | 559/581/60 (2/11) |
| Zero pressure weight | 190/185/25 (2/1) | 194/189/17 (6/2) | 189/188/23 (0/0) | 573/562/65 (8/3) |

Four self-play boards per radius per policy. Count each newly opened enemy
edge with multiple source slots on the sending tick. Precision and recall
pool all twelve boards using the original solo and coordinated forecasts.

| Policy | Multi-slot edges | Solo precision / recall | Coordinated precision / recall |
|---|---:|---|---|
| Open first | 26,640 | 30.65% / 33.58% | 28.06% / 50.69% |
| Conditional clear | 27,055 | 27.26% / 33.21% | 25.21% / 50.06% |
| Zero pressure weight | 24,897 | 29.29% / 34.07% | 25.38% / 50.06% |

Conditional clearing increased the raw overlap count. Zero reduced it by
1,743 but both forecasts lost precision. These are different trajectories,
so the counts alone cannot establish how often a given source switches.

From `python/` with the project venv active:

```bash
slot=~/code/mk5-main/scripts/cpu-slot
"$slot" --threads 8 -- env PYTHONPATH=. python -m scripts.match_capture --screen-press

for mode in '--clear-if-multi' '--press 0'; do
  "$slot" --threads 8 --timeout 3600 -- env PYTHONPATH=. python -m scripts.match_capture $mode
done
for mode in '' '--clear-if-multi' '--press 0'; do
  "$slot" --threads 1 -- env PYTHONPATH=. python -m scripts.diagnose_capture --boards 4 $mode
done
```

## What this is

The board of the autonomous "greatest champion" campaign
([[v2-beat-the-solver-plan]]). A persistent queue + scheduler
(`python/scripts/champion_lab.py`) keeps <=2 evolution runs and a few eval
jobs alive at once, evaluates every finished checkpoint on the same boards
(R=7,12,20, 22% dead, six seats) vs the fixed baseline `lightning_sum_throttled`, and
ranks them below. Each `champion_lab.py tick` moves it one step: collect,
evaluate, launch. In June 2026 a 10-minute /loop did that, refreshed this
page and proposed experiments; the campaign has rested since 2026-06-16.

**Score** = 0.5·mean-win-rate + 0.5·worst-scale-win-rate (so a champion that
wins at R=7 but loses at R=20 can't top a transfer-robust one). Baseline
self-play = 0.50. A score clearly above 0.50 whose worst-scale win rate is
also above 0.50 is a genuine, transfer-robust improvement over the champion —
the campaign's target. Promotion to a named solver still goes through Todd
(`eval_solvers.py`), never the lab's internal score.

**Read "won from both seats" first.** The win rates leave out games that ran
out of time, so a player that stalls looks better than it is. The last count is
of boards a player won twice, once from each side.

**Until 2026-12-26 the table compared unlike things.** Each player was scored
on boards as dense as the ones it was trained on, so `evolve_r0_ref` (15 dead
cells at every size) stood sixth at 0.613, below players scored at 22% dead. On
their boards, with June's seed and code, it scores 0.769 against 0.747 for
June's leader. The boards are named by the lab now (`EVAL_WORLD`).

Raw state lives under `python/lab/` (gitignored, durable on disk); this page
is the committed, human-readable projection.

## 2026-12-28 · Should Ring 1 clear the old edge first?

Keep open-first. With one stale slot and one replacement, opening first
sends half the overflow down each for five ticks. Clearing first sends
nothing until the next decision. A changing ranking can delay reopening
further. This experiment changes priority globally, including relay moves.

| Radius | Clear-first W/L/timeout | Sweeps clear–open | Split | Unresolved |
|---|---|---|---|---|
| 7 | 11/336/53 | 0–138 | 11 | 51 |
| 12 | 0/387/13 | 0–187 | 0 | 13 |
| 20 | 0/392/8 | 0–192 | 0 | 8 |
| All | 11/1115/74 | 0–517 | 11 | 72 |

The lab's EVAL_WORLD holdout uses seed 20260613, 200 boards per radius,
swapped parity, six seats, 22% dead rounded, retry connectivity, snap, AI every five
ticks and a 3000-tick limit. Either timeout makes a pair unresolved.

On the twelve boards below, divide overflow before the edge cap by actual
post-action outdegree. Hold other allied pressures fixed. This changes
forecasts only. On the same 35,389 openings it removes 421 solo false
positives at the cost of 90 true positives. Multiple slots are the first
matching discrepancy in the audit, so remaining errors in that bucket
can have other causes. Clear-first self-play uses the same seeds with
different trajectories. Its two forecasts agree with their split variants.

| Order / forecast | TP/FP/FN | Precision / recall | FP by multiple slots / target changed / source lost / defender / third party / ally / other |
|---|---|---|---|
| Open solo | 316/715/625 | 30.65% / 33.58% | 632/81/0/2/0/0/0 |
| Open solo split | 226/294/715 | 43.46% / 24.02% | 235/57/0/2/0/0/0 |
| Open coordinated | 477/1223/464 | 28.06% / 50.69% | 952/256/3/12/0/0/0 |
| Open coordinated split | 383/799/558 | 32.40% / 40.70% | 528/256/3/12/0/0/0 |
| Clear solo | 336/305/740 | 52.42% / 31.23% | 0/82/0/65/24/27/107 |
| Clear coordinated | 499/591/577 | 45.78% / 46.38% | 0/316/0/102/25/41/107 |

From ~/code/flux/python, using the checked-in ranking genome:

```sh
~/code/mk5-main/scripts/cpu-slot --threads 1 -- env PYTHONPATH=. .venv/bin/python -m scripts.diagnose_capture --boards 4
~/code/mk5-main/scripts/cpu-slot --threads 1 -- env PYTHONPATH=. .venv/bin/python -m scripts.diagnose_capture --boards 4 --clear-first
~/code/mk5-main/scripts/cpu-slot --threads 8 -- env PYTHONPATH=. .venv/bin/python -m scripts.match_capture --clear-first
```

## 2026-12-28 · Which newly opened attacks land?

Both forecasts miss many captures and both bonuses rarely change a move.
On 12 boards, 941 of 35,389 new enemy edges ended in a capture at arrival.
Solo precision was 316/1,031 (30.7%), recall 316/941 (33.6%). Coordinated
pressure raised recall to 477/941 (50.7%) at 477/1,700 precision (28.1%).

| Radius | Enemy opens | Solo TP / FP / FN | Coordinated TP / FP / FN | Solo / coordinated action changes | Owned cell decisions |
|---|---:|---:|---:|---:|---:|
| 7 | 3,135 | 16 / 38 / 29 | 19 / 67 / 26 | 2 / 23 | 121,779 |
| 12 | 10,396 | 66 / 225 / 126 | 96 / 379 / 96 | 18 / 69 | 450,618 |
| 20 | 21,858 | 234 / 452 / 470 | 362 / 777 / 342 | 38 / 131 | 1,021,596 |

The one-slot assumption often fails during a switch. The policy opens
before clearing. Multiple outgoing slots at emission account for 632/715
solo and 952/1,223 coordinated false positives, and 420/625 and 293/464
misses respectively. Another 256 coordinated positives had already changed
hands before arrival. These are ordered observations, not isolated causal
effects. Test the pressure split on switches next.

All six seats play `evolve_r1_rank`. Compare each actual cell action
(including clears and waits) with the same random draws and the frozen
solo 0.05 or coordinated 0.25 bonus. Only 58 and 223 of 1,593,993 actions
changed (0.0036% and 0.0140%). These are local alternatives on the parent
trajectory. Their eventual match outcomes cannot be inferred here.

Count each newly opened enemy edge once, including simultaneous attacks on
one target. The first tick consumes old pressure and emits the new flow.
Credit a transition to the attacking seat on the following tick only.
From `~/code/flux/python` run
`~/code/mk5-main/scripts/cpu-slot --threads 1 -- env PYTHONPATH=. .venv/bin/python -m scripts.diagnose_capture --boards 4`.
Four seeds starting at 306000 + 1000 × radius per size, rounded 22% dead,
snap flow, AI every fifth tick, 3000 ticks maximum.

## 2026-12-28 · Does allied pressure help select attacks?

Keep `evolve_r1_rank`. The challenger went 555/564/81 with 4–5 sweeps,
535 splits and 56 unresolved boards. This measures match outcomes. The
experiment did not label individual captures to measure prediction accuracy.

On gated enemy attacks, `rank_coordinated` replaces the candidate's current
edge with its one-slot overflow and adds the other friendly edges already
aimed at the target. The sum must strictly exceed the defender's strength
after capped regeneration. Allies may redirect before arrival. The default
weight is zero and the genome is unchanged.

Use the solo command below with `--coordinated`. On R7 seeds 29300–29331,
weights 0.05, 0.25 and 1 scored 27/29/8, 26/26/12 and 25/26/13 respectively.
All swept 2–1. Freeze 0.25 by wins plus half credit for ties. Add
`--confirm 0.25` for six seats swapping parity, 22% dead rounded to nearest
cell, retry connectivity, alpha 1, AI every five ticks and 3000 ticks maximum.
Pairs with any timeout count as unresolved.

| Radius | Seeds | W/L/T | Sweeps bonus–parent | Split | Unresolved |
|---|---|---|---|---|---|
| 7 | 300000–300199 | 185/184/31 | 2–1 | 176 | 21 |
| 12 | 305000–305199 | 189/188/23 | 2–3 | 179 | 16 |
| 20 | 313000–313199 | 181/192/27 | 0–1 | 180 | 19 |

## 2026-12-27 · Can this attack capture alone?

The research-only `rank_capture` bonus applies to gated enemy attacks.
Under snap physics with one open slot, add the source's regen and incoming
friendly pressure, fill its missing strength and cap overflow at MAX_EDGE.
That pressure arrives next tick. Against an isolated enemy at its observed
strength it must strictly exceed min(1000, strength + 5). Equality leaves
the defender alive. This estimates a solo hit. Intervening captures, other
incoming flows at the target and temporarily open extra slots can change it.
See `python/flux_v2/step.py` and `python/flux_v2/ring1.py`.

From `python/` run `../../mk5-main/scripts/cpu-slot --threads 8 --timeout 3600
-- env PYTHONPATH=. python -m scripts.match_capture` in the Flux environment.
Only the bonus varied against `evolve_r1_rank`. On R7 seeds 27600–27631,
0.05, 0.25 and 1.0 each scored 30/30/4 with 0–0 sweeps, 29 splits and
three unresolved pairs. Freeze the smallest tied value, 0.05. Append
`--confirm 0.05` for 200 boards per radius, six seats swapping parity,
22% dead rounded to nearest cell, retry connectivity, alpha 1, AI every
five ticks and 3000 ticks maximum. Any pair with a timeout is unresolved.

| Radius | Seeds | W/L/T | Sweeps bonus–parent | Split | Unresolved |
|---|---|---|---|---|---|
| 7 | 283000–283199 | 189/189/22 | 2–2 | 179 | 17 |
| 12 | 288000–288199 | 191/193/16 | 0–2 | 188 | 10 |
| 20 | 296000–296199 | 188/184/28 | 1–0 | 182 | 17 |

Keep `evolve_r1_rank`. The bonus won 568 games and lost 566 with 66
timeouts. Of 600 pairs, 549 split and 44 were unresolved. Only seven
boards separated the players by sweeps, 3–4.

## 2026-12-27 · Evolving four ranking weights

Before fitting, fix holdout seed 273000 in `scripts/evolve_champion.py`
(`--eval-suite --confirm-pairs 200 --dead-frac .22 --workers 8`). Both
comparisons use the same 200 fresh boards per radius, six seats, even and
odd swapped, AI every five ticks, 3,000 ticks, retry connectivity and edge
alpha 1. A sweep wins both games. Unresolved means at least one timeout.

| First vs second | R | Wins / losses / timeouts | Sweeps first–second | Split | Unresolved |
|---|---:|---:|---:|---:|---:|
| `evolve_r1_rank` vs `evolve_r2_ms` | 7 | 240 / 146 / 14 | 50–4 | 133 | 13 |
| same | 12 | 262 / 134 / 4 | 65–2 | 129 | 4 |
| same | 20 | 250 / 133 / 17 | 52–1 | 130 | 17 |
| Fit vs `evolve_r1_rank` | 7 | 183 / 189 / 28 | 0–3 | 174 | 23 |
| same | 12 | 186 / 200 / 14 | 0–4 | 184 | 12 |
| same | 20 | 184 / 191 / 25 | 1–1 | 180 | 18 |

Keep `evolve_r1_rank`. The fit swept one board to its parent's eight
(two-sided exact sign p = 0.039). Only nine boards separated them on
sweeps. The training gain failed to transfer in this short run.

The parent swept 167–7 against June's ms_ring2 warm start. For the fit,
run from `python/` with `python scripts/evolve_champion.py --ring 1
--init evolve_r1_rank --rank-only --opponent evolve_r1_rank --radii 7,12,20
--dead-frac .22 --seed 273 --boards 12 --pop 8 --generations 8 --workers 8
--replay-every 0 --out /tmp/fit.json`. Confirm with `--ring 1 --resume
/tmp/fit.json --eval-opponent evolve_r1_rank --seed 273000` and the suite
flags above. The 12 fixed training boards gave the parent 0.5273 and the
generation 5 winner 0.5453. Equal mutation bounds kept all other weights
exact through recombination and resume. The winner's four weights in order
(`rank_pot_attack`, `rank_pot_relay`, `rank_press`, `rank_weak`) were
`[1.1964856101974184, 0.6236997129059996, -0.6643863955573174, 0.2130604080329487]`.

## Edge voting against Ring 1 (2026-12-27)

`edge_vote` is a hand-written trial of [[v2-edge-voting-policy]]. Each owned
cell considers live neighbors. Friendly relays must climb strictly uphill
in the default sum field. The source gives one point for a neutral or
enemy target, the destination contributes its field value, and each other
friendly edge into that destination adds 1/8, even if closed. Highest
positive sum wins, lowest slot breaks ties. Clear the lowest unwanted
open slot first, then open the winner when possible. Otherwise hold.

In `python/tests/test_v2_edge_vote.py`, 0 can attack 1 or 2. Only 2 also
touches ally 3. Slot 1 wins with 1 + 7/16 + 1/8 versus slot 0's 1 + 1/2.
Lowering 7/16 to 3/8 makes slot 0 win the tie.

From the repo root with the Python environment active:

```sh
~/code/mk5-main/scripts/cpu-slot --threads 1 --timeout 600 -- env PYTHONPATH=python python -m scripts.match_edge_vote
```

`eval_solvers.run_pair` plays seeds 17500–17519 twice per radius, swapping
even and odd seats among six players. Retry connectivity, 22% dead rounded
to nearest cell, AI every five ticks, edge alpha 1. Multiple survivors
at tick 3000 count as a timeout regardless of the runner's leading seat.

| Radius | Edge wins / losses / timeouts | Sweeps edge–Ring 1 | Split | Unresolved |
|---|---|---|---|---|
| 7 | 0 / 38 / 2 | 0–18 | 0 | 2 |
| 12 | 0 / 40 / 0 | 0–20 | 0 | 0 |
| 20 | 0 / 40 / 0 | 0–20 | 0 | 0 |
| Total | 0 / 118 / 2 | 0–58 | 0 | 2 |

Both unresolved boards had one loss and one timeout (R7 seeds 17506 and
17513). Keep `evolve_r1_ms`. This trial changes the field and picker too,
so it cannot isolate the effect of the neighboring votes.

### Friendly approaches alone

Both players use `evolve_r1_ms`. When desired slots exceed the throttle,
the challenger adds 0.125 per other neighbor owned by the acting seat
to each destination's rank score, including closed approaches. The weight
comes directly from the edge voter. Zero bypasses the addition. The field,
gates, throttle count and picker use the same genome on both sides.

Repeat the six-seat protocol above with seeds 17500–17519 at each radius:

```sh
~/code/mk5-main/scripts/cpu-slot --threads 1 --timeout 600 -- env PYTHONPATH=python python -m scripts.match_edge_vote --approach 0.125
```

| Radius | Bonus wins / losses / timeouts | Sweeps bonus–baseline | Split | Unresolved |
|---|---|---|---|---|
| 7 | 17 / 20 / 3 | 1–2 | 14 | 3 |
| 12 | 19 / 18 / 3 | 1–0 | 17 | 2 |
| 20 | 19 / 19 / 2 | 0–0 | 18 | 2 |
| Total | 55 / 57 / 8 | 2–2 | 49 | 7 |

Of 60 pairs, six had one timeout and one had two. With only four decisive
sweeps, the trial gives no evidence to change the default.

## Live leaderboard

_Updated 2026-12-27 · baseline `lightning_sum_throttled` = 0.50 · 0 running, 13 pending. `ms_ring1_from_evolver0` and
`evolve_r0_ref` are level here; head to head the first one wins, below._

| # | score | mean | worst | id | per-radius win% | won from both seats | key genome shift |
|---|---|---|---|---|---|---|---|
| 1 | 0.811 | 82% | 80% | `ms_ring1_from_evolver0` | R7=82% R12=80% R20=84% | 123–0 of 600 |  |
| 2 | 0.810 | 82% | 80% | `evolve_r0_ref` | R7=80% R12=83% R20=83% | 106–0 of 600 | weak_bonus=0.0048, expand_bonus=1.3176, defense_bonus=0.587, throttle=1.4226 |
| 3 | 0.756 | 76% | 75% | `ring0_r20` | R7=75% R12=75% R20=79% | 47–1 of 600 | gamma=0.7458, weak_bonus=0.4514, expand_bonus=1.2234, defense_bonus=0.7772 |
| 4 | 0.730 | 73% | 73% | `ring2_r20` | R7=73% R12=74% R20=73% | 31–3 of 600 |  |
| 5 | 0.708 | 72% | 70% | `ms_ring2` | R7=70% R12=71% R20=74% | 29–2 of 600 |  |
| 6 | 0.699 | 71% | 69% | `ms_ring0` | R7=70% R12=73% R20=69% | 21–3 of 600 | gamma=0.6091, weak_bonus=1.5777, expand_bonus=2.6609 |
| 7 | 0.699 | 72% | 68% | `ms_ring0_vs_evolver0` | R7=69% R12=68% R20=79% | 7–0 of 600 | defense_bonus=0.6114, throttle=1 |
| 8 | 0.695 | 70% | 69% | `ms_ring1_vs_evolver0` | R7=71% R12=69% R20=71% | 14–3 of 600 |  |
| 9 | 0.679 | 70% | 66% | `ms_ring2_vs_champ` | R7=68% R12=66% R20=76% | 20–7 of 600 |  |
| 10 | 0.677 | 69% | 66% | `ring1_r20_noanchor` | R7=66% R12=66% R20=75% | 33–7 of 600 |  |
| 11 | 0.676 | 68% | 67% | `ms_ring2_refined` | R7=67% R12=68% R20=69% | 15–7 of 600 |  |
| 12 | 0.675 | 68% | 67% | `ms_ring2_p12` | R7=67% R12=67% R20=69% | 22–5 of 600 |  |


## 2026-12-27 · What evolve_r1_ms does differently

`python/scripts/ablate_r1.py` splits the genes that differ into three groups
and plays hybrids against the endpoint each is one step from.

- **base**: `gamma`, `w_weak`, `w_expand`, `w_defense`, `fanout_eps`, `thr_base`
- **gate**: `atk_bias`, `atk_pot`, `atk_weak`
- **rank**: `rank_tier`, `rank_pot_attack`, `rank_pot_relay`, `rank_press`,
  `rank_weak`, `thr_frontier`

**Two parts cannot change a move** (`tests/test_v2_ablate_r1.py`). The gate is
least at 1.024 − 0.442 − 0.567 = +0.014, so every attack stays allowed, as in
`evolve_r0`. The throttle rounds to one slot for every mix of the two genomes.

**Protocol, fixed before the games.** Six seats, R=7/12/20, 22% dead, AI every
five ticks, 3,000 ticks, several survivors count as a timeout. New boards, seeds
24100 to 24299 at each radius, both seat groups. Each arm gets all 600 boards,
no early stop: `r1`, `r0+base`, `r0+rank`, `r1-base`, `r1-rank`, then the three
ranking genes that can reorder attacks, `rank_pot_attack`, `rank_press` and
`rank_weak`, each added to `evolve_r0` and dropped from `evolve_r1_ms`. The gate
arms are a control on 60 boards: every one must split or time out.

**Result: `evolve_r1_ms` picks its attacks by value; `evolve_r0` picks them by
direction.** Both open one edge per cell. When a cell can attack several
neighbours, `evolve_r0` scores them all alike and takes the first in
`HEX_DIRECTIONS` order, starting at (+1, 0). `evolve_r1_ms` takes the neighbour
with the highest potential (`rank_pot_attack` 0 → 1.11). That one gene, added to
`evolve_r0`, does as well as the whole ranking group.

| Arm | Opponent | Radius | Boards | Wins / losses / timeouts | Sweeps for–against | Split | Unresolved | Sign test p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `r0+base` | `evolve_r0` | 7 | 200 | 187 / 191 / 22 | 8–7 | 167 | 18 | 1 |
| `r0+base` | `evolve_r0` | 12 | 200 | 192 / 199 / 9 | 5–8 | 179 | 8 | 0.58 |
| `r0+base` | `evolve_r0` | 20 | 200 | 183 / 196 / 21 | 1–5 | 177 | 17 | 0.22 |
| `r0+base` | `evolve_r0` | All | 600 | 562 / 586 / 52 | 14–20 | 523 | 43 | 0.39 |
| `r0+gate` | `evolve_r0` | 7 | 20 | 18 / 18 / 4 | 0–0 | 18 | 2 | 1 |
| `r0+gate` | `evolve_r0` | 12 | 20 | 19 / 19 / 2 | 0–0 | 19 | 1 | 1 |
| `r0+gate` | `evolve_r0` | 20 | 20 | 17 / 17 / 6 | 0–0 | 17 | 3 | 1 |
| `r0+gate` | `evolve_r0` | All | 60 | 54 / 54 / 12 | 0–0 | 54 | 6 | 1 |
| `r0+rank` | `evolve_r0` | 7 | 200 | 209 / 158 / 33 | 23–4 | 143 | 30 | 0.00031 |
| `r0+rank` | `evolve_r0` | 12 | 200 | 211 / 171 / 18 | 20–5 | 159 | 16 | 0.0041 |
| `r0+rank` | `evolve_r0` | 20 | 200 | 207 / 168 / 25 | 11–1 | 165 | 23 | 0.0063 |
| `r0+rank` | `evolve_r0` | All | 600 | 627 / 497 / 76 | 54–10 | 467 | 69 | 2e-08 |
| `r0+rank_pot_attack` | `evolve_r0` | 7 | 200 | 197 / 164 / 39 | 18–3 | 146 | 33 | 0.0015 |
| `r0+rank_pot_attack` | `evolve_r0` | 12 | 200 | 218 / 168 / 14 | 25–5 | 157 | 13 | 0.00032 |
| `r0+rank_pot_attack` | `evolve_r0` | 20 | 200 | 206 / 179 / 15 | 10–1 | 177 | 12 | 0.012 |
| `r0+rank_pot_attack` | `evolve_r0` | All | 600 | 621 / 511 / 68 | 53–9 | 480 | 58 | 1.1e-08 |
| `r0+rank_press` | `evolve_r0` | 7 | 200 | 144 / 214 / 42 | 2–26 | 135 | 37 | 3e-06 |
| `r0+rank_press` | `evolve_r0` | 12 | 200 | 152 / 228 / 20 | 2–33 | 147 | 18 | 3.7e-08 |
| `r0+rank_press` | `evolve_r0` | 20 | 200 | 162 / 219 / 19 | 0–24 | 161 | 15 | 1.2e-07 |
| `r0+rank_press` | `evolve_r0` | All | 600 | 458 / 661 / 81 | 4–83 | 443 | 70 | 3e-20 |
| `r0+rank_weak` | `evolve_r0` | 7 | 200 | 197 / 171 / 32 | 16–5 | 152 | 27 | 0.027 |
| `r0+rank_weak` | `evolve_r0` | 12 | 200 | 199 / 184 / 17 | 8–3 | 174 | 15 | 0.23 |
| `r0+rank_weak` | `evolve_r0` | 20 | 200 | 194 / 185 / 21 | 3–0 | 182 | 15 | 0.25 |
| `r0+rank_weak` | `evolve_r0` | All | 600 | 590 / 540 / 70 | 27–8 | 508 | 57 | 0.0019 |
| `r1` | `evolve_r0` | 7 | 200 | 210 / 172 / 18 | 23–4 | 157 | 16 | 0.00031 |
| `r1` | `evolve_r0` | 12 | 200 | 206 / 179 / 15 | 15–4 | 168 | 13 | 0.019 |
| `r1` | `evolve_r0` | 20 | 200 | 197 / 183 / 20 | 5–1 | 177 | 17 | 0.22 |
| `r1` | `evolve_r0` | All | 600 | 613 / 534 / 53 | 43–9 | 502 | 46 | 2e-06 |
| `r1-base` | `evolve_r1_ms` | 7 | 200 | 187 / 181 / 32 | 7–4 | 165 | 24 | 0.55 |
| `r1-base` | `evolve_r1_ms` | 12 | 200 | 203 / 184 / 13 | 15–4 | 169 | 12 | 0.019 |
| `r1-base` | `evolve_r1_ms` | 20 | 200 | 200 / 185 / 15 | 7–1 | 180 | 12 | 0.07 |
| `r1-base` | `evolve_r1_ms` | All | 600 | 590 / 550 / 60 | 29–9 | 514 | 48 | 0.0017 |
| `r1-gate` | `evolve_r1_ms` | 7 | 20 | 19 / 19 / 2 | 0–0 | 19 | 1 | 1 |
| `r1-gate` | `evolve_r1_ms` | 12 | 20 | 20 / 20 / 0 | 0–0 | 20 | 0 | 1 |
| `r1-gate` | `evolve_r1_ms` | 20 | 20 | 20 / 20 / 0 | 0–0 | 20 | 0 | 1 |
| `r1-gate` | `evolve_r1_ms` | All | 60 | 59 / 59 / 2 | 0–0 | 59 | 1 | 1 |
| `r1-rank` | `evolve_r1_ms` | 7 | 200 | 171 / 217 / 12 | 6–30 | 153 | 11 | 7e-05 |
| `r1-rank` | `evolve_r1_ms` | 12 | 200 | 180 / 213 / 7 | 4–17 | 172 | 7 | 0.0072 |
| `r1-rank` | `evolve_r1_ms` | 20 | 200 | 181 / 201 / 18 | 2–8 | 175 | 15 | 0.11 |
| `r1-rank` | `evolve_r1_ms` | All | 600 | 532 / 631 / 37 | 12–55 | 500 | 33 | 1e-07 |
| `r1-rank_pot_attack` | `evolve_r1_ms` | 7 | 200 | 145 / 242 / 13 | 3–50 | 135 | 12 | 5.5e-12 |
| `r1-rank_pot_attack` | `evolve_r1_ms` | 12 | 200 | 137 / 256 / 7 | 1–57 | 135 | 7 | 4.1e-16 |
| `r1-rank_pot_attack` | `evolve_r1_ms` | 20 | 200 | 144 / 231 / 25 | 0–38 | 140 | 22 | 7.3e-12 |
| `r1-rank_pot_attack` | `evolve_r1_ms` | All | 600 | 426 / 729 / 45 | 4–145 | 410 | 41 | 5.7e-38 |
| `r1-rank_press` | `evolve_r1_ms` | 7 | 200 | 187 / 195 / 18 | 2–5 | 180 | 13 | 0.45 |
| `r1-rank_press` | `evolve_r1_ms` | 12 | 200 | 196 / 197 / 7 | 2–2 | 190 | 6 | 1 |
| `r1-rank_press` | `evolve_r1_ms` | 20 | 200 | 192 / 191 / 17 | 2–1 | 184 | 13 | 1 |
| `r1-rank_press` | `evolve_r1_ms` | All | 600 | 575 / 583 / 42 | 6–8 | 554 | 32 | 0.79 |
| `r1-rank_weak` | `evolve_r1_ms` | 7 | 200 | 185 / 196 / 19 | 3–8 | 174 | 15 | 0.23 |
| `r1-rank_weak` | `evolve_r1_ms` | 12 | 200 | 192 / 194 / 14 | 1–2 | 187 | 10 | 1 |
| `r1-rank_weak` | `evolve_r1_ms` | 20 | 200 | 188 / 190 / 22 | 0–0 | 186 | 14 | 1 |
| `r1-rank_weak` | `evolve_r1_ms` | All | 600 | 565 / 580 / 55 | 4–10 | 547 | 39 | 0.18 |

- The gate arms split or timed out on all 120 boards, as they must.
- With the gate inert, `r0+rank` and `r1-base` are the same player, and so are
  `r0+base` and `r1-rank`. The first pair beats both endpoints.
- **The base group did not help.** Added to `evolve_r0` it made no clear
  difference; taken out of `evolve_r1_ms` it left a better player.
- `rank_press` at −0.47 turns a cell away from the edge it is already using. As
  the only attack ranking it loses badly, which is probably why dropping
  `rank_pot_attack` alone costs so much: `rank_press` is then left in charge.

**A better player, `evolve_r1_rank`.** It is the `r1-base` arm: `evolve_r1_ms`
with `evolve_r0`'s base weights. Because it was picked after seeing the table, it
played `evolve_r1_ms` again on new boards, seeds 24300 to 24499 at each radius:

| Arm | Opponent | Radius | Boards | Wins / losses / timeouts | Sweeps for–against | Split | Unresolved | Sign test p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `r1-base` | `evolve_r1_ms` | 7 | 200 | 196 / 188 / 16 | 11–5 | 170 | 14 | 0.21 |
| `r1-base` | `evolve_r1_ms` | 12 | 200 | 205 / 179 / 16 | 13–1 | 172 | 14 | 0.0018 |
| `r1-base` | `evolve_r1_ms` | 20 | 200 | 199 / 175 / 26 | 8–0 | 169 | 23 | 0.0078 |
| `r1-base` | `evolve_r1_ms` | All | 600 | 600 / 542 / 58 | 32–6 | 511 | 51 | 2.4e-05 |

It is now in `flux_v2/evolved.json` and is the best research player. The lead is
still small, and most boards still go to whichever side the deal favours. It has
not been scored in the lab's table or against Ring 2.

`rank_weak`, which prefers weak enemies, also helped alone (27–8), but was not
missed when dropped (4–10, p = 0.18). Eleven arms were tested, so read single
p-values near 0.01 with that in mind.

## 2026-12-27 · Does seeing the opponent widen the lead?

The lead over `evolve_r0` held at 52.5% and 52.8% of decided games.
Both-seat sweeps were 38–17 and 49–15, together 87–32 against Ring 1’s
88–32 on the same boards. Head to head, Ring 2 scored 49.6% and 49.7%
against Ring 1 (7–7 and 2–6 sweeps). Keep `evolve_r1_ms`.

Ring 2 now accepts `--init evolve_r1_ms --off-cliffs`. The first 19 weights
come from the named player in genome order. The three new weights start at
zero, which skips the opponent field. On the first six training boards (two
per radius, both seats), stepping each alone by ±4% of its original range
gave these scores, counting a timeout as half a win.

| Weight | Step size | Negative | Positive |
|---|---:|---:|---:|
| w_opp_def | 0.16 | 0% | 37.5% |
| atk_opp | 0.24 | 12.5% | 54.2% |
| rank_opp | 0.24 | 41.7% | 50.0% |

So the search kept defense and attack nonnegative and allowed ranking
either sign. Two searches used seed 165, population five, four generations
each, 24 fixed boards (eight each at R7/12/20, 22% dead), against
`evolve_r1_ms`. At sigma 0.04 the starting player stayed best. At 0.004
generation two scored 0.525 versus 0.514 for the parent. Only this training
winner went to holdout. All 22 genes could vary within the bounds, so this
compares whole players and cannot isolate the effect of the opponent field.

Each row uses 200 boards, both seats, five workers, EVAL_WORLD. Win rates
exclude timeouts. Sweeps count boards won from both seats, Ring 2 first.
Seed 20260613 is the lab holdout, 20261227 the independent repeat.

| Seed | Opponent | R | W/L/timeout | Decided wins | Sweeps |
|---|---|---:|---:|---:|---:|
| 20260613 | `evolve_r1_ms` | 7 | 194/189/17 | 50.7% | 5–1 |
| 20260613 | `evolve_r1_ms` | 12 | 190/201/9 | 48.6% | 2–6 |
| 20260613 | `evolve_r1_ms` | 20 | 188/192/20 | 49.5% | 0–0 |
| 20260613 | `evolve_r0` | 7 | 197/179/24 | 52.4% | 15–7 |
| 20260613 | `evolve_r0` | 12 | 205/186/9 | 52.4% | 13–6 |
| 20260613 | `evolve_r0` | 20 | 201/180/19 | 52.8% | 10–4 |
| 20261227 | `evolve_r1_ms` | 7 | 193/193/14 | 50.0% | 1–3 |
| 20261227 | `evolve_r1_ms` | 12 | 191/190/19 | 50.1% | 1–1 |
| 20261227 | `evolve_r1_ms` | 20 | 184/193/23 | 48.8% | 0–2 |
| 20261227 | `evolve_r0` | 7 | 209/177/14 | 54.1% | 22–6 |
| 20261227 | `evolve_r0` | 12 | 200/185/15 | 51.9% | 15–6 |
| 20261227 | `evolve_r0` | 20 | 198/181/21 | 52.2% | 12–3 |

Frozen vector in `GENOME2_NAMES` order. To reproduce training with
`python/scripts/evolve_champion.py`, use `--ring 2 --init evolve_r1_ms
--off-cliffs --opponent evolve_r1_ms --radii 7,12,20 --dead-frac .22
--boards 24 --seed 165 --workers 5 --pop 5 --generations 4 --replay-every 0
--sigma .004`. Resume with `--confirm-pairs 200 --eval-suite --workers 5
--dead-frac .22`, setting `--seed` and `--eval-opponent` as above.

`[0.8105292917206086, 0.05592681243522517, 0.0, 1.9353958689487172, 0.682823089284449, 0.003986463852264852, 0.0, 0.0, 0.027008727063616976, 1.0440035412164146, -0.4653420083599863, -0.5546596525836782, 994.5874974612229, 1.0988332747126304, 0.4897839837965117, -0.47320539998391814, 0.20319844153102634, 0.6702772666793286, 0.3053045723859003, 0.0, 0.015241851327637326, -0.017721378362404196]`

## 2026-12-27 · A learned player beats evolve_r0

`evolve_r1_ms` (lab run `ms_ring1_from_evolver0`) beats `evolve_r0` at every
radius: 49 boards won from both seats to 17, and 39 to 15 on 600 fresh boards.
The margin is small. It wins 53% of decided games, and most boards still go to
whichever side the deal favours. It is 19 weights around the Bellman operator,
not a deep net, and it started as a copy of `evolve_r0`.

Two runs trained Ring 1 against `evolve_r0` on R=7/12/20 at 22% dead, population
12. Their settings and the scoring were fixed before the holdout.

- `ms_ring1_vs_evolver0`: starts at `lightning_sum_throttled`, as the script
  always did. 18 boards, seed 870087, 40 generations in 45 minutes. It lost.
- `ms_ring1_from_evolver0`: starts at `evolve_r0` (`--init evolve_r0`) and
  keeps off the cliffs below (`--off-cliffs`). 24 boards, seed 870089, 14
  generations in 35 minutes. Its best vector is from generation 13.

| Player | Opponent | Radius | Wins / losses / timeouts | Decided win % | Both seats, player–opponent | Split | Unresolved |
|---|---|---:|---:|---:|---:|---:|---:|
| `ms_ring1_from_evolver0` | `evolve_r0` | 7 | 200 / 181 / 19 | 52.5% | 15–6 | 162 | 17 |
| | | 12 | 206 / 179 / 15 | 53.5% | 19–7 | 163 | 11 |
| | | 20 | 203 / 178 / 19 | 53.3% | 15–4 | 163 | 18 |
| the same, fresh boards | `evolve_r0` | 7 | 206 / 175 / 19 | 54.1% | 17–6 | 160 | 17 |
| | | 12 | 203 / 180 / 17 | 53.0% | 13–5 | 167 | 15 |
| | | 20 | 196 / 178 / 26 | 52.4% | 9–4 | 163 | 24 |
| `ms_ring1_from_evolver0` | `lightning_sum_throttled` | 7 | 240 / 53 / 107 | 81.9% | 44–0 | 52 | 104 |
| | | 12 | 247 / 61 / 92 | 80.2% | 48–0 | 60 | 92 |
| | | 20 | 225 / 44 / 131 | 83.6% | 31–0 | 43 | 126 |
| `ms_ring1_vs_evolver0` | `evolve_r0` | 7 | 151 / 237 / 12 | 38.9% | 4–48 | 137 | 11 |
| | | 12 | 127 / 266 / 7 | 32.3% | 1–67 | 125 | 7 |
| | | 20 | 120 / 261 / 19 | 31.5% | 0–64 | 118 | 18 |
| `ms_ring1_vs_evolver0` | `lightning_sum_throttled` | 7 | 195 / 80 / 125 | 70.9% | 12–1 | 71 | 116 |
| | | 12 | 177 / 81 / 142 | 68.6% | 2–0 | 69 | 129 |
| | | 20 | 158 / 63 / 179 | 71.5% | 0–2 | 45 | 153 |

The holdout is EVAL_WORLD, seed 20260613, 200 boards a radius from both seats.
The fresh boards are the same with seed 20261227. The sign test on boards won
from both seats gives p ≈ 0.0001 on the first set and 0.002 on the second; no
single radius is decisive by itself.

**Todd agrees.** `eval_solvers.py evolve_r1_ms evolve_r0`, 200 more boards a
radius at 22% dead, seeds 9101 to 9108: 22–9, 23–6 and 14–5, together 59–20. It
settles timeouts by cells held, so its counts are not added to those above.

**The cliffs.** Ring 1 mutates all 19 weights at once. From `evolve_r0`, one
mutation step in any of these five loses nearly every game (12 games each, R=7
and 12): `w_mine` either way, `relay_margin` up, and `w_weak`, `w_enemy` or
`w_enemy_strong` down, below zero. A step in any other weight scored 0.40 to
0.50. So nearly every mutant of the first run scored about zero, while the
second run's averaged 0.44 in its first generation. `ring1.CLIFFS` holds the
safe side. The two runs also differ in where they start, so how much each change
helped is not measured. Earlier Ring 1 runs searched across the same cliffs,
which may be part of why they did poorly.

## 2026-12-27 · Ring 1 at generation 17

Keep `evolve_r1_ms`. Continuing the search raised training fitness from 0.622
to 0.625, but the challenger lost on sweeps on both seeds (2–8 and 4–7).
That ends the challenge before Todd’s solver evaluation.

We scored `best_vector` from `python/lab/runs/ms_ring1_from_evolver0_more.json`
with `scripts/evolve_champion.py --ring 1 --resume` in the Python directory.
The lab’s `hold.sh` and `fresh.sh` use EVAL_WORLD (six players, 22% dead,
edge alpha 1, base tick budget 3000), 200 boards per radius played both ways.
A sweep wins both games. An unresolved board has at least one timeout.

| Seed | Opponent | Radius | Wins / losses / timeouts | Sweeps for–against | Split | Unresolved |
|---|---|---:|---:|---:|---:|---:|
| 20260613 | `evolve_r1_ms` | 7 | 197 / 190 / 13 | 2–1 | 187 | 10 |
| 20260613 | `evolve_r1_ms` | 12 | 190 / 201 / 9 | 0–6 | 187 | 7 |
| 20260613 | `evolve_r1_ms` | 20 | 188 / 188 / 24 | 0–1 | 180 | 19 |
| 20260613 | `evolve_r0` | 7 | 195 / 182 / 23 | 14–7 | 160 | 19 |
| 20260613 | `evolve_r0` | 12 | 208 / 183 / 9 | 15–5 | 171 | 9 |
| 20260613 | `evolve_r0` | 20 | 198 / 181 / 21 | 11–4 | 166 | 19 |
| 20261227 | `evolve_r1_ms` | 7 | 193 / 198 / 9 | 2–5 | 186 | 7 |
| 20261227 | `evolve_r1_ms` | 12 | 192 / 196 / 12 | 1–1 | 189 | 9 |
| 20261227 | `evolve_r1_ms` | 20 | 189 / 189 / 22 | 1–1 | 182 | 16 |
| 20261227 | `evolve_r0` | 7 | 198 / 179 / 23 | 15–7 | 158 | 20 |
| 20261227 | `evolve_r0` | 12 | 196 / 182 / 22 | 11–5 | 162 | 22 |
| 20261227 | `evolve_r0` | 20 | 192 / 183 / 25 | 9–5 | 164 | 22 |

## 2026-12-27 · Ring 0 trained directly against evolve_r0

`ms_ring0_vs_evolver0` lost at every radius against `evolve_r0`. It swept 7 boards
to the incumbent’s 103. Against `lightning_sum_throttled` it swept 7 to 0,
but 361 of 600 boards had at least one timeout.

| Opponent | Radius | Wins / losses / timeouts | Decided win % | Both seats, candidate–opponent | Split | Unresolved |
|---|---:|---:|---:|---:|---:|---:|
| `lightning_sum_throttled` | 7 | 198 / 89 / 113 | 69.0% | 3–0 | 87 | 110 |
| `lightning_sum_throttled` | 12 | 199 / 94 / 107 | 67.9% | 4–0 | 92 | 104 |
| `lightning_sum_throttled` | 20 | 195 / 53 / 152 | 78.6% | 0–0 | 53 | 147 |
| `evolve_r0` | 7 | 159 / 223 / 18 | 41.6% | 4–37 | 143 | 16 |
| `evolve_r0` | 12 | 156 / 238 / 6 | 39.6% | 2–41 | 151 | 6 |
| `evolve_r0` | 20 | 166 / 222 / 12 | 42.8% | 1–25 | 162 | 12 |

Ring 0 ran 150 generations with seed 11456, population 12, 18 fixed boards
across R7/12/20, 22% dead, six workers and replays every ten generations.
Generation 32 supplied the best vector (fitness 0.4945). In checkpoint order
(gamma, weak_bonus, expand_bonus, defense_bonus, fanout_eps, throttle) it was
`[0.8471083252189349, 1.5487209252727165, 0.9026108736864751, 0.611403183593729, 0.039539611193507365, 1.0]`.

The holdout used `evolve_champion.py` at f8bbabb with the lab’s EVAL_WORLD,
seed 20260613, 200 boards per radius per opponent, swapping even and odd
seats on each board. Eight workers split the same seed list by index.
The blended scores were 0.699 against the baseline and 0.405 against
`evolve_r0`.

**Queued:** `ring2_r12`, `ring0_r20_p12`, `ms_ring0_fluid`, `ring0_p12`, `ms_ring1`, `ring1_r12_noanchor`, `ring0_r12`, `ms_ring0_wide`, `ms_ring0_dead40`, `ms_ring0_p12`, `ms_ring1_anchor`, `ms_ring1_p12`, `ms_ring1_fluid`

Related: [[v2-beat-the-solver-plan]], [[v2-grand-research-plan]], [[v2-todd-measurement-lab]].
