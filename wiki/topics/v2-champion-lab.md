---
title: v2 champion lab — autonomous campaign board
kind: topic
first_seen: 2026-06-13
last_updated: 2026-12-27
status: active
---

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

## Live leaderboard

_Updated 2026-12-27 · baseline `lightning_sum_throttled` = 0.50 · 0 running, 13 pending._

| # | score | mean | worst | id | per-radius win% | won from both seats | key genome shift |
|---|---|---|---|---|---|---|---|
| 1 | 0.810 | 82% | 80% | `evolve_r0_ref` | R7=80% R12=83% R20=83% | 106–0 of 600 | weak_bonus=0.0048, expand_bonus=1.3176, defense_bonus=0.587, throttle=1.4226 |
| 2 | 0.756 | 76% | 75% | `ring0_r20` | R7=75% R12=75% R20=79% | 47–1 of 600 | gamma=0.7458, weak_bonus=0.4514, expand_bonus=1.2234, defense_bonus=0.7772 |
| 3 | 0.730 | 73% | 73% | `ring2_r20` | R7=73% R12=74% R20=73% | 31–3 of 600 |  |
| 4 | 0.708 | 72% | 70% | `ms_ring2` | R7=70% R12=71% R20=74% | 29–2 of 600 |  |
| 5 | 0.699 | 71% | 69% | `ms_ring0` | R7=70% R12=73% R20=69% | 21–3 of 600 | gamma=0.6091, weak_bonus=1.5777, expand_bonus=2.6609 |
| 6 | 0.699 | 72% | 68% | `ms_ring0_vs_evolver0` | R7=69% R12=68% R20=79% | 7–0 of 600 | defense_bonus=0.6114, throttle=1 |
| 7 | 0.679 | 70% | 66% | `ms_ring2_vs_champ` | R7=68% R12=66% R20=76% | 20–7 of 600 |  |
| 8 | 0.677 | 69% | 66% | `ring1_r20_noanchor` | R7=66% R12=66% R20=75% | 33–7 of 600 |  |
| 9 | 0.676 | 68% | 67% | `ms_ring2_refined` | R7=67% R12=68% R20=69% | 15–7 of 600 |  |
| 10 | 0.675 | 68% | 67% | `ms_ring2_p12` | R7=67% R12=67% R20=69% | 22–5 of 600 |  |


## 2026-12-27 · Training directly against evolve_r0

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
