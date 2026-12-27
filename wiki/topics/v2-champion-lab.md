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

Run files are in `python/lab/runs/`. `ms_ring1_from_evolver0_more.json` carries
the search on to generation 17 (training fitness 0.625 from 0.622, unscored);
`--resume` keeps its bounds.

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
