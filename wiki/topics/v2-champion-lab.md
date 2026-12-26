---
title: v2 champion lab — autonomous campaign board
kind: topic
first_seen: 2026-06-13
last_updated: 2026-12-26T12:27:16+00:00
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

_Updated 2026-12-26T12:27:16+00:00 · baseline `lightning_sum_throttled` = 0.50 · 0 running, 14 pending._

| # | score | mean | worst | id | per-radius win% | won from both seats | key genome shift |
|---|---|---|---|---|---|---|---|
| 1 | 0.810 | 82% | 80% | `evolve_r0_ref` | R7=80% R12=83% R20=83% | 106–0 of 600 | weak_bonus=0.0048, expand_bonus=1.3176, defense_bonus=0.587, throttle=1.4226 |
| 2 | 0.756 | 76% | 75% | `ring0_r20` | R7=75% R12=75% R20=79% | 47–1 of 600 | gamma=0.7458, weak_bonus=0.4514, expand_bonus=1.2234, defense_bonus=0.7772 |
| 3 | 0.730 | 73% | 73% | `ring2_r20` | R7=73% R12=74% R20=73% | 31–3 of 600 |  |
| 4 | 0.708 | 72% | 70% | `ms_ring2` | R7=70% R12=71% R20=74% | 29–2 of 600 |  |
| 5 | 0.699 | 71% | 69% | `ms_ring0` | R7=70% R12=73% R20=69% | 21–3 of 600 | gamma=0.6091, weak_bonus=1.5777, expand_bonus=2.6609 |
| 6 | 0.679 | 70% | 66% | `ms_ring2_vs_champ` | R7=68% R12=66% R20=76% | 20–7 of 600 |  |
| 7 | 0.677 | 69% | 66% | `ring1_r20_noanchor` | R7=66% R12=66% R20=75% | 33–7 of 600 |  |
| 8 | 0.676 | 68% | 67% | `ms_ring2_refined` | R7=67% R12=68% R20=69% | 15–7 of 600 |  |
| 9 | 0.675 | 68% | 67% | `ms_ring2_p12` | R7=67% R12=67% R20=69% | 22–5 of 600 |  |


**Queued:** `ring2_r12`, `ring0_r20_p12`, `ms_ring0_fluid`, `ring0_p12`, `ms_ring1`, `ring1_r12_noanchor`, `ring0_r12`, `ms_ring0_vs_evolver0`, `ms_ring0_wide`, `ms_ring0_dead40`, `ms_ring0_p12`, `ms_ring1_anchor`, `ms_ring1_p12`, `ms_ring1_fluid`

Related: [[v2-beat-the-solver-plan]], [[v2-grand-research-plan]], [[v2-todd-measurement-lab]].
