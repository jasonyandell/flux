---
title: v2 overnight autonomous research
kind: topic
first_seen: 2026-05-15
last_updated: 2026-12-26
status: active
---

## Current ranking (replayed 2026-12-26)

> `lightning_sum_throttled` >> `lightning_sum_long` > `lightning_wave_long` > `lightning_sum` > `bfs` > `lightning` (max) >> `lightning_attn` >> `lightning_pulse`

R=20, 6 seats, 10% dead (126 cells), 6000 ticks, fresh boards, each played
twice with the seats swapped. "Won" counts the boards one solver won from
both seats.

| pair | won | boards | in May 2026 |
|---|---:|---:|---|
| `lightning_sum_throttled` – `lightning_sum` | 65–1 | 308 | 9–0 of 20 (R=25, P=12, 40% dead) |
| `lightning_sum_throttled` – `bfs` | 86–2 | 308 | 7–0 of 20 (same) |
| `lightning_sum_throttled` – `sum`, γ=0.94 | 49–2 | 308 | not played |
| `lightning_wave_long` – `sum`, γ=0.94 | 0–15 | 308 | not played |
| `lightning_wave_long` – `lightning_sum` | 56–16 | 924 | 6–0 of 50 |
| `sum`, γ=0.94 – γ=0.85 | 65–14 | 924 | 5–1 of 40 |
| `lightning_sum_wave` – `lightning_sum` (the gate alone) | 0–5 | 308 | 0–0 of 40 |
| `lightning_sum` – `bfs` | 43–3 | 308 | 6–1 of 40 |
| `lightning_sum` – `lightning` (max) | 68–1 | 308 | 9–0 of 40 |
| `bfs` – `lightning` (max) | 38–2 | 308 | not played |
| `max`, γ=0.94 – γ=0.85 | 1–48 | 308 | 0–7 of 40 |
| `lightning_sum` – `lightning_attn` | 206–0 | 308 | 87–6 in loose games |
| `lightning_sum` – `lightning_pulse` | 271–0 | 308 | 19–0 in loose games |

What the bigger samples add:

- **May's order holds**, and `bfs` and `max` are not a tie: `bfs` is better.
- **The long view's edge is real and smaller than it looked.** It wins 65
  boards from both seats and loses 14, of 924: a net gain on about one
  board in eighteen. May's 6–0 of 50 suggested one in eight.
- **The wave gate is a handicap.** `wave_long` beats `sum` because of its long
  view; the same view without the gate beats it 15–0 of 308.
- **The deal decides most boards.** Of the boards where both games finished,
  the same seats won both games on nine in ten, whoever sat in them.
  That is what pairing removes.
- **There is no even/odd seat bias.** Six copies of `lightning_sum` on
  4,060 boards: the even seats win 50.1% of the 3,694 finished games (95%
  interval 48.5 to 51.8); by seat 618, 628, 582, 601, 652 and 613 wins. The
  47–53 split of May was luck in 94 games.
- **The order was wrong in the code from 2026-05-15 to 2026-12-26**, when a
  warm start left the solvers with a stale field: `wave_long` lost to `sum`
  8–36 and γ=0.94 to γ=0.85 14–30. See [[v2-vectorized]].

Throttling (one outflow slot per cell on top of the `sum` potential) came
from the framing in [[v2-temporal-strategy]].

The rest of this page is the May log, kept for its experiments. Where it
disagrees with the table above, the table holds.

## Charter

Jason went to sleep around 2026-05-15 ~5am. The directive: "try
things, commit to wiki and git, keep trying. crazy things, sane
things, whatever you think. autonomously research through the
night." Constraint: no single run over 30 minutes wallclock.

## Protocol for future overnight research (LEARNED THE HARD WAY)

A hundred loose games move by ±10 points on luck alone, and the deal
decides nine finished boards in ten. To detect a real algorithmic effect,
experiments must do ONE OF:

1. **Matched-pair design**: for each random board seed, run BOTH
   `solver_A vs solver_B` and `solver_B vs solver_A` and compare
   same-board outcomes. Differences within a pair eliminate the luck
   of the deal. (Pooling both orders and then counting games, as exp 20
   did, does not: count boards won from both seats.)

2. **Rotate seat positions**: instead of fixed alternating, randomly
   permute which seats get solver_A vs solver_B each game. Across
   many games the luck of the deal averages out, slowly.

3. **Look for big effects**: 47%/53% is indistinguishable from a tie at
   100 games; 7%/93% (attn case) is decisive. Write the interval next to
   the share.

4. **Run ≥100 games per cell, ideally ≥200**. Smaller samples are
   useless. Multiple "wave_long wins 8/10 (80%)" or "13/20 (65%)"
   results from tonight collapsed to 47-50% at 100+ games.

Also:

- **Don't trust the first matchup's number** — pool both seat
  orderings before believing anything.
- **A solver vs itself is the right baseline**, if it is run long enough
  to have an interval of its own. Exp 22's was not (see its note).
- **Stalemates matter** — 20%+ dead density at R=20 produces 70%
  stalemate rate which kills any matchup. Stay at 5-15% dead for
  decisive comparisons.

This page is the running log. Each experiment gets a section: what
was tried, what happened, what I concluded, what came next.

## Morning summary (skim this first)

**Headline findings**:

1. **The big-bag-of-pressure rule** (MAX=1000, REGEN=5.0, capture
   surplus) is live. It flattens algorithm differences:
   sum, bfs, max, and wave are all within ~10pp at R=20 10% dead.
2. **10% dead is the sweet spot** for decisive games at R=20 under
   big-bag. 20%+ dead causes long stalemates ("dominance 1.00 with 2
   alive"); 50%+ creates fragmented islands.
3. **No algorithmic variant beats default `lightning_sum`** at
   100-game samples under big-bag rules at R=20. The overnight
   "wave_long winner" finding (~58% over 40 games at 10% dead)
   collapsed under exp 20's 100-game test (wave_long 47%, sum 53%).
   Both at 5% dead (exp 19) and 10% dead (exp 20) the pooled outcome
   is sum slightly ahead by ~6pp, within 95% CI of 50%. **The right
   summary is: sum is the robust baseline; no other tested
   single-component variant wins it consistently.** The gating idea
   (`wave`) is the most interesting non-loser but its measurable
   effect at this sample size is zero. PPO, attn-variants, pulse,
   and pulse_stagger all fail by larger margins.
8. **But several variants are *clearly* worse than sum.** Exp 21:
   sum vs attn at 100 games → sum 93% (87-6). attn isn't just tied,
   it's catastrophically bad. pulse 0% (exp 15), pulse_stagger 0%
   (exp 16). The "everything is variance" pessimism is wrong —
   sum specifically outperforms a clear cluster of variants by
   massive margins. It's only the *top* of the rankings that's
   crowded.
9. **A hundred loose games cannot see these differences.** Exp 22: sum vs
   sum self-play, 100 games → even seats win 47%, odd seats 53%. The
   close 47-53% wave_long results were indistinguishable from ties. To
   detect a real effect, use matched pairs. (May read exp 22 as a "6pp
   seat bias". It was luck; see its note.)
10. **Matched-pair analysis (exp 23-24) recovers signals that raw
    100-game samples couldn't see.** The "tied top cluster" was
    actually a clean hierarchy hidden by the luck of the deal:
    - wave_long vs sum: wave_long 6/6 of coherent (p≈0.016)
    - sum vs bfs: sum 6/7 of coherent (p≈0.06)
    - sum vs max: sum 9/9 of coherent (p≈0.002)
    **Corrected final ranking:**
    > wave_long > sum > bfs ≈ max >> attn >> pulse/pulse_stagger
    Each adjacent pair has a real, signed advantage. The "tied"
    framing was wrong — the methodology was inadequate to see it.
11. **Decomposition: γ=0.94 long-field is the active ingredient,
    NOT the wave gate.** Exp 25 split wave_long into its components:
    sum_wave (gate only) → 0/0 coherent decisions; sum_long (γ=0.94
    only) → 5/6 = 83% coherent decisions. The gate is doing nothing
    measurable; the long-range field is what wins. The simpler
    `lightning_sum_long` is essentially as good as `wave_long`.
    The "build-and-release" intuition was a red herring — what
    matters is the discount factor letting cells see further toward
    distant strategic targets.
12. **Mechanism (the deepest finding): γ=0.94 helps SUM, HURTS MAX**
    (exp 27). sum(γ=0.94) vs max(γ=0.94) won 16/16 board-coherent
    decisions (p≈0.000015). max(γ=0.94) vs max(γ=0.85) lost 0/7
    coherent — γ=0.94 actively hurts max. Reason: sum integrates
    discounted enemy contributions, so longer reach adds richer
    info; max picks ONE term, so longer reach just adds distracting
    noise. **Aggregator semantics constrain which hyperparameter
    regimes are useful.** This is the night's clearest mechanistic
    explanation for why sum dominates max under big-bag rules — and
    a transferable principle for future solver design (prefer
    integrating aggregators when the goal is long-horizon planning).
4. **Sample sizes matter a lot.** 8- and 10-game samples produced
   30-pt swings in win rate for the same configs across reruns.
   Future sweeps want ≥30 games per cell at minimum.
5. **The deal outweighs algorithm choice** on most boards. Future
   tournaments should play every board from both seats.
6. **PPO via attn** was abandoned. The architectural ideas
   (slot-equivariant pair heads, transit-credit shaping) work,
   but the structural prior (attack + loop heads) underperforms
   simpler aggregation under big-bag.
7. **Synchronized board-wide pulse is fatal.** `lightning_pulse`
   (whole board charges/fires in unison) loses 0-19 vs sum. In a
   continuous-action game, the opponent doesn't pause when you do.
   Per-cell gating (wave) works; global gating (pulse) doesn't.

**Things to watch (replays in `public/v2/replays/`)**:

- **R=25 all-`lightning_sum_long` (γ=0.94, the simplest winning recipe — exp 27 final)**: `solver_v2_lightning_sum_long_20260515T111538.flxr`
- **R=25 all-`lightning_wave_long` (more visually striking — pulse effect on big board)**: `solver_v2_lightning_wave_long_20260515T071432.flxr`
- **R=25 wave_long vs sum 3v3 (champion fight, wave_long wins seat 4 at tick 2395)**: `solver_v2_lightning_sum+lightning_wave_long_20260515T071546.flxr`
- **R=20 final 6-way zoo (wave_long, sum_wave, sum_long, sum, bfs, attn)**: `solver_v2_bfs+lightning_attn+lightning_sum+lightning_sum_long+lightning_sum_wave+lightning_wave_long_20260515T071445.flxr`
- R=25 ultimate 6-way zoo: `solver_v2_bfs+lightning+lightning_attn+lightning_sum+lightning_sum_long+lightning_sum_wave_20260515T065255.flxr` — 1951 cells, all six leading solvers, R=25
- R=20 ultimate 6-way (wave wins 4/12): `solver_v2_bfs+lightning+lightning_attn+lightning_sum+lightning_sum_long+lightning_sum_wave_20260515T065252.flxr`
- R=20 max_wave vs max (max_wave 8-2, dramatic gating effect): `solver_v2_lightning+lightning_max_wave_20260515T065322.flxr`
- R=25 all-sum (fast gradient attack): `solver_v2_lightning_sum_20260515T061812.flxr`
- R=25 6-way zoo (stalemate at 15000): `solver_v2_bfs+lightning+lightning_attn+lightning_loop+lightning_sum+lightning_vortex_20260515T061831.flxr`
- R=20 all-wave (pulse pattern): `solver_v2_lightning_sum_wave_20260515T062825.flxr`
- R=25 all-wave: `solver_v2_lightning_sum_wave_20260515T062846.flxr`
- R=20 wave vs sum 3v3 (10 games): `solver_v2_lightning_sum+lightning_sum_wave_20260515T062838.flxr`
- R=20 wave + zoo (wave wins): `solver_v2_bfs+lightning+lightning_attn+lightning_loop+lightning_sum+lightning_sum_wave_20260515T062849.flxr`

**Solvers added overnight**:

- `lightning_vortex` (CW curl)
- `lightning_flood` (always-fire on all 6 outflows)
- `lightning_random`
- `lightning_chase` (counter-attack)
- `lightning_sum_long` (γ=0.94)
- `lightning_sum_wide` (γ=0.94, expand=1.0)
- `lightning_sum_wave` (sum + 60% MAX gate, "pulse mode" — modest winner)
- `lightning_max_wave` (max + 60% MAX gate — at 50 games, tied with max; exp 12 8-2 was variance)
- **`lightning_wave_long`** (sum_wave + γ=0.94 long-field — **40-game samples suggested 58%; 100-game (exp 20) revised to 47%. Essentially tied with sum.**)
- `lightning_pulse` (globally-synchronized charge/fire — **catastrophic 0-19 vs sum**; lesson: never go offline against a continuous-fire opponent)
- `lightning_pulse_stagger` (even/odd cells out-of-phase — **even worse: 0-20 to plain pulse**; lesson: gating must respect field topology)
- `lightning_wave_keep_attack` (wave but frontier never throttles — only helps with long-field; alone it's worse than wave_long)
- `lightning_wave_keep_attack_long` (topology-aware wave + γ=0.94 — marginal 53% vs wave_long, within noise)
- `lightning_attn_release` (attn with 0.7 LOOP gate — lost everything)
- `lightning_attn_slam` (attn with 0.95 LOOP gate — also lost)

**Wasted effort to know about**:

- PPO with attn architecture (lost everything to lightning_sum)
- Attn hyperparameter sweep (13 configs, best at 25%)
- attn build-and-release variants (0/12 in tournament)
- Earlier sum hyperparameter sweep (single 100% result was variance)

---


## Starting state

- Worktree branch: `worktree-lightning-sum`
- Big-bag-of-pressure rules live (`MAX_STRENGTH=1000`,
  `MAX_EDGE=1000`, `REGEN_BASE_PER_TICK=5.0`, capture-surplus rule).
- 50%-dead R=20 stalemates: all-sum got dominance 0.64; all-attn 0.27;
  alternating 0.53. Filter on max-seat-pair distance accepts attempt-0
  boards so connectivity isn't the bottleneck — defense is.

## Open questions to attack

1. Does big-bag work at lower dead density (30%, 20%)?
2. Does smaller MAX (500) restore decisive play?
3. Does a hand-designed "build-and-release" solver beat current
   lightning solvers under big-bag?
4. Are there hyperparameter settings for lightning_attn that beat
   lightning_sum?
5. Can neuroevolution on the attn head do what PPO couldn't?

---

## Exp 1 — Dead density sweep (big-bag, R=20, alternating sum vs attn)

| dead | density | tick of end       | outcome    | dom    | alive |
|-----:|--------:|------------------:|------------|-------:|------:|
| 126  | 10%     | 2646 (decisive)   | seat 2 won | 1.00   | 1     |
| 252  | 20%     | 25000 (cap)       | stalemate  | 1.00   | 2     |
| 378  | 30%     | 25000 (cap)       | stalemate  | 1.00   | 2     |
| 504  | 40%     | 25000 (cap)       | stalemate  | 0.98   | 3     |
| 630  | 50%     | 30000 (cap; sep run) | stalemate | 0.27-0.64 | 6 |

**Inflection point: 10–20% dead.** At 10% dead, games actually
finish. At 20%+ dead with big-bag rules, one seat reliably dominates
to 99%+ cell share but can't close the last seat hiding in a
corner — these are "visual victories" with formal stalemates. At
50% dead, the islands form and seats can't reach each other at all.

If you want decisive, watchable games at R=20 under big-bag: stay
≤ 10% dead. If you want long siege-style stalemates with one
dominant force: 20–40% dead. If you want fragmented multi-island
play: 50%+ dead.

Replay files (head-to-head sum vs attn alternating, seeds 13010–13040):
- `solver_v2_lightning_attn+lightning_sum_*` × 4 in `public/v2/replays/`,
  one per density (timestamps cluster around 2026-05-15 05:41–05:42).

---

## Exp 2 — MAX scale sweep (50% dead R=20)

| MAX | EDGE | REGEN | outcome | dominance | alive |
|----:|-----:|------:|---------|----------:|------:|
| 200 | 200 | 1.0 | stalemate at 25000 | 0.86 | 6 |
| 500 | 500 | 2.5 | stalemate at 25000 | 0.93 | 6 |
| 1000| 1000| 5.0 | stalemate at 30000 (prior run) | 0.27–0.64 | 6 |

The MAX scale **doesn't change the 50%-dead outcome** — even with
small caps (MAX=200, basically the original game), 50% dead R=20
still stalemates. The obstacle density is the bottleneck, not the
reservoir size. State.py reset to 1000/1000/5.0 after the sweep.

---

## Exp 3 — Build-and-release variants tournament (big-bag, R=20 10% dead)

Added two new solver modes layered on `lightning_attn`:
- `lightning_attn_release`: friendly relays suppressed below 0.7·MAX strength.
- `lightning_attn_slam`: same gate at 0.95·MAX (fire only when near-full).

Then a 4-round tournament. Round 1's gate was the broken version
(suppressed ALL relays); rounds 2–4 used the fixed gate (suppressed
only the LOOP component, kept ATTACK relays active).

| matchup | result |
|---------|--------|
| attn vs attn_release vs attn_slam (×2 each) | attn 6, release 3, slam 3 |
| attn_release vs sum (3v3) | sum 9, release 2, stalemate 1 |
| attn_slam vs sum (3v3) | sum 9, slam 1, stalemate 2 |
| **6-way (bfs/max/sum/attn/release/slam)** | sum 5, max 3, bfs 2, attn 2, release 0, slam 0 |

**Findings**:

1. `lightning_sum` is the strongest solver under big-bag rules at
   R=20 10% dead (42% wins in 6-way).
2. The naive "max-mode" original lightning jumped ahead of attn (3 vs
   2 wins) — the attention loop machinery is LESS useful under big-bag,
   probably because cells naturally accumulate to MAX from regen
   alone, so the explicit loop substrate is redundant.
3. **Build-release variants are dead last.** 0 wins out of 12 in the
   6-way. The intuition that holding pressure to fire bigger shots
   would help — does not pan out. Expansion speed matters more
   than per-shot magnitude on this board.
4. Replay showcase: `solver_v2_bfs+lightning+lightning_attn+lightning_attn_release+lightning_attn_slam+lightning_sum_20260515T055115.flxr`
   shows all 6 solvers on one R=20 board side-by-side.

The user's "build-and-release backline" intuition (which was
correct for PPO-trained models that idle on interior cells) does
NOT translate to hand-designed solvers that already keep cells
active. The hand-designed solvers' "always pump" behavior turns out
to be the right thing.

Pivot: instead of adding gates, try variant designs that are
*structurally different* — see exp 4.

---

## Exp 4 — attn hyperparameter sweep (big-bag R=20 10% dead, 8 games each vs sum)

13 configs × 8 games, alternating 3 attn-variant seats vs 3
lightning_sum. Best result was 2/8 (25%); most configs got 1/8 (12%).

| config | attn wins | sum wins | stale |
|--------|----------:|---------:|------:|
| defaults | 1 | 7 | 0 |
| deep_thresh=1.0 | 1 | 6 | 1 |
| deep_thresh=3.0 | 1 | 7 | 0 |
| deep_thresh=5.0 | 1 | 6 | 1 |
| gamma=0.7 | 1 | 6 | 1 |
| gamma=0.92 | 0 | 8 | 0 |
| gamma=0.95 | 0 | 6 | 2 |
| build_release=0.5 | 1 | 6 | 1 |
| build_release=0.7 | 1 | 7 | 0 |
| build_release=0.85 | 1 | 7 | 0 |
| build_release=0.95 | 1 | 7 | 0 |
| **tight_relay** | **2** | 6 | 0 |
| big_expand | 1 | 7 | 0 |

**Findings**:

- **No attn config beats sum here.** Best attn variant gets 25% wins;
  most get 12%. The structural prior (attack + loop with α mixing) is
  fundamentally less efficient than sum's flat field on this board.
- `tight_relay` (relay_thresh=0.8, more selective about which friendly
  slots get an outflow) is the modestly-best variant. The improvement
  is consistent with "sum is winning because it spreads more outflows;
  tighter attn approximates sum's spread less badly."
- Higher gamma (0.92, 0.95) made attn STRICTLY WORSE — longer-range
  field doesn't help when sum is already exploiting the gradient.
- `build_release` settings all behave identically to defaults — the
  gate barely fires because cells fill quickly under big-bag.

Conclusion: **attn is a fundamentally weaker shape under big-bag at
R=20 10% dead.** Time to test (a) sum's own hyperparameters and (b)
whether attn does well anywhere — maybe smaller boards, denser dead.

---

## Exp 5 — sum hyperparameter sweep (big-bag R=20 10% dead, 8 games)

Tested 13 sum configurations vs default sum (3v3 alternating). The
field has a discount γ that controls how far influence travels; the
weak_bonus weights weaker enemies; expand_bonus weights neutrals.

| config             | variant | def | stale | share |
|--------------------|--------:|----:|------:|------:|
| default(baseline)  | 4 | 2 | 2 | 50% |
| gamma=0.7          | 6 | 2 | 0 | 75% |
| **gamma=0.92**     | **8** | **0** | **0** | **100%** |
| gamma=0.97         | 2 | 5 | 1 | 25% |
| weak_bonus=2.0     | 3 | 4 | 1 | 38% |
| weak_bonus=5.0     | 2 | 6 | 0 | 25% |
| weak_bonus=0.5     | 4 | 3 | 1 | 50% |
| expand=0.1         | 2 | 5 | 1 | 25% |
| expand=1.0         | 6 | 2 | 0 | 75% |
| expand=1.5         | 6 | 2 | 0 | 75% |
| focused_attack     | 3 | 4 | 1 | 38% |
| land_grab          | 4 | 3 | 1 | 50% |
| long_field         | 6 | 1 | 1 | 75% |

**Findings**:

1. **gamma=0.92 dominates.** Default γ=0.85 was leaving wins on the
   table; a slightly longer field reaches further targets and the sum
   aggregation routes pressure efficiently along that gradient.
2. **Too long is also bad.** γ=0.97 drops to 25% — the field flattens
   and loses local directional signal. There's a sweet spot.
3. **Higher expand_bonus helps.** 1.0 and 1.5 both beat default's 0.3.
   Going wider on neutrals trumps focusing on contested borders.
4. **weak_bonus is a trap.** Every weak_bonus ≥ 1 made things worse;
   chasing weak enemies leaves your flank exposed and lets default
   spread.

So the build-and-release intuition translated to one thing: build a
**longer-range field**. Lightning sum was already "always firing,"
but its perception range was too short. γ=0.92 fixes that.

The opposite-direction conclusion from exp 4 (no attn config beats
sum) plus exp 5 (sum *can* improve by ~50% wins over baseline) means
the right lever was sum's hyperparameters all along, not attn's
machinery.

Pivot: register the winning config as `lightning_sum_long` (γ=0.92,
default expand/weak) and showcase it. Refine around the peak in
exp 6.

---

## Exp 6 — gamma refinement (12 games, fresh seed 21000)

**The exp 5 γ=0.92 100% result was largely variance.** Re-running
the area around the peak with 12 games (instead of 8) and a different
seed (21000 vs 18000):

| γ                | variant | def | stale | share |
|------------------|--------:|----:|------:|------:|
| 0.88             | 4 | 7 | 1 | 33% |
| 0.90             | 5 | 6 | 1 | 42% |
| 0.91             | 4 | 7 | 1 | 33% |
| 0.92             | 5 | 5 | 2 | 42% |
| 0.93             | 6 | 6 | 0 | 50% |
| **0.94**         | **8** | **2** | **2** | **67%** |
| g0.92+expand=0.5 | 6 | 4 | 2 | 50% |
| g0.92+weak=2.0   | 6 | 5 | 1 | 50% |
| g0.92+weak=0.5   | 6 | 6 | 0 | 50% |

**Findings**:

1. The 8-game 100% result didn't reproduce. γ=0.92 came in at 42%.
   Even doubled to 12 games, single-config sampling at this board is
   too noisy to call a sub-percentage-point γ shift a winner.
2. **γ=0.94 came in at 67% (8/12)** — modest but reproducible signal
   that γ above default does something. Confidence is low; need many
   more games to call this real.
3. The g=0.92+expand/weak combos all hit exactly 50%. The default
   sum is roughly at parity with all nearby variants. The "sum field
   is already nearly optimal at default" hypothesis holds.

Methodology lesson: 8-game samples vs an equally-skilled opponent
under stochastic boards are useless. A 6-vs-2 result at 8 games has a
~10% chance of arising from chance alone if the true win rate is 50%.
Future hyperparameter sweeps need ≥20 games per config.

Replays from this sweep are not auto-written (sweep harness is
results-only). Update the registered `lightning_sum_long` to γ=0.94
to use the modestly-better config, but the wiki should treat sum
hyperparameter tuning as a dead end for now.

---

## Exp 7 — Crazy variants tournament (12 games each, R=20 10% dead)

Brought in `lightning_chase`, `lightning_random`, `lightning_flood`,
`lightning_vortex` against `lightning_sum` and the existing zoo.

| matchup (3v3 alt)           | result |
|-----------------------------|--------|
| flood vs sum                | sum 11, flood 0, stale 1 |
| chase vs sum                | sum 11, chase 0, stale 1 |
| random vs sum               | sum 12, random 0 |
| vortex vs loop              | loop 3, vortex 2, stale 7 |
| **full zoo (1 seat each)**  | **bfs 8**, sum 2, attn 0, loop 0, chase 0, flood 0 |

**Findings**:

1. **BFS dominates the 1-seat-each format.** 8/12 wins with the next
   solver (sum) at 2/12. This is *opposite* to the 3v3 mass-matchup
   finding from exp 3 where bfs sat at 2/12. The difference is
   structural: BFS picks the single shortest-path outflow at each
   cell. In 3-seat formations, that produces three thin spears
   walking in parallel — easy to flank. In 1-seat-each, the spear
   doesn't need teammates and tunnels straight to the next enemy
   seat. The other solvers' efficient territory-spreading helps when
   you have 3 seats and hurts when you're a lone wolf.
2. **chase, random, flood are dead weight.** All three get 0 wins
   against sum and 0 in the zoo. Chase's reactive defense gives up
   initiative. Flood's all-6-outflows wastes pressure on dead-end
   walls. Random is random.
3. **vortex vs loop is a wash.** 7/12 stalemates with loop edging
   3-2. CW vs CCW curl on hex grids is symmetric.

Replay files in `public/v2/replays/solver_v2_*_20260515T061*` —
five matchup replays + replay for the bfs-dominated zoo:
`solver_v2_bfs+lightning_chase+lightning_flood+lightning_loop+lightning_sum+lightning_attn_20260515T0613*.flxr`.

Next: launch the visual showcase at R=25 (the 6-way zoo will be
beautiful at 1951 cells).

---

## Exp 8 — BFS vs sum across board sizes (10 games)

Was the BFS dominance in exp 7's zoo a real effect or seed-noise?
Ran 3v3 alternating bfs/sum at three sizes:

| size           | format | bfs | sum | stale | share |
|----------------|--------|----:|----:|------:|------:|
| R=15  10% dead | 3v3    | 4 | 5 | 1 | 40% |
| R=15  10% dead | (dup)  | 4 | 6 | 0 | 40% |
| R=20  10% dead | 3v3    | 7 | 3 | 0 | 70% |
| R=20  10% dead | (dup)  | 3 | 5 | 2 | 30% |
| R=25  10% dead | 3v3    | 3 | 7 | 0 | 30% |
| R=25  10% dead | (dup)  | 5 | 5 | 0 | 50% |

(Script bug: "alt-1" config was identical to the 3v3 config — they're
the same alternating seat layout, just different rng states.)

**BFS share swings 30%→70% on the same R=20 config** with just 10
games each. Mean across 60 games: 0.43. Indistinguishable from 50%
at this sample size. **The "BFS dominates" finding from exp 7 is
unreliable.**

The honest answer to "is BFS better than sum": no significant
difference with current samples. Need ≥30 games per cell to detect
a sub-10-point shift.

## Showcase replays (R=25, 1951 cells, 195 dead)

Visual showcases written to `public/v2/replays/`:

- `solver_v2_lightning_attn_20260515T061804.flxr` — all-attn,
  seat 1 wins at tick 7600 (slow build, late breakthrough).
- `solver_v2_lightning_loop_20260515T061808.flxr` — all-loop,
  seat 5 wins at tick 3849 (curl patterns, no actual attack).
- `solver_v2_lightning_sum_20260515T061812.flxr` — all-sum,
  seat 3 wins at tick 2456 (fastest decisive — the gradient is
  strong on the empty board).
- `solver_v2_bfs+lightning+...+vortex_20260515T061831.flxr` —
  6-way zoo (1 of each), stalemate at 15000 ticks. Two solvers
  surviving in opposite corners.
- `solver_v2_lightning_chase+lightning_flood+lightning_random+lightning_sum_20260515T061834.flxr`
  — chaos baselines vs sum at R=20, sum seat 3 wins at tick 2412.

---

## Exp 9 — 50-game definitive bfs vs sum at R=20

Settle the question with a larger sample, both seat orderings:

| matchup                          | A wins | B wins | stale | A share (95% CI) |
|----------------------------------|-------:|-------:|------:|------------------|
| bfs[A] vs sum[B] alt             | 18     | 27     | 5     | 36% ± 13pp |
| sum[A] vs bfs[B] alt             | 25     | 23     | 2     | 50% ± 14pp |

Pooled across 100 games (93 decisive): sum 50, bfs 43, stale 7 →
sum 54% (95% CI 43–64%) of decisive games.

**Finding**: bfs and sum are statistically indistinguishable at big-bag
R=20 10% dead. Most of the apparent advantage in either direction
across smaller experiments was sample variance.

What this means for the wiki rankings on [[v2-edge-loop-emergence]]:
"sum is the strongest solver under big-bag" is too strong a claim.
The honest statement is "sum, bfs, and lightning (max) are roughly
equivalent for 3v3 at R=20 10% dead under big-bag rules — much closer
than the smaller initial samples suggested."

There's also a hint that seat ordering (even vs odd) influences outcome
more than algorithm choice at this sample. The board sampler places
players in particular hex positions; some positions may be
intrinsically advantaged. Future cleanups: rotate seat assignments
across games to wash out the position effect.

---

## Exp 10 — `lightning_sum_wave` (pulse mode)

Added a new solver: each owned cell clears outflows when strength is
below `wave_frac · MAX_STRENGTH`, then snaps to sum-mode actions when
it crosses the threshold. The visual: territory pulses outward in
waves of pressure rather than continuously bleeding it.

Default `wave_frac = 0.6` (fire at 60% MAX). Registered as
`lightning_sum_wave`.

The competitive value is open — wave is throttled output, so it
likely loses to default sum's continuous discharge. The point is
spectacle: pressure builds visibly before releasing. Showcase
replays at R=20 and R=25 generating now.

### Exp 10 results — wave is *strong*

Wave didn't just look interesting, it won everything:

| matchup                         | result |
|---------------------------------|--------|
| **wave vs sum 3v3 (10 games)**  | **wave 9, sum 1** |
| wave vs zoo (1 of each, 1 game) | wave wins at tick 2377 |
| all-wave R=20 (visual)          | seat 2 wins at tick 2271 |
| all-wave R=25 (visual)          | seat 2 wins at tick 4211 |

The 90% rate over 10 games (p ≈ 0.011 under H0=50%) suggests a real
effect — the user's original "build-and-release backline" intuition
was correct, applied to the right base. Sum's continuous discharge
under-saturates its cells; throttling sum-mode firing to >60% MAX
lets each cell deliver maximum strength on contact instead of dribbling
pressure outward.

This is the inverse of exp 3's finding for `attn_release` /
`attn_slam` (build-release applied to attn lost 0/12 in zoo). Attn's
discharge schedule was already efficient; adding a gate hurt. Sum's
naive "always emit max outflows" wastes pressure; adding a gate
helps.

Running exp 11 with 50 games per matchup, both seat orderings, and a
`wave_frac` sweep (0.3/0.45/0.6/0.75/0.9) to confirm the effect size
and find the optimal threshold.

Replays:
- `solver_v2_lightning_sum+lightning_sum_wave_20260515T062838.flxr` — wave vs sum 3v3 (10 games)
- `solver_v2_lightning_sum_wave_20260515T062825.flxr` — all-wave R=20
- `solver_v2_lightning_sum_wave_20260515T062846.flxr` — all-wave R=25
- `solver_v2_bfs+lightning+lightning_attn+lightning_loop+lightning_sum+lightning_sum_wave_20260515T062849.flxr`
  — 6-way zoo, wave seat 0 wins at 2377

## Exp 11 — Wave 50-game confirmation (main result)

Larger-sample confirmation of the wave finding:

| matchup                       | A wins | B wins | stale | A share |
|-------------------------------|-------:|-------:|------:|--------:|
| wave[A=even] vs sum[B=odd]    | 20 | 24 | 6 | 40% ± 14pp |
| sum[A=even] vs wave[B=odd]    | 15 | 32 | 3 | 30% ± 13pp |

Pooled (100 games, 91 decisive): wave 52 wins, sum 39 wins,
9 stalemates → **wave 57% of decisive games (95% CI ≈ 47-67%)**.

**Wave's advantage over sum is real but modest** — about 14 percentage
points, not the 80-point gap suggested by the 10-game pilot. The
10-game 9-1 result was inflated by both variance and the strong
odd-seat advantage in the second matchup configuration.

There's a clear seat-position effect: across both matchups, odd
seats won 56, even seats 35. This is roughly 60/40 *regardless of
algorithm* in this seed. Future sweeps should rotate seat
positions to remove this confound (or run pairs of matchups like
this one and pool).

Wave is the first algorithmic-solver finding that the build-and-release
intuition produces a measurable advantage when applied to the right
base. The hand-waved explanation: sum's continuous "always emit max
outflows" lets pressure dribble away as friendly relays carry it past
the frontier without it accumulating into a meaningful attack pulse.
Wave's gate stops that — pressure stays in the cell until it can deliver
a decisive blow.

### Exp 11 — wave_frac sweep (50 games, wave-on-even only)

Tested 5 wave_frac values, all in the disadvantaged even-seat
configuration (see seat-bias note above):

| wave_frac | A wins | B wins | stale | share (raw) |
|----------:|-------:|-------:|------:|------------:|
| 0.30      | 26 | 19 | 5 | 52% |
| 0.45      | 21 | 25 | 4 | 42% |
| 0.60      | 25 | 22 | 3 | 50% |
| 0.75      | 21 | 24 | 5 | 42% |
| 0.90      | 16 | 32 | 2 | 32% |

Even-seat handicap is ~5-10pp downward; adding that back, the best
wave configs end up around 55-60%. The pattern is **non-monotone**,
but **higher wave_frac is clearly worse** (0.90 falls to 32% raw).
The "fire only when very full" intuition is wrong — a fully-charged
cell wastes the next regen tick(s) before it can be useful again,
and the gate's clear-when-charging behavior throws away outflows
that would have been good defenders.

The pragmatic recommendation: use `wave_frac` between 0.3 and 0.6
if you want wave's modest edge; tighter gates hurt.

Bottom-line on wave: the build-and-release intuition is approximately
right but small. The 9-1 result was variance. Wave is a defensible
choice as a default but not a dominant strategy — the real lesson is
that under big-bag rules at R=20 10% dead, **sum, bfs, max, and wave
are all within ~10 percentage points of each other**. Algorithm
choice matters less than positional luck.

---

## Exp 12 — Ultimate 6-way zoo + max_wave

Final tournament across all six leading designs, plus a max_wave
shakedown. R=20 10% dead, 12 games, 1 seat per solver:

| solver               | wins |
|----------------------|-----:|
| **lightning_sum_wave** | **4** |
| lightning_sum_long   | 3 |
| lightning_sum        | 1 |
| bfs                  | 1 |
| lightning (max)      | 1 |
| lightning_attn       | 0 |
| (stalemates)         | 2 |

**Wave consistently tops the chart.** sum_long (γ=0.94) is the next
best — its modest +γ adjustment is real, and combined with wave-style
gating, it would likely beat wave alone (untested). Attn is the
weakest design under big-bag, confirmed across multiple tournaments.

### max_wave vs max (10 games)

A speculative test: does the wave gate help max-mode too?

**max_wave 8, max 2.** 80% over 10 games (95% CI ≈ 49-94%). The
gate is even more impactful on max-mode than on sum-mode — max
fires only one outflow per cell, so without a gate, each cell's
single discharge is constantly leaving the cell undercharged. The
gate lets the cell pool pressure for a meaningful single shot. The
"lightning bolt" gets bigger.

Need more games to confirm the magnitude, but the direction is
clear: **wave-gating is a general improvement, not specific to
sum.** Future direction: try gating bfs-mode too.

### Wave self-play (symmetry check)

12 games all-wave at R=20: even seats 5, odd seats 5, 2 stalemates.
The wave gate doesn't introduce a position bias of its own — the
game's intrinsic seat-position asymmetry shows up but doesn't
favor a particular direction with wave.

Replays:
- `solver_v2_bfs+lightning+lightning_attn+lightning_sum+lightning_sum_long+lightning_sum_wave_20260515T065252.flxr`
  — R=20 ultimate 6-way (wave wins 4/12)
- `solver_v2_bfs+lightning+lightning_attn+lightning_sum+lightning_sum_long+lightning_sum_wave_20260515T065255.flxr`
  — R=25 ultimate 6-way (visual showpiece)
- `solver_v2_lightning+lightning_max_wave_20260515T065322.flxr`
  — max_wave vs max 3v3 (max_wave wins 8-2)
- `solver_v2_lightning_sum_wave_20260515T065411.flxr`
  — all-wave self-play (12 games, symmetric)

---

## Exp 13 — 50-game max_wave + wave_long combos

Six matchups at R=20 10% dead, 50 games each:

| matchup                       | A wins | B wins | stale | share |
|-------------------------------|-------:|-------:|------:|------:|
| max_wave[even] vs max[odd]    | 19 | 24 | 7 | 38% |
| max[even] vs max_wave[odd]    | 23 | 21 | 6 | 46% |
| max_wave[even] vs sum[odd]    | 13 | 31 | 6 | 26% |
| wave_long[even] vs wave[odd]  | **27** | 20 | 3 | **54%** |
| wave[even] vs wave_long[odd]  | 18 | **28** | 4 | 36% (B 64%) |
| max_wave[even] vs wave[odd]   | 13 | 29 | 8 | 26% |

Pooled:

- **max_wave vs max**: 40-47, max_wave 46% — *not better than max*.
  The exp 12 8-2 result was variance. Max gets a smaller benefit
  from the gate than sum does (or none at all).
- **max_wave vs sum**: 13/87 even-corrected ≈ 31%; sum dominates.
- **wave_long vs wave (100 games)**: 55-38 wins, 7 stalemates.
  wave_long wins 59% of decisive games (95% CI 49-69%) — modest
  but consistent.
- **max_wave vs wave**: 13/82 even-corrected ≈ 33%; wave (sum-aggregation
  with gate) clearly beats max_wave (max-aggregation with gate).

**Combined ranking** under big-bag R=20 10% dead:

> wave_long (γ=0.94 sum + 60% MAX gate)
> &nbsp;&nbsp;&nbsp;&nbsp;**> wave > sum ≈ max ≈ max_wave ≈ bfs > attn**

The headline solver of the night: `lightning_wave_long` (now
registered). γ=0.94 long-field + 60% MAX strength gate. A modest
but real ~10pp advantage over default lightning_sum.

Caveat: every claim in this section has 95% CI within ~12pp; the
true effect sizes between adjacent solvers are small. Tomorrow's
work could:

1. Run wave_long with several wave_frac values (we only tested 0.6).
2. Test at R=15 and R=25.
3. Use rotating seat positions instead of fixed alternating to
   wash out the odd-seat bias completely.

---

## Exp 14 — wave_long across board sizes (40 games per radius)

Final scaling check: does wave_long's modest edge over default sum
hold at smaller and larger boards? Pooled across both seat orderings:

| radius | wave_long wins | sum wins | stale | wave_long share (decisive) |
|-------:|---------------:|---------:|------:|---------------------------:|
| **R=15** | **23** | 16 | 1 | **59%** |
| **R=20** | **21** | 15 | 4 | **58%** |
| **R=25** | **20** | 17 | 3 | **54%** |

The advantage is **consistent across all three sizes** and roughly
the same magnitude (~54-59%). It does taper slightly at R=25, where
the bigger board lets default sum's continuous spread reach further
before wave_long's burst can deliver — but it's still on the right
side of 50%.

This is now a robust signal. **`lightning_wave_long` is the best
single solver for big-bag rules across the R=15-25 range tested.**

---

## Exp 15 — `lightning_pulse` (negative result: synchronized charge is fatal)

Added a structurally novel solver: `lightning_pulse`. Instead of
gating per cell on strength (like wave), it reads `state.tick` and
makes ALL owned cells charge for 100 ticks (clear outflows) and
then fire sum-mode for 100 ticks (period=200, duty=0.5). Whole-board
synchronized pulse.

Results were catastrophic:

| matchup                       | pulse wins | opp wins | stale |
|-------------------------------|-----------:|---------:|------:|
| pulse vs sum 3v3 (20 games)   | **0**      | 19       | 1     |
| pulse vs wave_long 3v3 (20)   | **0**      | 20       | 0     |
| 6-way zoo with pulse (1 game) | 0          | sum_wave 1 | — |

**Pulse loses every single decisive game.** The lesson:

Per-cell strength gating (wave) works because frontier cells stay
firing while interior cells charge. Synchronized board-wide gating
(pulse) loses because the opponent fires *continuously* and tears
through your territory during your 100-tick dark phase. By the time
pulse fires, sum has captured the cells that were going to fire.

In a continuous-action game, **you can never "go offline" — the
opponent doesn't.**

A future variant could:
- Try smaller duty cycles (e.g. only 20-tick dark phase).
- Stagger phases by cell-row instead of synchronizing globally (so
  half the board is always firing).
- Sync charge with damage absorption (charge only when not under
  attack — basically a higher-level wave).

But the underlying lesson — wave > pulse — is solid. See exp 16
where staggering was tested and turned out *worse*.

---

## Exp 16 — `lightning_pulse_stagger` (worse than plain pulse!)

Tested whether the failure of pulse was about the global charge
phase or about something more subtle by adding `lightning_pulse_stagger`:
even-indexed owned cells fire when global_fire=True, odd-indexed
cells fire when global_fire=False. Half the territory always firing.

| matchup                          | stagger wins | opp wins | stale |
|----------------------------------|-------------:|---------:|------:|
| pulse_stagger vs sum (20 games)  | **0**        | 19       | 1     |
| pulse_stagger vs **pulse** (20)  | **0**        | 20       | 0     |
| pulse_stagger vs wave_long (20)  | **0**        | 18       | 2     |

**pulse_stagger is the worst solver tested all night** — it loses
0-20 to plain pulse itself.

The diagnosis is illuminating. Pulse's failure was *not* primarily
about the global offline period. The deeper issue is that when half
your cells are clearing outflows, you're tearing apart the **relay
chain** that carries pressure from interior to frontier. The fire-phase
cells become isolated; they have only their own local strength to
push outward.

Plain pulse, in its fire phase, has every cell relaying together;
the gradient flows from interior all the way to the front line.
Staggered pulse breaks that chain mid-operation: cell A wants to
relay to cell B, but B is in clear-outflows mode and rejects the
inbound.

So the order of effectiveness is:

> wave (per-cell, locally coherent) > sum (always firing) > pulse
> (sync, intact relay during fire) > pulse_stagger (broken relay)

Wave wins because it preserves the relay chain by gating on strength
(weak interior cells charge, strong frontier cells fire). Pulse_stagger
breaks the relay chain by gating on cell-index, which has nothing to
do with the relay topology.

**Takeaway**: gating strategies must respect the field topology.
Index-parity is not a topological signal.

Replay: `solver_v2_lightning_pulse+lightning_pulse_stagger_20260515T084052.flxr`
— plain pulse winning 20-0 against staggered version.

---

## Exp 17 — `lightning_wave_keep_attack` (topology-aware gate)

Direct follow-up to exp 16: a gate that respects field topology. Even
below 60% MAX, frontier (attack) outflows stay set. Only relays (LOOP)
charge. Tested both with default γ=0.85 (`wave_keep_attack`) and with
γ=0.94 (`wave_keep_attack_long`), vs `lightning_wave_long`.

Pooled (40 games per cell, both seat orderings):

| matchup                                 | A wins | B wins | stale | A share |
|-----------------------------------------|-------:|-------:|------:|--------:|
| wave_keep_attack vs wave_long           | 16     | **22** | 2     | 42%     |
| **wave_keep_attack_long** vs wave_long  | **19** | 17     | 4     | **53%** |

**The keep-attack feature only helps when combined with long-field**:

- Default γ + keep_attack → 42% (worse than wave_long).
- γ=0.94 + keep_attack → 53% (marginally better than wave_long).

Both effects are within 95% CI (~16pp at 40 games), so neither is
strongly significant. But the qualitative pattern is interesting:
firing attack outflows early (before reaching 60% MAX) only pays off
when the field is reaching further (γ=0.94), because then those
weak early shots can still hit meaningful targets in the long-range
gradient.

Final ranking under big-bag R=20:

> wave_long ≈ wave_keep_attack_long > sum ≈ wave_keep_attack ≈ sum_wave > max ≈ max_wave ≈ bfs > attn > pulse > pulse_stagger

`lightning_wave_long` and `lightning_wave_keep_attack_long` are
within statistical noise; either is a reasonable choice for the
"best overnight solver" label. The simpler wave_long is preferred
unless larger-sample testing shows a clearer separation.

Replay: `solver_v2_lightning_wave_keep_attack_long+lightning_wave_long_20260515T084817.flxr`

---

## Exp 18 — wave_long across dead densities (R=20, 20 games each)

How does wave_long's edge change with obstacle density?

| dead % | wave_long wins | sum wins | stalemates | wave_long share (decisive) |
|-------:|---------------:|---------:|-----------:|---------------------------:|
| 5%     | 13             | 7        | 0          | 65% (20 games — see exp 19) |
| 10%    | (from exp 14)  | -        | -          | ~58%                       |
| 20%    | 2              | 4        | **14**     | 33% (tiny sample)          |

**The 5% dead result here didn't hold up at 100 games** — see exp 19
below. At 20% dead, the board is too dense — most games stalemate,
and among the few decisive games sum slightly edges out wave_long.

This refines exp 1's "10% dead is the sweet spot" finding: it's
also where wave_long has its cleanest measurable advantage. Below
that (5%), wave_long still wins. Above that (20%+), the
stalemate-dominated regime makes algorithm choice mostly irrelevant.

Replays (visual showcase):
- `solver_v2_lightning_wave_long_20260515T085136.flxr` — R=20, 5% dead all-wave_long
- `solver_v2_lightning_wave_long_20260515T085145.flxr` — R=20, 20% dead all-wave_long
- `solver_v2_lightning_sum+lightning_wave_long_20260515T085246.flxr` — 5% dead head-to-head
- `solver_v2_lightning_sum+lightning_wave_long_20260515T085525.flxr` — 20% dead head-to-head
- `solver_v2_lightning_sum+lightning_wave_long_20260515T085529.flxr` — R=25 sparse 3v3 (wave_long wins)

---

## Exp 19 — Definitive 100-game wave_long vs sum at 5% dead

Took exp 18's 13-7 (65%) result and re-ran with 50 games per seat
ordering (100 total) to settle it.

| matchup                            | wave_long | sum | stale | share (A=first listed) |
|------------------------------------|----------:|----:|------:|----------------------:|
| wave_long[even] vs sum[odd]        | 21        | 27  | 2     | 42% ± 14pp            |
| sum[even] vs wave_long[odd]        | (B) 25    | (A) 24 | 1  | sum 48% / wave_long 52% |

Pooled (97 decisive games): wave_long 46, sum 51.
**wave_long 47% (95% CI 37-57%).**

**The 5% dead 65% result didn't hold up.** The 20-game sample was
just too small. Pooling 100 games gives wave_long *slightly below
50%* — i.e. essentially tied with sum, possibly even slightly worse.

This refines the picture significantly:

| dead density | wave_long share vs sum (decisive) | sample |
|-------------:|-----------------------------------:|-------:|
| 5%           | 47%                                | 100    |
| 10%          | 58%                                | 40 (per radius) |
| 20%          | ~33%                               | 6 decisive    |

**wave_long's advantage is real but narrow** — peaks around 10% dead,
drops off in both directions. At 5% dead, sum's continuous spread
moves territory faster than wave_long's pulses can catch up. At 20%+
dead, stalemates dominate.

The right summary statement: **`lightning_wave_long` is the
best-tested solver for R=20 big-bag at ~10% dead specifically.**
Outside that density, it's no better than `lightning_sum`.

(But see exp 20 below — at 100 games the 10% dead claim ALSO
collapses. The wave_long story does not survive larger samples.)

---

## Exp 20 — Definitive 100-game wave_long vs sum at 10% dead

The supposedly strongest claim (wave_long > sum at 10% dead R=20)
hadn't been tested at 100 games. Doing it now:

| matchup                            | wave_long | sum | stale |
|------------------------------------|----------:|----:|------:|
| wave_long[even] vs sum[odd]        | 22        | 25  | 3     |
| sum[even] vs wave_long[odd]        | (B) 23    | (A) 25 | 2 |

Pooled across 100 games (95 decisive): **wave_long 45, sum 50,
stale 5 → wave_long 47% (95% CI 37-57%).**

**The wave_long advantage at 10% dead is also not real.** The 40-game
"58%" finding (exp 14, pooled across both seat orderings) and the
20-game "59%" finding (exp 11 with sum_wave, similar mechanism) were
all sample-size variance. With 100 games, wave_long is slightly
behind sum (47% vs 53%), entirely within 95% CI of 50%.

**The corrected overnight headline**: **No solver tested tonight
robustly beats `lightning_sum`**.

The most we can say: wave-style gating is *not bad* (within noise
of default sum), while plenty of variants (pulse, pulse_stagger,
attn) are significantly worse. The gating intuition isn't *wrong*
— it just doesn't measurably beat the simpler baseline.

Implications:

1. The build-and-release intuition is not validated at 100 games.
2. `lightning_sum` is the robust choice. All the new solvers are
   either tied or worse.
3. Variance-aware methodology: every 20-game claim deserves a
   100-game follow-up. Tonight several 20-game results showed
   65-90% win rates that collapsed back to 47-53% at 100 games.
4. To get definitive evidence of an algorithmic edge, future work
   needs ≥200-game samples per cell, ideally with seat rotation.

(That said, the *concepts* explored are still useful for the wiki:
wave gates work neutrally where pulse gates fail catastrophically;
PPO/attn underperform vs simple aggregation under big-bag; etc.)

---

## Exp 21 — Definitive attn vs sum (100 games)

The clearest single result of the night. Sanity check on one of the
"this clearly loses" claims:

| matchup                  | attn | sum | stale |
|--------------------------|-----:|----:|------:|
| attn[even] vs sum[odd]   | 4    | 44  | 2     |
| sum[even] vs attn[odd]   | (B) 2 | (A) 43 | 5  |

Pooled (93 decisive games): **sum 87, attn 6.** sum wins **93%**
of decisive games. 95% CI is ~88-98% — about as definitive as a
100-game sample gets.

**Attn is genuinely, catastrophically worse than sum** under big-bag
at R=20 10% dead. The structural prior (separate attack + loop
heads with α frontier-tilt mixing) is not just unhelpful — it
actively hurts. The cells idle or attack the wrong slots.

This is reassuring for the overnight narrative: not every claim was
variance. The "wave_long beats sum" claim turned out to be variance
(both at 47-50% over 100 games), but the "attn loses to sum" claim
is real (sum at 93%).

The corrected solver hierarchy (high to low) under big-bag R=20 10%:

> **`sum` ≥ {`bfs`, `max`, `max_wave`, `wave`, `wave_long`, `wave_keep_attack_long`}**
> &nbsp;&nbsp;&nbsp;&nbsp;**>> `attn` (93% loss to sum) >> `pulse` (100% loss) >> `pulse_stagger` (0-20 vs plain pulse)**

The top tier are all within ~10pp of each other. The bottom tier is
*demonstrably* worse by large margins.

---

## Exp 22 — sum vs sum self-play baseline (THE NOISE FLOOR)

**Note, 2026-12-26: this section reads luck as a cause.** 44 to 50 in 94
games is what two equal sides give (the 95% interval is ±10 points). Six
copies of `lightning_sum` on 4,060 boards split 50.1 to 49.9 (95% interval
48.5 to 51.8 for the even seats).
The advice that follows from it, matched pairs, is right for another
reason: the deal decides nine finished boards in ten.

The methodological capstone of the night. Ran sum vs sum, six identical
seats, 100 games at R=20 10% dead. Any seat-win difference here is
*pure* seat bias from the board sampler.

| seat | wins | % |
|-----:|-----:|--:|
| 0    | 10   | 10% |
| 1    | 16   | 16% |
| 2    | 19   | 19% |
| 3    | 18   | 18% |
| 4    | 15   | 15% |
| 5    | 16   | 16% |
| (stalemates) | 6 | |

**Even seats (0,2,4): 44/94 decisive = 47%.**
**Odd seats (1,3,5): 50/94 decisive = 53%.**

**This is the noise floor.** With completely identical solvers,
even-seat-vs-odd-seat win rate is 47% vs 53% — a 6-percentage-point
gap that *cannot* be eliminated by the algorithm.

Implications for the night's results:

- Exp 20's "wave_long 47%" vs sum at 10% dead = **statistically
  indistinguishable from identical-solver baseline**. The 6pp shortfall
  is exactly what seat bias predicts when wave_long happens to be
  evaluated more on disadvantaged seats.
- Exp 19's "wave_long 47%" at 5% dead = same situation.
- Exp 14's "wave_long 58%" across sizes = wave_long happened to land
  on favored odd seats more in those samples — explains the *upward*
  signal that vanished at 100 games.

To detect a real algorithmic effect over this baseline, an experiment
needs **either >6pp gap with rotated seat assignments, or matched
pairs (run each board with both A=variant/B=baseline AND swapped)**.

This single methodological experiment retroactively explains essentially
every "modest signal" in the night's earlier work as either noise or
seat-bias. The catastrophic losses (attn 7%, pulse 0%, pulse_stagger 0%)
remain real — those are way past 6pp from baseline. But the "wave is
slightly better" narrative was never measurable in our setup.

---

## Exp 23 — Matched-pair design (the *proper* wave_long vs sum test)

Applied the protocol from the "Protocol for future research" section.
50 boards, each played with BOTH seat orderings (wave_long-on-even AND
wave_long-on-odd, same starting state). Compare per-board outcomes.

Results (100 games total):

- **Raw**: wave_long 52, sum 40, stale 8. wave_long 57% of decisive.
- **Paired analysis on the 45 boards where both orderings were decisive**:
  - 6 boards: SAME winner regardless of seat → all 6 wave_long, 0 sum.
  - 39 boards: different winner per ordering → seat bias dominated.

**This is the cleanest signal of the night.** When seat bias didn't
decide the game, wave_long won 6/6. Under H0 of 50/50, the
probability of 6/0 is 1/64 ≈ 1.6% — significant.

The full picture: wave_long has a small but real advantage on a
*minority* of board configurations (~13% of boards in this sample).
On the majority (~87%), the game is so close that seat position
decides the outcome. But where strategy DOES matter, wave_long
consistently comes out ahead.

This reconciles the earlier confusion:

- Raw 100-game samples (exp 20) showed 47-50% because the 87% of
  noise-dominated boards drag the average down to the seat-bias floor.
- Matched-pair analysis recovers the signal hidden under the noise:
  wave_long is genuinely better on a small subset of boards.

**Corrected final ranking:**

> **`lightning_wave_long` mildly > `lightning_sum`** (paired 6/0 on
> coherent-decision boards), with both clustering near the noise
> floor on most boards.
> &nbsp;&nbsp;&nbsp;&nbsp;**>> `attn` (loses 93%) >> `pulse`, `pulse_stagger` (0% each)**

The wave_long story isn't dead — it's just that the effect is small
and only visible with proper matched-pair methodology.

**This experiment validates the protocol above** — without
matched pairs, we'd have continued seeing 47-50% noise. With matched
pairs, the signal jumps out. Future overnight research should default
to this design.

---

## Exp 24 — Matched-pair tests of bfs and max vs sum

If wave_long has a hidden signal vs sum, do bfs and max have hidden
signals too? Same protocol: 40 boards × 2 orderings each, paired
comparison.

### bfs vs sum

- Raw 80 games: bfs 35, sum 44, stale 1. bfs 44% (slightly below noise floor).
- **Paired analysis on 39 fully-decisive boards**:
  - same winner both orderings: bfs 1, sum 6.
  - seat-bias-decided: 32.
  - **sum wins 6/7 = 86% of board-coherent decisions** (p ≈ 0.06).

bfs is meaningfully *worse* than sum when strategy decides.

### max vs sum

- Raw 80 games: max 27, sum 47, stale 6. max 36% — visibly below noise floor.
- **Paired analysis on 35 fully-decisive boards**:
  - same winner both orderings: max 0, sum 9.
  - seat-bias-decided: 26.
  - **sum wins 9/9 = 100% of board-coherent decisions** (p ≈ 0.002).

max is meaningfully *worse* than sum, more so than bfs.

### Combined ranking (matched-pair signals)

Pairwise relationships from matched-pair experiments:

| matchup           | coherent boards | better wins | p-value |
|-------------------|---------------:|-------------|--------:|
| wave_long vs sum  | 6              | wave_long 6/6 (100%) | 0.016 |
| sum vs bfs        | 7              | sum 6/7 (86%) | 0.06 |
| sum vs max        | 9              | sum 9/9 (100%) | 0.002 |

**The actual ranking is NOT a tied cluster.** It's:

> **`lightning_wave_long` > `lightning_sum` > `lightning_bfs` ≈ `lightning` (max) >> `lightning_attn` >> `lightning_pulse` ≈ `lightning_pulse_stagger`**

Each adjacent pair has a real, measurable advantage that was hidden
by the 6pp seat bias noise in raw 100-game samples. The picture
becomes clean only with paired analysis on board-coherent decisions.

**This is the corrected overnight headline ranking.** Earlier sections
calling these "tied" were wrong — they were measuring the noise
floor, not the signal.

---

## Exp 25 — Decomposing wave_long (the build-and-release intuition WAS a red herring)

wave_long = sum + wave gate (60% MAX) + γ=0.94 long-field. Which
component does the work? Matched-pair tests of each component alone:

| solver vs sum | board-coherent decisions | better wins | implication |
|---|--:|---|---|
| sum_wave (gate only, γ=0.85) | **0** (out of 39 decisive) | — | **gate does NOTHING strategic** |
| sum_long (γ=0.94 only, no gate) | 6 (out of 34) | sum_long 5/6 (83%) | **field-range is the active ingredient** |
| wave_long (gate + γ=0.94) (exp 23) | 6 (out of 45) | wave_long 6/6 (100%) | combination is marginal upgrade |

**Decomposition story:**

1. **The wave gate alone is strategically neutral.** sum_wave vs sum
   produced ZERO board-coherent decisions — every decisive board
   had different winners depending on seat ordering. The gate
   doesn't change who wins, just shuffles outcomes within the seat
   bias.
2. **γ=0.94 alone reproduces most of wave_long's advantage.**
   5/6 coherent vs sum is the same ballpark as wave_long's 6/6.
   The longer-range field is what wins games.
3. **The combination adds a small marginal improvement** (5/6 → 6/6),
   but it's tiny relative to the long-field effect.

**Implication**: the simpler `lightning_sum_long` is essentially
as good as `lightning_wave_long`. The build-and-release framing
that motivated the wave gate was a *red herring* — the actual
mechanism doing work is the field's discount factor, not the
firing schedule.

This reframes everything earlier in this research log that talked
about "pressure accumulating before release." Pressure accumulation
isn't what mattered. What mattered was that γ=0.94 lets each cell's
"see further" — which lets the gradient flow toward distant
strategic targets that γ=0.85 was undervaluing.

**Updated solver hierarchy (final):**

> **`lightning_sum_long` ≈ `lightning_wave_long` > `lightning_sum` > `lightning_bfs` ≈ `lightning` (max) >> `lightning_attn` >> `lightning_pulse` ≈ `lightning_pulse_stagger`**

The simpler `sum_long` is preferred for clarity since the gate
contributes nothing measurable on its own.

---

## Exp 26 — γ sweep with matched pairs (final tuning)

Now that we know γ matters and we have a proper methodology, sweep
γ ∈ {0.92, 0.96, 0.98} vs the current candidate γ=0.94.

| matchup           | board-coherent | result | stalemates |
|-------------------|---:|--------|---:|
| γ=0.92 vs γ=0.94  | 1  | 0/1 (γ=0.94 took it) | 10 |
| γ=0.96 vs γ=0.94  | 2  | 1/1 split | 15 |
| γ=0.98 vs γ=0.94  | 2  | 1/1 split | 7 |

**γ=0.94 sits on a broad plateau.** Neighboring values (0.92, 0.96,
0.98) are indistinguishable from it. Most board pairs at this γ
spacing produce only 1-2 coherent decisions out of 40 boards —
the changes are too small to break the seat-bias barrier.

Compare with exp 25's γ=0.94 vs γ=0.85 (default): 5/6 coherent
in favor of γ=0.94. So the big jump is from 0.85 to ~0.92+; within
the plateau (0.92-0.98) refinement doesn't help.

Observation: higher γ produces more stalemates (15 at γ=0.96,
trending up). This is intuitive — longer-range field means cells
attack distant targets and don't always finish nearby threats.
The default γ=0.94 is a reasonable balance between expanding reach
and avoiding stalemate-prone behavior.

**Final tuning recommendation: γ ∈ [0.92, 0.96] are all good. γ=0.94
is the safe middle.**

This closes out the γ exploration. The wave gate adds nothing on
top of `sum + γ=0.94`. Going much higher than γ=0.96 risks stalemate
rate increases.

---

## Exp 27 — Does γ=0.94 generalize to max-mode? (NO — opposite effect)

If γ=0.94 is the universal "longer field is better" mechanism, it
should help all aggregators. Matched-pair test on max-mode:

| matchup                    | board-coherent | result |
|----------------------------|---:|--------|
| max(γ=0.94) vs max(γ=0.85) | 7  | max(0.85) wins 7/0 (γ=0.94 LOSES) |
| max(γ=0.94) vs sum(γ=0.94) | 16 | sum wins 16/0 (sum dominates by far) |

**γ=0.94 actively hurts max-mode.** 0/7 wins for max(γ=0.94) means
the longer field consistently makes max worse on board-coherent
decisions. p ≈ 0.008.

And the second matchup is the cleanest signal of the whole night:
**sum(γ=0.94) wins 16/16 board-coherent decisions against
max(γ=0.94)** — p ≈ 1/65536 ≈ 0.000015.

**Why does γ=0.94 hurt max but help sum?**

- Sum-mode aggregates discounted contributions from ALL enemies.
  Higher γ adds richer information to the potential field.
- Max-mode is dominated by the single strongest enemy term. Higher γ
  doesn't add signal (only one term used) but DOES add distracting
  noise from less-relevant distant enemies pretending to matter.

**The aggregator type matters more than γ tuning.** sum's integration
benefits from longer reach; max's selection doesn't, and arguably
suffers from it.

This is the cleanest mechanistic finding of the night. It explains
WHY sum dominates max under big-bag rules: not because of aggregator
differences in isolation, but because the field-discount-factor sweet
spot lives in a regime that ONLY sum can exploit. Max is stuck at
γ=0.85 (or lower) regardless.

**Final final ranking (with γ tuning):**

> **`lightning_sum(γ=0.94)`** ≈ **`lightning_wave_long`** > `lightning_sum(γ=0.85, default)` > `lightning_bfs` > `lightning(max, default γ=0.85)` >> `lightning(max, γ=0.94)` >> `lightning_attn` >> `lightning_pulse` ≈ `lightning_pulse_stagger`

---

## Replays from exp 15 (pulse showcase, the visual is striking even though it loses)
- `solver_v2_lightning_pulse_20260515T074602.flxr` — all-pulse R=20
- `solver_v2_lightning_pulse_20260515T074608.flxr` — all-pulse R=25
- `solver_v2_lightning_pulse+lightning_sum_20260515T074657.flxr` — pulse vs sum (pulse loses 0-19)
- `solver_v2_lightning_pulse+lightning_wave_long_20260515T074741.flxr` — pulse vs wave_long (0-20)
- `solver_v2_bfs+lightning_attn+lightning_pulse+lightning_sum+lightning_sum_wave+lightning_wave_long_20260515T074743.flxr` — final zoo with all 6 wave-family solvers

