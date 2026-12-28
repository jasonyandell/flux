"""Tune on fixed small boards, or evaluate one frozen coefficient."""
import argparse
from collections import Counter
from functools import partial
from multiprocessing import get_context

import numpy as np

from flux_v2.ring1 import field_policy_actions, _IDX
from scripts.ablate_r1 import EVOLVED
from scripts.evolve_champion import _get_board, _play
from scripts.run_v2_solver import _solver_instance

PARENT = "evolve_r1_rank"
VECTOR = list(EVOLVED[PARENT]["genome"].values())


def match(job):
    weight, radius, seed, bonus = job
    cfg = dict(radius=radius, num_players=6, num_dead_cells=round(.22 * (1 + 3 * radius * (radius + 1))),
               connect_mode="retry", ai_period_ticks=5, edge_alpha=1., max_ticks=3000)
    board = _get_board(seed, cfg)
    vector = VECTOR.copy()
    options = {bonus: weight}
    if bonus == "rank_press":
        vector[_IDX[bonus]] = weight
        options = {}
    candidate = partial(field_policy_actions, vector=vector, **options)
    pair = ""
    for half in range(2):
        score = _play(board, candidate, _solver_instance(PARENT), set(range(half, 6, 2)),
                      cfg, [seed, half])[0]
        pair += {1: "W", 0: "L", .5: "T"}[score]
    return pair


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--clear-first", action="store_true")
    mode.add_argument("--screen-press", action="store_true")
    mode.add_argument("--press", type=float)
    mode.add_argument("--clear-if-multi", action="store_true")
    mode.add_argument("--coordinated", action="store_true")
    parser.add_argument("--confirm", type=float)
    args = parser.parse_args()
    holdout = args.clear_first or args.clear_if_multi or args.press is not None
    if args.screen_press:
        bonus = "rank_press"
        trials = [(w, 7, 32000, 32) for w in (0., .25, .50)]
    elif holdout:
        bonus = "clear_if_multi" if args.clear_if_multi else "clear_first"
        weight = True
        if args.press is not None:
            bonus = "rank_press"
            weight = args.press
        trials = [(weight, r, 20260613, 200) for r in (7, 12, 20)]
    else:
        bonus = "rank_coordinated" if args.coordinated else "rank_capture"
        base = 293 if args.coordinated else 276
        trials = [(w, 7, base * 100, 32) for w in (.05, .25, 1.)] if args.confirm is None else [
            (args.confirm, r, base * 1000 + 1000 * r, 200) for r in (7, 12, 20)]
    with get_context("spawn").Pool(8) as pool:
        for w, radius, start, count in trials:
            seeds = range(start, start + count)
            if holdout:
                rng = np.random.default_rng(start + 777_777 + radius * 101)
                seeds = rng.integers(0, 2**31 - 1, size=count)
            jobs = [(w, radius, int(s), bonus) for s in seeds]
            pairs = Counter(pool.imap_unordered(match, jobs))
            games = Counter()
            for pair, n in pairs.items():
                for side in pair:
                    games[side] += n
            print(w, radius, start, dict(games), dict(pairs), flush=True)


if __name__ == "__main__":
    main()
