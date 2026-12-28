"""Tune on fixed small boards, or evaluate one frozen coefficient."""
import argparse
from collections import Counter
from functools import partial
from multiprocessing import get_context

from flux_v2.ring1 import field_policy_actions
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
    candidate = partial(field_policy_actions, vector=VECTOR, **{bonus: weight})
    pair = ""
    for half in range(2):
        score = _play(board, candidate, _solver_instance(PARENT), set(range(half, 6, 2)),
                      cfg, [seed, half])[0]
        pair += {1: "W", 0: "L", .5: "T"}[score]
    return pair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", type=float)
    parser.add_argument("--coordinated", action="store_true")
    args = parser.parse_args()
    weight = args.confirm
    bonus = "rank_coordinated" if args.coordinated else "rank_capture"
    base = 293 if args.coordinated else 276
    trials = [(w, 7, base * 100, 32) for w in (.05, .25, 1.)] if weight is None else [
        (weight, r, base * 1000 + 1000 * r, 200) for r in (7, 12, 20)]
    with get_context("spawn").Pool(8) as pool:
        for w, radius, start, count in trials:
            pairs = Counter(pool.imap_unordered(match, [(w, radius, s, bonus) for s in range(start, start + count)]))
            games = Counter()
            for pair, n in pairs.items():
                for side in pair:
                    games[side] += n
            print(w, radius, start, dict(games), dict(pairs), flush=True)


if __name__ == "__main__":
    main()
