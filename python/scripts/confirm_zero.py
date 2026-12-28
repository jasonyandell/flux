"""Frozen zero-pressure comparison against evolve_r1_rank."""
from collections import Counter
from math import comb
from multiprocessing import get_context

import numpy as np

from scripts.match_capture import match


def boards():
    used = set(range(32000, 32032))
    for radius in (7, 12, 20):
        rng = np.random.default_rng(20260613 + 777_777 + radius * 101)
        used.update(rng.integers(0, 2**31 - 1, size=200))
        used.update(range(306000 + radius * 1000, 306004 + radius * 1000))
    assert len(used) == 644
    for radius in (7, 12, 20):
        seeds = range(3540000 + radius * 1000, 3540200 + radius * 1000)
        assert used.isdisjoint(seeds)
        used.update(seeds)
        yield radius, [(0., radius, seed, "rank_press") for seed in seeds]


def main():
    total = Counter()
    with get_context("spawn").Pool(8) as pool:
        for radius, jobs in boards():
            pairs = Counter(pool.imap_unordered(match, jobs))
            assert pairs.total() == 200
            total.update(pairs)
            print(radius, pairs, flush=True)
    games = Counter(side for pair in total.elements() for side in pair)
    assert games.total() == 1200
    wins, losses = total["WW"], total["LL"]
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    print(games, total, "two-sided p", min(1., 2 * tail / 2**n))


if __name__ == "__main__":
    main()
