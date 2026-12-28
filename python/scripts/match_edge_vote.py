"""Reproduce the matched edge_vote trial, counting multi-survivor games as timeouts."""
from collections import Counter
import argparse
import json
from pathlib import Path

import numpy as np
from flux_v2.ring1 import field_policy_actions
from scripts.run_v2_solver import SOLVERS

from scripts.eval_solvers import run_pair


def outcome(result, half, candidate):
    cells = result[f"{half}_cells"]
    survivors = sum(count > 0 for count in cells)
    if survivors > 1:
        assert result[f"{half}_ticks"] == 3000
        return "T"
    assert survivors == 1
    return "W" if result[f"{half}_winner_solver"] == candidate else "L"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--approach", type=float, help="Ring 1 bonus per other friendly neighbor")
    weight = parser.parse_args().approach
    candidate = "edge_vote"
    if weight is not None:
        candidate = "r1_approach"
        players = json.loads((Path(__file__).resolve().parents[1] / "flux_v2/evolved.json").read_text())
        vector = np.array(list(players["evolve_r1_ms"]["genome"].values()))

        def challenger(state, seat, rng=None):
            return field_policy_actions(state, seat, rng, vector, rank_approach=weight)

        SOLVERS[candidate] = challenger
    total = Counter()
    for radius in (7, 12, 20):
        dead = round(.22 * (1 + 3 * radius * (radius + 1)))
        pairs = Counter()
        for seed in range(17500, 17520):
            result = run_pair(
                candidate, "evolve_r1_ms", radius, 6, dead, 5, 3000,
                seed, "retry", 1.0, False, 100,
            )
            pairs[outcome(result, "g1", candidate) + outcome(result, "g2", candidate)] += 1
        games = Counter()
        for pair, count in pairs.items():
            for side in pair:
                games[side] += count
        assert pairs.total() == 20 and games.total() == 40
        print(radius, dict(games), dict(pairs), flush=True)
        total.update(games)
    assert total.total() == 120
    print("Total", dict(total))


if __name__ == "__main__":
    main()
