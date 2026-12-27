"""Reproduce the matched edge_vote trial, counting multi-survivor games as timeouts."""
from collections import Counter

from scripts.eval_solvers import run_pair


def outcome(result, half):
    cells = result[f"{half}_cells"]
    survivors = sum(count > 0 for count in cells)
    if survivors > 1:
        assert result[f"{half}_ticks"] == 3000
        return "T"
    assert survivors == 1
    return "W" if result[f"{half}_winner_solver"] == "edge_vote" else "L"


def main():
    total = Counter()
    for radius in (7, 12, 20):
        dead = round(.22 * (1 + 3 * radius * (radius + 1)))
        pairs = Counter()
        for seed in range(17500, 17520):
            result = run_pair(
                "edge_vote", "evolve_r1_ms", radius, 6, dead, 5, 3000,
                seed, "retry", 1.0, False, 100,
            )
            pairs[outcome(result, "g1") + outcome(result, "g2")] += 1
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
