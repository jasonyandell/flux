"""Which of evolve_r1_ms's changes to evolve_r0 win boards?

An arm is a hybrid of the two genomes, played against the endpoint it is one
step from. `r0+rank` is evolve_r0 with evolve_r1_ms's ranking group, against
evolve_r0. `r1-rank` is evolve_r1_ms with evolve_r0's ranking group, against
evolve_r1_ms. A gene name works in place of a group, and `r1` is evolve_r1_ms
itself against evolve_r0. Every seed is one board played from both seat groups.

    python -m scripts.ablate_r1 play r0+rank 7 0 200 --out DIR
    python -m scripts.ablate_r1 table DIR

`play` appends one line per board and skips the boards already there.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from flux_v2.ring1 import GENOME_NAMES, from_ring0, make_field_solver
from scripts.eval_solvers import run_pair
from scripts.match_edge_vote import outcome
from scripts.run_v2_solver import SOLVERS

GROUPS = {
    "base": ("gamma", "w_weak", "w_expand", "w_defense", "fanout_eps", "thr_base"),
    "gate": ("atk_bias", "atk_pot", "atk_weak"),
    "rank": ("rank_tier", "rank_pot_attack", "rank_pot_relay", "rank_press",
             "rank_weak", "thr_frontier"),
}
FIRST_SEED = 24100
EVOLVED = json.loads(
    (Path(__file__).resolve().parents[1] / "flux_v2" / "evolved.json").read_text())
R0 = from_ring0(EVOLVED["evolve_r0"]["genome"])
R1 = np.array([EVOLVED["evolve_r1_ms"]["genome"][name] for name in GENOME_NAMES])


def hybrid(start: np.ndarray, donor: np.ndarray, parts) -> np.ndarray:
    """`start`, with the genes of `parts` (groups or gene names) from `donor`."""
    vector = start.copy()
    for part in parts:
        for gene in GROUPS.get(part, (part,)):
            i = GENOME_NAMES.index(gene)
            vector[i] = donor[i]
    return vector


def parse_arm(arm: str) -> tuple[np.ndarray, str]:
    """(genome, opponent) for an arm name."""
    if arm == "r1":
        return R1.copy(), "evolve_r0"
    side, sign, parts = arm[:2], arm[2:3], arm[3:].split(",")
    if side + sign == "r0+":
        return hybrid(R0, R1, parts), "evolve_r0"
    if side + sign == "r1-":
        return hybrid(R1, R0, parts), "evolve_r1_ms"
    raise ValueError(f"unknown arm {arm!r}")


def play(arm: str, radius: int, start: int, stop: int, out: Path) -> None:
    vector, opponent = parse_arm(arm)
    SOLVERS[arm] = make_field_solver(vector)
    dead = round(.22 * (1 + 3 * radius * (radius + 1)))
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{arm}_{radius}_{start}.jsonl"
    done = {json.loads(line)["seed"] for line in path.read_text().splitlines()} \
        if path.exists() else set()
    with path.open("a") as f:
        for seed in range(FIRST_SEED + start, FIRST_SEED + stop):
            if seed in done:
                continue
            r = run_pair(arm, opponent, radius, 6, dead, 5, 3000, seed,
                         "retry", 1.0, False, 100)
            pair = outcome(r, "g1", arm) + outcome(r, "g2", arm)
            f.write(json.dumps({"arm": arm, "opponent": opponent, "radius": radius,
                                "seed": seed, "pair": pair}) + "\n")
            f.flush()


def sign_test(a: int, b: int) -> float:
    n = a + b
    return min(1.0, 2 * sum(comb(n, k) for k in range(max(a, b), n + 1)) / 2 ** n)


def table(out: Path) -> None:
    boards = {}
    for path in out.glob("*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            boards[row["arm"], row["radius"], row["seed"]] = row
    counts: dict[tuple, Counter] = {}
    for (arm, radius, _), row in boards.items():
        for key in ((arm, row["opponent"], radius), (arm, row["opponent"], "All")):
            counts.setdefault(key, Counter())[row["pair"]] += 1
    print("| Arm | Opponent | Radius | Boards | Wins / losses / timeouts "
          "| Sweeps for–against | Split | Unresolved | Sign test p |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for (arm, opponent, radius), c in sorted(counts.items(), key=lambda x: (
            x[0][0], x[0][2] == "All", x[0][2] if x[0][2] != "All" else 0)):
        games = Counter("".join(c.elements()))
        unresolved = sum(n for pair, n in c.items() if "T" in pair)
        print(f"| `{arm}` | `{opponent}` | {radius} | {c.total()} "
              f"| {games['W']} / {games['L']} / {games['T']} | {c['WW']}–{c['LL']} "
              f"| {c['WL'] + c['LW']} | {unresolved} | {sign_test(c['WW'], c['LL']):.2g} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play")
    p.add_argument("arm")
    p.add_argument("radius", type=int)
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    p.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("table")
    t.add_argument("out", type=Path)
    args = ap.parse_args()
    if args.command == "play":
        play(args.arm, args.radius, args.start, args.stop, args.out)
    else:
        table(args.out)


if __name__ == "__main__":
    main()
