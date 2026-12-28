"""Audit new enemy edges on one shared Ring 1 self-play trajectory."""
import argparse
from collections import Counter
from copy import deepcopy

import numpy as np

from flux_v2 import ACTION_NOOP, apply_actions, tick
from flux_v2.ring1 import _IDX, _captures, _coordinated_pressure, _solo_pressure, field_policy_actions
from flux_v2.state import OPPOSITE_SLOT
from scripts.evolve_champion import _get_board
from scripts.match_capture import VECTOR

BONUSES = {"rank_capture": .05, "rank_coordinated": .25}


def cause(before, sent, source, slot, seat, predicted):
    """First observed discrepancy, in temporal order."""
    target = before.neighbors[source, slot]
    if sent.owner[target] != before.owner[target]:
        return "target changed before arrival"
    if sent.owner[source] != seat:
        return "source lost"
    if sent.outflow[source].sum() != 1:
        return "multiple slots"
    neighbors = sent.neighbors[target]
    seats = sent.owner[neighbors]
    incoming = sent.edge_pressure[neighbors, OPPOSITE_SLOT]
    active = (neighbors >= 0) & (incoming > 0)
    if predicted and np.any(active & (seats == sent.owner[target])):
        return "defender support"
    if np.any(active & (seats >= 0) & (seats != seat) & (seats != sent.owner[target])):
        return "third party"
    if np.any(active & (seats == seat) & (neighbors != source)):
        return "allied inflow"
    return "other"


def observe(counts, before, opened, sent, arrived, forecasts):
    sources, slots = np.where(opened.outflow & ~before.outflow)
    for source, slot in zip(sources, slots):
        target = before.neighbors[source, slot]
        seat = before.owner[source]
        if before.owner[target] < 0 or before.owner[target] == seat:
            continue
        actual = sent.owner[target] != seat and arrived.owner[target] == seat
        for name, forecast in forecasts.items():
            counts[name]["multi"] += int(sent.outflow[source].sum() > 1)
            predicted = forecast[source, slot]
            label = ("T" if predicted == actual else "F") + ("P" if predicted else "N")
            counts[name][label] += 1
            if predicted != actual:
                counts[name][label, cause(before, sent, source, slot, seat, predicted)] += 1


def run(radius, seed, limit=3000, clear_first=False, clear_if_multi=False, press=None):
    vector = VECTOR.copy()
    if press is not None:
        vector[_IDX["rank_press"]] = press
    cfg = dict(radius=radius, num_players=6, connect_mode="retry",
               num_dead_cells=round(.22 * (1 + 3 * radius * (radius + 1))))
    state = _get_board(seed, cfg)
    rng = np.random.default_rng([seed, 0])
    counts = {name: Counter() for name in (*BONUSES, "split_solo", "split_allied")}
    while state.tick < limit:
        t = state.tick + 1
        if t % 5:
            state = tick(state, edge_alpha=1.)
        else:
            actions = np.full(state.N, ACTION_NOOP, dtype=np.int32)
            forecasts = {name: np.zeros_like(state.outflow, dtype=bool) for name in BONUSES}
            for seat in range(6):
                mine = state.owner == seat
                if not mine.any():
                    continue
                trials = {name: field_policy_actions(state, seat, deepcopy(rng), vector, clear_first=clear_first, clear_if_multi=clear_if_multi, **{name: weight})
                          for name, weight in BONUSES.items()}
                actions[mine] = field_policy_actions(state, seat, rng, vector, clear_first=clear_first, clear_if_multi=clear_if_multi)[mine]
                strength = state.strength[state.neighbors[mine]]
                forecasts["rank_capture"][mine] = _captures(_solo_pressure(state, seat)[mine, None], strength)
                forecasts["rank_coordinated"][mine] = _captures(_coordinated_pressure(state, seat)[mine], strength)
                for name, trial in trials.items():
                    counts[name]["decisions"] += int(mine.sum())
                    counts[name]["flips"] += int(np.count_nonzero(trial[mine] != actions[mine]))
            opened = apply_actions(state, actions)
            # Keep other allied edges at their pre-action pressure.
            split = np.zeros_like(state.edge_pressure)
            support = np.zeros_like(split)
            for seat in range(6):
                mine = state.owner == seat
                split[mine] = _solo_pressure(state, seat, opened.outflow)[mine, None]
                support[mine] = (_coordinated_pressure(state, seat)[mine]
                                 - _solo_pressure(state, seat)[mine, None])
            strength = state.strength[state.neighbors]
            forecasts["split_solo"] = _captures(split, strength)
            forecasts["split_allied"] = _captures(support + split, strength)
            sent = tick(opened, edge_alpha=1.)
            arrived = tick(sent, edge_alpha=1.)
            observe(counts, state, opened, sent, arrived, forecasts)
            state = arrived
        if np.unique(state.owner[state.owner >= 0]).size <= 1:
            break
    return counts


def rate(n, total):
    return f"{n / total:.3%}" if total else "n/a"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boards", type=int, default=4)
    parser.add_argument("--clear-first", action="store_true")
    parser.add_argument("--clear-if-multi", action="store_true")
    parser.add_argument("--press", type=float)
    args = parser.parse_args()
    for radius in (7, 12, 20):
        totals = {name: Counter() for name in (*BONUSES, "split_solo", "split_allied")}
        for seed in range(306000 + radius * 1000, 306000 + radius * 1000 + args.boards):
            for name, counts in run(radius, seed, clear_first=args.clear_first, clear_if_multi=args.clear_if_multi, press=args.press).items():
                totals[name].update(counts)
        for name, c in totals.items():
            print(radius, name, dict(c), "precision", rate(c["TP"], c["TP"] + c["FP"]),
                  "recall", rate(c["TP"], c["TP"] + c["FN"]),
                  "flips", rate(c["flips"], c["decisions"]), flush=True)
