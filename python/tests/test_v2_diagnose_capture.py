from collections import Counter
from copy import deepcopy

import numpy as np

from flux_v2.state import OPPOSITE_SLOT
from scripts.diagnose_capture import observe, run
from scripts.run_v2_solver import _build_initial_state


def test_only_new_enemy_edges_and_arrival_transitions_count():
    before, _ = _build_initial_state(7, 6, 37, np.random.default_rng(306))
    target = np.flatnonzero((before.neighbors >= 0).all(axis=1))[0]
    source, ally, donor = before.neighbors[target, :3]
    slot = OPPOSITE_SLOT[0]
    before.owner[:] = 1
    before.owner[[source, ally]] = 0
    before.outflow[ally, OPPOSITE_SLOT[1]] = True
    opened = deepcopy(before)
    opened.outflow[source, slot] = True
    sent = deepcopy(opened)
    arrived = deepcopy(sent)
    yes = np.ones_like(before.outflow, dtype=bool)

    def score():
        counts = {"solo": Counter(), "joint": Counter()}
        observe(counts, before, opened, sent, arrived, {"solo": ~yes, "joint": yes})
        return counts

    sent.edge_pressure[donor, OPPOSITE_SLOT[2]] = 10
    assert score()["joint"] == Counter({"FP": 1, ("FP", "defender support"): 1})
    assert score()["solo"] == Counter(TN=1)
    arrived.owner[target] = 0
    sent.edge_pressure[ally, OPPOSITE_SLOT[1]] = 20
    assert score()["solo"] == Counter({"FN": 1, ("FN", "allied inflow"): 1})
    assert score()["joint"] == Counter(TP=1)
    sent.owner[target] = 0
    assert score()["joint"]["FP", "target changed before arrival"] == 1


def test_matched_replay():
    counts = run(7, 313000, 50)
    assert counts == run(7, 313000, 50)
    solo, joint = counts["rank_capture"], counts["rank_coordinated"]
    for forecast in counts.values():
        assert forecast["TP"] + forecast["FN"] == solo["TP"] + solo["FN"]
    assert solo["decisions"] == joint["decisions"] > 0
    assert solo["TP"] + solo["FN"] == joint["TP"] + joint["FN"]
