"""Hand tally on a triangle with one additional enemy leaf."""
import numpy as np

from flux_v2.edge_vote import _vote
from flux_v2.state import ACTION_CLEAR_BASE, ACTION_NOOP, ACTION_SET_BASE, DEAD, K


def test_adjacent_vote_and_tie_break():
    owner = np.array([0, 1, 1, 0, DEAD], dtype=np.int32)
    neighbors = np.full((5, K), -1, dtype=np.int32)
    neighbors[0, :4] = [1, 2, 3, 4]
    neighbors[1, 3] = 0
    neighbors[2, [4, 0]] = [0, 3]
    neighbors[3, [5, 3]] = [0, 2]
    field = np.array([.5, .5, .4375, .25, 10], dtype=np.float32)
    opened = np.zeros_like(neighbors, dtype=bool)

    def vote():
        return _vote(owner, neighbors, opened, field, 0)

    # 0→1 gets 1.5, 0→2 gets 1 + 7/16 + 1/8 from 3.
    assert vote().tolist() == [ACTION_SET_BASE + 1, ACTION_NOOP, ACTION_NOOP,
                               ACTION_SET_BASE + 3, ACTION_NOOP]
    opened[0, 1] = True
    assert vote()[0] == ACTION_NOOP
    field[2] = .375  # tie at 1.5, clear slot 1 before opening slot 0
    assert vote()[0] == ACTION_CLEAR_BASE + 1
    opened[0, 1] = False
    assert vote()[0] == ACTION_SET_BASE


def test_ring1_other_approach_breaks_tie():
    from flux_v2.ring1 import GENOME_NAMES, champion_vector, field_policy_actions
    from scripts.run_v2_solver import _build_initial_state

    state, _ = _build_initial_state(3, 2, 0, np.random.default_rng(17))
    state.owner[:] = DEAD
    state.owner[:4] = [0, 1, 1, 0]
    state.neighbors[:] = -1
    state.neighbors[0, :2] = [1, 2]
    state.neighbors[1, 3] = 0
    state.neighbors[2, [4, 0]] = [0, 3]
    state.neighbors[3, 3] = 2
    state.outflow[:] = 0
    vector = champion_vector()
    for i, name in enumerate(GENOME_NAMES):
        if name.startswith("rank_"):
            vector[i] = 0
    assert field_policy_actions(state, 0, vector=vector)[0] == ACTION_SET_BASE
    assert field_policy_actions(state, 0, vector=vector, rank_approach=.125)[0] == ACTION_SET_BASE + 1
