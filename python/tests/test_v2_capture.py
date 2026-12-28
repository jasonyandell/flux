"""One-slot attack under snap pressure."""
import numpy as np

from flux_v2.ring1 import _captures, _solo_pressure, field_policy_actions
from flux_v2.state import MAX_EDGE, MAX_STRENGTH, OPPOSITE_SLOT
from scripts.match_capture import PARENT, VECTOR
from scripts.run_v2_solver import SOLVERS, _build_initial_state


def test_capture_requires_surplus_after_capped_regen():
    np.testing.assert_array_equal(
        _captures(np.array([14, 15, 16, 1000]), np.array([10, 10, 10, 999])),
        [False, False, True, False],
    )


def test_overflow_and_zero_weight():
    state, _ = _build_initial_state(7, 6, 37, np.random.default_rng(276))
    for seat in range(6):
        expected = SOLVERS[PARENT](state, seat, np.random.default_rng(1))
        actual = field_policy_actions(state, seat, np.random.default_rng(1), VECTOR, rank_capture=0)
        np.testing.assert_array_equal(actual, expected)

    c = np.flatnonzero((state.neighbors >= 0).all(axis=1))[0]
    a, b, enemy = state.neighbors[c, :3]
    state.owner[:] = 1
    state.owner[[a, b, c]] = 0
    state.strength[c] = MAX_STRENGTH - 10
    state.edge_pressure[a, OPPOSITE_SLOT[0]] = 20
    state.edge_pressure[enemy, OPPOSITE_SLOT[2]] = 100
    assert _solo_pressure(state, 0)[c] == 15
    state.edge_pressure[[a, b], OPPOSITE_SLOT[:2]] = MAX_EDGE
    assert _solo_pressure(state, 0)[c] == MAX_EDGE


def test_bonus_selects_enemy_only_above_threshold():
    state, _ = _build_initial_state(7, 6, 37, np.random.default_rng(276))
    c = np.flatnonzero((state.neighbors >= 0).all(axis=1))[0]
    donor, target = state.neighbors[c, :2]
    state.owner[:] = -1
    state.owner[[c, donor]] = 0
    state.owner[target] = 1
    state.strength[c] = MAX_STRENGTH
    state.strength[target] = 10
    state.edge_pressure[donor, OPPOSITE_SLOT[0]] = 10

    def move(weight):
        return field_policy_actions(state, 0, vector=VECTOR, rank_capture=weight)[c]

    assert move(10) == move(0)
    state.edge_pressure[donor, OPPOSITE_SLOT[0]] = 11
    assert move(10) == 1
