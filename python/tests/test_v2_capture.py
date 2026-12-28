"""One-slot attack under snap pressure."""
import numpy as np

from flux_v2.ring1 import _captures, _coordinated_pressure, _solo_pressure, field_policy_actions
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
        actual = field_policy_actions(state, seat, np.random.default_rng(1), VECTOR, rank_capture=0, rank_coordinated=0)
        np.testing.assert_array_equal(actual, expected)
        assert actual.tobytes() == expected.tobytes()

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


def test_coordinated_replaces_own_edge_and_counts_only_friendly_support():
    state, _ = _build_initial_state(7, 6, 37, np.random.default_rng(293))
    target = np.flatnonzero((state.neighbors >= 0).all(axis=1))[0]
    source, ally, rival = state.neighbors[target, :3]
    state.owner[:] = 1
    state.owner[[source, ally]] = 0
    state.strength[source] = MAX_STRENGTH
    state.strength[target] = 10
    slot = OPPOSITE_SLOT[0]
    state.edge_pressure[source, slot] = 80
    state.edge_pressure[rival, OPPOSITE_SLOT[2]] = 90
    assert _solo_pressure(state, 0)[source] == 5
    for support, captures in [(10, False), (11, True)]:
        state.edge_pressure[ally, OPPOSITE_SLOT[1]] = support
        pressure = _coordinated_pressure(state, 0)[source, slot]
        assert pressure == 5 + support
        assert _captures(pressure, state.strength[target]) == captures


def test_ally_can_tip_a_gated_attack_that_solo_cannot_win():
    state, _ = _build_initial_state(7, 6, 37, np.random.default_rng(293))
    source = np.flatnonzero((state.neighbors >= 0).all(axis=1))[0]
    target = state.neighbors[source, 1]
    ally = state.neighbors[target, OPPOSITE_SLOT[0]]
    state.owner[:] = -1
    state.owner[[source, ally]] = 0
    state.owner[target] = 1
    state.strength[source] = MAX_STRENGTH
    state.strength[target] = 10
    state.edge_pressure[ally, 0] = 11
    assert field_policy_actions(state, 0, vector=VECTOR, rank_capture=10)[source] != 1
    assert field_policy_actions(state, 0, vector=VECTOR, rank_coordinated=10)[source] == 1


def test_switch_order_and_split_until_next_decision():
    from flux_v2 import apply_actions, tick
    from flux_v2.solver_vec import _actions_from_desired

    state, _ = _build_initial_state(7, 6, 37, np.random.default_rng(276))
    c = np.flatnonzero((state.neighbors >= 0).all(axis=1))[0]
    state.owner[:] = 1
    state.owner[c] = 0
    state.strength[:] = MAX_STRENGTH
    state.outflow[c, 0] = True
    desired = np.zeros_like(state.outflow)
    desired[c, 1] = True

    def move(board, clear_first):
        actions = _actions_from_desired(board.owner == 0, desired, board.outflow, None, clear_first)
        return apply_actions(board, actions)

    for clear_first, expected in [(False, [2.5, 2.5]), (True, [0, 0])]:
        board = move(state, clear_first)
        if not clear_first:
            assert _solo_pressure(state, 0, board.outflow)[c] == 2.5
        for _ in range(5):
            board = tick(board, edge_alpha=1.)
            np.testing.assert_array_equal(board.edge_pressure[c, :2], expected)
        board = tick(move(board, clear_first), edge_alpha=1.)
        np.testing.assert_array_equal(board.edge_pressure[c, :2], [0, 5])


def test_clear_if_multi_preserves_last_slot_during_switch():
    from flux_v2.solver_vec import _actions_from_desired, ACTION_CLEAR_BASE, ACTION_SET_BASE

    cur = np.zeros((3, 6), dtype=bool)
    cur[:, 0] = True
    cur[1:, 1] = True
    desired = np.zeros_like(cur)
    desired[:, 2] = True
    desired[2, 0] = True
    actions = _actions_from_desired(np.ones(3, dtype=bool), desired, cur, None, clear_if_multi=True)
    np.testing.assert_array_equal(actions, [ACTION_SET_BASE + 2, ACTION_CLEAR_BASE, ACTION_CLEAR_BASE + 1])


def test_pressure_breaks_equal_attack_scores():
    from flux_v2.solver_vec import ACTION_NOOP, ACTION_SET_BASE
    from flux_v2.ring1 import _IDX

    state, _ = _build_initial_state(7, 6, 37, np.random.default_rng(276))
    c = np.flatnonzero((state.neighbors >= 0).all(axis=1))[0]
    state.owner[:] = 1
    state.owner[c] = 0
    state.strength[:] = MAX_STRENGTH
    state.outflow[c, 3] = True
    state.edge_pressure[c, 3] = 5
    vector = VECTOR.copy()
    for name in ("rank_pot_attack", "rank_weak", "thr_frontier"):
        vector[_IDX[name]] = 0.
    vector[_IDX["thr_base"]] = 1.
    vector[_IDX["atk_bias"]] = 10.
    for weight in (-.471, 0., .25, .50):
        vector[_IDX["rank_press"]] = weight
        action = field_policy_actions(state, 0, vector=vector)[c]
        assert action == (ACTION_NOOP if weight > 0 else ACTION_SET_BASE)
