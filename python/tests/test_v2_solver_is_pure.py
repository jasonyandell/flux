"""A player's move depends on the board in front of it, the seat and the random draws. Nothing else.

From May to December 2026 the field was not solved afresh each turn: it took four more
steps from the previous turn's field, as a speed-up. At gamma 0.94 four steps leave a 10%
error, and that turned rankings around: on the same 308 boards, each played from both
seats, wave_long against sum went from 16-11 to 8-36 and the long view against the short
one from 24-11 to 14-30 (boards one side won from both seats). The all-one-player path
also kept neighbour counts under a memory address, so a later game could be played with
another board's counts.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from flux_v2.ring1 import champion_vector, field_policy_actions, opp_potential
from flux_v2.solver_lightning import lightning_solver_actions
from flux_v2.solver_vec import compute_potential, lightning_sum_batched
from scripts.run_v2_solver import run_game

SEATS = 6


def _game_at(tick, seed, player="lightning_sum"):
    state, *_ = run_game(12, SEATS, 40, 5, tick, np.random.default_rng(seed), [player] * SEATS, record_frames=False)
    return state


def _sharing_one_board(states):
    """Give every state the same neighbours array, as inside one real game."""
    for s in states[1:]:
        assert np.array_equal(s.neighbors, states[0].neighbors)
        s.neighbors = states[0].neighbors
    return states


QUESTIONS = {
    "sum 0.85": lambda s, seat: compute_potential(s, seat, gamma=0.85, mode="sum"),
    "sum 0.94": lambda s, seat: compute_potential(s, seat, gamma=0.94, mode="sum"),
    "max 0.94": lambda s, seat: compute_potential(s, seat, gamma=0.94, mode="max"),
    "the learned player's enemy field": lambda s, seat: opp_potential(s, seat, gamma=0.94),
    "the learned player's moves": lambda s, seat: field_policy_actions(s, seat, vector=champion_vector()),
    "the moves of all seats at once": lambda s, seat: lightning_sum_batched(s)[seat],
}


@pytest.mark.parametrize("ask", QUESTIONS.values(), ids=QUESTIONS.keys())
def test_the_answer_does_not_depend_on_what_was_asked_before(ask):
    moments = _sharing_one_board([_game_at(t, seed=3) for t in (20, 100, 200, 300)])
    for seat in range(SEATS):
        first = [np.array(ask(s, seat)) for s in moments]
        for s, before in reversed(list(zip(moments, first))):
            assert np.array_equal(before, ask(s, seat)), f"seat {seat}, tick {s.tick}: another answer the second time"


def test_all_seats_at_once_plays_the_moves_of_one_seat_at_a_time():
    """On boards that differ only in their dead cells, one after the other."""
    for state in _sharing_one_board([_game_at(500, seed, "lightning_sum_long") for seed in (900, 901, 902)]):
        together = lightning_sum_batched(state, gamma=0.94)
        for seat in range(SEATS):
            mine = state.owner == seat
            alone = lightning_solver_actions(state, seat, mode="sum", gamma=0.94)
            assert np.array_equal(together[seat][mine], alone[mine]), f"seat {seat}, {mine.sum()} cells"
