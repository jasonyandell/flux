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
