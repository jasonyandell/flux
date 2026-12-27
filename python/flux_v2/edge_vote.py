"""One desired outlet per cell, elected by the endpoints and adjacent edges."""
import numpy as np
from numba import njit

from .solver_vec import compute_potential
from .state import ACTION_CLEAR_BASE, ACTION_NOOP, ACTION_SET_BASE, DEAD, K, State


@njit(cache=True)
def _vote(owner, neighbors, outflow, potential, seat):
    actions = np.full(len(owner), ACTION_NOOP, dtype=np.int32)
    for src in range(len(owner)):
        if owner[src] != seat:
            continue
        best = -1
        best_score = 0.0
        for slot in range(K):
            dst = neighbors[src, slot]
            if dst < 0 or owner[dst] == DEAD:
                continue
            # Source votes for expansion/attack. Destination votes its field.
            attack = owner[dst] != seat
            if not attack and potential[dst] <= potential[src]:
                continue
            score = (1.0 if attack else 0.0) + potential[dst]
            # Other friendly approaches vote for concentrating on this target.
            for other in neighbors[dst]:
                if other >= 0 and other != src and owner[other] == seat:
                    score += 0.125
            if score > best_score:
                best_score = score
                best = slot

        # Close one obsolete outlet before opening its replacement.
        for slot in range(K):
            if outflow[src, slot] and slot != best:
                actions[src] = ACTION_CLEAR_BASE + slot
                break
        else:
            if best >= 0 and not outflow[src, best]:
                actions[src] = ACTION_SET_BASE + best
    return actions


def edge_vote_actions(state: State, seat: int, rng=None) -> np.ndarray:
    """Strict improvement in slot order breaks ties. No random draws."""
    potential = compute_potential(state, seat, mode="sum")
    return _vote(state.owner, state.neighbors, state.outflow, potential, seat)
