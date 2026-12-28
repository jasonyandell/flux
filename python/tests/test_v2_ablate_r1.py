"""The ablation's hybrids meet evolve_r0 and evolve_r1_ms at the ends, and two
parts of evolve_r1_ms's genome cannot change a move."""
import numpy as np
import pytest

from flux_v2.ring1 import GENOME_NAMES, from_ring0, make_field_solver
from flux_v2.state import K
from scripts.ablate_r1 import EVOLVED, GROUPS, R0, R1, hybrid, parse_arm
from scripts.run_v2_solver import SOLVERS, run_game


def _gene(vector, name):
    return vector[GENOME_NAMES.index(name)]


def test_endpoints():
    assert (R0 == from_ring0(EVOLVED["evolve_r0"]["genome"])).all()
    assert tuple(EVOLVED["evolve_r1_ms"]["genome"]) == GENOME_NAMES
    assert (R1 == list(EVOLVED["evolve_r1_ms"]["genome"].values())).all()
    assert (hybrid(R0, R1, ()) == R0).all()
    assert (hybrid(R0, R1, GROUPS) == R1).all()
    assert (hybrid(R1, R0, GROUPS) == R0).all()


def test_groups_split_the_genes_that_differ():
    genes = [gene for group in GROUPS.values() for gene in group]
    assert len(genes) == len(set(genes))
    assert {n for n, a, b in zip(GENOME_NAMES, R0, R1) if a != b} == set(genes)


@pytest.mark.parametrize("group", GROUPS)
def test_adding_one_group_is_dropping_the_other_two(group):
    others = [g for g in GROUPS if g != group]
    added, opponent = parse_arm(f"r0+{group}")
    dropped, other_opponent = parse_arm(f"r1-{','.join(others)}")
    assert (added == dropped).all()
    assert (opponent, other_opponent) == ("evolve_r0", "evolve_r1_ms")


def test_the_named_player_is_the_arm_that_won():
    assert (list(EVOLVED["evolve_r1_rank"]["genome"].values()) == parse_arm("r1-base")[0]).all()


def test_the_attack_gate_never_closes():
    # Both features lie in [0, 1], so the gate is least at a corner.
    for v in (R0, R1):
        assert (_gene(v, "atk_bias") + min(0, _gene(v, "atk_pot"))
                + min(0, _gene(v, "atk_weak"))) > 0


def test_the_throttle_is_always_one_slot():
    for base in (R0, R1):
        for frontier in (R0, R1):
            for on in (0, 1):
                count = np.rint(_gene(base, "thr_base") + on * _gene(frontier, "thr_frontier"))
                assert np.clip(count, 1, K) == 1


@pytest.mark.parametrize("arm", ["r0+gate", "r1-gate", "r0+thr_base,thr_frontier"])
def test_so_those_arms_play_their_opponents_game(arm, monkeypatch):
    vector, opponent = parse_arm(arm)
    monkeypatch.setitem(SOLVERS, arm, make_field_solver(vector))

    def play(name):
        return run_game(7, 6, 37, 5, 600, np.random.default_rng(3),
                        [name, opponent] * 3, record_stride=10 ** 9)[0]

    a, b = play(arm), play(opponent)
    assert a.tick == b.tick
    assert (a.owner == b.owner).all()
    assert (a.strength == b.strength).all()
    assert (a.outflow == b.outflow).all()
