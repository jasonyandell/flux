"""The evolved players are part of the repo: same name, same player, on any
machine, whatever is or is not in checkpoints/."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.evolve_champion import ring_spec
from scripts.run_v2_solver import SOLVERS, run_game

EVOLVED = json.loads(
    (Path(__file__).resolve().parents[1] / "flux_v2" / "evolved.json").read_text())


@pytest.mark.parametrize("name", EVOLVED)
def test_the_genome_has_its_rings_parameters_in_order(name):
    player = EVOLVED[name]
    names, _, lo, hi, _ = ring_spec(player["ring"])
    vec = np.array(list(player["genome"].values()))
    assert tuple(player["genome"]) == tuple(names)
    assert (vec >= lo).all() and (vec <= hi).all()


@pytest.mark.parametrize("name", EVOLVED)
def test_it_plays(name):
    assert name in SOLVERS
    state, _, _, _ = run_game(6, 4, 8, 5, 300, np.random.default_rng(1),
                              [name, "lightning_sum"] * 2, record_stride=10 ** 9)
    assert (state.owner[state.owner >= 0] % 2 == 0).any()
