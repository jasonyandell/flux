"""The champion lab must score every player on the same boards.

In June 2026 `evolve_champion.py --eval-suite` read the board density from each
player's own training settings. evolve_r0 had been trained with 15 dead cells,
so it was scored on nearly open boards and listed below players scored on boards
22% dead. On equal boards, with the same seed and code, it came out ahead.
"""
import json
import sys

import pytest

from scripts import champion_lab, evolve_champion as ec


def _checkpoint(path, **trained_on):
    _, x0, _, _, _ = ec.ring_spec(0)
    world = {"num_players": 6, "num_dead_cells": 15, "ai_period_ticks": 5,
             "max_ticks": 3000, "edge_alpha": 1.0, "connect_mode": "retry"}
    path.write_text(json.dumps({
        "ring": 0, "mean": list(x0), "sigma_mult": 0.1, "best_vector": list(x0),
        "best_fitness": 0.5, "generation": 1, "specs": [],
        "config": {"radius": 7, "opponent": "bfs", "dom_coef": 0.2, **world,
                   **trained_on}}))
    return path


def _boards_scored_on(monkeypatch, ckpt, extra):
    """The arguments the suite would play with, without playing."""
    seen = []

    def record(best_vec, ring, cfg, radius, num_dead, max_ticks, pairs, seed):
        seen.append((radius, num_dead, max_ticks, pairs, seed, cfg["opponent"],
                     cfg["num_players"], cfg["edge_alpha"],
                     cfg["ai_period_ticks"], cfg["connect_mode"]))
        return {"radius": radius, "win_rate": 0.5, "ci_lo": 0.4, "ci_hi": 0.6,
                "coherent_cand": 0, "coherent_opp": 0, "sign_p": 1.0,
                "decided": 40}

    monkeypatch.setattr(ec, "_eval_one_radius", record)
    monkeypatch.setattr(sys, "argv", [
        "evolve_champion.py", "--ring", "0", "--resume", str(ckpt),
        "--confirm-pairs", "20", "--eval-suite", *extra])
    ec.main()
    return seen


def test_the_suite_ignores_what_a_player_was_trained_on(tmp_path, monkeypatch):
    lab = ["--seed", "1", *champion_lab.EVAL_WORLD]
    # as evolve_r0's checkpoint was: 15 dead cells, no density written down
    a = _checkpoint(tmp_path / "a.json")
    # as the queued twelve-seat, fluid-edge runs would have been
    b = _checkpoint(tmp_path / "b.json", dead_frac=0.4, num_players=12,
                    edge_alpha=0.05, max_ticks=9000, radii=[20])
    on_a = _boards_scored_on(monkeypatch, a, lab)
    on_b = _boards_scored_on(monkeypatch, b, lab)
    assert on_a == on_b
    assert [(r, dead) for r, dead, *_ in on_a] == [(7, 37), (12, 103), (20, 277)]


def test_the_suite_refuses_to_guess_the_boards(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        _boards_scored_on(monkeypatch, _checkpoint(tmp_path / "a.json"), [])


def test_the_lab_names_its_world(monkeypatch):
    sent = {}
    monkeypatch.setattr(champion_lab, "_spawn",
                        lambda cmd, log: sent.setdefault("cmd", cmd) and 1)
    monkeypatch.setattr(champion_lab, "_event", lambda *a, **k: None)
    champion_lab._launch_eval({"id": "x", "ring": 0, "ckpt": "x.json"})
    cmd = sent["cmd"]
    assert cmd[cmd.index("--dead-frac") + 1] == "0.22"


def test_the_lab_leaves_out_a_score_that_does_not_name_its_boards(tmp_path, monkeypatch):
    # two evaluations of June 2026 were still waiting to be collected when this
    # changed; their logs say nothing about the boards
    monkeypatch.setattr(champion_lab, "LB", tmp_path / "leaderboard.json")
    monkeypatch.setattr(champion_lab, "EVENTS", tmp_path / "events.jsonl")
    suite = {"score": 0.605, "mean_win_rate": 0.65, "worst_win_rate": 0.56,
             "per_radius": []}
    log = tmp_path / "x.eval.log"
    job = {"id": "x", "ring": 0, "log": str(log)}
    log.write_text("EVALJSON:" + json.dumps(suite) + "\n")
    champion_lab._ingest_eval(job)
    assert not (tmp_path / "leaderboard.json").exists()
    with log.open("a") as f:   # the lab appends, and reads the last one
        f.write("EVALJSON:" + json.dumps({**suite, "world": {"dead_frac": 0.22}}) + "\n")
    champion_lab._ingest_eval(job)
    assert [e["id"] for e in json.loads((tmp_path / "leaderboard.json").read_text())] == ["x"]


def test_more_workers_play_the_same_games(tmp_path):
    cfg = json.loads(_checkpoint(tmp_path / "a.json").read_text())["config"]
    x0 = ec.ring_spec(0)[1]
    one, two = (ec._eval_suite(x0, 0, cfg, [5], 0.22, None, 3000, 4, 1,
                               workers=n) for n in (1, 2))
    assert one == two
