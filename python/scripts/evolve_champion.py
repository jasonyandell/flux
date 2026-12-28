"""Evolve a flux v2 champion — Rings 0, 1 and 2 of the beat-the-solver plan.

Self-contained (μ, λ) evolution strategy, no external optimizer deps, fully
offline. Fitness is matched-pair performance against a frozen opponent
(default: the reigning champion `lightning_sum_throttled`) on a FIXED set of
deterministic boards — common random numbers, so candidates are compared on
the same deals. On fresh boards the deal decides most games.

Ring 0: the champion's own scalar knobs (gamma, weak/expand/defense bonuses,
        fanout_eps, throttle) — the class trivially contains the champion.
Ring 1: the field-policy genome from flux_v2.ring1 (neural intrinsic +
        readout + per-cell throttle around the frozen Bellman operator) —
        initialized at the champion exactly (Gate 2 parity is tested in
        tests/test_v2_ring1_parity.py).

Ring 2: Ring 1 plus opponent defense, attack and ranking weights. With
        --init evolve_r1_ms these start at zero, preserving Ring 1 actions.

Per-game score: 1 / 0 for a decisive win / loss, 0.5 for timeout, plus a
small cell-share margin term — both stalemate pathologies (waste-bound and
pressure-shy) read 0% on wins alone, so the margin supplies gradient where
win rate is flat.

Usage (screen world, overnight-friendly):
    .venv/bin/python scripts/evolve_champion.py --ring 0 \
        --generations 200 --pop 12 --boards 12 --workers 8

    .venv/bin/python scripts/evolve_champion.py --ring 1 \
        --generations 300 --pop 16 --boards 12 --workers 8

Watch:  tail -F /tmp/flux-evolve-r{0,1}.log
Resume: --resume python/checkpoints/evolve/<file>.json
Holdout confirm (fresh boards, Wilson CI):
    .venv/bin/python scripts/evolve_champion.py --ring 0 \
        --resume python/checkpoints/evolve/ring0.json --confirm-pairs 40

See wiki/topics/v2-beat-the-solver-plan.md (Ring 0 / Ring 1 / gates).
Promotion to "new champion" goes through Todd's official protocol
(scripts/eval_solvers.py), never on ES internal fitness.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from flux_v2 import ACTION_NOOP, apply_actions, tick
from flux_v2.replay import append_index, state_to_frame
from flux_v2.ring1 import (
    GENOME2_NAMES as R2_NAMES,
    GENOME_NAMES as R1_NAMES,
    champion2_vector,
    champion_vector,
    from_ring0,
    genome2_bounds,
    genome_bounds,
    make_field2_solver,
    make_field_solver,
    off_cliffs,
)
from flux_v2.solver_lightning import lightning_solver_actions
from flux_v2.state import copy_state

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT_DIR = REPO_ROOT / "python" / "checkpoints" / "evolve"

# ---------------------------------------------------------------------------
# Ring 0 genome
# ---------------------------------------------------------------------------

R0_NAMES = ("gamma", "weak_bonus", "expand_bonus", "defense_bonus",
            "fanout_eps", "throttle")
R0_CHAMPION = np.array([0.85, 1.0, 0.6, 0.0, 0.05, 1.0], dtype=np.float64)
R0_LO = np.array([0.55, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
R0_HI = np.array([0.985, 3.0, 3.0, 3.0, 0.6, 4.49], dtype=np.float64)


def make_ring0_solver(vec: np.ndarray):
    gamma, weak, expand, defense, eps, thr = [float(x) for x in vec]
    throttle = int(np.clip(round(thr), 1, 6))

    def _solver(state, seat, rng=None):
        return lightning_solver_actions(
            state, seat, rng=rng, mode="sum",
            gamma=gamma, weak_bonus=weak, expand_bonus=expand,
            defense_bonus=defense, fanout_eps=eps, throttle=throttle,
        )

    return _solver


def ring_spec(ring: int):
    """(names, x0, lo, hi, make_solver) per ring."""
    if ring == 0:
        return R0_NAMES, R0_CHAMPION.copy(), R0_LO, R0_HI, make_ring0_solver
    if ring == 1:
        lo, hi = genome_bounds()
        return R1_NAMES, champion_vector(), lo, hi, make_field_solver
    if ring == 2:
        lo, hi = genome2_bounds()
        return R2_NAMES, champion2_vector(), lo, hi, make_field2_solver
    raise ValueError(f"unknown ring {ring}")


def describe_diff(ring: int, vec: np.ndarray, tol: float = 1e-9) -> str:
    names, x0, _, _, _ = ring_spec(ring)
    parts = [
        f"{n}={float(v):.3g}"
        for n, v, c in zip(names, vec, x0)
        if abs(float(v) - float(c)) > tol
    ]
    return " ".join(parts) if parts else "(= champion)"


# ---------------------------------------------------------------------------
# Match runner (CRN matched pairs vs frozen opponent)
# ---------------------------------------------------------------------------

_BOARD_CACHE: dict = {}


def _get_board(seed: int, cfg: dict):
    key = (seed, cfg["radius"], cfg["num_players"], cfg["num_dead_cells"],
           cfg["connect_mode"])
    hit = _BOARD_CACHE.get(key)
    if hit is None:
        from scripts.run_v2_solver import _build_initial_state
        rng = np.random.default_rng(seed)
        state0, _dead = _build_initial_state(
            cfg["radius"], cfg["num_players"], cfg["num_dead_cells"], rng,
            connect_mode=cfg["connect_mode"],
        )
        _BOARD_CACHE[key] = state0
        hit = state0
    return hit


def _cells_of(state, seats: list[int]) -> int:
    return int(np.isin(state.owner, seats).sum())


def _play(state0, cand_fn, opp_fn, cand_seats: set[int], cfg: dict,
          game_seed, record_stride: int = 0):
    """One game: candidate on cand_seats, opponent elsewhere.

    Returns (score, share, decisive, ticks, frames, final_state):
      score 1.0/0.0 decisive win/loss for the candidate, 0.5 timeout;
      share = candidate cell share among player-owned cells at the end.
    """
    state = copy_state(state0)
    rng = np.random.default_rng(game_seed)
    P = cfg["num_players"]
    ai_period = cfg["ai_period_ticks"]
    edge_alpha = cfg["edge_alpha"]
    frames = [state_to_frame(state)] if record_stride else []
    for t in range(1, cfg["max_ticks"] + 1):
        if t % ai_period == 0:
            combined = np.full(state.N, ACTION_NOOP, dtype=np.int32)
            owner = state.owner
            for seat in range(P):
                fn = cand_fn if seat in cand_seats else opp_fn
                acts = fn(state, seat, rng=rng)
                mask = owner == seat
                combined[mask] = acts[mask]
            state = apply_actions(state, combined)
        state = tick(state, edge_alpha=edge_alpha)
        if record_stride and t % record_stride == 0:
            frames.append(state_to_frame(state))
        cells = np.bincount(state.owner[state.owner >= 0], minlength=P)
        if (cells > 0).sum() <= 1:
            if record_stride:
                frames.append(state_to_frame(state))
            break
    cells = np.bincount(state.owner[state.owner >= 0], minlength=P)
    alive = int((cells > 0).sum())
    cand_cells = int(cells[sorted(cand_seats)].sum())
    total = int(cells.sum())
    share = cand_cells / total if total > 0 else 0.5
    decisive = alive <= 1
    if decisive:
        score = 1.0 if cand_cells > 0 else 0.0
    else:
        score = 0.5
    return score, share, decisive, state.tick, frames, state


def _hex_cells(radius: int) -> int:
    return 3 * radius * radius + 3 * radius + 1


def _make_specs(radii, num_players, dead_frac, fixed_dead, base_max_ticks, seeds):
    """Build per-board specs. Multi-scale: radius cycles through `radii`, dead
    count scales with area via `dead_frac`. Single-scale (radii=[r],
    dead_frac=None) reproduces the original fixed-board behavior."""
    specs = []
    radii = list(radii)
    for i, s in enumerate(seeds):
        r = radii[i % len(radii)]
        nd = int(round(dead_frac * _hex_cells(r))) if dead_frac else int(fixed_dead)
        mt = max(int(base_max_ticks), 400 * r // 7)
        specs.append({"seed": int(s), "radius": int(r),
                      "num_dead": int(nd), "max_ticks": int(mt)})
    return specs


def _spec_cfg(cfg: dict, spec: dict) -> dict:
    """cfg overlaid with one board's geometry — feeds _get_board/_play
    unchanged so single-scale callers and gate0 are unaffected."""
    return {**cfg, "radius": spec["radius"],
            "num_dead_cells": spec["num_dead"], "max_ticks": spec["max_ticks"]}


def _eval_vector(vec: np.ndarray, ring: int, specs, cfg: dict) -> dict:
    """CRN fitness of one genome over all boards (2 seat-swapped halves each)."""
    _, _, _, _, make_solver = ring_spec(ring)
    cand_fn = make_solver(np.asarray(vec, dtype=np.float64))
    from scripts.run_v2_solver import _solver_instance
    P = cfg["num_players"]
    even = set(range(0, P, 2))
    odd = set(range(1, P, 2))
    scores, shares, decisives = [], [], 0
    for spec in specs:
        scfg = _spec_cfg(cfg, spec)
        bs = spec["seed"]
        state0 = _get_board(int(bs), scfg)
        for half, seats in ((0, even), (1, odd)):
            opp_fn = _solver_instance(cfg["opponent"])
            score, share, decisive, _, _, _ = _play(
                state0, cand_fn, opp_fn, seats, scfg,
                game_seed=[int(bs), half],
            )
            scores.append(score)
            shares.append(share)
            decisives += int(decisive)
    n = len(scores)
    score_mean = float(np.mean(scores))
    margin_mean = float(np.mean(shares)) - 0.5
    fitness = score_mean + cfg["dom_coef"] * margin_mean
    # Champion anchor: penalize drift from the champion in normalized param
    # space. A regularizer against CRN overfitting — keeps the genome near the
    # known-good champion unless the games really support moving (the
    # teacher-lock-in vs deviation tension from the plan). Reported separately
    # so score_mean/margin stay the true game outcomes.
    anchor_pen = 0.0
    anchor_coef = cfg.get("anchor_coef", 0.0)
    if anchor_coef > 0.0:
        names0, x0, lo, hi, _ = ring_spec(ring)
        rng_span = np.maximum(hi - lo, 1e-9)
        anchor_pen = float(np.mean(((np.asarray(vec) - x0) / rng_span) ** 2))
        fitness -= anchor_coef * anchor_pen
    return {
        "fitness": fitness,
        "score_mean": score_mean,
        "margin_mean": margin_mean,
        "anchor_pen": anchor_pen,
        "decisive_frac": decisives / n,
        "games": n,
    }


def _eval_worker(payload: dict) -> dict:
    """Top-level worker for multiprocessing (spawn-safe)."""
    res = _eval_vector(
        np.asarray(payload["vec"], dtype=np.float64),
        payload["ring"], payload["specs"], payload["cfg"],
    )
    res["idx"] = payload["idx"]
    return res


# ---------------------------------------------------------------------------
# Checkpoint / replay / confirm
# ---------------------------------------------------------------------------


def _save_ckpt(path: Path, ring, names, mean, sigma_mult, best_vec, best_fit,
               gen, specs, cfg, history):
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "ring": ring,
        "names": list(names),
        "mean": [float(x) for x in mean],
        "sigma_mult": float(sigma_mult),
        "best_vector": [float(x) for x in best_vec],
        "best_fitness": float(best_fit),
        "generation": int(gen),
        "specs": specs,
        "config": cfg,
        "history": history[-500:],
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(blob, indent=1))
    tmp.replace(path)


def _emit_replay(best_vec, ring, specs, cfg, gen):
    from scripts.run_v2_solver import (
        DEFAULT_OUT_DIR, _solver_instance, write_replay,
    )
    _, _, _, _, make_solver = ring_spec(ring)
    cand_fn = make_solver(best_vec)
    opp_fn = _solver_instance(cfg["opponent"])
    P = cfg["num_players"]
    # Pick the largest-radius board so the showcased replay is the visually
    # richest one the campaign trains on.
    spec = max(specs, key=lambda s: s["radius"])
    cfg = _spec_cfg(cfg, spec)
    state0 = _get_board(int(spec["seed"]), cfg)
    stride = 10
    score, share, decisive, ticks, frames, state = _play(
        state0, cand_fn, opp_fn, set(range(0, P, 2)), cfg,
        game_seed=[int(spec["seed"]), 0], record_stride=stride,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    ea = float(cfg["edge_alpha"])
    alpha_tag = f"_ea{ea:g}".replace(".", "p")
    name = f"evolve_r{ring}_gen{gen:04d}{alpha_tag}_{stamp}.flxr"
    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    seats = [
        f"evolve_r{ring}" if s % 2 == 0 else cfg["opponent"] for s in range(P)
    ]
    cells = np.bincount(state.owner[state.owner >= 0], minlength=P)
    metadata = {
        "kind": "evolve_v2",
        "model": f"evolve_r{ring}_gen{gen}",
        "ruleset": "v2-pressure" if ea >= 1.0 else f"v2-fluid-{ea:g}",
        "edge_alpha": ea,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "seats": seats,
        "seed": int(spec["seed"]),
        "radius": int(cfg["radius"]),
        "num_players": P,
        "num_dead_cells": int(cfg["num_dead_cells"]),
        "ai_period_ticks": int(cfg["ai_period_ticks"]),
        "max_ticks": int(cfg["max_ticks"]),
        "record_stride": stride,
        "winner": int(cells.argmax()) if decisive and cells.max() > 0 else -1,
        "ticks": int(ticks),
        "generation": int(gen),
        "iteration": int(gen),
        "genome": {n: float(v) for n, v in zip(ring_spec(ring)[0], best_vec)},
        "score_vs_opponent": score,
        "cell_share": share,
    }
    path = DEFAULT_OUT_DIR / name
    write_replay(path, frames, cfg["radius"], P, state.N, stride, metadata)
    entry = {k: metadata.get(k) for k in (
        "saved_at", "kind", "model", "ruleset", "edge_alpha", "seats", "seed",
        "winner", "ticks", "generation", "iteration", "radius", "num_players",
        "num_dead_cells",
    )}
    entry["file"] = name
    append_index(DEFAULT_OUT_DIR, entry)
    return name, score


def _wilson(wins: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.5, 0.0, 1.0
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    radius = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, center - radius, center + radius


def _holdout_board(job) -> list:
    """One holdout board, played from both seats: [(score, decisive)] * 2."""
    best_vec, ring, scfg, bs = job
    from scripts.run_v2_solver import _solver_instance
    cand_fn = ring_spec(ring)[4](best_vec)
    state0 = _get_board(bs, scfg)
    P = scfg["num_players"]
    halves = []
    for half, seats in ((0, set(range(0, P, 2))), (1, set(range(1, P, 2)))):
        score, _, decisive, _, _, _ = _play(
            state0, cand_fn, _solver_instance(scfg["opponent"]), seats, scfg,
            game_seed=[bs, half],
        )
        halves.append((score, decisive))
    return halves


def _eval_one_radius(best_vec, ring, cfg, radius, num_dead, max_ticks,
                     pairs, seed, map_fn=map):
    """Holdout matched pairs at ONE radius on fresh boards vs cfg['opponent'].
    `map_fn` may be a pool's `imap`: a board's result depends on its seed only."""
    rng = np.random.default_rng(seed + 777_777 + radius * 101)
    seeds = rng.integers(0, 2**31 - 1, size=pairs, dtype=np.int64)
    scfg = {**cfg, "radius": radius, "num_dead_cells": num_dead,
            "max_ticks": max_ticks}
    wins = losses = timeouts = coh_c = coh_o = split = unresolved = 0
    for halves in map_fn(_holdout_board,
                         [(best_vec, ring, scfg, int(bs)) for bs in seeds]):
        for score, decisive in halves:
            if not decisive:
                timeouts += 1
            elif score >= 1.0:
                wins += 1
            else:
                losses += 1
        s1, d1 = halves[0]
        s2, d2 = halves[1]
        if not (d1 and d2):
            unresolved += 1
        elif s1 >= 1.0 and s2 >= 1.0:
            coh_c += 1
        elif s1 <= 0.0 and s2 <= 0.0:
            coh_o += 1
        else:
            split += 1
    decided = wins + losses
    p, lo, hi = _wilson(wins, max(decided, 1))
    nc = coh_c + coh_o
    pval = 1.0
    if nc:
        ps = sum(math.comb(nc, k) for k in range(max(coh_c, coh_o), nc + 1))
        pval = min(2 * ps * (0.5 ** nc), 1.0)
    return {"radius": radius, "pairs": pairs, "wins": wins, "losses": losses,
            "timeouts": timeouts, "decided": decided, "win_rate": p,
            "ci_lo": lo, "ci_hi": hi, "coherent_cand": coh_c,
            "coherent_opp": coh_o, "split": split, "unresolved": unresolved,
            "sign_p": pval}


# What a player is scored in: the boards, the seats and the rules.
WORLD_KEYS = ("num_players", "num_dead_cells", "dead_frac", "ai_period_ticks",
              "max_ticks", "edge_alpha", "connect_mode")


def _eval_suite(best_vec, ring, cfg, radii, dead_frac, fixed_dead, base_ticks,
                pairs, seed, workers=1):
    """Per-radius holdout suite → dict for the leaderboard. The aggregate score
    rewards winning at every scale and penalizes losing at any (min across
    radii matters most for a transfer-robust champion)."""
    def score_all(**kw):
        per = []
        for r in radii:
            nd = int(round(dead_frac * _hex_cells(r))) if dead_frac else int(fixed_dead)
            mt = max(int(base_ticks), 400 * r // 7)
            per.append(_eval_one_radius(best_vec, ring, cfg, r, nd, mt, pairs,
                                        seed, **kw))
        return per

    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            per = score_all(map_fn=pool.imap)
    else:
        per = score_all()
    rates = [e["win_rate"] for e in per]
    agg = float(np.mean(rates)) if rates else 0.0
    worst = float(np.min(rates)) if rates else 0.0
    # blended score: mean win rate, but the worst scale pulls it down so a
    # champion that wins at R=7 and loses at R=20 doesn't top a robust one.
    score = 0.5 * agg + 0.5 * worst
    return {"opponent": cfg["opponent"], "radii": list(radii), "per_radius": per,
            "mean_win_rate": agg, "worst_win_rate": worst, "score": score,
            "world": {k: cfg.get(k) for k in WORLD_KEYS}}


def _confirm(best_vec, ring, cfg, pairs: int, seed: int, radii=None,
             dead_frac=None, fixed_dead=None, base_ticks=None,
             emit_json=False, workers=1):
    """Holdout suite across radii. Prints human-readable summary; optionally
    prints a JSON line (prefixed EVALJSON:) for machine ingestion."""
    radii = radii or [cfg.get("radius", 7)]
    fixed_dead = fixed_dead if fixed_dead is not None else cfg.get("num_dead_cells", 15)
    base_ticks = base_ticks or cfg.get("max_ticks", 3000)
    t0 = time.time()
    suite = _eval_suite(best_vec, ring, cfg, radii, dead_frac, fixed_dead,
                        base_ticks, pairs, seed, workers=workers)
    print(f"\n== holdout suite: ring{ring} best vs {cfg['opponent']} "
          f"({pairs} pairs/radius) ==")
    for e in suite["per_radius"]:
        print(f"  R={e['radius']:>2}: win {e['win_rate']:.1%} "
              f"[{e['ci_lo']:.1%},{e['ci_hi']:.1%}]  "
              f"coherent {e['coherent_cand']}-{e['coherent_opp']} "
              f"(p≈{e['sign_p']:.3f}, {e['decided']} decided)")
    print(f"  mean {suite['mean_win_rate']:.1%} | worst {suite['worst_win_rate']:.1%} "
          f"| score {suite['score']:.3f}  ({time.time()-t0:.0f}s)")
    if emit_json:
        print("EVALJSON:" + json.dumps(suite), flush=True)
    return suite


# ---------------------------------------------------------------------------
# ES loop
# ---------------------------------------------------------------------------


RANK_GENES = ("rank_pot_attack", "rank_pot_relay", "rank_press", "rank_weak")


def ranking_bounds(names, start, lo, hi):
    """Equal bounds pin frozen genes even after floating-point recombination."""
    active = np.isin(names, RANK_GENES)
    return np.where(active, lo, start), np.where(active, hi, start)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ring", type=int, choices=(0, 1, 2), default=0)
    ap.add_argument("--generations", type=int, default=100)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--boards", type=int, default=12,
                    help="CRN matched-pair boards per evaluation (2 games each)")
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--radii", type=str, default="",
                    help="comma list, e.g. 7,12,20 — multi-scale training; "
                         "overrides --radius. Boards cycle through these radii.")
    ap.add_argument("--dead-frac", type=float, default=0.0,
                    help="dead-cell fraction (scales with area, multi-scale). "
                         "0 = use fixed --num-dead-cells")
    ap.add_argument("--num-players", type=int, default=6)
    ap.add_argument("--num-dead-cells", type=int, default=15)
    ap.add_argument("--ai-period-ticks", type=int, default=5)
    ap.add_argument("--max-ticks", type=int, default=3000)
    ap.add_argument("--edge-alpha", type=float, default=1.0)
    ap.add_argument("--connect-mode", choices=("retry", "carve"), default="retry")
    ap.add_argument("--opponent", type=str, default="lightning_sum_throttled")
    ap.add_argument("--init", type=str, default="",
                    help="start from a registered player in this ring or the "
                         "preceding ring (flux_v2/evolved.json)")
    ap.add_argument("--rank-only", action="store_true",
                    help="ring 1: mutate only attack and relay potential, "
                         "pressure and weakness weights")
    ap.add_argument("--off-cliffs", action="store_true",
                    help="rings 1 and 2: restrict mutation bounds so that "
                         "one step does not lose the game")
    ap.add_argument("--dom-coef", type=float, default=0.2,
                    help="weight of the cell-share margin term in fitness")
    ap.add_argument("--anchor-coef", type=float, default=0.0,
                    help="regularizer toward the champion (normalized L2); "
                         "fights CRN overfitting, esp. for ring 1")
    ap.add_argument("--sigma", type=float, default=0.0,
                    help="initial mutation scale as a fraction of each "
                         "param's range (0 = auto: 0.10 ring0, 0.04 ring1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0,
                    help="training: 0 = auto (cpu-2, max 8), 1 = in-process. "
                         "Holdout: in-process unless above 1")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--replay-every", type=int, default=10,
                    help="emit a best-vs-opponent replay every N generations "
                         "(0 = off)")
    ap.add_argument("--confirm-pairs", type=int, default=0,
                    help="run a fresh-board holdout eval of the current best "
                         "and exit (use with --resume)")
    ap.add_argument("--eval-suite", action="store_true",
                    help="with --resume + --confirm-pairs: evaluate per-radius "
                         "across --eval-radii and print an EVALJSON line. The "
                         "world (seats, --dead-frac, ticks, edges) comes from "
                         "this command line, not from the checkpoint")
    ap.add_argument("--eval-radii", type=str, default="7,12,20",
                    help="radii for the eval suite leaderboard metric")
    ap.add_argument("--eval-opponent", type=str, default="",
                    help="override the opponent for the eval suite (so the "
                         "leaderboard scores all candidates vs one baseline)")
    args = ap.parse_args()

    radii = [int(r) for r in args.radii.split(",") if r.strip()] or [args.radius]
    dead_frac = args.dead_frac if args.dead_frac > 0 else None
    names, x0, lo, hi, _ = ring_spec(args.ring)
    if args.init:
        player = json.loads((REPO_ROOT / "python" / "flux_v2" / "evolved.json")
                            .read_text())[args.init]
        if player["ring"] == args.ring:
            x0 = np.array([player["genome"][name] for name in names], dtype=float)
        elif player["ring"] != args.ring - 1 or args.anchor_coef:
            ap.error("--init requires the same ring or the preceding ring without an anchor")
        elif args.ring == 1:
            x0 = from_ring0(player["genome"])
        else:
            x0 = np.array([player["genome"][name] for name in R1_NAMES] +
                          [0.0] * (len(R2_NAMES) - len(R1_NAMES)))
    if args.off_cliffs and args.ring == 0:
        ap.error("--off-cliffs is for rings 1 and 2")
    cfg = {
        "radius": radii[0], "num_players": args.num_players,
        "num_dead_cells": args.num_dead_cells,
        "ai_period_ticks": args.ai_period_ticks, "max_ticks": args.max_ticks,
        "edge_alpha": args.edge_alpha, "connect_mode": args.connect_mode,
        "opponent": args.opponent, "dom_coef": args.dom_coef,
        "anchor_coef": args.anchor_coef,
        "radii": radii, "dead_frac": dead_frac, "init": args.init,
        "off_cliffs": args.off_cliffs, "rank_only": args.rank_only,
    }
    world = {k: cfg[k] for k in WORLD_KEYS}

    out = Path(args.out) if args.out else DEFAULT_CKPT_DIR / f"ring{args.ring}.json"
    rng = np.random.default_rng(args.seed)
    mean = x0.copy()
    sigma_mult = 1.0
    best_vec = x0.copy()
    best_fit = -np.inf
    start_gen = 0
    history: list[dict] = []
    seeds = rng.integers(0, 2**31 - 1, size=args.boards, dtype=np.int64)
    specs = _make_specs(radii, args.num_players, dead_frac,
                        args.num_dead_cells, args.max_ticks, seeds)

    if args.resume:
        blob = json.loads(Path(args.resume).read_text())
        assert blob["ring"] == args.ring, "checkpoint ring mismatch"
        mean = np.array(blob["mean"], dtype=np.float64)
        sigma_mult = float(blob["sigma_mult"])
        best_vec = np.array(blob["best_vector"], dtype=np.float64)
        best_fit = float(blob["best_fitness"])
        start_gen = int(blob["generation"])
        cfg = blob["config"]
        cfg.setdefault("radii", [cfg.get("radius", 7)])
        cfg.setdefault("dead_frac", None)
        history = blob.get("history", [])
        if "specs" in blob:
            specs = blob["specs"]
        else:  # back-compat: old single-scale checkpoint stored board_seeds
            specs = _make_specs(
                cfg["radii"], cfg["num_players"], cfg.get("dead_frac"),
                cfg.get("num_dead_cells", 15), cfg.get("max_ticks", 3000),
                blob.get("board_seeds", seeds),
            )
        out = Path(args.resume)
        print(f"resumed gen {start_gen}, best {best_fit:.4f}: "
              f"{describe_diff(args.ring, best_vec)}")

    if args.rank_only and args.ring != 1:
        ap.error("--rank-only requires ring 1")
    if args.rank_only and not cfg.get("rank_only"):
        ap.error("cannot switch an existing run to --rank-only")
    if cfg.get("off_cliffs"):  # a resumed run keeps its bounds
        lo, hi = off_cliffs(lo, hi)

    if cfg.get("rank_only"):
        lo, hi = ranking_bounds(names, mean, lo, hi)

    if args.confirm_pairs > 0:
        eval_radii = [int(r) for r in args.eval_radii.split(",") if r.strip()]
        if args.eval_opponent:
            cfg = {**cfg, "opponent": args.eval_opponent}
        if args.eval_suite:
            # Every player is scored in the same world. Until 2026-12-26 this
            # took the checkpoint's own training settings, so evolve_r0 was
            # scored on boards 1 to 9% blocked and ranked against players
            # scored on boards 22% blocked.
            if dead_frac is None:
                ap.error("--eval-suite needs --dead-frac: name the boards")
            cfg = {**cfg, **world}
        _confirm(best_vec, args.ring, cfg, args.confirm_pairs, args.seed,
                 radii=eval_radii if args.eval_suite else cfg["radii"],
                 dead_frac=cfg.get("dead_frac"),
                 fixed_dead=cfg.get("num_dead_cells", 15),
                 base_ticks=cfg.get("max_ticks", 3000),
                 emit_json=args.eval_suite, workers=args.workers)
        return

    sigma_frac = args.sigma if args.sigma > 0 else (0.10 if args.ring == 0 else 0.04)
    sigma0 = sigma_frac * (hi - lo)
    lam = max(args.pop, 4)
    mu = max(lam // 4, 2)
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w = w / w.sum()

    workers = args.workers
    if workers <= 0:
        import os
        workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    pool = None
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(workers)

    radii_tag = ",".join(str(r) for r in radii)
    dead_tag = f"frac{dead_frac:g}" if dead_frac else str(args.num_dead_cells)
    print(f"evolve ring{args.ring} vs {cfg['opponent']} | pop {lam} mu {mu} "
          f"| boards {len(specs)} (CRN, {2*len(specs)} games/cand) "
          f"| R={radii_tag} P={cfg['num_players']} dead={dead_tag} "
          f"ea={cfg['edge_alpha']:g} | workers {workers}")
    print(f"checkpoint: {out}")

    es_rng = np.random.default_rng(args.seed + 1000 + start_gen)
    try:
        for gen in range(start_gen + 1, args.generations + 1):
            t0 = time.time()
            cands = [mean.copy()]
            for _ in range(lam - 1):
                z = es_rng.standard_normal(len(mean))
                cands.append(np.clip(mean + sigma_mult * sigma0 * z, lo, hi))

            payloads = [
                {"vec": c.tolist(), "ring": args.ring, "idx": i,
                 "specs": specs, "cfg": cfg}
                for i, c in enumerate(cands)
            ]
            if pool is not None:
                results = pool.map(_eval_worker, payloads)
            else:
                results = [_eval_worker(p) for p in payloads]
            results.sort(key=lambda r: r["idx"])
            fits = np.array([r["fitness"] for r in results])

            order = np.argsort(-fits)
            gen_best_i = int(order[0])
            gen_best_fit = float(fits[gen_best_i])
            improved = gen_best_fit > best_fit
            if improved:
                best_fit = gen_best_fit
                best_vec = cands[gen_best_i].copy()

            # Rank-weighted recombination over this gen's elites PLUS the
            # best-ever genome (CRN makes its cached fitness comparable) —
            # anchors the mean so one bad generation can't walk it into a
            # losing region of a cliff-y fitness landscape.
            elite_pool = [(float(fits[i]), cands[i]) for i in order[:mu]]
            if np.isfinite(best_fit):
                elite_pool.append((best_fit, best_vec))
            elite_pool.sort(key=lambda p: -p[0])
            new_mean = np.zeros_like(mean)
            for wi, (_, e) in zip(w, elite_pool[:mu]):
                new_mean += wi * e
            mean = np.clip(new_mean, lo, hi)
            sigma_mult = min(max(sigma_mult * (1.05 if improved else 0.97),
                                 0.05), 3.0)

            r0 = results[0]  # unmutated mean — baseline drift check
            gb = results[gen_best_i]
            history.append({
                "gen": gen, "best_fit": gen_best_fit,
                "best_ever": best_fit,
                "mean_fit": float(fits.mean()),
                "mean_self": float(r0["fitness"]),
                "decisive": gb["decisive_frac"],
                "sigma": sigma_mult,
            })
            print(
                f"gen {gen:4d} | best {gen_best_fit:+.4f} "
                f"(ever {best_fit:+.4f}) | pop mean {fits.mean():+.4f} | "
                f"mean-genome {r0['fitness']:+.4f} | "
                f"win% {gb['score_mean']:.0%} dec% {gb['decisive_frac']:.0%} | "
                f"sigma {sigma_mult:.2f} | {time.time()-t0:.1f}s",
                flush=True,
            )
            if improved:
                print(f"      new best: {describe_diff(args.ring, best_vec)}",
                      flush=True)
            _save_ckpt(out, args.ring, names, mean, sigma_mult, best_vec,
                       best_fit, gen, specs, cfg, history)
            if args.replay_every and gen % args.replay_every == 0:
                try:
                    rname, rscore = _emit_replay(
                        best_vec, args.ring, specs, cfg, gen)
                    print(f"      replay → public/v2/replays/{rname} "
                          f"(score {rscore:g})", flush=True)
                except Exception as e:  # replay is decorative; never kill the run
                    print(f"      replay emit failed: {e}", flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted — checkpoint saved at last completed generation")
    finally:
        if pool is not None:
            pool.terminate()

    print(f"\nbest ever {best_fit:+.4f}: {describe_diff(args.ring, best_vec)}")
    print(f"checkpoint: {out}")
    print("next: holdout confirm with "
          f"--resume {out} --confirm-pairs 40, then Todd's eval_solvers.py")


if __name__ == "__main__":
    main()
