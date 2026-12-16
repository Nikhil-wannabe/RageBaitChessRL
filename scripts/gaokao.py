"""Protocol 06 Chess Gaokao & Forensic A/B Verification Suite.

Evaluates:
(a) WAC-50 Tactical Gauntlet (>= 94% gate)
(b) Forensic PGN Engine Ladder vs Stockfish Skill 5 / 10 / 15 / 20
(c) Bayesian Convergence Benchmark across all 4 HumanSim tiers (Move-10 > 80% gate)
(d) 3-Way A/B Proof on held-out seeds: Trained Policy vs Init Policy vs Stockfish PV1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import chess
import numpy as np
import torch

from src.arena import ArenaGameSpec, run_arena_games
from src.config import GAOKAO_GAMES_DIR, MODELS_DIR, PROJECT_ROOT, TIERS
from src.human_sim import HumanSimOpponent
from src.policy_net import load_checkpoint
from src.ragebait_agent import RageBaitAgent
from src.uci_pool import StockfishEngine, StockfishPool


def run_wac_gauntlet(
    wac_path: Path,
    weights_path: Path,
    device: torch.device,
    workers: int = 6,
) -> dict[str, Any]:
    """Run WAC-55 tactical puzzle suite with depth=18 override (>= 94% gate)."""
    with wac_path.open("r", encoding="utf-8") as f:
        puzzles = json.load(f)

    policy_net, value_net, _ = load_checkpoint(weights_path, device=device)
    policy_net.eval()

    def _solve_one(engine: StockfishEngine, item: dict[str, Any]) -> dict[str, Any]:
        engine.new_game()
        board = chess.Board(item["fen"])
        agent = RageBaitAgent(
            engine=engine,
            policy_net=policy_net,
            value_net=value_net,
            device=device,
            mode="ragebait",
            deterministic=True,
            use_poisoned_candy=False,
            live_mode=False,
        )
        agent.reset_game()
        dec = agent.select_move(
            board,
            clock=None,
            deterministic=True,
            is_wac=True,
            depth_override=18,
        )
        passed = dec.move_uci in item["best_moves_uci"]
        return {
            "id": item["id"],
            "played_uci": dec.move_uci,
            "expected_uci": item["best_moves_uci"],
            "passed": passed,
            "tactical_override": dec.tactical_override,
        }

    with StockfishPool(num_workers=max(1, min(workers, len(puzzles)))) as pool:
        results = pool.map_tasks(_solve_one, puzzles)

    solved = sum(1 for r in results if r["passed"])
    acc = solved / max(1, len(results))
    return {
        "total": len(results),
        "solved": solved,
        "accuracy": round(acc, 4),
        "gate_passed": acc >= 0.94,
        "failures": [r for r in results if not r["passed"]],
    }


_LADDER_ECO_OPENINGS: tuple[tuple[str, ...], ...] = (
    ("e2e4", "e7e5"),
    ("e2e4", "c7c5"),
    ("e2e4", "e7e6"),
    ("e2e4", "c7c6"),
    ("d2d4", "d7d5"),
    ("d2d4", "g8f6"),
    ("c2c4", "e7e5"),
    ("g1f3", "d7d5"),
    ("e2e4", "d7d6"),
    ("d2d4", "e7e6"),
)


def run_engine_ladder(
    weights_path: Path,
    pgn_dir: Path,
    games_per_skill: int,
    seed: int,
    workers: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run Forensic PGN Engine Ladder vs Stockfish Skill 5, 10, 15, 20."""
    pgn_dir.mkdir(parents=True, exist_ok=True)
    policy_net, value_net, _ = load_checkpoint(weights_path, device=device)
    policy_net.eval()

    def _agent_factory(engine: StockfishEngine) -> RageBaitAgent:
        return RageBaitAgent(
            engine=engine,
            policy_net=policy_net,
            value_net=value_net,
            device=device,
            mode="ragebait",
            deterministic=True,
            use_poisoned_candy=True,
            live_mode=False,
        )

    skills = (5, 10, 15, 20)
    ladder_summary: dict[str, Any] = {}
    for skill in skills:
        tier_label = "Shark" if skill == 20 else ("Club" if skill == 15 else ("Intermediate" if skill == 10 else "Beginner"))
        specs = [
            ArenaGameSpec(
                episode_id=f"skill_{skill}_{i:03d}",
                agent_color=chess.WHITE if (i % 2 == 0) else chess.BLACK,
                opponent_kind="stockfish_skill",
                opponent_tier=tier_label,
                opponent_skill=skill,
                seed=seed + skill * 1000 + i,
                timed=False,
                deterministic=True,
                use_poisoned_candy=(skill < 20),
                opponent_nodes=12000,
                opening_uci=_LADDER_ECO_OPENINGS[(i // 2) % len(_LADDER_ECO_OPENINGS)],
                extra_headers={
                    "StockfishSkill": str(skill),
                    "AgentWeights": str(weights_path),
                },
            )
            for i in range(games_per_skill)
        ]
        episodes = run_arena_games(specs, _agent_factory, workers=workers, collect_transitions=False)
        for i, ep in enumerate(episodes):
            pgn_file = pgn_dir / f"skill_{skill}_game_{i:03d}.pgn"
            pgn_file.write_text(ep.pgn, encoding="utf-8")

        wins = sum(1 for e in episodes if e.outcome == "win")
        draws = sum(1 for e in episodes if e.outcome == "draw")
        losses = sum(1 for e in episodes if e.outcome == "loss")
        thrown = sum(1 for e in episodes if e.draw_from_winning or e.loss_from_winning or (e.confirmed_peak_cp >= 500.0 and e.outcome != "win"))
        serious_cnt = sum(1 for e in episodes if "SeriousMode \"True\"" in e.pgn)
        ladder_summary[f"skill_{skill}"] = {
            "games": len(episodes),
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "win_rate": round(wins / max(1, len(episodes)), 4),
            "non_loss_rate": round((wins + draws) / max(1, len(episodes)), 4),
            "thrown_wins": thrown,
            "serious_mode_games": serious_cnt,
            "agent_serious_nodes": 24000,
            "agent_serious_multipv": 1,
            "opponent_nodes": 12000,
            "opponent_multipv": 1,
        }
    return ladder_summary


def run_bayesian_benchmark(
    weights_path: Path,
    games_per_tier: int,
    seed: int,
    workers: int,
    device: torch.device,
) -> dict[str, Any]:
    """Benchmark Move-10 Bayesian classification accuracy across all 4 HumanSim tiers."""
    policy_net, value_net, _ = load_checkpoint(weights_path, device=device)
    policy_net.eval()

    def _agent_factory(engine: StockfishEngine) -> RageBaitAgent:
        return RageBaitAgent(
            engine=engine,
            policy_net=policy_net,
            value_net=value_net,
            device=device,
            mode="ragebait",
            deterministic=True,
            use_poisoned_candy=True,
            live_mode=False,
        )

    specs: list[ArenaGameSpec] = []
    for t_idx, tier in enumerate(TIERS):
        for i in range(games_per_tier):
            specs.append(
                ArenaGameSpec(
                    episode_id=f"bayes_{tier}_{i:03d}",
                    agent_color=chess.WHITE if (i % 2 == 0) else chess.BLACK,
                    opponent_kind="human_sim",
                    opponent_tier=tier,
                    seed=seed + 20000 + t_idx * 1000 + i,
                    timed=True,
                    deterministic=True,
                    max_plies=30,
                )
            )

    episodes = run_arena_games(specs, _agent_factory, workers=workers, collect_transitions=False)
    per_tier: dict[str, Any] = {}
    total_correct = 0
    total_eval = 0
    for tier in TIERS:
        tier_eps = [e for e in episodes if e.opponent_tier == tier]
        # Use move10_predicted_tier if reached >= 10 opponent moves, else final MAP tier
        correct = 0
        for ep in tier_eps:
            pred = ep.move10_predicted_tier or TIERS[max(range(4), key=lambda k: ep.final_belief[k])]
            if pred == tier:
                correct += 1
        total_correct += correct
        total_eval += len(tier_eps)
        per_tier[tier] = {
            "games": len(tier_eps),
            "move10_correct": correct,
            "accuracy": round(correct / max(1, len(tier_eps)), 4),
        }

    overall_acc = total_correct / max(1, total_eval)
    return {
        "overall_move10_accuracy": round(overall_acc, 4),
        "gate_passed": overall_acc > 0.80,
        "per_tier": per_tier,
    }


def _paired_significance(
    trained_vals: list[float],
    baseline_vals: list[float],
    n_resamples: int = 10000,
    rng_seed: int = 2026,
) -> dict[str, Any]:
    """Compute paired bootstrap 95% CI and one-sided sign-flip permutation p-value (H1: trained > baseline)."""
    if not trained_vals or len(trained_vals) != len(baseline_vals):
        return {
            "mean_diff": 0.0,
            "paired_wins": 0,
            "paired_ties": 0,
            "paired_losses": 0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_value": 1.0,
        }
    diffs = np.asarray(trained_vals, dtype=np.float64) - np.asarray(baseline_vals, dtype=np.float64)
    n = diffs.size
    obs_mean = float(np.mean(diffs))
    p_wins = int(np.sum(diffs > 1e-9))
    p_ties = int(np.sum(np.abs(diffs) <= 1e-9))
    p_losses = int(np.sum(diffs < -1e-9))

    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    signs = rng.choice([-1.0, 1.0], size=(n_resamples, n))
    perm_means = (diffs[None, :] * signs).mean(axis=1)
    p_val = float((np.sum(perm_means >= obs_mean - 1e-12) + 1) / (n_resamples + 1))

    return {
        "mean_diff": round(obs_mean, 4),
        "paired_wins": p_wins,
        "paired_ties": p_ties,
        "paired_losses": p_losses,
        "ci95_low": round(float(ci_low), 4),
        "ci95_high": round(float(ci_high), 4),
        "p_value": round(p_val, 6),
    }


def run_ab_proof(
    weights_path: Path,
    init_weights_path: Path,
    ab_games: int,
    seed: int,
    workers: int,
    device: torch.device,
) -> dict[str, Any]:
    """3-Way A/B Proof on held-out seeds: Trained vs Init vs Stockfish PV1."""
    trained_pol, trained_val, _ = load_checkpoint(weights_path, device=device)
    trained_pol.eval()
    init_pol, init_val, _ = load_checkpoint(init_weights_path, device=device)
    init_pol.eval()

    target_tiers = ("Beginner", "Intermediate", "Club")
    ab_seeds = [seed + 90000 + i * 17 for i in range(ab_games)]
    base_specs = [
        ArenaGameSpec(
            episode_id=f"ab_{i:03d}",
            agent_color=chess.WHITE if (i % 2 == 0) else chess.BLACK,
            opponent_kind="human_sim",
            opponent_tier=target_tiers[i % len(target_tiers)],
            seed=ab_seeds[i],
            timed=True,
            deterministic=True,
            use_poisoned_candy=True,
        )
        for i in range(ab_games)
    ]

    arms = {
        "trained_policy": lambda eng: RageBaitAgent(
            engine=eng,
            policy_net=trained_pol,
            value_net=trained_val,
            device=device,
            mode="ragebait",
            deterministic=True,
            use_poisoned_candy=True,
        ),
        "init_policy": lambda eng: RageBaitAgent(
            engine=eng,
            policy_net=init_pol,
            value_net=init_val,
            device=device,
            mode="ragebait",
            deterministic=True,
            use_poisoned_candy=True,
        ),
        "stockfish_pv1": lambda eng: RageBaitAgent(
            engine=eng,
            policy_net=trained_pol,
            value_net=trained_val,
            device=device,
            mode="serious",
            deterministic=True,
            use_poisoned_candy=False,
        ),
    }

    summary: dict[str, Any] = {
        "ab_seed_range": [ab_seeds[0], ab_seeds[-1]] if ab_seeds else [seed + 90000, seed + 90000],
    }
    arm_episodes: dict[str, list[Any]] = {}
    for arm_name, factory in arms.items():
        eps = run_arena_games(base_specs, factory, workers=workers, collect_transitions=False)
        arm_episodes[arm_name] = eps
        wins = sum(1 for e in eps if e.outcome == "win")
        thrown = sum(1 for e in eps if e.draw_from_winning or e.loss_from_winning or (e.confirmed_peak_cp >= 500.0 and e.outcome != "win"))
        trap_eps = sum(1 for e in eps if e.trap_reward > 0.0)
        traps = np.array([e.trap_reward for e in eps], dtype=np.float64)
        totals = np.array([e.total_reward for e in eps], dtype=np.float64)
        dramas = np.array([e.drama_reward for e in eps], dtype=np.float64)
        bms = np.array([e.bm_reward for e in eps], dtype=np.float64)
        plies = np.array([e.plies for e in eps], dtype=np.float64)
        summary[arm_name] = {
            "games": len(eps),
            "win_rate": round(wins / max(1, len(eps)), 4),
            "thrown_win_rate": round(thrown / max(1, len(eps)), 4),
            "blunder_induction_rate": round(trap_eps / max(1, len(eps)), 4),
            "mean_trap_reward": round(float(traps.mean()) if traps.size else 0.0, 4),
            "std_trap_reward": round(float(traps.std()) if traps.size else 0.0, 4),
            "mean_drama_reward": round(float(dramas.mean()) if dramas.size else 0.0, 4),
            "mean_bm_reward": round(float(bms.mean()) if bms.size else 0.0, 4),
            "mean_total_reward": round(float(totals.mean()) if totals.size else 0.0, 4),
            "std_total_reward": round(float(totals.std()) if totals.size else 0.0, 4),
            "mean_plies": round(float(plies.mean()) if plies.size else 0.0, 2),
        }

    tr_eps = arm_episodes["trained_policy"]
    in_eps = arm_episodes["init_policy"]
    pv_eps = arm_episodes["stockfish_pv1"]
    summary["significance"] = {
        "trained_vs_init": {
            "trap_reward": _paired_significance([e.trap_reward for e in tr_eps], [e.trap_reward for e in in_eps]),
            "total_reward": _paired_significance([e.total_reward for e in tr_eps], [e.total_reward for e in in_eps]),
        },
        "trained_vs_pv1": {
            "trap_reward": _paired_significance([e.trap_reward for e in tr_eps], [e.trap_reward for e in pv_eps]),
            "total_reward": _paired_significance([e.total_reward for e in tr_eps], [e.total_reward for e in pv_eps]),
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Protocol 06 Chess Gaokao & A/B Verification")
    parser.add_argument("--weights", type=Path, default=MODELS_DIR / "ragebait_policy_cycle_1.pt")
    parser.add_argument("--init-weights", type=Path, default=MODELS_DIR / "init.pt")
    parser.add_argument("--wac-path", type=Path, default=PROJECT_ROOT / "scripts" / "wac50.json")
    parser.add_argument("--report-out", type=Path, default=PROJECT_ROOT / "GAOKAO_REPORT.json")
    parser.add_argument("--pgn-dir", type=Path, default=GAOKAO_GAMES_DIR)
    parser.add_argument("--games-per-skill", type=int, default=20)
    parser.add_argument("--ab-games", type=int, default=36)
    parser.add_argument("--bayes-games-per-tier", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wac = run_wac_gauntlet(args.wac_path, args.weights, device=device, workers=args.workers)
    ladder = run_engine_ladder(
        args.weights,
        pgn_dir=args.pgn_dir,
        games_per_skill=args.games_per_skill,
        seed=args.seed,
        workers=args.workers,
        device=device,
    )
    bayes = run_bayesian_benchmark(
        args.weights,
        games_per_tier=args.bayes_games_per_tier,
        seed=args.seed,
        workers=args.workers,
        device=device,
    )
    ab = run_ab_proof(
        args.weights,
        init_weights_path=args.init_weights,
        ab_games=args.ab_games,
        seed=args.seed,
        workers=args.workers,
        device=device,
    )

    report = {
        "weights": str(args.weights),
        "init_weights": str(args.init_weights),
        "seed": args.seed,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "wac50": wac,
        "engine_ladder": ladder,
        "bayesian_convergence": bayes,
        "ab_proof": ab,
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    with args.report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
