"""Unit and integration tests for human_sim, arena reward math, wac50.json, and PPO smoke."""

from __future__ import annotations

import json
import random
from pathlib import Path

import chess
import pytest

from src.arena import (
    StepRewardTracker,
    build_pgn_string,
    compute_terminal_reward,
    potential_phi,
    update_confirmed_peak,
)
from src.config import (
    DRAW_FROM_WINNING_PENALTY,
    DRAW_NON_SHARK_PENALTY,
    DRAW_SHARK_BONUS,
    EPISODE_BM_CAP,
    EPISODE_DRAMA_CAP,
    EPISODE_TRAP_CAP,
    LOSS_FROM_WINNING_PENALTY,
    LOSS_NORMAL_PENALTY,
    PROJECT_ROOT,
    TIERS,
    WIN_REWARD,
)
from src.human_sim import HumanSimOpponent
from src.types import CandidateMove
from src.uci_pool import StockfishEngine


def test_reward_monotonicity_and_throw_cliffs() -> None:
    """Verify exact Section 4.1 -1000 Draw-From-Winning and -1200 Loss-From-Winning cliffs."""
    assert LOSS_FROM_WINNING_PENALTY == -1200.0
    assert DRAW_FROM_WINNING_PENALTY == -1000.0
    assert LOSS_FROM_WINNING_PENALTY < DRAW_FROM_WINNING_PENALTY < LOSS_NORMAL_PENALTY < WIN_REWARD

    # Single-ply >= +500 triggers confirmed peak
    peak = update_confirmed_peak(-1e9, None, 520.0)
    assert peak == 520.0

    r_draw_win, dfw, lfw = compute_terminal_reward("draw", peak, 200.0, 40, [0.25, 0.25, 0.25, 0.25])
    assert r_draw_win == -1000.0
    assert dfw is True and lfw is False

    r_loss_win, dfw2, lfw2 = compute_terminal_reward("loss", peak, 200.0, 40, [0.25, 0.25, 0.25, 0.25])
    assert r_loss_win == -1200.0
    assert dfw2 is False and lfw2 is True

    # 2-consecutive-ply >= +300 triggers confirmed peak, single-ply 320 does NOT
    peak_1ply = update_confirmed_peak(-1e9, 100.0, 320.0)
    assert peak_1ply < 300.0
    peak_2ply = update_confirmed_peak(peak_1ply, 320.0, 310.0)
    assert peak_2ply == 310.0

    # Non-winning draws: -15 non-Shark, +10 Shark
    r_draw_nonshark, dfw3, _ = compute_terminal_reward("draw", 100.0, 50.0, 40, [0.3, 0.4, 0.2, 0.1])
    assert r_draw_nonshark == DRAW_NON_SHARK_PENALTY == -15.0
    assert dfw3 is False

    r_draw_shark, _, _ = compute_terminal_reward("draw", 100.0, 50.0, 40, [0.05, 0.10, 0.25, 0.60])
    assert r_draw_shark == DRAW_SHARK_BONUS == 10.0


def test_step_reward_caps_and_terminal_zeroing() -> None:
    """Verify Ng-Harada-Russell terminal-zeroed shaping and trap/drama caps."""
    tracker = StepRewardTracker()
    cand = CandidateMove(
        uci="e2e4",
        score_cp=50,
        delta_self_eff=10.0,
        poisoned_candy=45.0,
        refutation_narrowness=0.80,
        has_bait=True,
    )

    # Accumulate multiple trap & drama steps to verify hard episode caps (20.0 and 8.0)
    for ply in range(1, 12):
        tracker.compute_step(
            v_t=50.0,
            v_next=80.0,
            q_chosen=40.0,
            delta_self_eff=10.0,
            delta_max_cp=50.0,
            delta_opp_eff=300.0,
            cand=cand,
            board_before=None,
            board_after=None,
            move=None,
            ply=ply,
            clock_tell="long_tank",
            shark_prob=0.10,
            done=False,
        )

    assert tracker.s_trap <= EPISODE_TRAP_CAP + 1e-6
    assert tracker.s_drama <= EPISODE_DRAMA_CAP + 1e-6
    assert tracker.s_bm <= EPISODE_BM_CAP + 1e-6

    # Verify terminal-zeroed potential: done=True gives r_win == -Phi(v_t)
    t2 = StepRewardTracker()
    _, bd = t2.compute_step(
        v_t=120.0,
        v_next=999.0,
        q_chosen=120.0,
        delta_self_eff=0.0,
        delta_max_cp=30.0,
        delta_opp_eff=0.0,
        cand=None,
        board_before=None,
        board_after=None,
        move=None,
        ply=20,
        clock_tell="any",
        shark_prob=0.25,
        done=True,
        outcome="win",
        final_belief=[0.6, 0.2, 0.1, 0.1],
    )
    assert abs(bd["win"] - (-potential_phi(120.0))) < 1e-6
    assert bd["term"] == WIN_REWARD + 12.0


def test_wac50_legality() -> None:
    """Verify scripts/wac50.json has >=50 positions and 100% legal FENs and solution moves."""
    wac_path = PROJECT_ROOT / "scripts" / "wac50.json"
    assert wac_path.exists(), "scripts/wac50.json missing"
    data = json.loads(wac_path.read_text(encoding="utf-8"))
    assert len(data) >= 50
    for item in data:
        board = chess.Board(item["fen"])
        assert item["best_moves_uci"], f"Empty best_moves_uci for {item['id']}"
        for uci in item["best_moves_uci"]:
            mv = chess.Move.from_uci(uci)
            assert mv in board.legal_moves, f"Illegal move {uci} in {item['id']}"
        bm_mv = board.parse_san(item["bm_san"])
        assert bm_mv.uci() in item["best_moves_uci"]


def test_human_sim_all_tiers_and_clock() -> None:
    """Verify HumanSimOpponent produces legal moves & realistic clock across all 4 tiers."""
    board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 4 5")
    with StockfishEngine(threads=1, hash_mb=16) as engine:
        for tier in TIERS:
            opp = HumanSimOpponent(tier=tier, engine=engine, rng=random.Random(42))
            move, cpl, dt, info = opp.select_move(board, base_time_sec=300.0, rem_time_sec=280.0)
            assert move in board.legal_moves
            assert cpl >= 0.0
            assert 0.10 <= dt <= 100.0
            assert "gamma_t" in info


def test_pgn_export_legality() -> None:
    """Verify build_pgn_string produces valid PGN."""
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
        board.push_uci(uci)
    pgn = build_pgn_string(board, {"Event": "Test", "Result": "*"})
    assert "1. e4 e5 2. Nf3 Nc6" in pgn


def test_arena_integration_if_agent_ready() -> None:
    """Run a 2-game arena integration check once policy_net & ragebait_agent exist."""
    pytest.importorskip("src.policy_net")
    pytest.importorskip("src.ragebait_agent")
    from src.arena import ArenaGameSpec, run_arena_games
    from src.policy_net import RageBaitPolicyNet, RageBaitValueNet
    from src.ragebait_agent import RageBaitAgent

    pol = RageBaitPolicyNet()
    val = RageBaitValueNet()
    specs = [
        ArenaGameSpec(
            episode_id="test_w",
            agent_color=chess.WHITE,
            opponent_kind="human_sim",
            opponent_tier="Beginner",
            seed=11,
            max_plies=20,
        ),
        ArenaGameSpec(
            episode_id="test_b",
            agent_color=chess.BLACK,
            opponent_kind="stockfish_skill",
            opponent_tier="Beginner",
            opponent_skill=5,
            seed=12,
            max_plies=20,
            timed=False,
        ),
    ]
    eps = run_arena_games(
        specs,
        agent_factory=lambda eng: RageBaitAgent(engine=eng, policy_net=pol, value_net=val),
        workers=2,
        collect_transitions=True,
    )
    assert len(eps) == 2
    for ep in eps:
        assert ep.pgn
        assert ep.plies > 0
