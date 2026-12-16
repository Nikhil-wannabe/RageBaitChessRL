"""Comprehensive unit & RTX 4050 CUDA integration tests for RageBaitChessRL Phase 2 Policy Brain.

Verifies all RL_PSYCH_MATH.md v2.0 invariants (P0-3..P0-7, P1-1..P1-4):
- Bayesian opponent profiler (Stockfish Skill 20 convergence, 4-tier discrimination, clock gate, CUSUM, hysteresis)
- 56-dim candidate feature extractor (shapes, zero NaN/Inf)
- Decoupled RageBaitPolicyNet + RageBaitValueNet on RTX 4050 CUDA (exact params, latency <2ms, VRAM <2GB, FP16-safe mask)
- RageBaitAgent safety gates (Kill-Switch, Ratchet, Halfmove, Emergency Blitz, WAC Override, Anti-Draw Mask, Safe BM)
- Deterministic models/init.pt checkpoint + SHA-256 verification.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from src.bayesian_profiler import BayesianOpponentProfiler
from src.config import (
    BELIEF_FLOOR_EPS,
    D_IN,
    K_MULTIPV,
    MODELS_DIR,
    compute_delta_max,
)
from src.features import extract_candidate_features
from src.policy_net import (
    RageBaitPolicyNet,
    RageBaitValueNet,
    count_parameters,
    create_initial_checkpoint,
    load_checkpoint,
    sha256_file,
    symexp,
    symlog,
)
from src.ragebait_agent import RageBaitAgent
from src.types import BayesianState, CandidateMove, ClockTelemetry
from src.uci_pool import StockfishEngine


@pytest.fixture(scope="module")
def sf_engine():
    with StockfishEngine(threads=1, hash_mb=32) as eng:
        yield eng


# ---------------------------------------------------------------------------
# 1. Bayesian Opponent Profiler Tests (P0-3 & P1-3)
# ---------------------------------------------------------------------------
def test_bayesian_skill20_untimed_convergence_p0_3():
    """Stockfish Skill 20 untimed (dt=0.05s, 1.d4, t_exit=4, 3cp CPL) locks Shark >0.80 by Move 10."""
    profiler = BayesianOpponentProfiler()
    board = chess.Board()
    # Legal 10-move sequence for opponent (White) with synthetic Skill-20 low CPL
    moves_pairs = [
        ("d2d4", "d7d5"),
        ("c2c4", "e7e6"),
        ("b1c3", "g8f6"),
        ("c1g5", "f8e7"),
        ("e2e3", "e8g8"),
        ("g1f3", "h7h6"),
        ("g5h4", "b7b6"),
        ("c4d5", "f6d5"),
        ("h4e7", "d8e7"),
        ("c3d5", "e6d5"),
    ]
    for idx, (w_uci, b_uci) in enumerate(moves_pairs, start=1):
        in_book = idx <= 3  # leaves book at move 4
        state = profiler.update(
            board_before=board,
            opp_move=w_uci,
            opp_cpl_cp=3.0,
            opp_best_cp=25.0,
            opp_second_cp=-20.0,
            move_time_sec=0.05,  # engine speed -> must trigger alpha_clk = 0!
            base_time_sec=300.0,
            increment_sec=0.0,
            in_book=in_book,
        )
        board.push_uci(w_uci)
        board.push_uci(b_uci)
        assert not state.clock_active, "Engine-speed dt=0.05s must keep clock gate OFF"
        assert math.isclose(sum(state.probs), 1.0, abs_tol=1e-6)
        for p, eps in zip(state.probs, BELIEF_FLOOR_EPS):
            assert p >= eps - 1e-6

    print(f"\n[BAYES Skill-20 Move-10] probs={[round(x, 4) for x in state.probs]} shark_lock={state.shark_lock}")
    assert state.shark_prob > 0.80, f"Expected P(Shark) > 0.80 by Move 10, got {state.shark_prob:.4f}"
    assert state.shark_lock is True
    assert state.map_tier == "Shark"


def test_bayesian_four_tier_separation_and_gates():
    """All 4 tiers separate cleanly by Move 10, and constant clock/agent_left_book_first gates hold."""
    # Midgame board with plenty of non-trivial legal moves (non-recapture)
    mid_fen = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 4 8"
    board = chess.Board(mid_fen)
    legal_non_cap = [m for m in board.legal_moves if not board.is_capture(m)][0]

    tier_profiles = [
        # Realistic draws matching RL_PSYCH_MATH.md §1.2B 3-component mixtures + §1.2A.3 book depths
        ("Beginner", [15, 140, 210, 95, 180, 120, 250, 85, 160, 190], [1.8, 2.2, 1.5, 2.8, 1.2, 3.0, 2.1, 1.9, 2.5, 1.7], 2),
        ("Intermediate", [8, 12, 65, 14, 72, 10, 55, 18, 95, 48], [1.6, 2.5, 1.9, 2.1, 1.7, 2.4, 2.0, 1.8, 3.2, 2.8], 4),
        ("Club", [4, 18, 8, 32, 6, 12, 38, 9, 15, 24], [2.2, 2.8, 1.9, 2.4, 2.0, 2.6, 2.3, 1.8, 2.1, 2.5], 6),
        ("Shark", [2, 4, 1, 5, 3, 2, 4, 1, 3, 2], [0.6, 0.9, 1.1, 0.8, 1.2, 0.9, 1.0, 0.7, 3.1, 2.8], 8),
    ]

    for expected_tier, cpls, dts, book_depth in tier_profiles:
        prof = BayesianOpponentProfiler()
        for idx, (cpl, dt) in enumerate(zip(cpls, dts), start=1):
            st = prof.update(
                board_before=board,
                opp_move=legal_non_cap,
                opp_cpl_cp=float(cpl),
                opp_best_cp=20.0,
                opp_second_cp=-75.0,
                move_time_sec=dt,
                base_time_sec=300.0,
                in_book=(idx <= book_depth),
            )
        assert st.map_tier == expected_tier, f"Expected {expected_tier}, got {st.map_tier} ({st.probs})"

    # Constant clock gate (std < 0.15s by move 3 -> clock_active == False)
    prof_const = BayesianOpponentProfiler()
    for _ in range(4):
        st = prof_const.update(
            board_before=board,
            opp_move=legal_non_cap,
            opp_cpl_cp=10.0,
            opp_best_cp=0.0,
            opp_second_cp=-50.0,
            move_time_sec=1.00,
            agent_left_book_first=True,
        )
    assert st.clock_active is False
    assert st.book_exit_recorded is False


def test_bayesian_dual_trigger_cusum_and_hysteresis():
    """Verify Trigger A (5-move sharp burst), Trigger B (6-move quiet squeeze), and Shark hysteresis."""
    mid_fen = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 4 8"
    board = chess.Board(mid_fen)
    quiet_move = [m for m in board.legal_moves if not board.is_capture(m)][0]

    # Trigger A: Tactical precision burst after sandbagging as Beginner
    prof_a = BayesianOpponentProfiler()
    for _ in range(4):
        prof_a.update(board, quiet_move, opp_cpl_cp=240.0, opp_best_cp=0.0, opp_second_cp=-120.0)
    assert prof_a.state.shark_prob < 0.10
    for _ in range(5):
        st_a = prof_a.update(board, quiet_move, opp_cpl_cp=4.0, opp_best_cp=50.0, opp_second_cp=-90.0)
    assert st_a.cusum_triggered is True
    assert st_a.shark_prob >= 0.65
    assert st_a.shark_lock is True

    # Trigger B: Quiet positional squeeze (gamma = 0.50, avg <= 7.0, max <= 18.0)
    prof_b = BayesianOpponentProfiler()
    for _ in range(4):
        prof_b.update(board, quiet_move, opp_cpl_cp=260.0, opp_best_cp=0.0, opp_second_cp=-100.0)
    assert prof_b.state.shark_prob < 0.10
    for cpl in (5.0, 6.0, 4.0, 8.0, 5.0, 6.0):
        st_b = prof_b.update(board, quiet_move, opp_cpl_cp=cpl, opp_best_cp=10.0, opp_second_cp=5.0)
    assert st_b.cusum_triggered is True
    assert st_b.shark_prob >= 0.65
    assert st_b.shark_lock is True

    # Hysteresis: 2 consecutive non-trivial moves with P(Shark) < 0.35 releases shark_lock
    prof_b.update(board, quiet_move, opp_cpl_cp=350.0, opp_best_cp=0.0, opp_second_cp=-120.0)
    prof_b.update(board, quiet_move, opp_cpl_cp=350.0, opp_best_cp=0.0, opp_second_cp=-120.0)
    prof_b.update(board, quiet_move, opp_cpl_cp=350.0, opp_best_cp=0.0, opp_second_cp=-120.0)
    assert prof_b.state.shark_prob < 0.35
    assert prof_b.state.shark_lock is False


# ---------------------------------------------------------------------------
# 2. Feature Extraction Tests
# ---------------------------------------------------------------------------
def test_feature_extraction_shape_and_finiteness():
    board = chess.Board()
    cands = [
        CandidateMove(uci="e2e4", san="e4", multipv_rank=1, score_cp=30, moved_piece_value=1.0),
        CandidateMove(uci="d2d4", san="d4", multipv_rank=2, score_cp=25, delta_self_eff=5.0, moved_piece_value=1.0),
        CandidateMove(uci="g1f3", san="Nf3", multipv_rank=3, score_cp=20, delta_self_eff=10.0, moved_piece_value=3.0),
    ]
    belief = BayesianState()
    feats, valid = extract_candidate_features(board, cands, belief, clock=None, v_peak_conf=float("-inf"))
    assert feats.shape == (K_MULTIPV, D_IN)
    assert feats.dtype == np.float32
    assert valid.shape == (K_MULTIPV,)
    assert valid.dtype == np.bool_
    assert list(valid) == [True, True, True, False, False, False, False, False]
    assert np.isfinite(feats).all()
    assert float(np.abs(feats[3:]).sum()) == 0.0


# ---------------------------------------------------------------------------
# 3. Decoupled Policy & Value Net RTX 4050 CUDA + Checkpoint Tests
# ---------------------------------------------------------------------------
def test_policy_and_value_net_cuda_perf_vram_fp16_and_init_checkpoint():
    assert torch.cuda.is_available(), "CUDA RTX 4050 MUST be available"
    device = torch.device("cuda")

    policy_net = RageBaitPolicyNet().to(device)
    value_net = RageBaitValueNet().to(device)

    actor_params = count_parameters(policy_net)
    critic_params = count_parameters(value_net)
    assert actor_params == 297_857, f"Expected 297,857 actor params, got {actor_params}"
    assert critic_params == 87_010, f"Expected 87,010 critic params, got {critic_params}"
    assert next(policy_net.parameters()).is_cuda
    assert next(value_net.parameters()).is_cuda

    # symlog / symexp round-trip
    vals = torch.tensor([-1200.0, -1000.0, -50.0, 0.0, 100.0, 150.0], device=device)
    rt = symexp(symlog(vals))
    assert torch.allclose(rt, vals, atol=1e-3)

    # FP32 & FP16 safe masking check (P1-4)
    torch.manual_seed(123)
    x_f32 = torch.randn((4, K_MULTIPV, D_IN), device=device, dtype=torch.float32)
    safe_mask = torch.tensor(
        [
            [True, True, False, False, False, False, False, False],
            [True, False, False, False, False, False, False, False],
            [True, True, True, True, False, False, False, False],
            [True, False, True, False, False, False, False, False],
        ],
        device=device,
        dtype=torch.bool,
    )
    valid_mask = torch.tensor(
        [
            [True, True, True, True, False, False, False, False],
            [True, True, False, False, False, False, False, False],
            [True, True, True, True, True, False, False, False],
            [True, True, True, False, False, False, False, False],
        ],
        device=device,
        dtype=torch.bool,
    )

    for use_amp in (False, True):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = policy_net(x_f32, safe_mask=safe_mask, valid_mask=valid_mask)
            act, lp, ent, probs = policy_net.act(x_f32, safe_mask=safe_mask, deterministic=False, valid_mask=valid_mask)
            v_sym = value_net(x_f32, valid_mask=valid_mask)

        assert torch.isfinite(lp).all()
        assert torch.isfinite(ent).all()
        assert torch.isfinite(probs).all()
        assert torch.isfinite(v_sym).all()
        assert v_sym.shape == (4,)
        assert logits.shape == (4, K_MULTIPV)
        # Masked slots must have strictly 0 probability
        assert float(probs[~safe_mask].abs().max().item()) == 0.0
        # Chosen actions must always be inside safe_mask
        assert safe_mask.gather(1, act.unsqueeze(1)).all()
        # Single-safe-action row (row 1) must have 0 entropy
        assert abs(float(ent[1].item())) < 1e-5

    # Latency benchmark (B=1, warmed up, synced CUDA timing)
    x_single = torch.randn((1, K_MULTIPV, D_IN), device=device, dtype=torch.float32)
    m_single = torch.tensor([[True, True, True, True, False, False, False, False]], device=device)
    with torch.no_grad():
        for _ in range(30):
            policy_net.act(x_single, m_single, deterministic=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_iters = 200
        for _ in range(n_iters):
            policy_net.act(x_single, m_single, deterministic=True)
        torch.cuda.synchronize()
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    # Peak VRAM benchmark on B=512 forward + backward step
    torch.cuda.reset_peak_memory_stats(device)
    x_big = torch.randn((512, K_MULTIPV, D_IN), device=device, dtype=torch.float32)
    m_big = torch.ones((512, K_MULTIPV), device=device, dtype=torch.bool)
    actions_big = torch.zeros((512,), device=device, dtype=torch.long)
    lp_b, ent_b, _ = policy_net.evaluate_actions(x_big, m_big, actions_big, valid_mask=m_big)
    val_b = value_net(x_big, valid_mask=m_big)
    loss = (-lp_b.mean() - 0.01 * ent_b.mean()) + val_b.pow(2).mean()
    loss.backward()
    torch.cuda.synchronize()
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    # Save & verify deterministic models/init.pt checkpoint
    init_path = MODELS_DIR / "init.pt"
    saved_path, digest, byte_size = create_initial_checkpoint(init_path, seed=42)
    assert saved_path.exists()
    assert byte_size > 1_000_000
    assert digest == sha256_file(saved_path)
    p_loaded, v_loaded, meta = load_checkpoint(saved_path, device=device)
    assert v_loaded is not None
    assert meta["seed"] == 42
    assert count_parameters(p_loaded) == 297_857
    assert count_parameters(v_loaded) == 87_010

    print(
        f"\n[CUDA METRICS] device={torch.cuda.get_device_name(0)} "
        f"actor_params={actor_params} critic_params={critic_params} total={actor_params + critic_params} "
        f"latency_ms={avg_ms:.3f} peak_vram_mb={peak_vram_mb:.2f} "
        f"init_pt_bytes={byte_size} sha256={digest}"
    )
    assert avg_ms < 2.0, f"Forward latency {avg_ms:.3f} ms exceeded 2.0 ms budget"
    assert peak_vram_mb < 2048.0, f"Peak VRAM {peak_vram_mb:.2f} MB exceeded 2.0 GB cap"


# ---------------------------------------------------------------------------
# 4. RageBaitAgent Safety Invariants (P0-5, P0-6, P1-2)
# ---------------------------------------------------------------------------
def test_agent_serious_mode_kill_switches_and_emergency_clock(sf_engine):
    agent = RageBaitAgent(engine=sf_engine, weights_path=MODELS_DIR / "init.pt", mode="ragebait", deterministic=True)

    # (a) Disadvantage < -50 cp (White down a full Queen)
    agent.reset_game()
    b_down = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1")
    d_down = agent.select_move(b_down)
    assert d_down.serious_mode is True
    assert d_down.chosen_index == 0
    assert chess.Move.from_uci(d_down.move_uci) in b_down.legal_moves

    # (b) SharkLock >= 0.55 triggers Serious Mode even in equal position
    agent.reset_game()
    agent.profiler.state.probs = [0.05, 0.10, 0.15, 0.70]
    agent.profiler.state.shark_lock = True
    b_eq = chess.Board()
    d_shark = agent.select_move(b_eq)
    assert d_shark.serious_mode is True
    assert d_shark.chosen_index == 0

    # (c) Anti-Throw Ratchet: confirmed peak +420 cp, eval drops to +240 cp -> Serious Mode
    agent.reset_game()
    agent.v_peak_conf = 420.0
    b_small_edge = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1")
    d_ratchet = agent.select_move(b_small_edge)
    assert d_ratchet.serious_mode is True
    assert d_ratchet.chosen_index == 0

    # (d) Halfmove >= 50 when winning (V1 >= +200 cp) -> Serious Mode (valid non-check FEN!)
    agent.reset_game()
    b_hm50 = chess.Board("7k/8/8/8/8/8/4R3/4K3 w - - 52 60")
    assert b_hm50.is_valid()
    d_hm50 = agent.select_move(b_hm50)
    assert d_hm50.serious_mode is True
    assert d_hm50.chosen_index == 0

    # (e) Emergency Blitz clock (< 15s) -> Serious Mode + fast movetime cap (no hang!)
    agent.reset_game()
    clk_emerg = ClockTelemetry(agent_rem_s=6.0, opp_rem_s=60.0, base_time_s=300.0, inc_s=0.0, clock_enabled=True)
    t0 = time.perf_counter()
    d_emerg = agent.select_move(chess.Board(), clock=clk_emerg)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert d_emerg.serious_mode is True
    assert d_emerg.clock_regime == "EMERGENCY_BLITZ"
    assert d_emerg.delay_s <= 0.20
    assert elapsed_ms < 1000.0


def test_agent_wac_tactical_override(sf_engine):
    """Classic WAC-001 tactical queen sacrifice (Qg6! winning) forces tactical_override & exact PV1."""
    agent = RageBaitAgent(engine=sf_engine, weights_path=MODELS_DIR / "init.pt", mode="ragebait", deterministic=True)
    # WAC.001: 2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1 -> best move Qg6 (g3g6)
    wac1 = chess.Board("2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1")
    dec = agent.select_move(wac1, is_wac=True)
    assert dec.tactical_override is True
    assert dec.chosen_index == 0
    assert dec.move_uci == "g3g6", f"Expected WAC-001 Qg6 (g3g6), got {dec.move_uci}"


def test_agent_strict_clamps_zero_stalemate_zero_repetition_and_safe_bm(sf_engine):
    # Verify strict monotone winning clamps in compute_delta_max
    b_beg = [0.90, 0.05, 0.04, 0.01]
    assert compute_delta_max(b_beg, 310.0) <= 45.0
    assert compute_delta_max(b_beg, 360.0) <= 20.0
    assert 360.0 - compute_delta_max(b_beg, 360.0) >= 300.0
    assert 515.0 - compute_delta_max(b_beg, 515.0) >= 500.0
    assert 720.0 - compute_delta_max(b_beg, 720.0) >= 650.0

    agent = RageBaitAgent(engine=sf_engine, weights_path=MODELS_DIR / "init.pt", mode="ragebait", deterministic=True)

    # Zero-Stalemate mask: K on f6, Q on g5 vs k on h8 -> Qg7/Qf7 stalemate or Kf7 vs Qg6 stalemate
    # 7k/8/5K2/6Q1/8/8/8/8 w - - 0 1 -> g5g6 is NOT stalemate (Kh7), g5f6 illegal, g5h6 is check;
    # 7k/5Q2/6K1/8/8/8/8/8 w - - 0 1 -> Qf8# mate, Qg7# mate;
    # Position where one legal move immediately stalemates Black:
    # 7k/8/6K1/5Q2/8/8/8/8 w - - 0 1 -> Qf7 is STALEMATE! (Black king on h8 has no legal moves)
    b_stale = chess.Board("7k/8/6K1/5Q2/8/8/8/8 w - - 0 1")
    agent.reset_game()
    dec_s = agent.select_move(b_stale)
    assert chess.Move.from_uci(dec_s.move_uci) in b_stale.legal_moves
    b_after = b_stale.copy()
    b_after.push_uci(dec_s.move_uci)
    assert not b_after.is_stalemate(), "Agent MUST NEVER stalemate in a winning position"
    for c in dec_s.candidates:
        if c.uci == "f5f7":
            assert c.is_stalemate_after is True
            assert c.safe_mask is False

    # Zero-Repetition-2 mask: build a valid winning position with an existing repetition in move_stack
    b_rep = chess.Board("7k/8/8/8/8/8/4Q3/4K3 w - - 0 1")
    assert b_rep.is_valid()
    b_rep.push_uci("e2d2")
    b_rep.push_uci("h8g8")
    b_rep.push_uci("d2e2")
    b_rep.push_uci("g8h8")
    # Now e2d2 would create a 2nd repetition of the position after 1.Qd2!
    agent.reset_game()
    agent.profiler.state.probs = [0.80, 0.10, 0.08, 0.02]
    dec_r = agent.select_move(b_rep)
    b_rep_after = b_rep.copy(stack=True)
    b_rep_after.push_uci(dec_r.move_uci)
    assert not b_rep_after.is_repetition(2), "Winning agent MUST block is_repetition(2)"
    for c in dec_r.candidates:
        if c.creates_repetition_2:
            assert c.safe_mask is False

    # Safe Endgame BM #1: Safe En Passant in crushing (+900+) position with P(Shark) < 0.35
    b_ep = chess.Board("4k3/8/8/3pP3/8/8/4Q3/4K3 w - d6 0 1")
    agent.reset_game()
    agent.profiler.state.probs = [0.80, 0.10, 0.08, 0.02]
    dec_ep = agent.select_move(b_ep)
    ep_cands = [c for c in dec_ep.candidates if c.is_en_passant]
    assert len(ep_cands) >= 1, "Expected legal en passant e5d6 in MultiPV candidates"
    assert ep_cands[0].bm_eligible is True
    assert ep_cands[0].safe_mask is True

    # Safe Endgame BM #2: Smothered Knight underpromotion checkmate-in-1 (f7f8n#)
    b_kn = chess.Board("6bn/5Ppk/6pp/4K3/8/8/8/8 w - - 0 1")
    agent.reset_game()
    agent.profiler.state.probs = [0.80, 0.10, 0.08, 0.02]
    dec_kn = agent.select_move(b_kn)
    assert dec_kn.move_uci == "f7f8n", f"Expected smothered Knight underpromo f7f8n#, got {dec_kn.move_uci}"
    kn_cand = dec_kn.candidates[dec_kn.chosen_index]
    assert kn_cand.is_underpromotion_knight is True
    assert kn_cand.bm_eligible is True

    # Verify all agent modes produce legal moves
    for mode in ("ragebait", "serious", "pv1", "untrained"):
        ag = RageBaitAgent(engine=sf_engine, weights_path=MODELS_DIR / "init.pt", mode=mode, deterministic=True)
        d = ag.select_move(chess.Board())
        assert chess.Move.from_uci(d.move_uci) in chess.Board().legal_moves
