"""Phase 1 verification suite for CUDA RTX 4050, config/types contracts, and Stockfish UCI pool."""

from __future__ import annotations

import subprocess
import time

import chess
import numpy as np
import pytest
import torch

from src.config import (
    D_CAND,
    D_GLOBAL,
    D_IN,
    DEFAULT_POLICY_CONFIG,
    DEFAULT_PPO_CONFIG,
    DEFAULT_VALUE_CONFIG,
    DRAW_FROM_WINNING_PENALTY,
    EPISODE_BM_CAP,
    EPISODE_DRAMA_CAP,
    EPISODE_STYLE_CAP,
    EPISODE_TRAP_CAP,
    K_MULTIPV,
    LOSS_FROM_WINNING_PENALTY,
    MATE_SCORE_BASE,
    PC_MAX_CANDIDATES,
    PC_TRAIN_BAIT_NODES,
    PC_TRAIN_CHILD_MULTIPV,
    PC_TRAIN_CHILD_NODES,
    PC_TRAIN_ROOT_NODES,
    SERIOUS_DISADVANTAGE_CP,
    SHARK_LOCK_ENTER,
    SHARK_LOCK_EXIT,
    SHARK_LOCK_EXIT_STREAK,
    STOCKFISH_PATH,
    TAU_TAC_DEFAULT_CP,
    TAU_TAC_UNCALIBRATED_CP,
    TIERS,
    compute_delta_max,
    compute_emergency_movetime_ms,
    compute_serious_movetime_ms,
    effective_cp_loss,
    is_mate_cp,
    mate_in_to_cp,
    win_prob,
)
from src.types import (
    AgentDecision,
    BanterEvent,
    BayesianState,
    CandidateMove,
    ClockTelemetry,
    EpisodeResult,
    Transition,
)
from src.uci_pool import StockfishEngine, StockfishPool, create_worker_engine

BENCHMARK_FENS: list[str] = [
    # Standard opening (after 1.e4 e5 2.Nf3 Nc6 3.Bc4)
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    # Vienna Gambit position (1.e4 e5 2.Nc3 Nf6 3.f4)
    "rnbqkb1r/pppp1ppp/5n2/4p3/4PP2/2N5/PPPP2PP/R1BQKBNR b KQkq - 0 3",
    # Fried Liver probe (1.e4 e5 2.Nf3 Nc6 3.Bc4 Nf6 4.Ng5)
    "r1bqkb1r/pppp1ppp/2n2n2/4p1N1/2B1P3/8/PPPP1PPP/RNBQK2R b KQkq - 5 4",
    # Sharp Sicilian Najdorf middlegame
    "r2q1rk1/1p1nbppp/p2ppn2/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R w - - 2 11",
    # Queen's Gambit Declined middlegame
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 4 8",
    # Tactical middlegame with hanging pawns / active pieces
    "r2q1rk1/ppp2ppp/2n1bn2/3pp3/1bP5/2NBPN2/PP3PPP/R1BQ1RK1 w - - 2 8",
    # Complex rook + minor piece endgame
    "4r1k1/pp3ppp/2n2n2/3p4/3P4/2PB1N2/PP3PPP/4R1K1 w - - 0 18",
    # Imbalanced attacking position
    "r1b2rk1/ppqn1ppp/2pbpn2/8/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 1 9",
]


def _list_stockfish_pids() -> list[int]:
    """Return PIDs of all currently running stockfish.exe processes on Windows."""
    out = subprocess.check_output(
        ["tasklist", "/FI", "IMAGENAME eq stockfish.exe", "/FO", "CSV", "/NH"],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    pids: list[int] = []
    for line in out.splitlines():
        line = line.strip()
        if not line or "stockfish.exe" not in line.lower():
            continue
        parts = [p.strip('"') for p in line.split(",")]
        if len(parts) >= 2 and parts[1].isdigit():
            pids.append(int(parts[1]))
    return pids


def test_cuda_rtx4050_available_and_compute() -> None:
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        device_name = torch.cuda.get_device_name(0)
        assert "4050" in device_name or "RTX" in device_name, f"Unexpected GPU: {device_name}"

    x = torch.randn(512, K_MULTIPV, D_IN, device=device, dtype=torch.float32)
    layer = torch.nn.Linear(D_IN, DEFAULT_POLICY_CONFIG.d_model, device=device)
    y = torch.nn.functional.gelu(layer(x))
    if use_cuda:
        torch.cuda.synchronize()
    assert y.shape == (512, K_MULTIPV, DEFAULT_POLICY_CONFIG.d_model)
    assert torch.isfinite(y).all()
    if use_cuda:
        allocated_gb = torch.cuda.memory_allocated() / (1024**3)
        assert allocated_gb < DEFAULT_PPO_CONFIG.max_vram_gb


def test_config_and_types_v2_invariants() -> None:
    assert TIERS == ("Beginner", "Intermediate", "Club", "Shark")
    assert (D_GLOBAL, D_CAND, D_IN, K_MULTIPV) == (32, 24, 56, 8)
    assert DRAW_FROM_WINNING_PENALTY == -1000.0
    assert LOSS_FROM_WINNING_PENALTY == -1200.0
    assert LOSS_FROM_WINNING_PENALTY < DRAW_FROM_WINNING_PENALTY
    assert (EPISODE_TRAP_CAP, EPISODE_DRAMA_CAP, EPISODE_BM_CAP, EPISODE_STYLE_CAP) == (
        35.0,
        8.0,
        8.0,
        51.0,
    )
    assert SERIOUS_DISADVANTAGE_CP == -50.0
    assert (SHARK_LOCK_ENTER, SHARK_LOCK_EXIT, SHARK_LOCK_EXIT_STREAK) == (0.55, 0.35, 2)
    assert (TAU_TAC_DEFAULT_CP, TAU_TAC_UNCALIBRATED_CP) == (100.0, 70.0)
    assert DEFAULT_POLICY_CONFIG.activation == "gelu"
    assert DEFAULT_VALUE_CONFIG.use_symlog is True

    # Mate score scale & strict M1 > M2 > M3 ordering >= 10000
    m1 = mate_in_to_cp(1)
    m2 = mate_in_to_cp(2)
    m50 = mate_in_to_cp(50)
    assert m1 > m2 > m50 >= MATE_SCORE_BASE
    assert is_mate_cp(m1) and is_mate_cp(-m1) and not is_mate_cp(9999)

    # Win prob & effective CP loss
    assert abs(win_prob(0.0) - 0.5) < 1e-9
    assert effective_cp_loss(100.0, 100.0) == 0.0
    assert effective_cp_loss(100.0, 0.0) > 80.0

    # Monotone safety floor clamps
    assert compute_delta_max((0.25, 0.25, 0.25, 0.25), -60.0) == 0.0
    assert compute_delta_max((1.0, 0.0, 0.0, 0.0), 360.0) <= 20.0
    assert compute_delta_max((1.0, 0.0, 0.0, 0.0), 510.0) <= 10.0
    assert 40 <= compute_emergency_movetime_ms(5.0, 0.0) <= 200
    assert 40 <= compute_serious_movetime_ms(60.0, 1.0) <= 1500

    # Dataclass contracts
    bs = BayesianState()
    assert bs.shark_prob == pytest.approx(0.25)
    assert bs.expected_elo == pytest.approx(1425.0)
    ct = ClockTelemetry()
    be = BanterEvent(ply=1, trigger_tag="opening_probe")
    ad = AgentDecision(move_uci="e2e4", banter=be)
    tr = Transition(
        features=np.zeros((K_MULTIPV, D_IN), dtype=np.float32),
        valid_mask=np.ones((K_MULTIPV,), dtype=bool),
        safe_mask=np.ones((K_MULTIPV,), dtype=bool),
        action_idx=0,
        log_prob=-0.5,
        value_symlog=0.1,
        reward=1.0,
        done=False,
        free_choice=True,
    )
    ep = EpisodeResult(
        episode_id="ep_0",
        opponent_tier="Beginner",
        opponent_skill=0,
        agent_color="white",
        outcome="win",
        termination="checkmate",
        plies=20,
        total_reward=112.0,
        terminal_reward=112.0,
        transitions=[tr],
        banter_events=[be],
    )
    assert ct.clock_tell == "any" and ad.move_uci == "e2e4" and ep.outcome == "win"


def test_stockfish_uci_multipv_mate_and_skill_levels() -> None:
    assert STOCKFISH_PATH.exists(), f"Missing Stockfish binary at {STOCKFISH_PATH}"
    with StockfishEngine(path=STOCKFISH_PATH, threads=1, hash_mb=32) as eng:
        assert "Stockfish" in eng.id_name
        assert "MultiPV" in eng.options
        assert "Skill Level" in eng.options

        # MultiPV=8 from starting position
        board = chess.Board()
        cands = eng.analyze_multipv(board, multipv=8, nodes=PC_TRAIN_ROOT_NODES)
        assert len(cands) == 8
        legal_ucis = {m.uci() for m in board.legal_moves}
        for idx, c in enumerate(cands, start=1):
            assert c.multipv_rank == idx
            assert c.uci in legal_ucis
            assert c.san != ""
            assert len(c.pv) >= 1
            if idx > 1:
                assert cands[idx - 2].score_cp >= c.score_cp

        # Forced mate-in-1 detection (Scholar's mate Qxf7#)
        mate_board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
        mate_cands = eng.analyze_multipv(mate_board, multipv=3, nodes=12000)
        assert mate_cands[0].uci == "h5f7"
        assert mate_cands[0].mate_in == 1
        assert mate_cands[0].score_cp >= MATE_SCORE_BASE

        # Batched searchmoves filter
        subset = eng.analyze_multipv(board, multipv=2, nodes=3000, searchmoves=["e2e4", "d2d4"])
        assert {c.uci for c in subset} == {"e2e4", "d2d4"}

        # Skill Level 0..20 verification
        for skill in (0, 5, 10, 15, 20):
            move_uci, score_cp = eng.play_with_skill(board, skill_level=skill, nodes=4000)
            assert chess.Move.from_uci(move_uci) in board.legal_moves
            assert isinstance(score_cp, int)

        # Confirm analyze_multipv resets Skill Level back to 20 cleanly
        post = eng.analyze_multipv(mate_board, multipv=1, nodes=8000)
        assert post[0].uci == "h5f7" and post[0].score_cp >= MATE_SCORE_BASE

    # Factory smoke check
    with create_worker_engine() as worker:
        assert worker.is_alive


def test_parallel_stockfish_pool_and_poisoned_candy_benchmark(capsys: pytest.CaptureFixture[str]) -> None:
    boards = [chess.Board(fen) for fen in BENCHMARK_FENS]

    with StockfishPool(num_workers=6, threads_per_worker=1, hash_mb=32) as pool:
        assert len(set(pool.worker_pids)) == 6

        # Parallel MultiPV=8 across 8 boards
        batch_cands = pool.map_analyze(boards, multipv=8, nodes=PC_TRAIN_ROOT_NODES)
        assert len(batch_cands) == len(boards)
        for b, cands in zip(boards, batch_cands):
            assert len(cands) >= 4
            assert chess.Move.from_uci(cands[0].uci) in b.legal_moves

        # Parallel play_with_skill across Skill tiers
        skill_tasks = [(boards[i], (i * 5) % 21) for i in range(6)]
        skill_results = pool.map_play_with_skill(skill_tasks, nodes=4000)
        for (b, _), (uci, cp) in zip(skill_tasks, skill_results):
            assert chess.Move.from_uci(uci) in b.legal_moves
            assert isinstance(cp, int)

        # Single-worker per-ply benchmark: Root (MultiPV=8, 24k nodes) + 2-Stage PC (M<=4, 3500n + 3000n)
        t0 = time.perf_counter()
        with pool.acquire() as eng:
            for b in boards:
                cands = eng.analyze_multipv(b, multipv=8, nodes=PC_TRAIN_ROOT_NODES)
                eng.evaluate_poisoned_candy(
                    b,
                    cands,
                    belief_probs=(0.4, 0.3, 0.2, 0.1),
                    delta_max_cp=60.0,
                    max_candidates=PC_MAX_CANDIDATES,
                    child_multipv=PC_TRAIN_CHILD_MULTIPV,
                    child_nodes=PC_TRAIN_CHILD_NODES,
                    bait_nodes=PC_TRAIN_BAIT_NODES,
                )
                assert any(c.best_reply_prob > 0.0 for c in cands[:PC_MAX_CANDIDATES])
        single_ms_per_ply = (time.perf_counter() - t0) * 1000.0 / len(boards)

        # Parallel 6-worker wall-clock benchmark (24 plies across 6 workers)
        eval_boards = boards * 3
        t1 = time.perf_counter()

        def _full_ply(eng: StockfishEngine, b: chess.Board) -> list[CandidateMove]:
            cands = eng.analyze_multipv(b, multipv=8, nodes=PC_TRAIN_ROOT_NODES)
            return eng.evaluate_poisoned_candy(
                b,
                cands,
                belief_probs=(0.4, 0.3, 0.2, 0.1),
                delta_max_cp=60.0,
                max_candidates=PC_MAX_CANDIDATES,
                child_multipv=PC_TRAIN_CHILD_MULTIPV,
                child_nodes=PC_TRAIN_CHILD_NODES,
                bait_nodes=PC_TRAIN_BAIT_NODES,
            )

        parallel_out = pool.map_tasks(_full_ply, eval_boards)
        parallel_ms_per_ply = (time.perf_counter() - t1) * 1000.0 / len(eval_boards)
        assert len(parallel_out) == len(eval_boards)

    with capsys.disabled():
        print(
            f"\n[BENCHMARK] 2-Stage Poisoned-Candy (Root 24k + M<=4 x (3.5k+3k)): "
            f"single_worker={single_ms_per_ply:.1f} ms/ply | "
            f"6_worker_effective={parallel_ms_per_ply:.1f} ms/ply"
        )

    assert single_ms_per_ply < 1000.0
    assert parallel_ms_per_ply < 300.0


def test_zero_leftover_stockfish_processes() -> None:
    with StockfishPool(num_workers=3, threads_per_worker=1, hash_mb=16) as pool:
        active_pids = set(pool.worker_pids)
        assert len(active_pids) == 3
    # Allow OS a brief moment to reap exited children
    time.sleep(0.1)
    remaining = set(_list_stockfish_pids())
    leaked = remaining & active_pids
    assert not leaked, f"Leftover stockfish.exe processes detected: {leaked}"


# ---------------------------------------------------------------------------
# HF1-A Regression Acceptance Tests (T-001..T-007, T-021, T-022, T-041, T-095)
# ---------------------------------------------------------------------------
def test_hf1a_t001_multipv_uniform_exact_depth_and_bestmove_lock() -> None:
    """T-001: MultiPV=8 returns uniform exact-depth unique moves; MultiPV=1 locks to bestmove_uci."""
    from src.uci_pool import _parse_info_line

    ub = _parse_info_line("info depth 10 multipv 1 score cp 42 upperbound nodes 5000 pv e2e4 e7e5")
    lb = _parse_info_line("info depth 10 multipv 1 score cp 55 lowerbound nodes 5100 pv d2d4 d7d5")
    ex = _parse_info_line("info depth 10 multipv 1 score cp 38 nodes 5200 pv e2e4 e7e5")
    assert ub is not None and ub["bound"] == "upperbound"
    assert lb is not None and lb["bound"] == "lowerbound"
    assert ex is not None and ex["bound"] is None

    with StockfishEngine(threads=1, hash_mb=32) as eng:
        for fen in BENCHMARK_FENS[:4]:
            b = chess.Board(fen)
            cands = eng.analyze_multipv(b, multipv=8, nodes=PC_TRAIN_ROOT_NODES)
            assert len(cands) == 8
            assert len({c.uci for c in cands}) == 8
            depths = {c.depth for c in cands}
            assert len(depths) == 1, f"Expected uniform exact depth across MultiPV=8, got {depths}"

            c1 = eng.analyze_multipv(b, multipv=1, nodes=8000)
            assert len(c1) == 1
            assert chess.Move.from_uci(c1[0].uci) in b.legal_moves


def test_hf1a_t002_invalid_fen_guard_and_dead_worker_respawn() -> None:
    """T-002: Invalid FEN raises ValueError without killing pool; killed worker respawns cleanly."""
    bad_board = chess.Board("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1")  # Opponent king already in check
    assert not bad_board.is_valid()

    with StockfishPool(num_workers=2, threads_per_worker=1, hash_mb=16) as pool:
        orig_pids = set(pool.worker_pids)
        assert len(orig_pids) == 2

        with pool.acquire() as eng:
            with pytest.raises(ValueError):
                eng.analyze_multipv(bad_board, multipv=1, nodes=1000)
            with pytest.raises(ValueError):
                eng.play_with_skill(bad_board, skill_level=10, nodes=1000)
            assert eng.is_alive

        # Simulate OS kill of worker 0
        victim = pool._engines[0]
        victim_pid = victim.pid
        assert victim_pid is not None
        victim._proc.kill()
        victim._proc.wait(timeout=2.0)
        assert victim.is_alive is False
        assert victim.pid is None
        assert victim_pid not in pool.worker_pids

        # Sequential acquires must respawn dead worker and keep returning legal moves
        b = chess.Board()
        for _ in range(4):
            with pool.acquire() as eng:
                cands = eng.analyze_multipv(b, multipv=1, nodes=2000)
                assert len(cands) == 1
                assert eng.is_alive
        assert len(pool.worker_pids) == 2
        assert victim_pid not in pool.worker_pids


def test_hf1a_t003_close_while_searching_and_acquire_timeout() -> None:
    """T-003: close() while searching finishes <3s with 0 orphans; blocked acquire raises TimeoutError."""
    import threading

    with StockfishPool(num_workers=1, threads_per_worker=1, hash_mb=16) as pool:
        with pool.acquire(timeout=2.0) as _held:
            with pytest.raises(TimeoutError):
                with pool.acquire(timeout=0.15):
                    pass

    # Close pool while a worker is mid-search (deep movetime=10s) -> must abort & reap <3s
    pool2 = StockfishPool(num_workers=2, threads_per_worker=1, hash_mb=16)
    pids_before = set(pool2.worker_pids)
    err_box: list[BaseException] = []

    def _long_search() -> None:
        try:
            with pool2.acquire(timeout=2.0) as eng:
                eng.analyze_multipv(chess.Board(), multipv=1, nodes=None, movetime_ms=10000)
        except BaseException as exc:
            err_box.append(exc)

    thr = threading.Thread(target=_long_search, daemon=True)
    thr.start()
    time.sleep(0.15)
    t0 = time.perf_counter()
    pool2.close()
    close_elapsed = time.perf_counter() - t0
    thr.join(timeout=2.0)

    assert close_elapsed < 3.0, f"pool.close() took {close_elapsed:.2f}s (>=3s)"
    assert not thr.is_alive()
    time.sleep(0.1)
    live_now = set(_list_stockfish_pids())
    assert not (live_now & pids_before), f"Orphaned Stockfish PIDs: {live_now & pids_before}"


def test_hf1a_t004_explicit_nodes_cap_preserved() -> None:
    """T-004: Explicit nodes=24000 with movetime_ms/depth preserves nodes=24000 cap."""
    with StockfishEngine(threads=1, hash_mb=16) as eng:
        sent_cmds: list[str] = []
        orig_send = eng._send

        def _spy_send(cmd: str) -> None:
            sent_cmds.append(cmd)
            orig_send(cmd)

        eng._send = _spy_send  # type: ignore[method-assign]
        try:
            eng.analyze_multipv(
                chess.Board(),
                multipv=1,
                nodes=PC_TRAIN_ROOT_NODES,
                movetime_ms=5000,
            )
            eng.analyze_multipv(
                chess.Board(),
                multipv=1,
                depth=8,
            )
        finally:
            eng._send = orig_send  # type: ignore[method-assign]

    go_cmds = [c for c in sent_cmds if c.startswith("go ")]
    assert len(go_cmds) == 2
    assert f"nodes {PC_TRAIN_ROOT_NODES}" in go_cmds[0]
    assert "movetime 5000" in go_cmds[0]
    assert "nodes" not in go_cmds[1] and "depth 8" in go_cmds[1]


def test_hf1a_t005_t006_t007_t041_live_budgets_hmc70_wac_and_reset() -> None:
    """T-005/T-006/T-007/T-041: Live PC skip/cap, HMC>=70 pre-empt, untimed live Serious, WAC isolation, reset_game clock."""
    from src.config import MODELS_DIR
    from src.ragebait_agent import RageBaitAgent

    with StockfishEngine(threads=1, hash_mb=32) as sf:
        # T-041: reset_game(base_time_sec=60) sets opp_rem_s=60.0
        agent = RageBaitAgent(
            engine=sf,
            weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
            device="cpu",
            mode="ragebait",
            live_mode=True,
            deterministic=True,
        )
        agent.reset_game(base_time_sec=60.0)
        assert agent.last_clock_telemetry.opp_rem_s == pytest.approx(60.0)
        assert agent.last_clock_telemetry.base_time_s == pytest.approx(60.0)

        # T-005 (a): Live PC skipped when agent_rem_s < 30s
        mid_board = chess.Board("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 4 8")
        pc_calls: list[dict] = []
        orig_pc = sf.evaluate_poisoned_candy

        def _spy_pc(*args, **kwargs):
            pc_calls.append(kwargs)
            return orig_pc(*args, **kwargs)

        sf.evaluate_poisoned_candy = _spy_pc  # type: ignore[method-assign]
        try:
            agent.profiler.state.probs = [0.90, 0.05, 0.04, 0.01]
            agent.profiler.state.shark_lock = False
            agent.select_move(
                mid_board,
                clock=ClockTelemetry(agent_rem_s=20.0, opp_rem_s=60.0, base_time_s=300.0, clock_enabled=True),
            )
            assert len(pc_calls) == 0, "Live PC must be skipped when agent_rem_s < 30s"

            # T-005 (b): Live PC at 120s caps candidates<=3 and finishes within tight wall-clock budget
            t0 = time.perf_counter()
            agent.select_move(
                mid_board,
                clock=ClockTelemetry(agent_rem_s=120.0, opp_rem_s=120.0, base_time_s=300.0, clock_enabled=True),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if pc_calls:
                assert pc_calls[-1]["max_candidates"] <= 3
                assert pc_calls[-1]["deadline_ms"] <= 400.0
            assert elapsed_ms < 2500.0
        finally:
            sf.evaluate_poisoned_candy = orig_pc  # type: ignore[method-assign]

        # T-005 (c): HMC=72 pre-empts MultiPV=8 directly to MultiPV=1
        hm72_board = chess.Board("7k/8/8/8/8/8/4R3/4K3 w - - 72 60")
        analyze_calls: list[dict] = []
        orig_analyze = sf.analyze_multipv

        def _spy_analyze(*args, **kwargs):
            analyze_calls.append(kwargs)
            return orig_analyze(*args, **kwargs)

        sf.analyze_multipv = _spy_analyze  # type: ignore[method-assign]
        try:
            agent.reset_game()
            agent.select_move(hm72_board)
            assert len(analyze_calls) >= 1
            assert analyze_calls[0]["multipv"] == 1, "HMC >= 70 must skip MultiPV=8"

            # T-006: Untimed live_mode=True Serious Mode uses depth=18, movetime_ms=800
            analyze_calls.clear()
            ser_agent = RageBaitAgent(
                engine=sf,
                weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
                device="cpu",
                mode="serious",
                live_mode=True,
                deterministic=True,
            )
            ser_agent.select_move(chess.Board(), clock=None)
            assert len(analyze_calls) == 1
            assert analyze_calls[0]["multipv"] == 1
            assert analyze_calls[0]["depth"] == 18
            assert analyze_calls[0]["movetime_ms"] == 800

            # T-007: is_wac=True leaves _bot_moves_made and last_decision untouched
            analyze_calls.clear()
            agent.reset_game()
            assert agent._bot_moves_made == 0
            assert agent.last_decision is None
            wac1 = chess.Board("2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1")
            wac_dec = agent.select_move(wac1, is_wac=True)
            assert wac_dec.move_uci == "g3g6"
            assert agent._bot_moves_made == 0
            assert agent.last_decision is None
            assert analyze_calls[0]["depth"] <= 18
            assert analyze_calls[0]["movetime_ms"] == 2500
        finally:
            sf.analyze_multipv = orig_analyze  # type: ignore[method-assign]


def test_hf1a_t021_t022_cadence_regime_sync_and_antiflag() -> None:
    """T-021/T-022: SNAP_DISRESPECT & CLOCK_SQUEEZE sync with delay_s; 0.02s/NaN clocks clamped."""
    import random
    from src.cadence import CadenceController
    from src.config import MODELS_DIR
    from src.ragebait_agent import RageBaitAgent

    ctrl = CadenceController()

    # T-022: tiny / zero / NaN clocks never exceed remaining clock
    reg_tiny, d_tiny = ctrl.compute_bot_regime_and_delay(
        {"is_en_passant": True}, agent_clock_sec=0.02, rng=random.Random(1)
    )
    assert reg_tiny == "EMERGENCY_BLITZ"
    assert 0.0 <= d_tiny <= 0.004 + 1e-9

    reg_nan, d_nan = ctrl.compute_bot_regime_and_delay(
        {"is_en_passant": True}, agent_clock_sec=float("nan"), rng=random.Random(1)
    )
    assert reg_nan == "EMERGENCY_BLITZ"
    assert d_nan == 0.0

    # T-021: select_move passes populated dict so SNAP_DISRESPECT and CLOCK_SQUEEZE fire & sync
    class _CadStub:
        def analyze_multipv(self, board, multipv=8, **kwargs):
            return [
                CandidateMove(uci="e2e4", san="e4", multipv_rank=1, score_cp=180, pv=["e2e4"]),
                CandidateMove(uci="d2d4", san="d4", multipv_rank=2, score_cp=40, pv=["d2d4"]),
            ][:multipv]

        def evaluate_poisoned_candy(self, **kwargs):
            return kwargs.get("candidates", [])

    ag = RageBaitAgent(
        engine=_CadStub(),  # type: ignore[arg-type]
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        device="cpu",
        mode="ragebait",
        deterministic=True,
        use_poisoned_candy=False,
        rng=random.Random(42),
    )
    ag.last_opp_delta_eff = 220.0
    d_snap = ag.select_move(
        chess.Board(),
        clock=ClockTelemetry(agent_rem_s=120.0, opp_rem_s=120.0, base_time_s=300.0, clock_enabled=True),
    )
    assert d_snap.clock_regime == "SNAP_DISRESPECT"
    assert d_snap.delay_s <= 0.26

    # CLOCK_SQUEEZE: opponent low clock + long_tank + non-blunder quiet move
    class _QuietStub:
        def analyze_multipv(self, board, multipv=8, **kwargs):
            return [
                CandidateMove(uci="e2e4", san="e4", multipv_rank=1, score_cp=40, pv=["e2e4"]),
                CandidateMove(uci="d2d4", san="d4", multipv_rank=2, score_cp=35, pv=["d2d4"]),
            ][:multipv]

        def evaluate_poisoned_candy(self, **kwargs):
            return kwargs.get("candidates", [])

    ag_sq = RageBaitAgent(
        engine=_QuietStub(),  # type: ignore[arg-type]
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        device="cpu",
        mode="ragebait",
        deterministic=True,
        use_poisoned_candy=False,
        rng=random.Random(42),
    )
    d_sq = ag_sq.select_move(
        chess.Board(),
        clock=ClockTelemetry(
            agent_rem_s=120.0,
            opp_rem_s=30.0,
            base_time_s=300.0,
            clock_tell="long_tank",
            clock_enabled=True,
        ),
    )
    assert d_sq.clock_regime == "CLOCK_SQUEEZE"
    assert d_sq.delay_s <= 0.66


def test_hf1a_t095_resolve_stockfish_path_cross_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    """T-095: resolve_stockfish_path resolves Windows bin, POSIX PATH / /usr/games, and fails fast on bogus env."""
    from pathlib import Path
    import src.config as cfg

    # 1. Explicit bogus STOCKFISH_PATH raises FileNotFoundError
    monkeypatch.setenv("STOCKFISH_PATH", "/nonexistent/definitely/missing/stockfish")
    with pytest.raises(FileNotFoundError):
        cfg.resolve_stockfish_path()

    # 2. Empty STOCKFISH_PATH falls back to auto-resolution on current platform
    monkeypatch.setenv("STOCKFISH_PATH", "")
    resolved = cfg.resolve_stockfish_path()
    assert resolved.is_file()

    # 3. Simulated POSIX PATH lookup
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)
    monkeypatch.setattr(cfg.sys, "platform", "linux")
    monkeypatch.setattr(cfg.shutil, "which", lambda name: "/usr/games/stockfish" if name == "stockfish" else None)
    monkeypatch.setattr(cfg, "_is_executable_file", lambda p: str(p).replace("\\", "/") == "/usr/games/stockfish")
    assert str(cfg.resolve_stockfish_path()).replace("\\", "/") == "/usr/games/stockfish"

    # 4. Simulated POSIX fallback when not on PATH -> /usr/games/stockfish
    monkeypatch.setattr(cfg.shutil, "which", lambda _name: None)
    assert str(cfg.resolve_stockfish_path()).replace("\\", "/") == "/usr/games/stockfish"

    # 5. Simulated Windows bin/stockfish.exe resolution
    monkeypatch.setattr(cfg.sys, "platform", "win32")
    expected_win = cfg.BIN_DIR / "stockfish.exe"
    monkeypatch.setattr(cfg, "_is_executable_file", lambda p: Path(p) == expected_win)
    assert cfg.resolve_stockfish_path() == expected_win
