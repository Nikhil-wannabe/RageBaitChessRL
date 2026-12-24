"""Phase 1 tests: high-frequency slot-interpolated banter, endgame BM farming, & CPU inference."""

from __future__ import annotations

import random
import re

import chess
import pytest
import torch

from src.banter import BanterEngine
from src.cadence import CadenceController
from src.config import (
    BANTER_DEDUP_WINDOW,
    BOT_MOODS,
    HUMILIATION_CORPUS_PATH,
    HUMILIATION_TRIGGERS,
    K_MULTIPV,
    MODELS_DIR,
    mate_in_to_cp,
)
from src.policy_net import count_parameters, load_checkpoint
from src.probe_book import ProbeBook
from src.ragebait_agent import RageBaitAgent, _estimate_ply
from src.types import AgentDecision, BanterEvent, CandidateMove, ClockTelemetry
from src.uci_pool import StockfishEngine

_RAW_ENUM_RE = re.compile(r"STYLE_|TELL:|[{}]|\bNone\b")


@pytest.fixture(scope="module")
def sf_engine() -> StockfishEngine:
    engine = StockfishEngine()
    try:
        yield engine
    finally:
        engine.close()


class _FastGameStubEngine:
    """Fast deterministic legal-move engine stub for 45-move banter rate & dedup testing."""

    def analyze_multipv(
        self,
        board: chess.Board,
        multipv: int = 8,
        searchmoves: list[str] | None = None,
        **kwargs,
    ) -> list[CandidateMove]:
        moves = list(board.legal_moves)
        if searchmoves:
            allowed = set(searchmoves)
            moves = [m for m in moves if m.uci() in allowed] or moves
        # Prefer safe non-drawing moves
        scored: list[tuple[int, chess.Move]] = []
        for idx, mv in enumerate(moves[: max(multipv, 8)]):
            sim = board.copy(stack=True)
            sim.push(mv)
            if sim.is_checkmate():
                score = 10990
            elif sim.is_stalemate() or sim.is_repetition(2):
                score = 0
            elif board.is_capture(mv):
                score = 120 - idx * 5
            elif board.gives_check(mv):
                score = 95 - idx * 5
            else:
                score = 45 - idx * 4
            scored.append((score, mv))
        scored.sort(key=lambda x: -x[0])
        cands: list[CandidateMove] = []
        for rank, (sc, mv) in enumerate(scored[:multipv], start=1):
            cands.append(
                CandidateMove(
                    uci=mv.uci(),
                    san=board.san(mv),
                    multipv_rank=rank,
                    score_cp=sc,
                    mate_in=1 if sc >= 10000 else None,
                    pv=[mv.uci()],
                    is_capture=board.is_capture(mv),
                    is_check=board.gives_check(mv),
                    is_en_passant=board.is_en_passant(mv),
                    is_underpromotion_knight=(mv.promotion == chess.KNIGHT),
                )
            )
        return cands

    def evaluate_poisoned_candy(self, **kwargs):
        return kwargs.get("candidates", [])


def test_corpora_loaded_and_slot_interpolation_clean() -> None:
    """Both corpora load (>=450 unique lines), all 14 triggers interpolate cleanly with zero leaks."""
    assert HUMILIATION_CORPUS_PATH.exists()
    engine = BanterEngine()
    assert len(engine.lines) >= 500

    loaded_triggers = {str(line.get("trigger_event", "")) for line in engine.lines}
    for trig in HUMILIATION_TRIGGERS:
        assert trig in loaded_triggers, f"Missing humiliation trigger {trig!r}"

    rng = random.Random(7)
    full_slots = {
        "move_san": "Nxf7",
        "cpl_loss": 240,
        "think_sec": 5.3,
        "piece": "Queen",
        "square": "d5",
        "inferred_tier": "Intermediate",
        "promo_piece": "Knight",
        "eval_pawns": "+9.5",
    }
    null_slots = {k: None for k in full_slots}

    for trig in HUMILIATION_TRIGGERS:
        for slot_arg in (full_slots, null_slots, None):
            ev = engine.select_banter(
                trigger_event=trig,
                target_tier="Intermediate",
                clock_tell="any",
                rng=rng,
                ply=14,
                move_uci="f3g5",
                eval_cp=250,
                slots=slot_arg,
            )
            assert isinstance(ev, BanterEvent)
            assert ev.text.strip() != ""
            assert ev.mood in BOT_MOODS
            assert not _RAW_ENUM_RE.search(ev.text), f"Leaked token in {ev.text!r}"
            assert "icbm" not in ev.text.lower()


def test_high_frequency_banter_rate_and_40_move_dedup() -> None:
    """Over 42 realistic bot moves: >=85% banter rate, 0 repeats in 40-move window, clean slots."""
    stub = _FastGameStubEngine()
    agent = RageBaitAgent(
        engine=stub,
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        device="cpu",
        mode="ragebait",
        deterministic=True,
        use_poisoned_candy=False,
        rng=random.Random(101),
    )
    agent.profiler.state.probs = [0.75, 0.15, 0.08, 0.02]

    # Realistic 42-bot-move simulation alternating opponent tells/CPL profiles + quiet moves
    board = chess.Board()
    # Start with Vienna Gambit opening so opening_name gets populated
    opening_pairs = [
        ("e2e4", "e7e5"),
        ("b1c3", "g8f6"),
    ]
    bot_moves = 0
    banter_hits = 0
    recent_ids: list[str] = []

    scenario_cycle = [
        (0.0, 2.0),    # accurate
        (35.0, 1.8),   # inaccuracy >= 20
        (95.0, 2.2),   # mistake >= 80
        (240.0, 1.5),  # blunder >= 200
        (10.0, 6.5),   # long tank > 4.0s
        (130.0, 0.25), # rage premove < 0.6s
        (5.0, 1.9),    # quiet neutral
        (12.0, 2.1),   # quiet neutral
    ]

    for w_uci, b_uci in opening_pairs:
        board.push_uci(w_uci)
        agent.observe_opponent_move(
            board_before=board,
            opp_move=b_uci,
            move_time_sec=1.6,
            precomputed_opp_eval={"best_eval_cp": 20.0, "chosen_eval_cp": 15.0, "raw_cpl_cp": 5.0},
        )
        board.push_uci(b_uci)

    step = 0
    while bot_moves < 42:
        if board.is_game_over():
            # Continue on a fresh middlegame board without resetting agent dedup history
            board = chess.Board("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 4 8")
        dec = agent.select_move(board, clock=ClockTelemetry(agent_rem_s=240.0, opp_rem_s=220.0))
        assert isinstance(dec, AgentDecision)
        assert dec.bot_mood in BOT_MOODS
        assert chess.Move.from_uci(dec.move_uci) in board.legal_moves
        if bot_moves == 0:
            assert dec.opening_name != "", "Expected opening_name to be classified"

        bot_moves += 1
        if dec.banter is not None:
            banter_hits += 1
            assert dec.banter_text == dec.banter.text
            assert dec.banter_text.strip() != ""
            assert not _RAW_ENUM_RE.search(dec.banter_text), f"Bad banter text: {dec.banter_text!r}"
            assert dec.banter_debug is not None
            for req_key in ("trigger", "line_id", "pillar", "mood", "clock_tell", "tier", "slots"):
                assert req_key in dec.banter_debug
            lid = dec.banter_debug["line_id"]
            assert lid not in recent_ids[-BANTER_DEDUP_WINDOW:], (
                f"Repeated line_id {lid!r} inside {BANTER_DEDUP_WINDOW}-move sliding window!"
            )
            recent_ids.append(lid)
        else:
            assert dec.banter_text == ""
            assert dec.banter_debug is None

        board.push_uci(dec.move_uci)
        if board.is_game_over():
            continue

        # Play a legal opponent reply with varied CPL and move time
        opp_moves = list(board.legal_moves)
        opp_mv = opp_moves[step % len(opp_moves)]
        cpl_val, dt_val = scenario_cycle[step % len(scenario_cycle)]
        agent.observe_opponent_move(
            board_before=board,
            opp_move=opp_mv,
            move_time_sec=dt_val,
            precomputed_opp_eval={
                "best_eval_cp": 10.0,
                "chosen_eval_cp": 10.0 - cpl_val,
                "raw_cpl_cp": cpl_val,
            },
        )
        board.push(opp_mv)
        step += 1

    banter_rate = banter_hits / float(bot_moves)
    assert banter_rate >= 0.85, f"Expected >= 85% banter rate, got {banter_rate:.1%}"
    assert banter_rate <= 0.96, f"Expected <= 96% banter rate, got {banter_rate:.1%}"


def test_endgame_bm_knight_and_queen_promotion_farming_15_positions(sf_engine: StockfishEngine) -> None:
    """Across 15 winning positions (>= +900 cp, non-Shark), farm =Q and =N with 0 stalemates/reps."""
    # Each tuple: (fen, preset_bm_promotions_done)
    # All 15 FENs are strictly valid FIDE positions with eval >= +900 cp and legal promotions or passed pawns.
    positions: list[tuple[str, int]] = [
        ("8/P6k/5K2/8/8/8/4R3/8 w - - 0 40", 0),          # M2 crushing -> a7a8q (=Q)
        ("8/P6k/5K2/8/8/8/4R3/8 w - - 0 40", 1),          # M2 crushing -> a7a8n (=N)
        ("8/1P5k/5K2/8/8/8/4R3/8 w - - 0 40", 0),         # M2 crushing -> b7b8q (=Q)
        ("8/1P5k/5K2/8/8/8/4R3/8 w - - 0 40", 1),         # M2 crushing -> b7b8n (=N)
        ("8/P6k/5K2/8/8/8/4Q3/8 w - - 0 40", 0),          # Queen + pawn on a7 -> =Q
        ("8/P6k/5K2/8/8/8/4Q3/8 w - - 0 40", 1),          # Queen + pawn on a7 -> =N
        ("8/1P5k/5K2/8/8/8/3Q1Q2/8 w - - 0 40", 0),       # Already 2 Queens -> prefers =N
        ("8/P5k1/4K3/8/8/8/3Q4/8 w - - 0 40", 0),         # a7a8q (=Q)
        ("8/P5k1/4K3/8/8/8/3Q4/8 w - - 0 40", 1),         # a7a8q / a7a8n
        ("6k1/2P5/5Kp1/8/8/8/3Q4/8 w - - 0 40", 0),       # c7c8q (=Q)
        ("6k1/2P5/5Kp1/8/8/8/3Q4/8 w - - 0 40", 1),       # c7c8n (=N)
        ("8/3P3k/5K2/8/8/8/2R2Q2/8 w - - 0 40", 0),       # d7d8q (=Q)
        ("8/3P3k/5K2/8/8/8/2R2Q2/8 w - - 0 40", 1),       # d7d8n (=N)
        ("8/8/P3K2k/8/8/8/4R3/8 w - - 0 40", 0),          # Passed pawn advance a6a7 (non-M1)
        ("8/8/1P5k/5K2/8/8/2Q5/8 w - - 0 40", 0),         # Passed pawn advance b6b7
    ]
    assert len(positions) == 15

    agent = RageBaitAgent(
        engine=sf_engine,
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        mode="ragebait",
        deterministic=True,
        use_poisoned_candy=False,
    )

    queen_promos = 0
    knight_promos = 0
    passed_advances = 0

    for fen, prior_promos in positions:
        board = chess.Board(fen)
        assert board.is_valid(), f"Invalid test FEN: {fen}"
        agent.reset_game()
        agent.profiler.state.probs = [0.85, 0.10, 0.04, 0.01]
        agent.profiler.state.shark_lock = False
        agent.bm_promotions_done = prior_promos

        dec = agent.select_move(board, nodes_override=8000)
        mv = chess.Move.from_uci(dec.move_uci)
        assert mv in board.legal_moves
        assert dec.best_eval_cp >= 900

        sim = board.copy(stack=True)
        sim.push(mv)
        assert not sim.is_stalemate(), f"Stalemate on {fen} via {dec.move_uci}"
        assert not sim.is_insufficient_material(), f"Insufficient material on {fen}"
        assert not sim.can_claim_fifty_moves(), f"50-move draw on {fen}"
        assert not sim.is_repetition(2), f"Repetition on {fen}"

        if mv.promotion == chess.QUEEN:
            queen_promos += 1
            assert dec.bm_promotions_done == prior_promos + 1
            assert dec.bot_mood == "sadistic_bm"
            assert dec.banter_debug is not None
            assert dec.banter_debug["trigger"] in ("bm_promotion_farm", "underpromotion_bm", "multi_queen_bm")
            assert dec.banter_debug["slots"]["promo_piece"] == "Queen"
            assert not _RAW_ENUM_RE.search(dec.banter_text)
        elif mv.promotion == chess.KNIGHT:
            knight_promos += 1
            assert dec.bm_promotions_done == prior_promos + 1
            assert dec.bot_mood == "sadistic_bm"
            assert dec.banter_debug is not None
            assert dec.banter_debug["trigger"] in ("bm_promotion_farm", "underpromotion_bm", "multi_queen_bm")
            assert dec.banter_debug["slots"]["promo_piece"] == "Knight"
            assert not _RAW_ENUM_RE.search(dec.banter_text)
        elif board.piece_type_at(mv.from_square) == chess.PAWN:
            passed_advances += 1
            assert dec.bot_mood == "sadistic_bm"
            assert dec.bm_promotions_done == prior_promos

    assert queen_promos >= 5, f"Expected >= 5 Queen promotions, got {queen_promos}"
    assert knight_promos >= 5, f"Expected >= 5 Knight promotions, got {knight_promos}"
    assert passed_advances >= 2, f"Expected >= 2 passed-pawn advances, got {passed_advances}"


def test_endgame_bm_stops_at_cap_halfmove_35_and_shark_gate(sf_engine: StockfishEngine) -> None:
    """Verify immediate forced mate when bm_promotions_done >= 3, halfmove >= 35, or shark >= 0.35."""
    # Re8# is mate-in-1; a7a8q / a7a8n are safe non-mate promotions
    mate_and_promo_fen = "2b3k1/P7/6Kp/8/8/8/4R3/8 w - - 0 40"
    agent = RageBaitAgent(
        engine=sf_engine,
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        mode="ragebait",
        deterministic=True,
        use_poisoned_candy=False,
    )

    # (1) Once bm_promotions_done == 3 -> execute immediate forced checkmate (Re8#)
    agent.reset_game()
    agent.profiler.state.probs = [0.85, 0.10, 0.04, 0.01]
    agent.bm_promotions_done = 3
    b1 = chess.Board(mate_and_promo_fen)
    d1 = agent.select_move(b1, nodes_override=8000)
    b1.push_uci(d1.move_uci)
    assert b1.is_checkmate(), f"Expected immediate checkmate at bm_promotions_done=3, got {d1.move_uci}"

    # (2) Once halfmove_clock >= 35 -> execute immediate forced checkmate (Re8#)
    agent.reset_game()
    agent.profiler.state.probs = [0.85, 0.10, 0.04, 0.01]
    b2 = chess.Board("2b3k1/P7/6Kp/8/8/8/4R3/8 w - - 35 60")
    d2 = agent.select_move(b2, nodes_override=8000)
    b2.push_uci(d2.move_uci)
    assert b2.is_checkmate(), f"Expected immediate checkmate at halfmove_clock=35, got {d2.move_uci}"

    # (3) When shark_prob >= 0.35 -> zero farming, execute immediate forced checkmate (Re8#)
    agent.reset_game()
    agent.profiler.state.probs = [0.10, 0.20, 0.30, 0.40]
    agent.profiler.state.shark_lock = False
    b3 = chess.Board(mate_and_promo_fen)
    d3 = agent.select_move(b3, nodes_override=8000)
    b3.push_uci(d3.move_uci)
    assert b3.is_checkmate(), f"Expected zero BM farming when shark_prob>=0.35, got {d3.move_uci}"


def test_cpu_mode_checkpoint_and_shared_weights_isolation(sf_engine: StockfishEngine) -> None:
    """CPU-mode inference loads cycle_3 checkpoint cleanly and shared-weight sessions stay isolated."""
    ckpt = MODELS_DIR / "ragebait_policy_cycle_3.pt"
    assert ckpt.exists()

    pnet, vnet, _meta = load_checkpoint(ckpt, device="cpu")
    assert count_parameters(pnet) == 297_857
    assert vnet is not None and count_parameters(vnet) == 87_010
    assert next(pnet.parameters()).device.type == "cpu"

    shared_probe = ProbeBook()
    shared_banter = BanterEngine()
    shared_cadence = CadenceController()

    sess_a = RageBaitAgent(
        engine=sf_engine,
        policy_net=pnet,
        value_net=vnet,
        device="cpu",
        probe_book=shared_probe,
        banter_engine=shared_banter,
        cadence=shared_cadence,
        deterministic=True,
    )
    sess_b = RageBaitAgent(
        engine=sf_engine,
        policy_net=pnet,
        value_net=vnet,
        device="cpu",
        probe_book=shared_probe,
        banter_engine=shared_banter,
        cadence=shared_cadence,
        deterministic=True,
    )

    assert sess_a.device == torch.device("cpu")
    assert sess_a.policy_net is sess_b.policy_net
    assert sess_a.value_net is sess_b.value_net
    assert sess_a.banter_engine is sess_b.banter_engine
    assert sess_a.probe_book is sess_b.probe_book

    board = chess.Board("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 4 8")
    dec_a = sess_a.select_move(board, nodes_override=4000)
    assert chess.Move.from_uci(dec_a.move_uci) in board.legal_moves
    assert dec_a.bot_mood in BOT_MOODS

    # Mutate session A state -> verify session B stays completely isolated
    sess_a.bm_promotions_done = 2
    sess_a.traps_sprung = 3
    sess_a.opening_name = "Vienna Gambit"
    assert sess_b.bm_promotions_done == 0
    assert sess_b.traps_sprung == 0
    assert sess_b.opening_name == ""

    sess_a.reset_game()
    assert sess_a.bm_promotions_done == 0
    assert sess_a.traps_sprung == 0
    assert sess_a.opening_name == ""
    assert sess_a.bot_mood == "smug"


def test_phase1b_regressions_bm_k_multipv_ply_dedup_and_nonfinite_slots(
    sf_engine: StockfishEngine,
) -> None:
    """Regressions for #34: chosen_index < K_MULTIPV, FEN ply estimation, generic dedup, non-finite slots."""
    # (1) P0: BM farm insertion must never produce chosen_index >= K_MULTIPV
    board = chess.Board("8/P4K1k/Q7/8/8/8/8/8 w - - 0 40")
    agent = RageBaitAgent(
        engine=sf_engine,
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        device="cpu",
        mode="ragebait",
        deterministic=True,
        use_poisoned_candy=False,
    )
    agent.profiler.state.probs = [0.85, 0.10, 0.04, 0.01]
    agent.profiler.state.shark_lock = False
    dec = agent.select_move(board, nodes_override=8000)
    assert 0 <= dec.chosen_index < K_MULTIPV, f"OOB chosen_index={dec.chosen_index}"
    assert len(dec.candidates) <= K_MULTIPV
    assert dec.candidates[dec.chosen_index].uci == dec.move_uci
    assert dec.chosen_eval_cp <= mate_in_to_cp(1)

    # (2) P1: _estimate_ply must not drop to move_stack length on FEN-loaded endgames
    b_fen = chess.Board("8/P4K1k/Q7/8/8/8/8/8 w - - 0 40")
    assert _estimate_ply(b_fen) == 78
    b_fen.push_uci("a6a5")
    b_fen.push_uci("h7h6")
    assert _estimate_ply(b_fen) == 80
    dec_fen = agent.select_move(b_fen, nodes_override=4000)
    if dec_fen.banter_debug is not None:
        assert dec_fen.banter_debug["trigger"] != "opening_shame"

    # (3) P1: 40-move mittens_psyop exhaustion stays within generic fallback triggers
    be = BanterEngine()
    rng = random.Random(19)
    forbidden_special = {
        "en_passant",
        "bongcloud_opening",
        "rook_sacrifice",
        "style_mate_or_underpromotion",
        "bm_promotion_farm",
        "checkmate_execution",
    }
    seen: list[str] = []
    for i in range(40):
        ev = be.select_banter(trigger_event="mittens_psyop", target_tier="Beginner", rng=rng, ply=20 + i)
        assert ev.trigger_tag not in forbidden_special, f"Leaked special trigger {ev.trigger_tag!r}"
        lid = ev.metadata["id"]
        assert lid not in seen, f"Duplicate {lid!r} inside 40-move window"
        seen.append(lid)

    # (4) P1: Non-finite floats & bare STYLE_/TELL: tags never raise OverflowError or leak
    bad_slots = {
        "move_san": "STYLE_Qh5",
        "cpl_loss": float("inf"),
        "think_sec": float("nan"),
        "piece": "TELL:",
        "square": float("-inf"),
        "inferred_tier": "nan",
        "promo_piece": "STYLE_",
        "eval_pawns": float("inf"),
    }
    for trig in HUMILIATION_TRIGGERS:
        ev = be.select_banter(trigger_event=trig, target_tier="Club", rng=rng, slots=bad_slots)
        assert ev.text.strip() != ""
        assert not _RAW_ENUM_RE.search(ev.text), f"Leaked raw tag in {ev.text!r}"
        assert not re.search(r"\b(?:inf|nan)\b", ev.text, re.IGNORECASE), f"Leaked non-finite in {ev.text!r}"


# ---------------------------------------------------------------------------
# HF1-A Regression Acceptance Tests (T-010..T-014, T-017, T-023, T-058, T-063)
# ---------------------------------------------------------------------------
def test_hf1a_t010_t011_zero_missed_m1_and_no_hanging_bm_queens(sf_engine: StockfishEngine) -> None:
    """T-010/T-011: Never skip M1; reject SEE<0 hanging BM queens; M1/M2 never pick slower M4 or non-mate."""
    agent = RageBaitAgent(
        engine=sf_engine,
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        device="cpu",
        mode="ragebait",
        deterministic=True,
        use_poisoned_candy=False,
    )

    m1_fens = [
        "2b3k1/P7/6Kp/8/8/8/4R3/8 w - - 0 40",         # Re8# M1
        "k7/7P/P7/8/8/8/1Q6/4K2R w - - 0 40",          # Qb7# M1
        "6k1/P3Q3/5K2/8/8/8/6p1/2r5 w - - 0 45",       # e7g7# M1 (a7a8q hangs to Rc1)
        "7k/P7/5K2/6Q1/8/8/2b5/4r3 w - - 0 45",        # g5g7# M1 (a7a8q hangs to Re1)
        "7k/R4P2/5K2/8/8/8/8/8 w - - 34 55",           # f7f8q# M1
    ]
    for fen in m1_fens:
        b = chess.Board(fen)
        agent.reset_game()
        agent.profiler.state.probs = [0.85, 0.10, 0.04, 0.01]
        dec = agent.select_move(b, nodes_override=8000)
        sim = b.copy(stack=True)
        sim.push_uci(dec.move_uci)
        assert sim.is_checkmate(), f"Missed M1 on {fen}: played {dec.move_uci}"

    # T-011: Synthetic M2 position must never mark slower M4 or +650 cp non-mate bm_eligible
    class _M2Stub:
        def analyze_multipv(self, board, multipv=8, **kwargs):
            return [
                CandidateMove(uci="e2h2", san="Rh2+", multipv_rank=1, score_cp=10980, mate_in=2, pv=["e2h2"]),
                CandidateMove(uci="e2e7", san="Re7", multipv_rank=2, score_cp=10960, mate_in=4, pv=["e2e7"]),
                CandidateMove(uci="a7a8n", san="a8=N", multipv_rank=3, score_cp=650, mate_in=None, is_underpromotion_knight=True, pv=["a7a8n"]),
            ][:multipv]

        def evaluate_poisoned_candy(self, **kwargs):
            return kwargs.get("candidates", [])

    ag_m2 = RageBaitAgent(
        engine=_M2Stub(),  # type: ignore[arg-type]
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        device="cpu",
        mode="ragebait",
        deterministic=True,
        use_poisoned_candy=False,
    )
    ag_m2.profiler.state.probs = [0.85, 0.10, 0.04, 0.01]
    b_m2 = chess.Board("8/P6k/5K2/8/8/8/4R3/8 w - - 0 40")
    dec_m2 = ag_m2.select_move(b_m2)
    assert dec_m2.candidates[1].bm_eligible is False
    assert dec_m2.candidates[2].bm_eligible is False
    assert dec_m2.move_uci == "e2h2"


def test_hf1a_t012_t013_t014_rb_underpromo_hmc36_and_ratchet_mate_horizon() -> None:
    """T-012/T-013/T-014: Reject =R/=B when =Q wins; HMC=36 disables BM on non-mate; mate-horizon fluctuation no ratchet."""
    # T-012: =R/=B rejected when =Q wins, and =Q preferred over tied =R
    b_promo = chess.Board("6k1/P7/5K2/8/8/8/8/1R6 w - - 0 45")

    class _RBStub:
        def analyze_multipv(self, board, multipv=8, **kwargs):
            return [
                CandidateMove(uci="a7a8r", san="a8=R+", multipv_rank=1, score_cp=10980, mate_in=2, pv=["a7a8r"]),
                CandidateMove(uci="a7a8q", san="a8=Q+", multipv_rank=2, score_cp=10980, mate_in=2, pv=["a7a8q"]),
                CandidateMove(uci="a7a8b", san="a8=B", multipv_rank=3, score_cp=950, pv=["a7a8b"]),
            ][:multipv]

        def evaluate_poisoned_candy(self, **kwargs):
            return kwargs.get("candidates", [])

    ag_rb = RageBaitAgent(
        engine=_RBStub(),  # type: ignore[arg-type]
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        device="cpu",
        mode="ragebait",
        deterministic=True,
        use_poisoned_candy=False,
    )
    ag_rb.profiler.state.probs = [0.85, 0.10, 0.04, 0.01]
    dec_rb = ag_rb.select_move(b_promo)
    assert dec_rb.move_uci == "a7a8q", f"Expected =Q over tied =R, got {dec_rb.move_uci}"
    for c in dec_rb.candidates:
        if c.uci in ("a7a8r", "a7a8b"):
            assert c.bm_eligible is False
            assert c.safe_mask is False

    # T-013: HMC=36 disables BM window & free_choice even on non-mate crushing position
    b_hm36 = chess.Board("4k3/P2b1p2/3n2p1/8/4K3/8/2Q1R3/8 w - - 36 70")

    class _NonMateStub:
        def analyze_multipv(self, board, multipv=8, **kwargs):
            return [
                CandidateMove(uci="e4f4", san="Kf4", multipv_rank=1, score_cp=1200, pv=["e4f4"]),
                CandidateMove(uci="e4e3", san="Ke3", multipv_rank=2, score_cp=1170, pv=["e4e3"]),
            ][:multipv]

        def evaluate_poisoned_candy(self, **kwargs):
            return kwargs.get("candidates", [])

    ag_hm = RageBaitAgent(
        engine=_NonMateStub(),  # type: ignore[arg-type]
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        device="cpu",
        mode="ragebait",
        deterministic=True,
        use_poisoned_candy=False,
    )
    ag_hm.profiler.state.probs = [0.85, 0.10, 0.04, 0.01]
    dec_hm = ag_hm.select_move(b_hm36)
    assert dec_hm.delta_max_cp == 0.0
    assert dec_hm.free_choice is False
    assert all(not c.bm_eligible for c in dec_hm.candidates)

    # T-014: Mate-horizon fluctuation (+10990 -> +10840 or +850) must NOT trip ratchet_tripped / serious_mode
    ag_rat = RageBaitAgent(
        engine=_NonMateStub(),  # type: ignore[arg-type]
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        device="cpu",
        mode="ragebait",
        deterministic=True,
        use_poisoned_candy=False,
    )
    ag_rat.profiler.state.probs = [0.85, 0.10, 0.04, 0.01]
    ag_rat.v_peak_conf = 10990.0
    b_hm0 = chess.Board("4k3/P2b1p2/3n2p1/8/4K3/8/2Q1R3/8 w - - 0 70")
    dec_rat = ag_rat.select_move(b_hm0)
    assert dec_rat.serious_mode is False


def test_hf1a_t017_probe_book_side_ownership_tiers_and_legal_traps() -> None:
    """T-017: 0 cross-side hits, 0 illegal trap replies, Englund not returned vs Club, Traxler not trap."""
    book = ProbeBook()
    report = book.verify_all_lines()
    assert report["failed"] == 0

    # 1. After 1.e4 (Black to move): must NEVER return White's Vienna Gambit
    b_e4 = chess.Board()
    b_e4.push_uci("e2e4")
    rng = random.Random(12)
    for tier_probs in ([0.85, 0.05, 0.05, 0.05], [0.05, 0.05, 0.85, 0.05]):
        for _ in range(10):
            hit = book.lookup(b_e4, belief=tier_probs, rng=rng)
            assert hit is not None
            assert hit["probe_id"] != "vienna_gambit"

    # 2. After 1.d4 (Black to move) vs Club: Englund Gambit (Beginner/Intermediate) must NOT be returned
    b_d4 = chess.Board()
    b_d4.push_uci("d2d4")
    club_belief = [0.05, 0.10, 0.80, 0.05]
    for _ in range(15):
        hit = book.lookup(b_d4, belief=club_belief, rng=rng)
        assert hit is not None
        assert hit["probe_id"] != "englund_trap"
        assert "Club" in hit["target_tiers"]

    # 3. Traxler 4...Bc5 against Fried Liver must NOT be classified as FallIntoTrap
    b_fl = chess.Board()
    for u in ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5"):
        b_fl.push_uci(u)
    ll_trax = book.get_probe_likelihood("f8c5", b_fl)
    assert ll_trax is not None
    assert ll_trax[0] < 0.50  # Sideline, NOT FallIntoTrap (0.62)


def test_hf1a_t023_t058_t063_clock_tells_ply1_and_banter_triggers() -> None:
    """T-023/T-058/T-063: Premover rage_premove fires when clock_active=False; ply-1 no opening_shame; 4 promos & 1x serious_mode."""
    stub = _FastGameStubEngine()
    agent = RageBaitAgent(
        engine=stub,  # type: ignore[arg-type]
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        device="cpu",
        mode="ragebait",
        deterministic=True,
        use_poisoned_candy=False,
        rng=random.Random(7),
    )

    # T-058: White bot ply-1 (no opponent move yet) must NEVER emit opening_shame
    dec_ply1 = agent.select_move(chess.Board())
    if dec_ply1.banter_debug is not None:
        assert dec_ply1.banter_debug["trigger"] != "opening_shame"

    # T-023: dt=0.15s premove blunder fires rage_premove even though clock_active=False (med_dt < 0.25)
    mid_board = chess.Board("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 4 8")
    quiet_mv = [m for m in mid_board.legal_moves if not mid_board.is_capture(m)][0]
    agent.reset_game(base_time_sec=300.0)
    st = agent.observe_opponent_move(
        board_before=mid_board,
        opp_move=quiet_mv,
        move_time_sec=0.15,
        base_time_sec=300.0,
        precomputed_opp_eval={"best_eval_cp": 20.0, "chosen_eval_cp": -220.0, "raw_cpl_cp": 240.0},
    )
    assert st.clock_active is False
    assert agent.last_clock_tell == "rage_premove"

    # T-023 (b): Low-clock blunder_panic with opp_rem_sec=20.0
    agent.observe_opponent_move(
        board_before=mid_board,
        opp_move=quiet_mv,
        move_time_sec=1.5,
        base_time_sec=300.0,
        opp_rem_sec=20.0,
        precomputed_opp_eval={"best_eval_cp": 20.0, "chosen_eval_cp": -250.0, "raw_cpl_cp": 270.0},
    )
    assert agent.last_clock_tell == "blunder_panic"

    # T-063 (a): All 4 FIDE promotions map cleanly in _build_banter_slots
    b_p = chess.Board("8/P6k/5K2/8/8/8/8/8 w - - 0 40")
    for promo_pt, expected_name in (
        (chess.KNIGHT, "Knight"),
        (chess.BISHOP, "Bishop"),
        (chess.ROOK, "Rook"),
        (chess.QUEEN, "Queen"),
    ):
        mv = chess.Move(chess.A7, chess.A8, promotion=promo_pt)
        slots = agent._build_banter_slots(
            trigger="bm_promotion_farm",
            board_before=b_p,
            chosen_move=mv,
            bot_move_san=b_p.san(mv),
            chosen_cand=CandidateMove(uci=mv.uci(), score_cp=900),
        )
        assert slots["promo_piece"] == expected_name

    # T-063 (b): serious_mode_activated fires AT MOST ONCE in mode="serious", NEVER in mode="ragebait" (hidden shark_lock)
    ag_ser = RageBaitAgent(
        engine=stub,  # type: ignore[arg-type]
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        device="cpu",
        mode="serious",
        deterministic=True,
        use_poisoned_candy=False,
        rng=random.Random(11),
    )
    ser_triggers: list[str] = []
    for _ in range(4):
        d = ag_ser.select_move(mid_board)
        if d.banter_debug is not None:
            ser_triggers.append(d.banter_debug["trigger"])
    assert ser_triggers.count("serious_mode_activated") <= 1

    ag_shark = RageBaitAgent(
        engine=stub,  # type: ignore[arg-type]
        weights_path=MODELS_DIR / "ragebait_policy_cycle_3.pt",
        device="cpu",
        mode="ragebait",
        deterministic=True,
        use_poisoned_candy=False,
        rng=random.Random(11),
    )
    ag_shark.profiler.state.probs = [0.02, 0.03, 0.05, 0.90]
    ag_shark.profiler.state.shark_lock = True
    for _ in range(3):
        d = ag_shark.select_move(mid_board)
        if d.banter_debug is not None:
            assert d.banter_debug["trigger"] != "serious_mode_activated"
