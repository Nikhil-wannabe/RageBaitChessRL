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
    assert len(engine.lines) >= 450
    assert len(engine.lines) == 506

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
        ("2b3k1/P7/6Kp/8/8/8/4R3/8 w - - 0 40", 0),       # Mate-in-1 (Re8#) skipped -> a7a8q (=Q)
        ("2b3k1/P7/6Kp/8/8/8/4R3/8 w - - 0 40", 1),       # Mate-in-1 (Re8#) skipped -> a7a8n (=N)
        ("2b3k1/1P6/6Kp/8/8/8/4R3/8 w - - 0 40", 0),      # b7b8q (=Q)
        ("2b3k1/1P6/6Kp/8/8/8/4R3/8 w - - 0 40", 1),      # b7b8n (=N)
        ("8/P6k/5K2/8/8/8/4Q3/8 w - - 0 40", 0),          # Queen + pawn on a7 -> =Q
        ("8/P6k/5K2/8/8/8/4Q3/8 w - - 0 40", 1),          # Queen + pawn on a7 -> =N
        ("8/1P5k/5K2/8/8/8/3Q1Q2/8 w - - 0 40", 0),       # Already 2 Queens -> prefers =N
        ("8/P5k1/4K3/8/8/8/3Q4/8 w - - 0 40", 0),         # a7a8q (=Q)
        ("8/P5k1/4K3/8/8/8/3Q4/8 w - - 0 40", 1),         # a7a8n (=N)
        ("6k1/2P5/5Kp1/8/8/8/3Q4/8 w - - 0 40", 0),       # c7c8q (=Q)
        ("6k1/2P5/5Kp1/8/8/8/3Q4/8 w - - 0 40", 1),       # c7c8n (=N)
        ("8/3P3k/5K2/8/8/8/2R2Q2/8 w - - 0 40", 0),       # d7d8q (=Q)
        ("8/3P3k/5K2/8/8/8/2R2Q2/8 w - - 0 40", 1),       # d7d8n (=N)
        ("2b3k1/8/P5Kp/8/8/8/4R3/8 w - - 0 40", 0),       # Passed pawn advance a6a7 over Re8#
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
            assert dec.banter_debug["trigger"] == "bm_promotion_farm"
            assert dec.banter_debug["slots"]["promo_piece"] == "Queen"
            assert not _RAW_ENUM_RE.search(dec.banter_text)
        elif mv.promotion == chess.KNIGHT:
            knight_promos += 1
            assert dec.bm_promotions_done == prior_promos + 1
            assert dec.bot_mood == "sadistic_bm"
            assert dec.banter_debug is not None
            assert dec.banter_debug["trigger"] == "bm_promotion_farm"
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
