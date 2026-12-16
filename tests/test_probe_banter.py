"""Unit tests for ProbeBook, BanterEngine, and CadenceController."""

from __future__ import annotations

import random

import chess
import pytest

from src.banter import BanterEngine
from src.cadence import CadenceController
from src.probe_book import ProbeBook
from src.types import BanterEvent, BayesianState, CandidateMove


def test_probe_book_board_replay_gate() -> None:
    book = ProbeBook()
    report = book.verify_all_lines()
    assert report["failed"] == 0
    assert report["total_lines"] >= 20
    assert report["passed"] == report["total_lines"]
    assert report["total_plies"] > 100


def test_probe_book_lookup_and_legality() -> None:
    book = ProbeBook()
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    board.push_uci("b1c3")
    board.push_uci("g8f6")

    res = book.lookup(board, belief=(0.1, 0.3, 0.4, 0.2), serious_mode=False)
    assert res is not None
    assert res["uci"] == "f2f4"
    assert chess.Move.from_uci(res["uci"]) in board.legal_moves
    assert book.is_in_book(board)

    # Serious mode disables book lookup
    assert book.lookup(board, serious_mode=True) is None


def test_probe_book_bongcloud_strictly_gated() -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")

    # Disabled by default
    default_book = ProbeBook(allow_bongcloud_opening=False)
    beginner_belief = BayesianState(probs=[0.85, 0.10, 0.03, 0.02])
    res_default = default_book.lookup(board, belief=beginner_belief)
    assert res_default is not None
    assert res_default["uci"] != "e1e2"

    # Even when enabled, blocked for Shark / non-Beginner
    bong_book = ProbeBook(allow_bongcloud_opening=True)
    shark_belief = BayesianState(probs=[0.02, 0.08, 0.20, 0.70])
    res_shark = bong_book.lookup(board, belief=shark_belief)
    assert res_shark is None or res_shark["uci"] != "e1e2"


def test_probe_book_likelihood_refute_vs_trap() -> None:
    book = ProbeBook()
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "b1c3", "g8f6", "f2f4"):
        board.push_uci(uci)

    refute_ll = book.get_probe_likelihood("d7d5", board)
    trap_ll = book.get_probe_likelihood("e5f4", board)
    assert refute_ll is not None and trap_ll is not None
    assert refute_ll[3] > refute_ll[0]  # Shark refutes far more than Beginner
    assert trap_ll[0] > trap_ll[3]      # Beginner falls into trap far more than Shark


def test_banter_engine_corpus_and_selection() -> None:
    engine = BanterEngine()
    assert len(engine.lines) >= 150
    for line in engine.lines:
        assert "icbm" not in str(line.get("text", "")).lower()

    rng = random.Random(42)
    seen_ids: list[str] = []
    for _ in range(5):
        ev = engine.select_banter(
            trigger_event="en_passant",
            target_tier="All",
            clock_tell="any",
            rng=rng,
            ply=18,
            move_uci="e5d6",
            eval_cp=120,
        )
        assert isinstance(ev, BanterEvent)
        assert ev.text
        seen_ids.append(ev.metadata["id"])
    # No immediate back-to-back repeats
    assert len(set(seen_ids)) > 1

    # Graceful fallback on unseen combination
    fb = engine.select_banter(
        trigger_event="nonexistent_trigger",
        target_tier="Shark",
        clock_tell="rage_premove",
        rng=rng,
    )
    assert isinstance(fb, BanterEvent)
    assert fb.text


def test_cadence_controller_tells_and_delays() -> None:
    ctrl = CadenceController()

    assert (
        ctrl.classify_clock_tell(
            human_move_time_sec=0.15,
            base_time_sec=300.0,
            opp_cpl_cp=180.0,
            prev_move_times=(2.0, 2.5, 3.0),
        )
        == "rage_premove"
    )
    assert (
        ctrl.classify_clock_tell(
            human_move_time_sec=18.0,
            base_time_sec=300.0,
            opp_cpl_cp=10.0,
            prev_move_times=(2.0, 2.5, 2.2),
        )
        == "long_tank"
    )
    assert ctrl.classify_clock_tell(human_move_time_sec=None) == "any"

    # 0.15s snap on devastating quiet move / trap punish
    snap_delay = ctrl.compute_bot_delay(
        {"quiet_devastating": True},
        agent_clock_sec=120.0,
    )
    assert snap_delay == pytest.approx(0.15, abs=0.05)

    # 4.5s mock-think before safe En Passant and Knight underpromotion
    ep_delay = ctrl.compute_bot_delay(
        CandidateMove(uci="e5d6", is_en_passant=True),
        agent_clock_sec=120.0,
    )
    assert ep_delay == pytest.approx(4.50, abs=0.90)

    knight_delay = ctrl.compute_bot_delay(
        CandidateMove(uci="e7e8n", is_underpromotion_knight=True),
        agent_clock_sec=120.0,
    )
    assert knight_delay == pytest.approx(4.50, abs=0.90)

    # < 15s anti-flagging clamp <= 0.05s
    emergency_delay = ctrl.compute_bot_delay(
        CandidateMove(uci="e5d6", is_en_passant=True),
        agent_clock_sec=12.0,
        rng=random.Random(7),
    )
    assert emergency_delay <= 0.05
