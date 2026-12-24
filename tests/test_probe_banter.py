"""Unit tests for ProbeBook, BanterEngine, CadenceController, and HF1-C roast/UI contracts."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import chess
import pytest

from src.banter import (
    BanterEngine,
    _BOT_ACTION_TRIGGERS,
    _GENERIC_FALLBACK_TRIGGERS,
    _RAW_TAG_PATTERN,
    _SLOT_PATTERN,
    _clean_slot_value,
    _render_banter_text,
)
from src.cadence import CadenceController
from src.config import (
    BOT_MOODS,
    HUMILIATION_CORPUS_PATH,
    TRANSCRIPT_CORPUS_PATH,
)
from src.probe_book import ProbeBook
from src.types import BanterEvent, BayesianState, CandidateMove

_REPO_ROOT = Path(__file__).resolve().parents[1]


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
    assert len(engine.lines) >= 500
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
            slots={"move_san": "exd6", "piece": "Pawn", "square": "d6"},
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


# ---------------------------------------------------------------------------
# HF1-C Regression & Acceptance Tests (T-058..T-064, T-068, Frontend Contracts)
# ---------------------------------------------------------------------------


def test_t058_zero_slot_owner_inversion_and_pov_slips() -> None:
    """T-058: 0 'your {piece}' in bot-action triggers & 0 3rd-person 'Your opponent' lines."""
    engine = BanterEngine()
    for line in engine.lines:
        txt = str(line.get("text", ""))
        trig = str(line.get("trigger_event", ""))
        assert not re.search(r"\byour\s+opponent(?:'s|\s+(?:is|was|has))", txt, re.IGNORECASE), (
            f"3rd-person POV leak in {line.get('id')}: {txt!r}"
        )
        if trig in _BOT_ACTION_TRIGGERS:
            assert not re.search(r"\byour\s+\{piece\}", txt, re.IGNORECASE), (
                f"Slot-owner inversion in {trig} ({line.get('id')}): {txt!r}"
            )

    with pytest.raises(ValueError):
        BanterEngine._validate_guardrails(
            "bad_bot_slot", "Check with {move_san} and your {piece} dies.", "check_delivered"
        )
    with pytest.raises(ValueError):
        BanterEngine._validate_guardrails(
            "bad_pov", "Never resign! Your opponent is also human.", "blunder_or_comeback"
        )


def test_t059_frequent_triggers_expanded_lru_and_clock_tell_isolation() -> None:
    """T-059: >=40 lines on frequent triggers; 50x checkmate never leaks mittens; no clock-tell cross-leak."""
    hum = json.loads(HUMILIATION_CORPUS_PATH.read_text(encoding="utf-8"))
    for freq_trig in (
        "inaccuracy_20cp",
        "mistake_80cp",
        "blunder_200cp",
        "check_delivered",
        "quiet_move_taunt",
    ):
        assert len(hum["triggers"][freq_trig]) >= 40, f"{freq_trig} has < 40 lines"

    engine = BanterEngine()
    rng = random.Random(123)

    # 50x checkmate_execution MUST stay inside checkmate_execution via LRU (never mittens_psyop)
    engine.reset_history()
    for _ in range(50):
        ev = engine.select_banter(
            trigger_event="checkmate_execution",
            target_tier="Beginner",
            clock_tell="any",
            rng=rng,
            slots={"move_san": "Qd2#", "piece": "Queen", "square": "d2"},
        )
        assert ev.trigger_tag == "checkmate_execution"
        assert "purr" not in ev.text.lower()
        assert "meow" not in ev.text.lower()

    # 50x rage_premove on clock_disrespect MUST never emit long_tank
    engine.reset_history()
    for _ in range(50):
        ev = engine.select_banter(
            trigger_event="clock_disrespect",
            target_tier="Beginner",
            clock_tell="rage_premove",
            rng=rng,
        )
        assert ev.clock_tell != "long_tank"
        assert "burning your clock" not in ev.text.lower()

    # 50x long_tank on clock_disrespect MUST never emit rage_premove
    engine.reset_history()
    for _ in range(50):
        ev = engine.select_banter(
            trigger_event="clock_disrespect",
            target_tier="Beginner",
            clock_tell="long_tank",
            rng=rng,
        )
        assert ev.clock_tell != "rage_premove"


def test_t060_guardrails_strip_slurs_memes_and_validate_corpora() -> None:
    """T-060: mined_snippets stripped; _validate_guardrails blocks memes/slurs/self-harm & passes 100% of corpora."""
    hum_raw = HUMILIATION_CORPUS_PATH.read_text(encoding="utf-8")
    tr_raw = TRANSCRIPT_CORPUS_PATH.read_text(encoding="utf-8")
    hum_json = json.loads(hum_raw)
    assert "mined_snippets" not in hum_json.get("mined_receipts", {})

    forbidden_disk = re.compile(
        r"\b(?:fuck\w*|shit\w*|retard\w*|faggot\w*|nigger\w*|kys|kill\s+yourself|suicide|"
        r"icbm|knook|il\s+vaticano|vaticano|siberian\s+swipe|omnipotent|brick\w*)\b",
        re.IGNORECASE,
    )
    assert not forbidden_disk.findall(hum_raw)
    assert not forbidden_disk.findall(tr_raw)

    # Guardrail validator blocks all illegal-move memes, slurs, profanity, and self-harm
    for bad_id, bad_txt in [
        ("m1", "ICBM gambit wins on move 5"),
        ("m2", "Promote to a knook for style"),
        ("m3", "Play Il Vaticano right now"),
        ("m4", "Siberian swipe takes the rook"),
        ("m5", "Omnipotent f6 pawn dominates"),
        ("m6", "Brick check: you played it"),
        ("a1", "That move is retarded"),
        ("a2", "Fuck this board"),
        ("a3", "Go kill yourself"),
    ]:
        with pytest.raises(ValueError):
            BanterEngine._validate_guardrails(bad_id, bad_txt, "opening_shame")

    # Every line across both loaded corpora passes guardrails
    engine = BanterEngine()
    for line in engine.lines:
        BanterEngine._validate_guardrails(
            str(line.get("id", "")),
            str(line.get("text", "")),
            str(line.get("trigger_event", "")),
        )


def test_t061_zero_polite_slop_centipawn_and_sharp_fallback() -> None:
    """T-061: 0 polite golf-announcer filler, 0 'centipawn', sharp zero-slot fallback."""
    engine = BanterEngine()
    polite_re = re.compile(
        r"\b(?:thank you|thanks|congratulations|i respect|i hope you learned|"
        r"i almost feel guilty|better luck|please review|professionally|clinical|"
        r"zero doubt|full humiliation|let us|certified)\b|-level\b",
        re.IGNORECASE,
    )
    for line in engine.lines:
        txt = str(line.get("text", ""))
        assert not polite_re.search(txt), f"Polite/slop hit in {line.get('id')}: {txt!r}"
        assert "centipawn" not in txt.lower(), f"Centipawn jargon in {line.get('id')}: {txt!r}"

    # Verify empty-render fallback is sharp and not old golf-announcer line
    engine_stub = BanterEngine()
    engine_stub.lines = [
        {
            "id": "empty_test",
            "text": "STYLE_EMPTY",
            "trigger_event": "quiet_move_taunt",
            "target_tier": "All",
            "clock_tell": "any",
            "mood": "smug",
            "tone": "smug",
            "pillar": "test",
            "corpus_source": "test",
        }
    ]
    ev = engine_stub.select_banter("quiet_move_taunt", rng=random.Random(1))
    assert ev.text.strip() != ""
    assert "interesting choice" not in ev.text.lower()


def test_t062_slot_hygiene_and_missing_slot_skip() -> None:
    """T-062: 0 awkward 'on/via {move_san}', 'down {...}', '{think_sec} seconds'; missing slots skip slotted lines."""
    engine = BanterEngine()
    bad_phrasing = re.compile(
        r"(?:\b(?:on|via)\s+\{move_san\}|\bdown\s+\{|\{promo_piece\}s|\{think_sec\}\s+seconds?)",
        re.IGNORECASE,
    )
    by_id: dict[str, str] = {}
    for line in engine.lines:
        txt = str(line.get("text", ""))
        by_id[str(line.get("id", ""))] = txt
        assert not bad_phrasing.search(txt), f"Awkward slot phrasing in {line.get('id')}: {txt!r}"

    rng = random.Random(77)
    for trig in (
        "hung_piece",
        "passive_retreat",
        "opening_shame",
        "rage_premove",
        "blunder_200cp",
        "check_delivered",
        "checkmate_execution",
        "bm_promotion_farm",
    ):
        for missing in (
            None,
            {"piece": None, "square": None, "move_san": ""},
            {"piece": "piece", "square": "the board", "move_san": "that move"},
        ):
            ev = engine.select_banter(trig, target_tier="Club", rng=rng, slots=missing)
            tmpl = by_id[ev.metadata["id"]]
            assert not _SLOT_PATTERN.search(tmpl), (
                f"Selected slotted template {tmpl!r} for {trig} when slots were missing"
            )
            assert "your piece on the board" not in ev.text.lower()


def test_t063_new_triggers_select_clean_lines() -> None:
    """T-063: all new triggers + bm_promotion_farm exist and select clean mood-valid lines."""
    engine = BanterEngine()
    rng = random.Random(99)
    full_slots = {
        "move_san": "e8=N+",
        "piece": "Knight",
        "square": "e8",
        "promo_piece": "Knight",
        "think_sec": 0.4,
    }
    for trig in (
        "resignation",
        "quiet_move_taunt",
        "underpromotion_bm",
        "multi_queen_bm",
        "clock_panic",
        "opening_blunder",
        "bm_promotion_farm",
    ):
        for slots_arg in (full_slots, None):
            ev = engine.select_banter(trig, target_tier="Club", rng=rng, slots=slots_arg)
            assert ev.trigger_tag == trig
            assert ev.text.strip() != ""
            assert ev.mood in BOT_MOODS
            assert not _RAW_TAG_PATTERN.search(ev.text)
            assert "{" not in ev.text and "}" not in ev.text


def test_t064_transcript_cleanup_and_no_mittens_generic_fallback() -> None:
    """T-064: 0 'Comback', 0 mid-game 'stalemate' lies, generic fallback never emits 'Purr'/'Meow'."""
    tr = json.loads(TRANSCRIPT_CORPUS_PATH.read_text(encoding="utf-8"))
    for entry in tr["banter_bank"]:
        txt = str(entry.get("text", ""))
        assert "comback" not in txt.lower()
        assert "stalemate" not in txt.lower()
        assert "meow" not in txt.lower()
        assert "purr" not in txt.lower()
        assert entry.get("mood") in BOT_MOODS

    assert "mittens_psyop" not in _GENERIC_FALLBACK_TRIGGERS
    assert _GENERIC_FALLBACK_TRIGGERS == ("quiet_move_taunt", "inaccuracy_20cp", "passive_retreat")

    engine = BanterEngine()
    rng = random.Random(55)
    for _ in range(40):
        ev = engine.select_banter("unknown_trigger_xyz", target_tier="Beginner", rng=rng)
        assert ev.trigger_tag in _GENERIC_FALLBACK_TRIGGERS
        assert "purr" not in ev.text.lower()
        assert "meow" not in ev.text.lower()


def test_t065_t066_alias_and_eval_pawns_string_clamping() -> None:
    """T-065/T-066: mate_threat maps to check_delivered (not checkmate); eval_pawns string clamps."""
    engine = BanterEngine()
    ev = engine.select_banter("mate_threat", rng=random.Random(3), slots={"move_san": "Qh7+"})
    assert ev.trigger_tag == "check_delivered"
    assert _clean_slot_value("eval_pawns", "+99.0", "Club", 0) == "+25.0"
    assert _clean_slot_value("eval_pawns", "-42.5", "Club", 0) == "-25.0"


def test_t068_fog_of_war_banter_slots_and_sanitizer() -> None:
    """T-068: 0 banned Fog-of-War slots in live corpora; sanitizer strips mid-string tags & enums."""
    engine = BanterEngine()
    for line in engine.lines:
        txt = str(line.get("text", ""))
        assert "{cpl_loss}" not in txt
        assert "{eval_pawns}" not in txt
        assert "{inferred_tier}" not in txt
        assert "centipawn" not in txt.lower()

    dirty = "Nice move TELL:rage_premove with shark_lock and serious_mode plus 80 centipawns TRIGGER:foo STYLE_BAR clock_tell"
    cleaned = _render_banter_text(dirty, {}, "Club", 0)
    for leaked in ("TELL:", "TRIGGER:", "STYLE_", "shark_lock", "serious_mode", "clock_tell", "centipawn"):
        assert leaked.lower() not in cleaned.lower(), f"Failed to strip {leaked!r}: {cleaned!r}"


def test_hf1c_frontend_security_fog_and_ergonomics_contracts() -> None:
    """Static verification of HF1-C frontend contracts across web/app.js, web/sfx.js, web/index.html, web/styles.css."""
    app_js = (_REPO_ROOT / "web" / "app.js").read_text(encoding="utf-8")
    sfx_js = (_REPO_ROOT / "web" / "sfx.js").read_text(encoding="utf-8")
    index_html = (_REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    styles_css = (_REPO_ROOT / "web" / "styles.css").read_text(encoding="utf-8")

    # Zero DOM XSS sinks
    xss_re = re.compile(
        r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\s*\(|new\s+Function|javascript:|srcdoc"
    )
    for src_name, content in (("app.js", app_js), ("sfx.js", sfx_js), ("index.html", index_html)):
        assert not xss_re.search(content), f"XSS sink detected in {src_name}"

    # T-049/T-051/T-067/T-068/T-069/T-070/T-075/T-076/T-077/T-079/T-082 contracts in web/app.js
    assert "X-Session-Token" in app_js
    assert "encodeURIComponent" in app_js
    assert 'a.download = "ragebait_match.pgn"' in app_js
    assert "data.player_blunder" in app_js
    assert "/api/autopsy/" in app_js
    assert "function clearAutopsyDOM()" in app_js
    assert "state.autopsyEvalVisible = true" in app_js
    assert "Waking engine..." in app_js
    assert "recoverExpiredSession" in app_js
    assert "state.resigning" in app_js
    assert "syncModeToServer" in app_js
    assert "setShareFallbackOpen" in app_js
    assert 'gradientUnits: "userSpaceOnUse"' in app_js
    assert "shark_lock|serious_mode|clock_tell|centipawns?" in app_js

    # T-078 localStorage persistence in web/sfx.js
    assert "localStorage" in sfx_js
    assert "ragebait_sfx_muted" in sfx_js

    # T-082/T-083/T-088/T-072 contracts in web/index.html
    assert 'clipPath id="avatarClip"' in index_html
    assert 'preserveAspectRatio="xMidYMid meet"' in index_html
    assert 'id="tell-timeline"' in index_html
    assert 'id="mobile-menu-btn"' in index_html

    # T-084/T-085/T-088/T-089/T-090 contracts in web/styles.css
    assert "color-scheme: dark;" in styles_css
    assert ":focus-visible" in styles_css
    assert 'body[data-board-theme="obsidian"] cg-board square.move-dest:hover' in styles_css
    assert "min-height: 44px;" in styles_css
    assert "height: 100dvh;" in styles_css
