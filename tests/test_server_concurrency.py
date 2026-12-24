"""Concurrency, security, Fog-of-War, session lifecycle, and zero-zombie tests for server.py."""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import chess
import pytest
import torch
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import server  # noqa: E402
from src.types import AgentDecision, ClockTelemetry  # noqa: E402

FORBIDDEN_LIVE_TELEMETRY_KEYS: tuple[str, ...] = (
    "eval_cp",
    "eval_history",
    "belief",
    "map_tier",
    "clock_regime",
    "clock_tell",
    "traps_sprung",
    "bm_promotions_done",
    "banter_debug",
    "shark_lock_triggered",
    "shark_lock_ply",
    "internal_serious_mode",
    "tell_timeline",
    "cadence_log",
    "blunder_plies",
)

AUTOPSY_REQUIRED_KEYS: tuple[str, ...] = (
    "eval_cp",
    "eval_history",
    "blunder_plies",
    "belief",
    "map_tier",
    "shark_lock_triggered",
    "shark_lock_ply",
    "internal_serious_mode",
    "clock_regime",
    "clock_tell",
    "traps_sprung",
    "bm_promotions_done",
    "banter_debug",
    "tell_timeline",
    "cadence_log",
    "autopsy_available",
)


def _count_stockfish_processes() -> int:
    if sys.platform.startswith("win"):
        out = subprocess.check_output(
            ["tasklist", "/FI", "IMAGENAME eq stockfish.exe", "/NH"],
            text=True,
            errors="replace",
        )
        return sum(1 for line in out.splitlines() if "stockfish.exe" in line.lower())
    out = subprocess.check_output(["ps", "-eo", "comm"], text=True, errors="replace")
    return sum(1 for line in out.splitlines() if "stockfish" in line.strip().lower())


def _assert_no_stockfish_leak(baseline: int, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        count = _count_stockfish_processes()
        if count <= baseline:
            return
        if time.monotonic() >= deadline:
            assert count <= baseline
        time.sleep(0.05)


def _assert_live_fog_of_war(payload: dict[str, Any]) -> None:
    assert payload["game_over"] is False
    for forbidden in FORBIDDEN_LIVE_TELEMETRY_KEYS:
        assert forbidden not in payload, f"Live payload leaked Fog-of-War key: {forbidden}"
    assert isinstance(payload["player_blunder"], bool)
    for item in payload.get("move_history", []):
        assert "eval_cp" not in item, "Live move_history item leaked eval_cp"
        assert "is_human_blunder" not in item


def test_health_contract_pool_workers_cpu_threads_and_degraded_503(monkeypatch) -> None:
    baseline = _count_stockfish_processes()
    expected_sha = hashlib.sha256(
        (PROJECT_ROOT / "models" / "ragebait_policy_cycle_3.pt").read_bytes()
    ).hexdigest()

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("STOCKFISH_POOL_WORKERS", "2")
    monkeypatch.setenv("TORCH_NUM_THREADS", "2")

    with TestClient(server.app, raise_server_exceptions=False) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        assert resp.headers.get("cache-control") == "no-store"
        data = resp.json()

        assert set(data.keys()) == {
            "status",
            "version",
            "device",
            "cuda",
            "stockfish_ok",
            "model_sha256",
        }
        assert data["status"] == "ok"
        assert data["version"] == "1.1.0"
        assert data["device"] == "cpu"
        assert data["cuda"] is False
        assert data["stockfish_ok"] is True
        assert data["model_sha256"] == expected_sha
        for forbidden in ("weights", "weights_sha256", "active_sessions", "max_sessions", "engine_pool_size"):
            assert forbidden not in data

        assert server.state.pool_size == 2
        assert server.state.pool is not None
        assert len(server.state.pool.worker_pids) == 2
        assert server.state.engine_executor is not None
        assert server.state.engine_executor.submit(torch.get_num_threads).result() == 2

        # Degraded pool -> HTTP 503 with status="degraded" and stockfish_ok=False
        class _DeadPool:
            worker_pids: list[int] = []

        orig_pool = server.state.pool
        try:
            server.state.pool = _DeadPool()  # type: ignore[assignment]
            degraded = client.get("/api/health")
            assert degraded.status_code == 503
            assert degraded.headers.get("cache-control") == "no-store"
            ddata = degraded.json()
            assert ddata["status"] == "degraded"
            assert ddata["stockfish_ok"] is False
        finally:
            server.state.pool = orig_pool

        # Uninitialized component -> HTTP 503
        orig_banter = server.state.banter_engine
        try:
            server.state.banter_engine = None
            degraded2 = client.get("/api/health")
            assert degraded2.status_code == 503
            assert degraded2.json()["status"] == "degraded"
        finally:
            server.state.banter_engine = orig_banter

    _assert_no_stockfish_leak(baseline)

    # Opt-in EXPECTED_WEIGHTS_SHA256 mismatch fails fast on startup with 0 zombies
    monkeypatch.setenv("EXPECTED_WEIGHTS_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        with TestClient(server.app):
            pass
    _assert_no_stockfish_leak(baseline)


def test_four_concurrent_sessions_isolated(monkeypatch) -> None:
    baseline = _count_stockfish_processes()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("STOCKFISH_POOL_WORKERS", "2")
    openings = ["e2e4", "d2d4", "c2c4", "g1f3"]

    with TestClient(server.app, raise_server_exceptions=False) as client:
        def _play_one(opening_uci: str) -> tuple[str, str, dict]:
            ng = client.post("/api/new_game", json={"human_color": "white", "mode": "ragebait"})
            assert ng.status_code == 200
            ng_data = ng.json()
            sid = ng_data["session_id"]
            tok = ng_data["session_token"]
            assert isinstance(tok, str) and len(tok) >= 16
            assert ng_data["game_id"] == sid
            assert ng_data["cadence_delay_sec"] == ng_data["bot_delay_sec"]
            _assert_live_fog_of_war(ng_data)

            mv = client.post(
                "/api/move",
                json={"session_id": sid, "uci": opening_uci, "human_move_time_sec": 1.2},
                headers={"X-Session-Token": tok},
            )
            assert mv.status_code == 200
            mv_data = mv.json()
            assert mv_data["session_id"] == sid
            assert mv_data["game_id"] == sid
            assert mv_data["cadence_delay_sec"] == mv_data["bot_delay_sec"]
            assert len(mv_data["move_history"]) == 2
            assert mv_data["move_history"][0]["uci"] == opening_uci
            assert mv_data["bot_move_uci"] is not None
            assert set(mv_data["captured"].keys()) == {"white", "black", "material_diff"}
            _assert_live_fog_of_war(mv_data)
            return sid, tok, mv_data

        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_play_one, openings))

        session_ids = [sid for sid, _, _ in results]
        assert len(set(session_ids)) == 4

        # Verify each session retained its own independent board state & autopsy telemetry
        for (sid, tok, mv_data), opening_uci in zip(results, openings):
            snap = client.get(f"/api/session/{sid}", headers={"X-Session-Token": tok})
            assert snap.status_code == 200
            snap_data = snap.json()
            assert snap_data["fen"] == mv_data["fen"]
            assert snap_data["move_history"][0]["uci"] == opening_uci
            _assert_live_fog_of_war(snap_data)

            aut = client.get(f"/api/autopsy/{sid}", headers={"X-Session-Token": tok})
            assert aut.status_code == 200
            aut_data = aut.json()
            assert isinstance(aut_data["eval_history"], list) and len(aut_data["eval_history"]) == 3
            assert aut_data["autopsy_available"] is True

    _assert_no_stockfish_leak(baseline)


def test_errors_mode_resign_pgn_post_gameover_and_eviction(monkeypatch) -> None:
    baseline = _count_stockfish_processes()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("STOCKFISH_POOL_WORKERS", "2")
    monkeypatch.setenv("MAX_SESSIONS", "2")
    monkeypatch.setenv("SESSION_TTL_SEC", "60")

    with TestClient(server.app, raise_server_exceptions=False) as client:
        # Unknown session -> 404
        r404 = client.post("/api/move", json={"session_id": "nonexistent", "uci": "e2e4"})
        assert r404.status_code == 404

        # Create game and test illegal move -> 400
        g1 = client.post("/api/new_game", json={"human_color": "white", "mode": "ragebait"}).json()
        sid1 = g1["session_id"]
        tok1 = g1["session_token"]

        r400 = client.post(
            "/api/move",
            json={"game_id": sid1, "uci": "e2e5"},
            headers={"X-Session-Token": tok1},
        )
        assert r400.status_code == 400

        # Mode switch (using game_id alias)
        rmode = client.post(
            "/api/mode",
            json={"game_id": sid1, "mode": "serious"},
            headers={"X-Session-Token": tok1},
        )
        assert rmode.status_code == 200
        mdata = rmode.json()
        assert mdata["session_id"] == sid1
        assert mdata["serious_mode"] is True
        assert mdata["bot_mood"] == "serious"

        # Make a legal move then export PGN and resign
        rmv = client.post(
            "/api/move",
            json={"session_id": sid1, "uci": "e2e4"},
            headers={"X-Session-Token": tok1},
        )
        assert rmv.status_code == 200

        rpgn = client.get(f"/api/pgn/{sid1}", headers={"X-Session-Token": tok1})
        assert rpgn.status_code == 200
        assert "text/plain" in rpgn.headers["content-type"]
        assert "1. e4" in rpgn.text

        rres = client.post(
            "/api/resign",
            json={"session_id": sid1},
            headers={"X-Session-Token": tok1},
        )
        assert rres.status_code == 200
        res_data = rres.json()
        assert res_data["game_over"] is True
        assert res_data["termination"] == "resignation"
        assert res_data["result"] == "0-1"
        assert res_data["autopsy_available"] is True
        assert res_data["banter"] is not None and res_data["banter"]["text"]
        assert res_data["banter_debug"]["trigger"] == "resignation"
        assert len(res_data["tell_timeline"]) >= 2
        assert len(res_data["cadence_log"]) >= 1

        # Double resign and post-game-over /api/mode -> 400
        assert (
            client.post(
                "/api/resign",
                json={"session_id": sid1},
                headers={"X-Session-Token": tok1},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/mode",
                json={"session_id": sid1, "mode": "ragebait"},
                headers={"X-Session-Token": tok1},
            ).status_code
            == 400
        )

        # Max-sessions eviction (MAX_SESSIONS=2): finished sid1 evicted first
        time.sleep(0.02)
        g2 = client.post("/api/new_game", json={"human_color": "white"}).json()
        time.sleep(0.02)
        g3 = client.post("/api/new_game", json={"human_color": "white"}).json()
        assert g2["session_id"] != g3["session_id"]
        assert client.get(f"/api/session/{sid1}").status_code == 404
        assert client.get(f"/api/session/{g3['session_id']}").status_code == 200

    _assert_no_stockfish_leak(baseline)


def test_fog_of_war_shark_lock_black_seed_terminal_evals_and_blunders(monkeypatch) -> None:
    baseline = _count_stockfish_processes()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("STOCKFISH_POOL_WORKERS", "2")

    with TestClient(server.app, raise_server_exceptions=False) as client:
        # 1. Black new_game seeds eval_history=[0, white_cp] while omitting telemetry live
        gb = client.post("/api/new_game", json={"human_color": "black", "mode": "ragebait"})
        assert gb.status_code == 200
        gb_data = gb.json()
        _assert_live_fog_of_war(gb_data)
        sid_b = gb_data["session_id"]
        tok_b = gb_data["session_token"]
        assert gb_data["bot_move_uci"] is not None

        aut_b = client.get(f"/api/autopsy/{sid_b}", headers={"X-Session-Token": tok_b}).json()
        for key in AUTOPSY_REQUIRED_KEYS:
            assert key in aut_b, f"Missing autopsy key: {key}"
        assert aut_b["eval_history"][0] == 0
        assert len(aut_b["eval_history"]) == 2
        assert aut_b["map_tier"] == "Uncertain"
        assert len(aut_b["cadence_log"]) == 1
        assert len(aut_b["tell_timeline"]) == 1

        # 2. Hidden shark_lock in ragebait mode MUST NOT leak serious_mode=True or bot_mood="serious" live
        gw = client.post("/api/new_game", json={"human_color": "white", "mode": "ragebait"}).json()
        sid_w = gw["session_id"]
        tok_w = gw["session_token"]
        sess_w = server.state.store.get(sid_w)
        sess_w.agent.belief_state.shark_lock = True
        sess_w.agent.belief_state.probs = [0.02, 0.03, 0.05, 0.90]
        sess_w.agent.belief_state.move_count = 6

        # Mode switch back to ragebait must NOT expose shark_lock
        rm = client.post(
            "/api/mode",
            json={"session_id": sid_w, "mode": "ragebait"},
            headers={"X-Session-Token": tok_w},
        )
        assert rm.status_code == 200
        rm_data = rm.json()
        assert rm_data["serious_mode"] is False
        assert rm_data["bot_mood"] != "serious"
        assert rm_data["bot_mood"] == "predator"

        # Playing a move while shark_lock=True keeps live serious_mode=False & bot_mood != "serious"
        mv_shark = client.post(
            "/api/move",
            json={"session_id": sid_w, "uci": "e2e4", "human_move_time_sec": 1.0},
            headers={"X-Session-Token": tok_w},
        )
        assert mv_shark.status_code == 200
        mv_shark_data = mv_shark.json()
        _assert_live_fog_of_war(mv_shark_data)
        assert mv_shark_data["serious_mode"] is False
        assert mv_shark_data["bot_mood"] != "serious"
        if mv_shark_data["banter"] is not None:
            assert mv_shark_data["banter"]["mood"] != "serious"

        # Autopsy reveals shark_lock_triggered & internal_serious_mode
        aut_w = client.get(f"/api/autopsy/{sid_w}", headers={"X-Session-Token": tok_w}).json()
        assert aut_w["shark_lock_triggered"] is True
        assert aut_w["shark_lock_ply"] == 1
        assert aut_w["internal_serious_mode"] is True

        # 3. Blunder detection: hanging Queen to Bc8xg4 triggers player_blunder=True and records blunder_plies
        g_bl = client.post("/api/new_game", json={"human_color": "white", "mode": "ragebait"}).json()
        sid_bl = g_bl["session_id"]
        tok_bl = g_bl["session_token"]
        sess_bl = server.state.store.get(sid_bl)
        sess_bl.board = chess.Board("rnbqkbnr/ppp2ppp/8/3pp3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3")
        sess_bl.pgn_sans = []
        sess_bl.eval_cp = 0
        sess_bl.eval_history = [0]

        mv_bl = client.post(
            "/api/move",
            json={"session_id": sid_bl, "uci": "d1g4", "human_move_time_sec": 0.8},
            headers={"X-Session-Token": tok_bl},
        )
        assert mv_bl.status_code == 200
        mv_bl_data = mv_bl.json()
        _assert_live_fog_of_war(mv_bl_data)
        assert mv_bl_data["player_blunder"] is True
        aut_bl = client.get(f"/api/autopsy/{sid_bl}", headers={"X-Session-Token": tok_bl}).json()
        assert 1 in aut_bl["blunder_plies"]
        assert aut_bl["move_history"][0]["is_human_blunder"] is True

        # 4. Terminal checkmate eval (+10990) & post-mate resign -> 400
        g_mate = client.post("/api/new_game", json={"human_color": "white", "mode": "ragebait"}).json()
        sid_m = g_mate["session_id"]
        tok_m = g_mate["session_token"]
        sess_m = server.state.store.get(sid_m)
        sess_m.board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
        sess_m.pgn_sans = []
        sess_m.eval_cp = 100
        sess_m.eval_history = [100]

        mv_mate = client.post(
            "/api/move",
            json={"session_id": sid_m, "uci": "h5f7", "human_move_time_sec": 0.7},
            headers={"X-Session-Token": tok_m},
        )
        assert mv_mate.status_code == 200
        mate_data = mv_mate.json()
        assert mate_data["game_over"] is True
        assert mate_data["result"] == "1-0"
        assert mate_data["termination"] == "checkmate"
        assert mate_data["eval_cp"] == 10990
        assert mate_data["eval_history"][-1] == 10990
        assert mate_data["autopsy_available"] is True
        assert (
            client.post(
                "/api/resign",
                json={"session_id": sid_m},
                headers={"X-Session-Token": tok_m},
            ).status_code
            == 400
        )

        # 5. Terminal stalemate eval (0)
        g_stale = client.post("/api/new_game", json={"human_color": "white", "mode": "ragebait"}).json()
        sid_st = g_stale["session_id"]
        tok_st = g_stale["session_token"]
        sess_st = server.state.store.get(sid_st)
        sess_st.board = chess.Board("7k/5K2/8/6Q1/8/8/8/8 w - - 0 1")
        sess_st.pgn_sans = []
        sess_st.eval_cp = 900
        sess_st.eval_history = [900]

        mv_st = client.post(
            "/api/move",
            json={"session_id": sid_st, "uci": "g5g6", "human_move_time_sec": 0.5},
            headers={"X-Session-Token": tok_st},
        )
        assert mv_st.status_code == 200
        st_data = mv_st.json()
        assert st_data["game_over"] is True
        assert st_data["termination"] == "stalemate"
        assert st_data["eval_cp"] == 0
        assert st_data["eval_history"][-1] == 0

    _assert_no_stockfish_leak(baseline)


def test_security_headers_docs_body_cap_validation_and_session_tokens(monkeypatch) -> None:
    baseline = _count_stockfish_processes()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("STOCKFISH_POOL_WORKERS", "2")

    with TestClient(server.app, raise_server_exceptions=False) as client:
        # Public API docs disabled by default
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404

        # Security headers on / and /api/* (HF-safe CSP, NO X-Frame-Options)
        for path in ("/", "/api/health"):
            r = client.get(path)
            assert r.status_code == 200
            assert r.headers.get("x-content-type-options") == "nosniff"
            assert r.headers.get("referrer-policy") == "no-referrer"
            assert "camera=()" in (r.headers.get("permissions-policy") or "")
            csp = r.headers.get("content-security-policy") or ""
            assert "frame-ancestors 'self' https://huggingface.co https://*.hf.space" in csp
            assert "x-frame-options" not in r.headers
            if path.startswith("/api/"):
                assert r.headers.get("cache-control") == "no-store"

        # 32 KB body size limit -> 413 (both Content-Length and chunked stream)
        oversized = '{"human_color":"white","pad":"' + ("A" * 34000) + '"}'
        r413 = client.post(
            "/api/new_game",
            content=oversized,
            headers={"Content-Type": "application/json"},
        )
        assert r413.status_code == 413
        assert r413.headers.get("x-content-type-options") == "nosniff"
        assert r413.headers.get("cache-control") == "no-store"

        def _chunked_body():
            for _ in range(5):
                yield b"A" * 8000

        r413_stream = client.post(
            "/api/new_game",
            content=_chunked_body(),
            headers={"Content-Type": "application/json"},
        )
        assert r413_stream.status_code == 413

        # RequestValidationError allowlists ONLY {loc, msg, type} — no echoed input or ctx
        secret_marker = "DO_NOT_ECHO_THIS_SENTINEL_12345"
        r422_extra = client.post(
            "/api/new_game",
            json={"human_color": "white", "unexpected": secret_marker},
        )
        assert r422_extra.status_code == 422
        assert secret_marker not in r422_extra.text
        for err in r422_extra.json()["detail"]:
            assert set(err.keys()) == {"loc", "msg", "type"}

        r422_nan = client.post(
            "/api/new_game",
            content='{"human_color":"white","time_control_sec":NaN}',
            headers={"Content-Type": "application/json"},
        )
        assert r422_nan.status_code == 422
        for err in r422_nan.json()["detail"]:
            assert set(err.keys()) == {"loc", "msg", "type"}

        assert client.get("/api/session/bad$id!").status_code == 422
        assert (
            client.post(
                "/api/move",
                json={"session_id": "abc", "game_id": "def", "uci": "e2e4"},
            ).status_code
            == 422
        )

        # X-Session-Token validation
        ng = client.post("/api/new_game", json={"human_color": "white"}).json()
        sid = ng["session_id"]
        tok = ng["session_token"]

        assert client.get(f"/api/session/{sid}", headers={"X-Session-Token": "wrong"}).status_code == 403
        assert client.get(f"/api/autopsy/{sid}", headers={"X-Session-Token": "wrong"}).status_code == 403
        assert client.get(f"/api/pgn/{sid}", headers={"X-Session-Token": "wrong"}).status_code == 403
        assert (
            client.post(
                "/api/mode",
                json={"session_id": sid, "mode": "serious"},
                headers={"X-Session-Token": "wrong"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/move",
                json={"session_id": sid, "uci": "e2e4"},
                headers={"X-Session-Token": "wrong"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/resign",
                json={"session_id": sid},
                headers={"X-Session-Token": "wrong"},
            ).status_code
            == 403
        )

        # Strict mode: REQUIRE_SESSION_TOKEN=1 rejects missing header with 403, accepts valid token
        monkeypatch.setenv("REQUIRE_SESSION_TOKEN", "1")
        assert client.get(f"/api/session/{sid}").status_code == 403
        assert client.get(f"/api/session/{sid}", headers={"X-Session-Token": tok}).status_code == 200
        monkeypatch.setenv("REQUIRE_SESSION_TOKEN", "0")

    _assert_no_stockfish_leak(baseline)


def test_cross_ip_eviction_protection_rate_limit_and_atomic_checkout(monkeypatch) -> None:
    baseline = _count_stockfish_processes()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("STOCKFISH_POOL_WORKERS", "2")
    monkeypatch.setenv("RATE_LIMIT_NEW_GAME_PER_MIN", "3")

    with TestClient(server.app, raise_server_exceptions=False) as client:
        # Per-IP sliding-window rate limit returns 429 with Retry-After
        for _ in range(3):
            assert client.post("/api/new_game", json={"human_color": "white"}).status_code == 200
        r429 = client.post("/api/new_game", json={"human_color": "white"})
        assert r429.status_code == 429
        assert int(r429.headers.get("retry-after", "0")) >= 1

        # Unit test SessionStore cross-IP eviction protection & atomic checkout
        store = server.SessionStore(max_sessions=10, max_sessions_per_ip=8, ttl_sec=1800.0)
        victim_agent = server._create_session_agent()
        victim = server.GameSession(
            session_id="victim-ip-b",
            human_color="white",
            mode="ragebait",
            time_control_sec=300.0,
            increment_sec=0.0,
            agent=victim_agent,
            owner_ip="203.0.113.20",
        )
        store.add(victim)

        # 64-session flood from IP-A stays capped at 8 and NEVER evicts IP-B
        for i in range(64):
            att = server.GameSession(
                session_id=f"attacker-a-{i}",
                human_color="white",
                mode="ragebait",
                time_control_sec=300.0,
                increment_sec=0.0,
                agent=server._create_session_agent(),
                owner_ip="198.51.100.1",
            )
            store.add(att)

        assert store.get("victim-ip-b").session_id == "victim-ip-b"
        assert store.count() == 9  # 1 (IP-B) + 8 (IP-A cap)

        # Filling the remaining global slot with IP-C, then IP-D must get 503 (never evict IP-B)
        store.add(
            server.GameSession(
                session_id="user-c",
                human_color="white",
                mode="ragebait",
                time_control_sec=300.0,
                increment_sec=0.0,
                agent=server._create_session_agent(),
                owner_ip="198.51.100.2",
            )
        )
        assert store.count() == 10
        with pytest.raises(server.HTTPException) as exc_info:
            store.add(
                server.GameSession(
                    session_id="user-d",
                    human_color="white",
                    mode="ragebait",
                    time_control_sec=300.0,
                    increment_sec=0.0,
                    agent=server._create_session_agent(),
                    owner_ip="198.51.100.3",
                )
            )
        assert exc_info.value.status_code == 503
        assert store.get("victim-ip-b").session_id == "victim-ip-b"

        # Atomic checkout prevents TTL eviction while pinned
        short_store = server.SessionStore(max_sessions=2, max_sessions_per_ip=2, ttl_sec=1.0)
        pinned = server.GameSession(
            session_id="pinned-1",
            human_color="white",
            mode="ragebait",
            time_control_sec=300.0,
            increment_sec=0.0,
            agent=server._create_session_agent(),
            owner_ip="127.0.0.1",
        )
        short_store.add(pinned)
        with short_store.checkout("pinned-1") as s_pin:
            s_pin.last_access = time.monotonic() - 10.0
            assert short_store.evict_expired() == 0
            assert short_store.count() == 1
        pinned.last_access = time.monotonic() - 10.0
        assert short_store.evict_expired() == 1
        assert short_store.count() == 0

    _assert_no_stockfish_leak(baseline)


def test_profiler_rollback_409_conflict_cancel_safety_and_pool_503(monkeypatch) -> None:
    baseline = _count_stockfish_processes()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("STOCKFISH_POOL_WORKERS", "2")
    monkeypatch.setenv("SESSION_TTL_SEC", "1.0")

    with TestClient(server.app, raise_server_exceptions=False) as client:
        s1_res = client.post("/api/new_game", json={"human_color": "white", "mode": "ragebait"}).json()
        s2_res = client.post("/api/new_game", json={"human_color": "white", "mode": "ragebait"}).json()
        sid1, tok1 = s1_res["session_id"], s1_res["session_token"]
        sid2 = s2_res["session_id"]

        sess1 = server.state.store.get(sid1)
        sess2 = server.state.store.get(sid2)
        assert sess1.agent.banter_engine is server.state.banter_engine
        assert sess2.agent.banter_engine is server.state.banter_engine
        assert sess1.agent.probe_book is server.state.probe_book
        assert sess1.agent.cadence is server.state.cadence
        assert sess1.agent._banter_recent_ids is not sess2.agent._banter_recent_ids

        # 1. Mid-turn rollback: select_move failure rolls back board AND profiler state cleanly
        def _boom(*_args, **_kwargs):
            raise RuntimeError("simulated engine failure")

        probs_before = list(sess1.agent.profiler.state.probs)
        assert sess1.agent.profiler.state.move_count == 0
        with monkeypatch.context() as mp:
            mp.setattr(sess1.agent, "select_move", _boom)
            r_err = client.post(
                "/api/move",
                json={"session_id": sid1, "uci": "e2e4", "human_move_time_sec": 2.5},
                headers={"X-Session-Token": tok1},
            )
        assert r_err.status_code == 500
        assert r_err.json() == {"detail": "Internal server error"}
        assert sess1.agent.profiler.state.move_count == 0
        assert sess1.agent.profiler.state.probs == probs_before
        assert sess1.agent.profiler.move_times == []
        assert len(sess1.board.move_stack) == 0

        # Retrying e2e4 succeeds cleanly and increments profiler move_count to exactly 1
        r_ok = client.post(
            "/api/move",
            json={"session_id": sid1, "uci": "e2e4", "human_move_time_sec": 1.0},
            headers={"X-Session-Token": tok1},
        )
        assert r_ok.status_code == 200
        assert sess1.agent.profiler.state.move_count == 1

        # 2. Simulated cancelled /api/move where thread_lock is still held -> 409 Conflict across all routes
        assert sess1.thread_lock.acquire(blocking=False)
        try:
            assert (
                client.post(
                    "/api/move",
                    json={"session_id": sid1, "uci": "d2d4"},
                    headers={"X-Session-Token": tok1},
                ).status_code
                == 409
            )
            assert (
                client.post(
                    "/api/mode",
                    json={"session_id": sid1, "mode": "serious"},
                    headers={"X-Session-Token": tok1},
                ).status_code
                == 409
            )
            assert (
                client.post(
                    "/api/resign",
                    json={"session_id": sid1},
                    headers={"X-Session-Token": tok1},
                ).status_code
                == 409
            )
            assert (
                client.get(f"/api/session/{sid1}", headers={"X-Session-Token": tok1}).status_code
                == 409
            )
            assert (
                client.get(f"/api/autopsy/{sid1}", headers={"X-Session-Token": tok1}).status_code
                == 409
            )
            assert (
                client.get(f"/api/pgn/{sid1}", headers={"X-Session-Token": tok1}).status_code
                == 409
            )
        finally:
            sess1.thread_lock.release()

        # Post-cancel retry with already-played e2e4 returns clean 400 (no AssertionError)
        assert (
            client.post(
                "/api/move",
                json={"session_id": sid1, "uci": "e2e4"},
                headers={"X-Session-Token": tok1},
            ).status_code
            == 400
        )

        # 3. Real concurrent /api/move burst on same session -> 1x 200 + 1x 409
        orig_select = sess1.agent.select_move
        entered = threading.Event()
        release = threading.Event()

        def _slow_select(*args, **kwargs):
            entered.set()
            release.wait(timeout=3.0)
            return orig_select(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(sess1.agent, "select_move", _slow_select)
            with ThreadPoolExecutor(max_workers=2) as ex:
                f1 = ex.submit(
                    client.post,
                    "/api/move",
                    json={"session_id": sid1, "uci": "d2d4"},
                    headers={"X-Session-Token": tok1},
                )
                assert entered.wait(timeout=3.0)
                r_conflict = client.post(
                    "/api/move",
                    json={"session_id": sid1, "uci": "g1f3"},
                    headers={"X-Session-Token": tok1},
                )
                release.set()
                r_first = f1.result(timeout=10.0)
        assert r_first.status_code == 200
        assert r_conflict.status_code == 409

        # 4. Pool TimeoutError -> 503 with Retry-After: 2
        s_timeout = client.post("/api/new_game", json={"human_color": "white"}).json()
        sid_timeout = s_timeout["session_id"]

        class _TimeoutPool:
            worker_pids = [1, 2]

            @contextmanager
            def acquire(self, timeout: float = 12.0):
                raise TimeoutError("pool exhausted")
                yield  # pragma: no cover

        orig_pool = server.state.pool
        try:
            server.state.pool = _TimeoutPool()  # type: ignore[assignment]
            r503 = client.post(
                "/api/move",
                json={"session_id": sid_timeout, "uci": "e2e4"},
            )
            assert r503.status_code == 503
            assert r503.headers.get("retry-after") == "2"
        finally:
            server.state.pool = orig_pool

        # 5. Cancelled BaseException during Black new_game leaks 0 sessions
        count_before = server.state.store.count()

        def _raise_cancelled(*_args, **_kwargs):
            raise asyncio.CancelledError("client disconnected")

        with monkeypatch.context() as mp:
            mp.setattr(server, "_run_bot_opening_move", _raise_cancelled)
            try:
                client.post("/api/new_game", json={"human_color": "black"})
            except BaseException:
                pass
        assert server.state.store.count() == count_before

        # 6. TTL expiry verified via store.count() == 0 and 404
        time.sleep(1.15)
        assert client.get("/api/health").status_code == 200
        assert server.state.store.count() == 0
        assert client.get(f"/api/session/{sid1}").status_code == 404

    _assert_no_stockfish_leak(baseline)


def test_clocks_telemetry_preservation_delay_subtraction_and_env_parsing(monkeypatch) -> None:
    baseline = _count_stockfish_processes()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("STOCKFISH_POOL_WORKERS", "2")

    # Safe _env_int / _env_float parsing (T-056)
    monkeypatch.setenv("TEST_INT_EMPTY", "")
    monkeypatch.setenv("TEST_INT_BAD", "not_a_number")
    monkeypatch.setenv("TEST_FLOAT_INF", "inf")
    monkeypatch.setenv("TEST_FLOAT_NAN", "NaN")
    assert server._env_int("TEST_INT_EMPTY", 7, 1, 10) == 7
    assert server._env_int("TEST_INT_BAD", 7, 1, 10) == 7
    assert server._env_float("TEST_FLOAT_INF", 42.0, 1.0, 100.0) == 42.0
    assert server._env_float("TEST_FLOAT_NAN", 42.0, 1.0, 100.0) == 42.0

    # Explicit bogus STOCKFISH_PATH fails fast
    monkeypatch.setenv("STOCKFISH_PATH", str(PROJECT_ROOT / "bin" / "definitely_missing_sf_999.exe"))
    with pytest.raises(FileNotFoundError):
        server.resolve_stockfish_path()
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)

    # PORT default is 8000 locally and respects PORT=7860
    monkeypatch.delenv("PORT", raising=False)
    assert server._env_int("PORT", 8000, 1, 65535) == 8000
    monkeypatch.setenv("PORT", "7860")
    assert server._env_int("PORT", 8000, 1, 65535) == 7860

    with TestClient(server.app, raise_server_exceptions=False) as client:
        ng = client.post(
            "/api/new_game",
            json={"human_color": "white", "mode": "ragebait", "time_control_sec": 300.0},
        ).json()
        sid = ng["session_id"]
        tok = ng["session_token"]
        sess = server.state.store.get(sid)

        # T-050 + T-051 + T-022: verify telemetry fields flow through dataclasses.replace,
        # spoofed 86400s clock is clamped, and compute_s is subtracted from delay_s
        captured_clock: dict[str, ClockTelemetry] = {}
        orig_observe = sess.agent.observe_opponent_move
        orig_select = sess.agent.select_move

        def _spy_observe(*args, **kwargs):
            res = orig_observe(*args, **kwargs)
            sess.agent.last_clock_telemetry = ClockTelemetry(
                opp_move_time_s=float(kwargs.get("move_time_sec") or 0.0),
                opp_rem_s=295.0,
                agent_rem_s=300.0,
                base_time_s=300.0,
                inc_s=0.0,
                clock_enabled=True,
                rolling_median_s=3.7,
                blunder_streak=2,
                panic_score=0.85,
                clock_tell="rage_premove",
                z_win=-2.1,
                cadence_ratio=1.65,
            )
            sess.agent.last_clock_tell = "rage_premove"
            return res

        def _spy_select(board, clock=None, **kwargs):
            assert clock is not None
            captured_clock["clock"] = clock
            time.sleep(0.15)
            dec = orig_select(board, clock=clock, **kwargs)
            dec.delay_s = 1.5
            return dec

        with monkeypatch.context() as mp:
            mp.setattr(sess.agent, "observe_opponent_move", _spy_observe)
            mp.setattr(sess.agent, "select_move", _spy_select)
            mv = client.post(
                "/api/move",
                json={
                    "session_id": sid,
                    "uci": "e2e4",
                    "human_move_time_sec": 3600.0,
                    "human_clock_sec": 86400.0,
                    "bot_clock_sec": 0.0,
                },
                headers={"X-Session-Token": tok},
            )
        assert mv.status_code == 200
        mv_data = mv.json()

        # T-050: tilt & cadence fields preserved into select_move
        clk = captured_clock["clock"]
        assert clk.blunder_streak == 2
        assert clk.panic_score == pytest.approx(0.85)
        assert clk.z_win == pytest.approx(-2.1)
        assert clk.cadence_ratio == pytest.approx(1.65)
        assert clk.rolling_median_s == pytest.approx(3.7)
        assert clk.opp_move_time_s <= 6.0  # 3600s spoof clamped

        # T-051: server-authoritative clocks resisted 86400s and 0.0s spoofs
        assert mv_data["human_clock_sec"] <= 300.0
        assert mv_data["bot_clock_sec"] > 200.0

        # T-022: compute_s (>= 0.15s) was subtracted from raw delay_s (1.5s)
        assert 0.0 <= mv_data["bot_delay_sec"] <= 1.38
        assert mv_data["cadence_delay_sec"] == mv_data["bot_delay_sec"]

        # T-051: 0.0s remaining server clock triggers time_forfeit + full autopsy
        sess.human_clock_sec = 0.0
        mv_flag = client.post(
            "/api/move",
            json={"session_id": sid, "uci": "d2d4"},
            headers={"X-Session-Token": tok},
        )
        assert mv_flag.status_code == 200
        flag_data = mv_flag.json()
        assert flag_data["game_over"] is True
        assert flag_data["termination"] == "time_forfeit"
        assert flag_data["result"] == "0-1"
        assert flag_data["human_clock_sec"] == 0.0
        assert flag_data["autopsy_available"] is True

    _assert_no_stockfish_leak(baseline)
