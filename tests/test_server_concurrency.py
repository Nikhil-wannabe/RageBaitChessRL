"""Concurrency, session isolation, eviction, and zero-zombie tests for server.py."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import server  # noqa: E402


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


def test_health_and_weights_sha256() -> None:
    baseline = _count_stockfish_processes()
    expected_sha = hashlib.sha256(
        (PROJECT_ROOT / "models" / "ragebait_policy_cycle_3.pt").read_bytes()
    ).hexdigest()

    with TestClient(server.app, raise_server_exceptions=False) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["version"] == "1.1.0"
        assert data["weights"] == "models/ragebait_policy_cycle_3.pt"
        assert data["weights_sha256"] == expected_sha
        assert data["stockfish_ok"] is True
        assert data["engine_pool_size"] >= 1
        assert data["max_sessions"] >= 1

    assert _count_stockfish_processes() <= baseline


def test_four_concurrent_sessions_isolated() -> None:
    baseline = _count_stockfish_processes()
    openings = ["e2e4", "d2d4", "c2c4", "g1f3"]

    with TestClient(server.app, raise_server_exceptions=False) as client:
        def _play_one(opening_uci: str) -> tuple[str, dict]:
            ng = client.post("/api/new_game", json={"human_color": "white", "mode": "ragebait"})
            assert ng.status_code == 200
            ng_data = ng.json()
            sid = ng_data["session_id"]
            assert ng_data["game_id"] == sid
            assert ng_data["cadence_delay_sec"] == ng_data["bot_delay_sec"]

            mv = client.post(
                "/api/move",
                json={"session_id": sid, "uci": opening_uci, "human_move_time_sec": 1.2},
            )
            assert mv.status_code == 200
            mv_data = mv.json()
            assert mv_data["session_id"] == sid
            assert mv_data["game_id"] == sid
            assert mv_data["cadence_delay_sec"] == mv_data["bot_delay_sec"]
            assert len(mv_data["move_history"]) == 2
            assert mv_data["move_history"][0]["uci"] == opening_uci
            assert mv_data["bot_move_uci"] is not None
            assert isinstance(mv_data["eval_history"], list) and len(mv_data["eval_history"]) >= 2
            assert set(mv_data["captured"].keys()) == {"white", "black", "material_diff"}
            return sid, mv_data

        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_play_one, openings))

        session_ids = [sid for sid, _ in results]
        assert len(set(session_ids)) == 4

        # Verify each session retained its own independent board state
        for (sid, mv_data), opening_uci in zip(results, openings):
            snap = client.get(f"/api/session/{sid}")
            assert snap.status_code == 200
            snap_data = snap.json()
            assert snap_data["fen"] == mv_data["fen"]
            assert snap_data["move_history"][0]["uci"] == opening_uci

    assert _count_stockfish_processes() <= baseline


def test_errors_mode_resign_pgn_and_eviction(monkeypatch) -> None:
    baseline = _count_stockfish_processes()
    monkeypatch.setenv("MAX_SESSIONS", "2")
    monkeypatch.setenv("SESSION_TTL_SEC", "60")

    with TestClient(server.app, raise_server_exceptions=False) as client:
        # Unknown session -> 404
        r404 = client.post("/api/move", json={"session_id": "nonexistent", "uci": "e2e4"})
        assert r404.status_code == 404

        # Create game and test illegal move -> 400
        g1 = client.post("/api/new_game", json={"human_color": "white", "mode": "ragebait"}).json()
        sid1 = g1["session_id"]

        r400 = client.post("/api/move", json={"game_id": sid1, "uci": "e2e5"})
        assert r400.status_code == 400

        # Mode switch (using game_id alias)
        rmode = client.post("/api/mode", json={"game_id": sid1, "mode": "serious"})
        assert rmode.status_code == 200
        mdata = rmode.json()
        assert mdata["session_id"] == sid1
        assert mdata["serious_mode"] is True

        # Make a legal move then export PGN and resign
        rmv = client.post("/api/move", json={"session_id": sid1, "uci": "e2e4"})
        assert rmv.status_code == 200

        rpgn = client.get(f"/api/pgn/{sid1}")
        assert rpgn.status_code == 200
        assert "text/plain" in rpgn.headers["content-type"]
        assert "1. e4" in rpgn.text

        rres = client.post("/api/resign", json={"session_id": sid1})
        assert rres.status_code == 200
        res_data = rres.json()
        assert res_data["game_over"] is True
        assert res_data["termination"] == "resignation"
        assert res_data["result"] == "0-1"

        # Max-sessions eviction (MAX_SESSIONS=2): creating 2 more evicts sid1
        time.sleep(0.02)
        g2 = client.post("/api/new_game", json={"human_color": "white"}).json()
        time.sleep(0.02)
        g3 = client.post("/api/new_game", json={"human_color": "white"}).json()
        assert g2["session_id"] != g3["session_id"]
        assert client.get(f"/api/session/{sid1}").status_code == 404
        assert client.get(f"/api/session/{g3['session_id']}").status_code == 200

    assert _count_stockfish_processes() <= baseline


def test_v11_fields_shared_components_security_rollback_and_ttl(monkeypatch) -> None:
    baseline = _count_stockfish_processes()
    monkeypatch.setenv("SESSION_TTL_SEC", "1.0")

    with TestClient(server.app, raise_server_exceptions=False) as client:
        # Security header on health
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.headers.get("x-content-type-options") == "nosniff"

        # Invalid session_id format -> 422, mismatched session_id/game_id -> 422, NaN -> 422
        assert client.get("/api/session/bad$id!").status_code == 422
        assert (
            client.post(
                "/api/move",
                json={"session_id": "abc", "game_id": "def", "uci": "e2e4"},
            ).status_code
            == 422
        )
        r_nan = client.post(
            "/api/new_game",
            content='{"human_color":"white","time_control_sec":NaN}',
            headers={"Content-Type": "application/json"},
        )
        assert r_nan.status_code == 422

        # Create two sessions and verify shared read-only components + isolated per-session state
        s1_res = client.post("/api/new_game", json={"human_color": "white", "mode": "ragebait"}).json()
        s2_res = client.post("/api/new_game", json={"human_color": "white", "mode": "ragebait"}).json()
        sid1, sid2 = s1_res["session_id"], s2_res["session_id"]

        sess1 = server.state.store.get(sid1)
        sess2 = server.state.store.get(sid2)
        assert sess1.agent.banter_engine is server.state.banter_engine
        assert sess2.agent.banter_engine is server.state.banter_engine
        assert sess1.agent.probe_book is server.state.probe_book
        assert sess1.agent.cadence is server.state.cadence
        assert sess1.agent._banter_recent_ids is not sess2.agent._banter_recent_ids

        # Play e2e4 and verify v1.1 telemetry fields + PGN nosniff
        mv = client.post("/api/move", json={"session_id": sid1, "uci": "e2e4", "human_move_time_sec": 1.0})
        assert mv.status_code == 200
        mv_data = mv.json()
        for key in (
            "bot_mood",
            "opening_name",
            "bm_promotions_done",
            "traps_sprung",
            "banter",
            "banter_debug",
            "eval_history",
            "captured",
        ):
            assert key in mv_data
        assert mv_data["bot_mood"] in ("smug", "scheming", "mocking", "predator", "serious", "sadistic_bm")

        pgn_resp = client.get(f"/api/pgn/{sid1}")
        assert pgn_resp.status_code == 200
        assert pgn_resp.headers.get("x-content-type-options") == "nosniff"

        # Mid-turn rollback: if select_move raises, session must NOT brick
        def _boom(*_args, **_kwargs):
            raise RuntimeError("simulated engine failure")

        monkeypatch.setattr(sess1.agent, "select_move", _boom)
        r_err = client.post("/api/move", json={"session_id": sid1, "uci": "d2d4"})
        assert r_err.status_code == 500
        assert r_err.json() == {"detail": "Internal server error"}
        monkeypatch.undo()

        # Verify session is still at human's turn and accepts d2d4 cleanly
        r_ok = client.post("/api/move", json={"session_id": sid1, "uci": "d2d4"})
        assert r_ok.status_code == 200

        # TTL eviction: wait > 1.0s and trigger eviction via health
        time.sleep(1.15)
        assert client.get("/api/health").json()["active_sessions"] == 0
        assert client.get(f"/api/session/{sid1}").status_code == 404

    assert _count_stockfish_processes() <= baseline
