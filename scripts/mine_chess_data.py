"""Empirical chess data miner for RageBaitChessRL.

Queries live Lichess Opening Explorer API and Chess.com Public API
to measure Elo-tier move distributions, trap collapse rates,
resignation/timeout tilt patterns, and real legal FIDE PGNs.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import chess
import chess.pgn
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "elo_tilt_stats.json")

HEADERS = {
    "User-Agent": "RageBaitChessRL-EmpiricalStudy/1.0 (contact: research@ragebaitchess.local)",
    "Accept": "application/json",
}

LICHESS_TIERS = {
    "Beginner": {"ratings": "0", "elo_range": "400-800"},
    "Intermediate": {"ratings": "1000,1200", "elo_range": "800-1400"},
    "Club": {"ratings": "1400,1600,1800", "elo_range": "1400-2000"},
    "Shark": {"ratings": "2000,2200,2500", "elo_range": "2000+"},
}

LICHESS_PROBES = [
    {"id": "start_pos", "name": "Starting Position (Move 1)", "category": "diagnostic_probe", "play": ""},
    {"id": "after_1e4", "name": "After 1.e4", "category": "diagnostic_probe", "play": "e2e4"},
    {"id": "after_1d4", "name": "After 1.d4", "category": "diagnostic_probe", "play": "d2d4"},
    {"id": "wayward_queen", "name": "Wayward Queen (1.e4 e5 2.Qh5)", "category": "diagnostic_probe", "play": "e2e4,e7e5,d1h5"},
    {"id": "scholars_mate_setup", "name": "Scholar's Mate Setup (1.e4 e5 2.Bc4 Nc6 3.Qh5)", "category": "trap", "play": "e2e4,e7e5,f1c4,b8c6,d1h5"},
    {"id": "ruy_lopez", "name": "Ruy Lopez (1.e4 e5 2.Nf3 Nc6 3.Bb5)", "category": "diagnostic_probe", "play": "e2e4,e7e5,g1f3,b8c6,f1b5"},
    {"id": "open_sicilian", "name": "Open Sicilian Probe (1.e4 c5 2.Nf3 d6 3.d4)", "category": "diagnostic_probe", "play": "e2e4,c7c5,g1f3,d7d6,d2d4"},
    {"id": "vienna_gambit", "name": "Vienna Gambit (1.e4 e5 2.Nc3 Nf6 3.f4)", "category": "gambit_trap", "play": "e2e4,e7e5,b1c3,g8f6,f2f4"},
    {"id": "scotch_gambit", "name": "Scotch Gambit (1.e4 e5 2.Nf3 Nc6 3.d4 exd4 4.Bc4)", "category": "gambit_trap", "play": "e2e4,e7e5,g1f3,b8c6,d2d4,e5d4,f1c4"},
    {"id": "fried_liver_setup", "name": "Two Knights / Fried Liver Setup (4.Ng5)", "category": "trap", "play": "e2e4,e7e5,g1f3,b8c6,f1c4,g8f6,f3g5"},
    {"id": "stafford_gambit", "name": "Stafford Gambit (1.e4 e5 2.Nf3 Nf6 3.Nxe5 Nc6 4.Nxc6 dxc6)", "category": "trap", "play": "e2e4,e7e5,g1f3,g8f6,f3e5,b8c6,e5c6,d7c6"},
    {"id": "rousseau_gambit", "name": "Rousseau Gambit (1.e4 e5 2.Nf3 Nc6 3.Bc4 f5)", "category": "trap", "play": "e2e4,e7e5,g1f3,b8c6,f1c4,f7f5"},
    {"id": "blackburne_shilling", "name": "Blackburne Shilling Trap (3...Nd4)", "category": "trap", "play": "e2e4,e7e5,g1f3,b8c6,f1c4,c6d4"},
    {"id": "smith_morra", "name": "Smith-Morra Gambit (1.e4 c5 2.d4 cxd4 3.c3)", "category": "gambit_trap", "play": "e2e4,c7c5,d2d4,c5d4,c2c3"},
    {"id": "englund_trap", "name": "Englund Gambit Trap (1.d4 e5 2.dxe5 Nc6 3.Nf3 Qe7)", "category": "trap", "play": "d2d4,e7e5,d4e5,b8c6,g1f3,d8e7"},
    {"id": "caro_kann_smothered", "name": "Caro-Kann Trap (1.e4 c6 2.d4 d5 3.Nc3 dxe4 4.Nxe4 Nd7 5.Qe2 Ngf6)", "category": "trap", "play": "e2e4,c7c6,d2d4,d7d5,b1c3,d5e4,c3e4,b8d7,d1e2,g8f6"},
]

CHESSCOM_CLUBS = [
    "team-usa",
    "chess-beginners",
    "team-uk",
    "chess-com-community",
]


def http_get_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None,
    receipts: dict[str, Any],
    api_name: str,
    pace_seconds: float = 0.6,
) -> dict[str, Any] | list[Any] | None:
    """Perform paced HTTP GET with backoff and exact receipt logging."""
    max_attempts = 4
    for attempt in range(max_attempts):
        time.sleep(pace_seconds)
        try:
            resp = session.get(url, params=params, headers=HEADERS, timeout=20)
            status = resp.status_code
            receipts["endpoints_queried"].append(
                {"api": api_name, "url": resp.url, "status": status, "attempt": attempt + 1}
            )
            if status == 200:
                receipts["http_200_counts"][api_name] += 1
                return resp.json()
            if status in (429, 403, 502, 503):
                wait_s = (2 ** attempt) * 1.5
                receipts["errors_and_retries"].append(
                    {
                        "api": api_name,
                        "url": resp.url,
                        "status": status,
                        "action": f"sleep_{wait_s}s_retry",
                    }
                )
                time.sleep(wait_s)
                continue
            receipts["errors_and_retries"].append(
                {"api": api_name, "url": resp.url, "status": status, "action": "skipped"}
            )
            return None
        except requests.RequestException as exc:
            wait_s = (2 ** attempt) * 1.5
            receipts["errors_and_retries"].append(
                {"api": api_name, "url": url, "error": str(exc), "action": f"sleep_{wait_s}s_retry"}
            )
            time.sleep(wait_s)
    return None


def mine_lichess_explorer(session: requests.Session, receipts: dict[str, Any]) -> dict[str, Any]:
    """Query Lichess Masters Opening Explorer across diagnostic probes and record /lichess status."""
    lichess_url = "https://explorer.lichess.ovh/lichess"
    masters_url = "https://explorer.lichess.ovh/masters"
    results: dict[str, Any] = {}

    # Probe /lichess endpoint once to record live HTTP status receipt
    http_get_json(
        session,
        lichess_url,
        {"variant": "standard", "speeds": "blitz,rapid", "ratings": "1600", "moves": 5},
        receipts,
        "lichess",
        pace_seconds=0.5,
    )

    for probe in LICHESS_PROBES:
        probe_entry: dict[str, Any] = {
            "name": probe["name"],
            "category": probe["category"],
            "play": probe["play"],
            "masters_baseline": {},
        }
        params: dict[str, Any] = {"moves": 8, "topGames": 0}
        if probe["play"]:
            params["play"] = probe["play"]

        data = http_get_json(session, masters_url, params, receipts, "lichess", pace_seconds=0.6)
        if isinstance(data, dict):
            white_wins = int(data.get("white", 0))
            draws = int(data.get("draws", 0))
            black_wins = int(data.get("black", 0))
            total_games = white_wins + draws + black_wins

            top_moves = []
            for mv in data.get("moves", [])[:6]:
                mw = int(mv.get("white", 0))
                md = int(mv.get("draws", 0))
                mb = int(mv.get("black", 0))
                mt = mw + md + mb
                top_moves.append(
                    {
                        "uci": mv.get("uci"),
                        "san": mv.get("san"),
                        "games": mt,
                        "share": round(mt / total_games, 4) if total_games > 0 else 0.0,
                        "white_win_rate": round(mw / mt, 4) if mt > 0 else 0.0,
                        "draw_rate": round(md / mt, 4) if mt > 0 else 0.0,
                        "black_win_rate": round(mb / mt, 4) if mt > 0 else 0.0,
                    }
                )

            probe_entry["masters_baseline"] = {
                "elo_range": "2200+ (Masters)",
                "total_games": total_games,
                "white_win_rate": round(white_wins / total_games, 4) if total_games > 0 else 0.0,
                "draw_rate": round(draws / total_games, 4) if total_games > 0 else 0.0,
                "black_win_rate": round(black_wins / total_games, 4) if total_games > 0 else 0.0,
                "top_moves": top_moves,
            }

        results[probe["id"]] = probe_entry
    return results


def classify_elo_tier(elo: int) -> str:
    """Map numeric Elo rating to one of the 4 RageBaitChessRL tiers."""
    if elo < 800:
        return "Beginner"
    if elo < 1400:
        return "Intermediate"
    if elo < 2000:
        return "Club"
    return "Shark"


def normalize_termination(result_str: str) -> str:
    """Normalize Chess.com player result string into tilt/outcome bucket."""
    r = result_str.lower()
    if r == "win":
        return "win"
    if r in ("resigned", "timeout", "checkmated", "abandoned"):
        return r
    return "draw_or_other"


def extract_legal_uci_and_clocks(pgn_text: str) -> tuple[list[str], int, bool] | None:
    """Replay PGN via python-chess to verify 100% legal FIDE moves."""
    try:
        game = chess.pgn.read_game(io.StringIO(pgn_text))
    except Exception:
        return None
    if game is None:
        return None

    board = game.board()
    uci_moves: list[str] = []
    clocks_present = "[%clk" in pgn_text
    for move in game.mainline_moves():
        if not board.is_legal(move):
            return None
        uci_moves.append(move.uci())
        board.push(move)

    if len(uci_moves) < 4:
        return None
    return uci_moves, len(uci_moves), clocks_present


def mine_chesscom_games(session: requests.Session, receipts: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Sample real Chess.com players across Elo tiers and analyze PGN games."""
    candidate_users: list[str] = []
    seen_users: set[str] = set()

    # 1. Leaderboards for Shark tier
    lb_data = http_get_json(
        session, "https://api.chess.com/pub/leaderboards", None, receipts, "chesscom", pace_seconds=0.4
    )
    if isinstance(lb_data, dict):
        for bucket in ("live_blitz", "live_rapid"):
            for entry in lb_data.get(bucket, [])[:10]:
                uname = entry.get("username")
                if uname and uname not in seen_users:
                    seen_users.add(uname)
                    candidate_users.append(uname)

    # 2. Public clubs for Beginner / Intermediate / Club / Shark spread
    for club in CHESSCOM_CLUBS:
        club_data = http_get_json(
            session,
            f"https://api.chess.com/pub/club/{club}/members",
            None,
            receipts,
            "chesscom",
            pace_seconds=0.4,
        )
        if isinstance(club_data, dict):
            for activity_key in ("weekly", "monthly", "all_time"):
                members = club_data.get(activity_key, [])
                for m in members[:12]:
                    uname = m.get("username")
                    if uname and uname not in seen_users:
                        seen_users.add(uname)
                        candidate_users.append(uname)

    tier_counters: dict[str, dict[str, int]] = {
        t: {
            "games": 0,
            "resignations": 0,
            "timeouts": 0,
            "checkmates": 0,
            "abandoned": 0,
            "draws": 0,
            "quick_collapse_le_24_plies": 0,
            "quick_resign_le_24_plies": 0,
            "total_plies": 0,
        }
        for t in LICHESS_TIERS
    }
    opening_prefixes: dict[str, dict[str, dict[str, int]]] = {
        t: defaultdict(lambda: {"games": 0, "white_wins": 0, "black_wins": 0, "draws": 0})
        for t in LICHESS_TIERS
    }
    sample_pgns: list[dict[str, Any]] = []
    tier_sample_counts: dict[str, int] = defaultdict(int)
    seen_game_urls: set[str] = set()

    for username in candidate_users:
        if len(sample_pgns) >= 40 and all(tier_counters[t]["games"] >= 100 for t in LICHESS_TIERS):
            break

        arch_data = http_get_json(
            session,
            f"https://api.chess.com/pub/player/{username}/games/archives",
            None,
            receipts,
            "chesscom",
            pace_seconds=0.35,
        )
        if not isinstance(arch_data, dict):
            continue
        archives = arch_data.get("archives", [])
        if not archives:
            continue

        latest_url = archives[-1]
        games_data = http_get_json(session, latest_url, None, receipts, "chesscom", pace_seconds=0.35)
        if not isinstance(games_data, dict):
            continue

        games_list = games_data.get("games", [])
        for g in reversed(games_list[-80:]):
            if g.get("rules") != "chess":
                continue
            if g.get("time_class") not in ("blitz", "rapid"):
                continue
            game_url = g.get("url", "")
            if not game_url or game_url in seen_game_urls:
                continue
            pgn_text = g.get("pgn")
            if not pgn_text:
                continue

            white = g.get("white", {})
            black = g.get("black", {})
            w_elo = int(white.get("rating", 0) or 0)
            b_elo = int(black.get("rating", 0) or 0)
            if w_elo <= 0 or b_elo <= 0:
                continue

            avg_elo = (w_elo + b_elo) // 2
            tier = classify_elo_tier(avg_elo)
            if tier_counters[tier]["games"] >= 150:
                continue

            parsed = extract_legal_uci_and_clocks(pgn_text)
            if parsed is None:
                continue
            uci_moves, ply_count, clocks_present = parsed
            seen_game_urls.add(game_url)

            w_res = normalize_termination(white.get("result", ""))
            b_res = normalize_termination(black.get("result", ""))
            loser_term = "draw_or_other"
            for r in (w_res, b_res):
                if r in ("resigned", "timeout", "checkmated", "abandoned"):
                    loser_term = r
                    break

            tc = tier_counters[tier]
            tc["games"] += 1
            tc["total_plies"] += ply_count
            if loser_term == "resigned":
                tc["resignations"] += 1
            elif loser_term == "timeout":
                tc["timeouts"] += 1
            elif loser_term == "checkmated":
                tc["checkmates"] += 1
            elif loser_term == "abandoned":
                tc["abandoned"] += 1
            else:
                tc["draws"] += 1

            if ply_count <= 24 and loser_term in ("resigned", "checkmated", "abandoned"):
                tc["quick_collapse_le_24_plies"] += 1
            if ply_count <= 24 and loser_term == "resigned":
                tc["quick_resign_le_24_plies"] += 1

            # Record empirical move 1-4 prefix stats per tier
            for k in (1, 2, 3, 4):
                if len(uci_moves) >= k:
                    prefix = ",".join(uci_moves[:k])
                    op_stat = opening_prefixes[tier][prefix]
                    op_stat["games"] += 1
                    if w_res == "win":
                        op_stat["white_wins"] += 1
                    elif b_res == "win":
                        op_stat["black_wins"] += 1
                    else:
                        op_stat["draws"] += 1

            if tier_sample_counts[tier] < 10 and len(sample_pgns) < 40:
                tier_sample_counts[tier] += 1
                sample_pgns.append(
                    {
                        "url": game_url,
                        "tier": tier,
                        "time_class": g.get("time_class"),
                        "time_control": g.get("time_control"),
                        "white_username": white.get("username"),
                        "white_elo": w_elo,
                        "white_result": white.get("result"),
                        "black_username": black.get("username"),
                        "black_elo": b_elo,
                        "black_result": black.get("result"),
                        "termination": loser_term,
                        "ply_count": ply_count,
                        "clocks_present": clocks_present,
                        "uci_moves": uci_moves,
                        "pgn": pgn_text,
                    }
                )

    tilt_summary: dict[str, Any] = {}
    for tier, c in tier_counters.items():
        n = c["games"]
        tilt_summary[tier] = {
            "games_sampled": n,
            "resignation_rate": round(c["resignations"] / n, 4) if n > 0 else 0.0,
            "timeout_rate": round(c["timeouts"] / n, 4) if n > 0 else 0.0,
            "checkmate_rate": round(c["checkmates"] / n, 4) if n > 0 else 0.0,
            "abandoned_rate": round(c["abandoned"] / n, 4) if n > 0 else 0.0,
            "draw_rate": round(c["draws"] / n, 4) if n > 0 else 0.0,
            "quick_collapse_le_24_plies_rate": round(c["quick_collapse_le_24_plies"] / n, 4) if n > 0 else 0.0,
            "quick_resign_le_24_plies_rate": round(c["quick_resign_le_24_plies"] / n, 4) if n > 0 else 0.0,
            "avg_plies": round(c["total_plies"] / n, 2) if n > 0 else 0.0,
            "raw_counts": c,
            "top_opening_prefixes": [
                {
                    "play": pref,
                    "games": st["games"],
                    "share": round(st["games"] / n, 4) if n > 0 else 0.0,
                    "white_win_rate": round(st["white_wins"] / st["games"], 4) if st["games"] > 0 else 0.0,
                    "black_win_rate": round(st["black_wins"] / st["games"], 4) if st["games"] > 0 else 0.0,
                }
                for pref, st in sorted(
                    opening_prefixes[tier].items(), key=lambda kv: kv[1]["games"], reverse=True
                )[:20]
            ],
        }

    return tilt_summary, sample_pgns


def main() -> None:
    receipts: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "http_200_counts": {"lichess": 0, "chesscom": 0},
        "endpoints_queried": [],
        "errors_and_retries": [],
    }

    with requests.Session() as session:
        tier_probe_stats = mine_lichess_explorer(session, receipts)
        chesscom_tilt_stats, sample_pgns = mine_chesscom_games(session, receipts)

    output = {
        "http_receipts": receipts,
        "tier_probe_stats": tier_probe_stats,
        "chesscom_tilt_stats": chesscom_tilt_stats,
        "sample_pgns": sample_pgns,
    }

    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(
        f"DONE lichess_200={receipts['http_200_counts']['lichess']} "
        f"chesscom_200={receipts['http_200_counts']['chesscom']} "
        f"sample_pgns={len(sample_pgns)} bytes={os.path.getsize(DATA_PATH)}"
    )


if __name__ == "__main__":
    main()
