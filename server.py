"""FastAPI Multi-User Web Server for RageBaitChessRL (v1.1)."""

from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import hashlib
import hmac
import inspect
import logging
import math
import os
import queue
import re
import secrets
import shutil
import sys
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, TypeVar

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chess  # noqa: E402
import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Path as ApiPath, Request  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field, model_validator  # noqa: E402
from starlette.datastructures import Headers, MutableHeaders  # noqa: E402
from starlette.types import ASGIApp, Message, Receive, Scope, Send  # noqa: E402

import src.config as src_config  # noqa: E402
from src.banter import BanterEngine  # noqa: E402
from src.cadence import CadenceController  # noqa: E402
from src.config import EMERGENCY_BLITZ_SEC, MATE_SCORE_BASE, PIECE_VALUES  # noqa: E402
from src.policy_net import RageBaitPolicyNet, RageBaitValueNet, load_checkpoint  # noqa: E402
from src.probe_book import ProbeBook  # noqa: E402
from src.ragebait_agent import RageBaitAgent  # noqa: E402
from src.types import ClockTelemetry  # noqa: E402
from src.uci_pool import StockfishPool  # noqa: E402

logger = logging.getLogger("ragebait.server")

APP_VERSION = "1.1.0"
WEIGHTS_REL = "models/ragebait_policy_cycle_3.pt"
WEIGHTS_PATH = PROJECT_ROOT / WEIGHTS_REL
WEB_DIR = PROJECT_ROOT / "web"

MAX_REQUEST_BODY_BYTES = 32768
ACTIVE_IDLE_EVICT_SEC = 300.0
EMERGENCY_SKIP_OBSERVE_SEC = 5.0
EMERGENCY_OBSERVE_NODES = 2500
MAX_CADENCE_DELAY_SEC = 4.5
BLUNDER_CLAMP_CP = 1000
BLUNDER_SWING_CP = 150
CHECKMATE_TERMINAL_CP = 10990

ALLOWED_BOT_MOODS: frozenset[str] = frozenset(
    ("smug", "scheming", "mocking", "predator", "serious", "sadistic_bm")
)
_INTERNAL_TAG_RE = re.compile(
    r"(?:(?:STYLE|TELL|TRIGGER)[_:][A-Za-z0-9_]*|\b(?:shark_lock|serious_mode|clock_tell|centipawns?)\b)",
    re.IGNORECASE,
)
_RESIGN_FALLBACK_LINES: tuple[str, ...] = (
    "Resigning already? Smartest move you played all game.",
    "Folding the board early—can't say I blame you.",
    "You clicked resign before I could finish the show. Shame.",
    "White flag up. Probably saved your clock the embarrassment.",
)
_AGENT_SHARED_ATTRS: frozenset[str] = frozenset(
    {
        "engine",
        "policy_net",
        "value_net",
        "device",
        "probe_book",
        "banter_engine",
        "cadence",
        "checkpoint_metadata",
        "profiler",
        "rng",
        "_banter_recent_ids",
    }
)

T = TypeVar("T")


def _env_int(
    name: str,
    default: int,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        val = int(default)
    else:
        try:
            val = int(raw.strip())
        except ValueError:
            logger.warning("Invalid integer env %s=%r; using default %d", name, raw, default)
            val = int(default)
    if min_val is not None:
        val = max(min_val, val)
    if max_val is not None:
        val = min(max_val, val)
    return val


def _env_float(
    name: str,
    default: float,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        val = float(default)
    else:
        try:
            parsed = float(raw.strip())
            if not math.isfinite(parsed):
                raise ValueError("non-finite float")
            val = parsed
        except ValueError:
            logger.warning("Invalid float env %s=%r; using default %s", name, raw, default)
            val = float(default)
    if min_val is not None:
        val = max(min_val, val)
    if max_val is not None:
        val = min(max_val, val)
    return val


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _resolve_pool_size() -> int:
    if os.environ.get("STOCKFISH_POOL_WORKERS", "").strip():
        return _env_int("STOCKFISH_POOL_WORKERS", 2, min_val=1, max_val=32)
    if os.environ.get("STOCKFISH_POOL_SIZE", "").strip():
        return _env_int("STOCKFISH_POOL_SIZE", 2, min_val=1, max_val=32)
    return 2


def _resolve_weights_path() -> Path:
    override = os.environ.get("WEIGHTS_PATH", "").strip()
    return Path(override) if override else WEIGHTS_PATH


DEFAULT_POOL_SIZE = _resolve_pool_size()
DEFAULT_MAX_SESSIONS = _env_int("MAX_SESSIONS", 64, min_val=1, max_val=512)
DEFAULT_MAX_SESSIONS_PER_IP = _env_int("MAX_SESSIONS_PER_IP", 8, min_val=1, max_val=64)
DEFAULT_SESSION_TTL_SEC = _env_float("SESSION_TTL_SEC", 1800.0, min_val=1.0, max_val=86400.0)
DEFAULT_FINISHED_SESSION_TTL_SEC = _env_float(
    "FINISHED_SESSION_TTL_SEC", 120.0, min_val=1.0, max_val=86400.0
)


def resolve_stockfish_path() -> Path:
    """Resolve Stockfish binary path across Windows and Linux environments.

    Fails fast if STOCKFISH_PATH is explicitly set to a missing or non-executable file.
    """
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path is not None and env_path.strip() != "":
        candidate = Path(env_path.strip())
        if not candidate.is_file():
            raise FileNotFoundError(
                f"Explicit STOCKFISH_PATH does not exist or is not a file: {candidate}"
            )
        if not os.access(candidate, os.X_OK):
            raise PermissionError(f"Explicit STOCKFISH_PATH is not executable: {candidate}")
        return candidate

    shared_resolver = getattr(src_config, "resolve_stockfish_path", None)
    if callable(shared_resolver):
        resolved = Path(shared_resolver())
        if resolved.is_file() and os.access(resolved, os.X_OK):
            return resolved

    candidates: list[Path] = []
    if sys.platform.startswith("win"):
        candidates.append(PROJECT_ROOT / "bin" / "stockfish.exe")
    candidates.extend(
        [
            Path("/usr/games/stockfish"),
            Path("/usr/bin/stockfish"),
            PROJECT_ROOT / "bin" / "stockfish",
        ]
    )
    which_path = shutil.which("stockfish")
    if which_path:
        candidates.append(Path(which_path))

    for candidate in candidates:
        if candidate.is_file() and (sys.platform.startswith("win") or os.access(candidate, os.X_OK)):
            return candidate
    raise FileNotFoundError(
        "Stockfish binary not found. Set STOCKFISH_PATH, install stockfish on PATH (/usr/games/stockfish), or place binary in bin/."
    )


def _cuda_disabled_by_env() -> bool:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        return False
    return cvd.strip().lower() in ("", "-1", "none")


def resolve_device() -> torch.device:
    """Select CUDA if available and not disabled by env, else CPU."""
    env_dev = os.environ.get("DEVICE", "").strip().lower()
    if env_dev == "cpu" or _cuda_disabled_by_env():
        return torch.device("cpu")
    if env_dev == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _legal_dests(board: chess.Board) -> dict[str, list[str]]:
    dests: dict[str, list[str]] = {}
    for move in board.legal_moves:
        from_sq = chess.square_name(move.from_square)
        to_sq = chess.square_name(move.to_square)
        dests.setdefault(from_sq, [])
        if to_sq not in dests[from_sq]:
            dests[from_sq].append(to_sq)
    return dests


def _termination_reason(board: chess.Board) -> Optional[str]:
    if not board.is_game_over():
        return None
    outcome = board.outcome()
    if outcome is None:
        return "game_over"
    return outcome.termination.name.lower()


def _compute_material_diff(board: chess.Board) -> int:
    diff = 0
    for piece_type, val in PIECE_VALUES.items():
        if piece_type == chess.KING:
            continue
        w_cnt = len(board.pieces(piece_type, chess.WHITE))
        b_cnt = len(board.pieces(piece_type, chess.BLACK))
        diff += int(val) * (w_cnt - b_cnt)
    return diff


def _record_capture(session: "GameSession", move: chess.Move) -> None:
    """Record captured enemy piece symbol before pushing move onto session.board."""
    board = session.board
    if not board.is_capture(move):
        return
    if board.is_en_passant(move):
        sym = "P"
    else:
        cap = board.piece_at(move.to_square)
        if cap is None:
            return
        sym = cap.symbol().upper()
    if board.turn == chess.WHITE:
        session.captured_white.append(sym)
    else:
        session.captured_black.append(sym)


def _sync_pgn_sans(session: "GameSession") -> list[str]:
    """Return cached O(N) SAN sequence, resyncing only if board.move_stack diverged."""
    if len(session.pgn_sans) == len(session.board.move_stack):
        return session.pgn_sans
    rebuilt: list[str] = []
    scratch = session.board.root()
    for mv in session.board.move_stack:
        rebuilt.append(scratch.san(mv))
        scratch.push(mv)
    session.pgn_sans = rebuilt
    return session.pgn_sans


def _session_outcome(session: "GameSession") -> tuple[bool, str, Optional[str]]:
    if session.resigned:
        result = "0-1" if session.human_color == "white" else "1-0"
        return True, result, "resignation"
    if session.time_forfeit:
        result = session.forfeit_result or ("0-1" if session.human_color == "white" else "1-0")
        return True, result, "time_forfeit"
    if session.board.is_game_over():
        return True, session.board.result(), _termination_reason(session.board)
    return False, "*", None


def _build_pgn(session: "GameSession") -> str:
    """Build standard PGN in O(N) using incrementally cached SAN moves."""
    _game_over, result, _termination = _session_outcome(session)
    if session.human_color == "white":
        white_name = "Human"
        black_name = f"RageBaitRL ({session.mode})"
    else:
        white_name = f"RageBaitRL ({session.mode})"
        black_name = "Human"

    headers = (
        '[Event "RageBaitChessRL Live Match"]',
        '[Site "RageBaitChessRL Web Arena"]',
        f'[Date "{session.created_date}"]',
        '[Round "1"]',
        f'[White "{white_name}"]',
        f'[Black "{black_name}"]',
        f'[Result "{result}"]',
    )
    sans = _sync_pgn_sans(session)
    tokens: list[str] = []
    for idx, san in enumerate(sans):
        if idx % 2 == 0:
            tokens.append(f"{(idx // 2) + 1}.")
        tokens.append(san)
    tokens.append(result)
    return "\n".join(headers) + "\n\n" + " ".join(tokens)


def _to_white_cp(eval_cp: int, side_to_move_before: chess.Color) -> int:
    return int(eval_cp) if side_to_move_before == chess.WHITE else -int(eval_cp)


def _clamp_eval_for_blunder(cp: int) -> int:
    return max(-BLUNDER_CLAMP_CP, min(BLUNDER_CLAMP_CP, int(cp)))


def _terminal_white_cp(board_after: chess.Board, mover_color: chess.Color) -> Optional[int]:
    if board_after.is_checkmate():
        return CHECKMATE_TERMINAL_CP if mover_color == chess.WHITE else -CHECKMATE_TERMINAL_CP
    if board_after.is_game_over():
        return 0
    return None


def _fog_safe_mood(raw_mood: str, session_mode: str) -> str:
    mood = str(raw_mood or "smug").strip()
    if mood not in ALLOWED_BOT_MOODS:
        mood = "smug"
    if session_mode == "serious":
        return "serious"
    if mood == "serious":
        return "predator"
    return mood


def _sanitize_live_banter_text(text: str) -> str:
    cleaned = _INTERNAL_TAG_RE.sub("", str(text or ""))
    cleaned = cleaned.replace("{", "").replace("}", "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def _fog_safe_banter(
    banter: Optional[dict[str, Any]],
    session_mode: str,
) -> Optional[dict[str, Any]]:
    if banter is None:
        return None
    text = _sanitize_live_banter_text(str(banter.get("text", "") or ""))
    if not text:
        return None
    mood = _fog_safe_mood(str(banter.get("mood", "smug")), session_mode)
    ply = int(banter.get("ply", 0) or 0)
    return {"text": text, "mood": mood, "ply": ply}


def _extract_banter_payload(
    decision: Any,
    fallback_mood: str,
    ply: int,
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    banter_obj = getattr(decision, "banter", None)
    banter_text = str(getattr(decision, "banter_text", "") or "").strip()
    if not banter_text and banter_obj is not None:
        banter_text = str(getattr(banter_obj, "text", "") or "").strip()
    banter_text = _sanitize_live_banter_text(banter_text)

    banter_payload: Optional[dict[str, Any]] = None
    if banter_text:
        mood = str(getattr(banter_obj, "mood", "") or fallback_mood or "smug")
        if mood not in ALLOWED_BOT_MOODS:
            mood = fallback_mood if fallback_mood in ALLOWED_BOT_MOODS else "smug"
        banter_ply = int(getattr(banter_obj, "ply", ply) or ply)
        banter_payload = {"text": banter_text, "mood": mood, "ply": banter_ply}

    banter_debug = getattr(decision, "banter_debug", None)
    if banter_debug is not None and not isinstance(banter_debug, dict):
        banter_debug = None

    return banter_payload, banter_debug


def _resolve_map_tier(session: "GameSession") -> str:
    bs = session.agent.belief_state
    probs = [float(x) for x in bs.probs]
    if bs.move_count == 0 or (len(probs) == 4 and (max(probs) - min(probs)) < 1e-6):
        return "Uncertain"
    return str(bs.map_tier)


def _snapshot_agent_state(agent: RageBaitAgent) -> dict[str, Any]:
    """Deep-copy all mutable per-game agent & Bayesian profiler state for atomic rollback."""
    mutable_attrs: dict[str, Any] = {}
    for key, val in agent.__dict__.items():
        if key in _AGENT_SHARED_ATTRS or callable(val):
            continue
        mutable_attrs[key] = copy.deepcopy(val)
    return {
        "attrs": mutable_attrs,
        "profiler_dict": copy.deepcopy(agent.profiler.__dict__),
        "banter_recent_ids": list(agent._banter_recent_ids),
        "rng_state": agent.rng.getstate(),
    }


def _restore_agent_state(agent: RageBaitAgent, snap: dict[str, Any]) -> None:
    """Restore agent & Bayesian profiler state after a failed mid-turn engine call."""
    for key, val in snap["attrs"].items():
        setattr(agent, key, val)
    agent.profiler.__dict__.clear()
    agent.profiler.__dict__.update(snap["profiler_dict"])
    agent._banter_recent_ids.clear()
    agent._banter_recent_ids.extend(snap["banter_recent_ids"])
    agent.rng.setstate(snap["rng_state"])


@contextmanager
def _acquire_engine(pool: StockfishPool, timeout: float = 12.0) -> Iterator[Any]:
    try:
        sig = inspect.signature(pool.acquire)
        accepts_timeout = "timeout" in sig.parameters
    except (TypeError, ValueError):
        accepts_timeout = False
    cm = pool.acquire(timeout=timeout) if accepts_timeout else pool.acquire()
    with cm as engine:
        yield engine


def _is_pool_healthy(pool: Optional[StockfishPool], expected_size: int) -> bool:
    if pool is None or getattr(pool, "_closed", False) or expected_size < 1:
        return False
    try:
        pids = list(pool.worker_pids)
    except Exception:
        return False
    if len(pids) != expected_size:
        return False
    engines = getattr(pool, "_engines", None)
    if isinstance(engines, list):
        alive_count = sum(
            1
            for eng in engines
            if bool(getattr(eng, "is_alive", True)) and getattr(eng, "pid", None) is not None
        )
        return alive_count == expected_size
    return True


def _build_csp_header() -> str:
    frame_ancestors = (
        os.environ.get("CSP_FRAME_ANCESTORS", "").strip()
        or "'self' https://huggingface.co https://*.hf.space"
    )
    return (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        "media-src 'self'; "
        "connect-src 'self'; "
        "font-src 'self'; "
        "object-src 'none'; "
        "base-uri 'none'; "
        "form-action 'self'; "
        f"frame-ancestors {frame_ancestors}"
    )


class MaxBodySizeMiddleware:
    """Pure ASGI 32 KB body cap enforcing both Content-Length and streaming receive()."""

    def __init__(self, app: ASGIApp, max_body_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.max_body_bytes = max(1, int(max_body_bytes))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        content_length_raw = headers.get("content-length")
        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw.strip())
            except ValueError:
                resp = JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header"},
                )
                await resp(scope, receive, send)
                return
            if content_length < 0:
                resp = JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header"},
                )
                await resp(scope, receive, send)
                return
            if content_length > self.max_body_bytes:
                resp = JSONResponse(
                    status_code=413,
                    content={"detail": "Request body too large"},
                )
                await resp(scope, receive, send)
                return

        method = str(scope.get("method", "GET")).upper()
        has_body_hint = (
            method in ("POST", "PUT", "PATCH", "DELETE")
            or content_length_raw is not None
            or ("transfer-encoding" in headers)
        )
        if not has_body_hint:
            await self.app(scope, receive, send)
            return

        chunks: list[bytes] = []
        total_bytes = 0
        disconnected = False
        while True:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                disconnected = True
                break
            if msg_type == "http.request":
                chunk = message.get("body", b"") or b""
                total_bytes += len(chunk)
                if total_bytes > self.max_body_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={"detail": "Request body too large"},
                    )
                    await resp(scope, receive, send)
                    return
                if chunk:
                    chunks.append(chunk)
                if not message.get("more_body", False):
                    break

        full_body = b"".join(chunks)
        body_sent = False

        async def _replay_receive() -> Message:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                if disconnected and not full_body:
                    return {"type": "http.disconnect"}
                return {
                    "type": "http.request",
                    "body": full_body,
                    "more_body": False,
                }
            return await receive()

        await self.app(scope, _replay_receive, send)


class SecurityHeadersMiddleware:
    """Pure ASGI security headers middleware with HF-Spaces-safe CSP (no X-Frame-Options)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))

        async def _send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("Referrer-Policy", "no-referrer")
                headers.setdefault(
                    "Permissions-Policy",
                    "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
                )
                headers.setdefault("Content-Security-Policy", _build_csp_header())
                if "x-frame-options" in headers:
                    del headers["x-frame-options"]
                if path.startswith("/api/"):
                    headers["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, _send_with_headers)


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding-window rate limiter returning HTTP 429 with Retry-After."""

    def __init__(
        self,
        new_game_per_min: int = 20,
        move_per_min: int = 90,
        other_per_min: int = 60,
        window_sec: float = 60.0,
    ) -> None:
        self._limits: dict[str, int] = {
            "new_game": max(1, int(new_game_per_min)),
            "move": max(1, int(move_per_min)),
            "other": max(1, int(other_per_min)),
        }
        self._window_sec: float = max(1.0, float(window_sec))
        self._lock = threading.Lock()
        self._events: dict[tuple[str, str], deque[float]] = {}

    def check(self, bucket: str, client_ip: str) -> None:
        limit = self._limits.get(bucket, self._limits["other"])
        now = time.monotonic()
        cutoff = now - self._window_sec
        key = (bucket, client_ip or "unknown")
        with self._lock:
            dq = self._events.get(key)
            if dq is None:
                dq = deque()
                self._events[key] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(math.ceil((dq[0] + self._window_sec) - now)))
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded",
                    headers={"Retry-After": str(retry_after)},
                )
            dq.append(now)
            if len(self._events) > 1024:
                stale_keys = [
                    k for k, v in self._events.items() if (not v) or (v[-1] <= cutoff)
                ]
                for k in stale_keys:
                    self._events.pop(k, None)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


@dataclass
class GameSession:
    session_id: str
    human_color: str
    mode: str
    time_control_sec: float
    increment_sec: float
    agent: RageBaitAgent
    owner_ip: str = "unknown"
    session_token: str = field(default_factory=lambda: secrets.token_urlsafe(24))
    board: chess.Board = field(default_factory=chess.Board)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    thread_lock: threading.Lock = field(default_factory=threading.Lock)
    in_use: int = 0
    last_access: float = field(default_factory=time.monotonic)
    turn_started_mono: float = field(default_factory=time.monotonic)
    finished_at: Optional[float] = None
    created_date: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y.%m.%d"))
    human_clock_sec: float = 300.0
    bot_clock_sec: float = 300.0
    eval_cp: int = 0
    eval_history: list[int] = field(default_factory=lambda: [0])
    blunder_plies: list[int] = field(default_factory=list)
    last_player_blunder: bool = False
    serious_mode: bool = False
    internal_serious_mode: bool = False
    shark_lock_triggered: bool = False
    shark_lock_ply: Optional[int] = None
    bot_mood: str = "smug"
    opening_name: str = ""
    bm_promotions_done: int = 0
    traps_sprung: int = 0
    clock_regime: str = "NORMAL"
    clock_tell: str = "any"
    bot_delay_sec: float = 0.0
    banter: Optional[dict[str, Any]] = None
    banter_debug: Optional[dict[str, Any]] = None
    tell_timeline: list[dict[str, Any]] = field(default_factory=list)
    cadence_log: list[dict[str, Any]] = field(default_factory=list)
    captured_white: list[str] = field(default_factory=list)
    captured_black: list[str] = field(default_factory=list)
    bot_move_uci: Optional[str] = None
    bot_move_san: Optional[str] = None
    move_history: list[dict[str, Any]] = field(default_factory=list)
    pgn_sans: list[str] = field(default_factory=list)
    resigned: bool = False
    time_forfeit: bool = False
    forfeit_result: Optional[str] = None

    def is_finished(self) -> bool:
        return bool(
            self.resigned
            or self.time_forfeit
            or self.finished_at is not None
            or self.board.is_game_over()
        )


class SessionStore:
    """Thread-safe multi-user session registry with atomic checkout, per-IP caps, and safe eviction."""

    def __init__(
        self,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        ttl_sec: float = DEFAULT_SESSION_TTL_SEC,
        max_sessions_per_ip: int = DEFAULT_MAX_SESSIONS_PER_IP,
        finished_ttl_sec: float = DEFAULT_FINISHED_SESSION_TTL_SEC,
    ) -> None:
        self.max_sessions = max(1, int(max_sessions))
        self.max_sessions_per_ip = max(1, int(max_sessions_per_ip))
        self.ttl_sec = max(1.0, float(ttl_sec)) if math.isfinite(ttl_sec) else 1800.0
        self.finished_ttl_sec = (
            max(1.0, float(finished_ttl_sec)) if math.isfinite(finished_ttl_sec) else 120.0
        )
        self._lock = threading.Lock()
        self._sessions: dict[str, GameSession] = {}

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)

    @staticmethod
    def _is_evictable_locked(sess: GameSession) -> bool:
        return (
            sess.in_use == 0
            and (not sess.lock.locked())
            and (not sess.thread_lock.locked())
        )

    def _is_expired_locked(self, sess: GameSession, now: float) -> bool:
        if sess.finished_at is not None or sess.resigned or sess.time_forfeit:
            eff_ttl = min(self.finished_ttl_sec, self.ttl_sec)
            ref = max(sess.finished_at or 0.0, sess.last_access)
            return (now - ref) > eff_ttl
        return (now - sess.last_access) > self.ttl_sec

    def _evict_expired_locked(self, now: float) -> None:
        expired = [
            sid
            for sid, sess in self._sessions.items()
            if self._is_evictable_locked(sess) and self._is_expired_locked(sess, now)
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def evict_expired(self) -> int:
        with self._lock:
            before = len(self._sessions)
            self._evict_expired_locked(time.monotonic())
            return before - len(self._sessions)

    def _select_same_ip_victim_locked(self, owner_ip: str) -> Optional[GameSession]:
        same_ip = [
            s
            for s in self._sessions.values()
            if s.owner_ip == owner_ip and self._is_evictable_locked(s)
        ]
        if not same_ip:
            return None
        finished = [s for s in same_ip if s.is_finished()]
        pool = finished if finished else same_ip
        return min(pool, key=lambda s: s.last_access)

    def _select_global_victim_locked(self, owner_ip: str, now: float) -> Optional[GameSession]:
        evictable = [s for s in self._sessions.values() if self._is_evictable_locked(s)]
        if not evictable:
            return None
        # Priority 1: finished games globally (oldest first)
        finished_global = [s for s in evictable if s.is_finished()]
        if finished_global:
            return min(finished_global, key=lambda s: s.last_access)
        # Priority 2: caller's own idle sessions
        same_ip_idle = [s for s in evictable if s.owner_ip == owner_ip]
        if same_ip_idle:
            return min(same_ip_idle, key=lambda s: s.last_access)
        # Priority 3: globally abandoned sessions idle > 300s (never active live games of other IPs)
        stale_idle = [s for s in evictable if (now - s.last_access) > ACTIVE_IDLE_EVICT_SEC]
        if stale_idle:
            return min(stale_idle, key=lambda s: s.last_access)
        return None

    def ensure_can_add(self, owner_ip: str) -> None:
        """Fail fast before running engine opening work if no session slot can be freed."""
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)
            same_ip_count = sum(1 for s in self._sessions.values() if s.owner_ip == owner_ip)
            if same_ip_count >= self.max_sessions_per_ip:
                if self._select_same_ip_victim_locked(owner_ip) is None:
                    raise HTTPException(
                        status_code=429,
                        detail="Too many active sessions for this client",
                        headers={"Retry-After": "5"},
                    )
            elif len(self._sessions) >= self.max_sessions:
                if self._select_global_victim_locked(owner_ip, now) is None:
                    raise HTTPException(
                        status_code=503,
                        detail="Server busy: maximum concurrent sessions reached",
                        headers={"Retry-After": "10"},
                    )

    def add(self, session: GameSession) -> None:
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)

            while (
                sum(1 for s in self._sessions.values() if s.owner_ip == session.owner_ip)
                >= self.max_sessions_per_ip
            ):
                victim = self._select_same_ip_victim_locked(session.owner_ip)
                if victim is None:
                    raise HTTPException(
                        status_code=429,
                        detail="Too many active sessions for this client",
                        headers={"Retry-After": "5"},
                    )
                self._sessions.pop(victim.session_id, None)

            if len(self._sessions) >= self.max_sessions:
                victim = self._select_global_victim_locked(session.owner_ip, now)
                if victim is None:
                    raise HTTPException(
                        status_code=503,
                        detail="Server busy: maximum concurrent sessions reached",
                        headers={"Retry-After": "10"},
                    )
                self._sessions.pop(victim.session_id, None)

            session.last_access = now
            self._sessions[session.session_id] = session

    def remove(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def get(self, session_id: str) -> GameSession:
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)
            session = self._sessions.get(session_id)
            if session is None:
                raise HTTPException(status_code=404, detail="Unknown session_id")
            session.last_access = now
            return session

    @contextmanager
    def checkout(self, session_id: str) -> Iterator[GameSession]:
        """Atomically pin a session with an in-use refcount so concurrent evictions cannot drop it."""
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)
            session = self._sessions.get(session_id)
            if session is None:
                raise HTTPException(status_code=404, detail="Unknown session_id")
            session.in_use += 1
            session.last_access = now
        try:
            yield session
        finally:
            with self._lock:
                session.in_use = max(0, session.in_use - 1)
                session.last_access = time.monotonic()

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()


class AppState:
    def __init__(self) -> None:
        self.pool: Optional[StockfishPool] = None
        self.policy_net: Optional[RageBaitPolicyNet] = None
        self.value_net: Optional[RageBaitValueNet] = None
        self.banter_engine: Optional[BanterEngine] = None
        self.probe_book: Optional[ProbeBook] = None
        self.cadence: Optional[CadenceController] = None
        self.device: torch.device = torch.device("cpu")
        self.weights_sha256: str = ""
        self.pool_size: int = DEFAULT_POOL_SIZE
        self.engine_executor: Optional[ThreadPoolExecutor] = None
        self.engine_semaphore: Optional[asyncio.Semaphore] = None
        self.rate_limiter: SlidingWindowRateLimiter = SlidingWindowRateLimiter()
        self.store: SessionStore = SessionStore(
            max_sessions=DEFAULT_MAX_SESSIONS,
            ttl_sec=DEFAULT_SESSION_TTL_SEC,
            max_sessions_per_ip=DEFAULT_MAX_SESSIONS_PER_IP,
            finished_ttl_sec=DEFAULT_FINISHED_SESSION_TTL_SEC,
        )


state = AppState()


def _get_client_ip(request: Request) -> str:
    if request.client is not None and request.client.host:
        return str(request.client.host)
    return "unknown"


def _verify_session_token(request: Request, session: GameSession) -> None:
    provided = request.headers.get("X-Session-Token")
    require_token = _env_bool("REQUIRE_SESSION_TOKEN", default=False)
    if provided is not None:
        if not hmac.compare_digest(provided, session.session_token):
            raise HTTPException(status_code=403, detail="Invalid session token")
    elif require_token:
        raise HTTPException(status_code=403, detail="Missing session token")


def _create_session_agent() -> RageBaitAgent:
    """Create a lightweight per-session RageBaitAgent sharing read-only weights and corpora."""
    return RageBaitAgent(
        engine=None,  # type: ignore[arg-type]
        policy_net=state.policy_net,
        value_net=state.value_net,
        device=state.device,
        mode="ragebait",
        live_mode=True,
        probe_book=state.probe_book,
        banter_engine=state.banter_engine,
        cadence=state.cadence,
    )


def _session_snapshot(
    session: GameSession,
    human_move_san: Optional[str] = None,
    include_autopsy: bool = False,
    include_token: bool = False,
) -> dict[str, Any]:
    game_over, result, termination = _session_outcome(session)
    show_autopsy = bool(game_over or include_autopsy)

    live_serious = session.mode == "serious"
    live_mood = _fog_safe_mood(session.bot_mood, session.mode)
    safe_banter = _fog_safe_banter(session.banter, session.mode)

    if show_autopsy:
        history_payload = [
            {
                "ply": int(item["ply"]),
                "side": str(item["side"]),
                "uci": str(item["uci"]),
                "san": str(item["san"]),
                "eval_cp": int(item.get("eval_cp", 0)),
                "is_human_blunder": bool(item.get("is_human_blunder", False)),
            }
            for item in session.move_history
        ]
    else:
        history_payload = [
            {
                "ply": int(item["ply"]),
                "side": str(item["side"]),
                "uci": str(item["uci"]),
                "san": str(item["san"]),
            }
            for item in session.move_history
        ]

    payload: dict[str, Any] = {
        "session_id": session.session_id,
        "game_id": session.session_id,
        "fen": session.board.fen(),
        "legal_dests": {} if game_over else _legal_dests(session.board),
        "human_color": session.human_color,
        "mode": session.mode,
        "serious_mode": live_serious,
        "bot_mood": live_mood,
        "opening_name": session.opening_name,
        "cadence_delay_sec": session.bot_delay_sec,
        "bot_delay_sec": session.bot_delay_sec,
        "player_blunder": bool(session.last_player_blunder),
        "banter": safe_banter,
        "captured": {
            "white": list(session.captured_white),
            "black": list(session.captured_black),
            "material_diff": _compute_material_diff(session.board),
        },
        "bot_move_uci": session.bot_move_uci,
        "bot_move_san": session.bot_move_san,
        "human_clock_sec": round(float(session.human_clock_sec), 3),
        "bot_clock_sec": round(float(session.bot_clock_sec), 3),
        "pgn": _build_pgn(session),
        "move_history": history_payload,
        "game_over": game_over,
        "result": result,
        "termination": termination,
    }
    if include_token:
        payload["session_token"] = session.session_token
    if human_move_san is not None:
        payload["human_move_san"] = human_move_san

    if show_autopsy:
        belief = [round(float(x), 4) for x in session.agent.belief_state.probs]
        shark_locked_now = bool(session.agent.belief_state.shark_lock)
        payload.update(
            {
                "eval_cp": int(session.eval_cp),
                "eval_history": list(session.eval_history),
                "blunder_plies": list(session.blunder_plies),
                "belief": belief,
                "map_tier": _resolve_map_tier(session),
                "shark_lock_triggered": bool(session.shark_lock_triggered or shark_locked_now),
                "shark_lock_ply": session.shark_lock_ply,
                "internal_serious_mode": bool(
                    session.internal_serious_mode or live_serious or shark_locked_now
                ),
                "clock_regime": session.clock_regime,
                "clock_tell": session.clock_tell,
                "traps_sprung": int(session.traps_sprung),
                "bm_promotions_done": int(session.bm_promotions_done),
                "banter_debug": session.banter_debug,
                "tell_timeline": list(session.tell_timeline),
                "cadence_log": list(session.cadence_log),
                "autopsy_available": True,
            }
        )

    return payload


def _compute_adjusted_delay_sec(
    raw_delay_s: float,
    compute_s: float,
    bot_rem_s: float,
) -> float:
    if not math.isfinite(raw_delay_s) or raw_delay_s < 0.0:
        raw_delay_s = 0.0
    if not math.isfinite(compute_s) or compute_s < 0.0:
        compute_s = 0.0
    delay = max(0.0, min(MAX_CADENCE_DELAY_SEC, raw_delay_s - compute_s))
    if not math.isfinite(bot_rem_s) or bot_rem_s <= 0.0:
        return 0.0
    if bot_rem_s < EMERGENCY_BLITZ_SEC:
        delay = min(delay, min(0.05, 0.20 * bot_rem_s))
    return round(max(0.0, min(MAX_CADENCE_DELAY_SEC, delay)), 3)


def _apply_decision_to_session(
    session: GameSession,
    decision: Any,
    compute_s: float = 0.0,
) -> tuple[str, str]:
    bot_move = chess.Move.from_uci(decision.move_uci)
    bot_move_san = session.board.san(bot_move)
    turn_before = session.board.turn
    _record_capture(session, bot_move)
    session.board.push(bot_move)
    session.pgn_sans.append(bot_move_san)
    bot_ply = len(session.board.move_stack)

    term_cp = _terminal_white_cp(session.board, turn_before)
    if term_cp is not None:
        white_cp = term_cp
    else:
        white_cp = _to_white_cp(decision.chosen_eval_cp, turn_before)

    session.eval_cp = int(white_cp)
    session.eval_history.append(int(white_cp))

    session.internal_serious_mode = bool(
        getattr(decision, "serious_mode", False)
        or (session.mode == "serious")
        or session.agent.belief_state.shark_lock
    )
    session.serious_mode = session.mode == "serious"

    raw_delay = float(getattr(decision, "delay_s", 0.0) or 0.0)
    session.bot_delay_sec = _compute_adjusted_delay_sec(
        raw_delay_s=raw_delay,
        compute_s=compute_s,
        bot_rem_s=session.bot_clock_sec,
    )
    session.clock_regime = str(getattr(decision, "clock_regime", "NORMAL") or "NORMAL")

    default_mood = "serious" if session.internal_serious_mode else "smug"
    raw_mood = str(
        getattr(decision, "bot_mood", getattr(session.agent, "bot_mood", default_mood))
        or default_mood
    )
    session.bot_mood = raw_mood if raw_mood in ALLOWED_BOT_MOODS else default_mood
    session.opening_name = str(
        getattr(decision, "opening_name", getattr(session.agent, "opening_name", session.opening_name))
        or session.opening_name
    )
    session.bm_promotions_done = int(
        getattr(
            decision,
            "bm_promotions_done",
            getattr(session.agent, "bm_promotions_done", session.bm_promotions_done),
        )
    )
    session.traps_sprung = int(getattr(session.agent, "traps_sprung", session.traps_sprung))

    banter_payload, banter_debug = _extract_banter_payload(decision, session.bot_mood, bot_ply)
    if banter_payload is not None:
        session.banter = banter_payload
        session.banter_debug = banter_debug

    session.cadence_log.append(
        {
            "ply": bot_ply,
            "delay_s": session.bot_delay_sec,
            "clock_regime": session.clock_regime,
        }
    )
    dbg = banter_debug if isinstance(banter_debug, dict) else {}
    session.tell_timeline.append(
        {
            "ply": bot_ply,
            "clock_tell": str(session.clock_tell or "any"),
            "clock_regime": session.clock_regime,
            "trigger": str(dbg.get("trigger", "") or ""),
            "line_id": str(dbg.get("line_id", "") or ""),
            "mood": _fog_safe_mood(session.bot_mood, session.mode),
        }
    )

    session.bot_move_uci = decision.move_uci
    session.bot_move_san = bot_move_san
    session.move_history.append(
        {
            "ply": bot_ply,
            "side": "bot",
            "uci": decision.move_uci,
            "san": bot_move_san,
            "eval_cp": int(white_cp),
            "is_human_blunder": False,
        }
    )
    if session.board.is_game_over() and session.finished_at is None:
        session.finished_at = time.monotonic()

    return decision.move_uci, bot_move_san


def _emit_resignation_banter(session: GameSession) -> None:
    ply = len(session.board.move_stack)
    map_tier = _resolve_map_tier(session)
    banter_tier = "All" if map_tier == "Uncertain" else map_tier
    slots: dict[str, Any] = {
        "move_san": session.agent.last_opp_move_san or session.bot_move_san or "",
        "piece": session.agent.last_opp_moved_piece or "",
        "square": session.agent.last_opp_to_square or "",
        "think_sec": (
            round(max(0.1, float(session.agent.last_opp_move_time_s)), 1)
            if session.agent.last_opp_move_time_s is not None
            else 1.5
        ),
        "promo_piece": "Queen",
    }

    banter_payload: Optional[dict[str, Any]] = None
    banter_debug: Optional[dict[str, Any]] = None

    if session.agent.banter_engine is not None:
        try:
            ev = session.agent.banter_engine.select_banter(
                trigger_event="resignation",
                target_tier=banter_tier,
                clock_tell=session.clock_tell or "any",
                rng=session.agent.rng,
                ply=ply,
                move_uci="",
                eval_cp=session.eval_cp,
                slots=slots,
                recent_ids=session.agent._banter_recent_ids,
            )
            ev_text = _sanitize_live_banter_text(getattr(ev, "text", ""))
            if ev is not None and getattr(ev, "trigger_tag", "") == "resignation" and ev_text:
                ev_mood = _fog_safe_mood(str(getattr(ev, "mood", "mocking")), session.mode)
                line_id = str((getattr(ev, "metadata", None) or {}).get("id", "resignation"))
                banter_payload = {"text": ev_text, "mood": ev_mood, "ply": ply}
                banter_debug = {
                    "trigger": "resignation",
                    "line_id": line_id,
                    "pillar": str(getattr(ev, "pillar", "") or "resignation"),
                    "mood": ev_mood,
                    "clock_tell": str(getattr(ev, "clock_tell", session.clock_tell or "any")),
                    "tier": map_tier,
                    "slots": dict(slots),
                }
        except Exception:
            banter_payload = None
            banter_debug = None

    if banter_payload is None:
        idx = int(session.agent.rng.randrange(len(_RESIGN_FALLBACK_LINES)))
        resign_mood = "serious" if session.mode == "serious" else "mocking"
        banter_payload = {
            "text": _RESIGN_FALLBACK_LINES[idx],
            "mood": resign_mood,
            "ply": ply,
        }
        banter_debug = {
            "trigger": "resignation",
            "line_id": f"resign_fallback_{idx:02d}",
            "pillar": "resignation",
            "mood": resign_mood,
            "clock_tell": str(session.clock_tell or "any"),
            "tier": map_tier,
            "slots": dict(slots),
        }

    session.banter = banter_payload
    session.banter_debug = banter_debug
    session.bot_mood = banter_payload["mood"]
    session.tell_timeline.append(
        {
            "ply": ply,
            "clock_tell": str(session.clock_tell or "any"),
            "clock_regime": str(session.clock_regime or "NORMAL"),
            "trigger": "resignation",
            "line_id": str((banter_debug or {}).get("line_id", "")),
            "mood": session.bot_mood,
        }
    )


def _init_runtime_components() -> tuple[
    torch.device,
    str,
    RageBaitPolicyNet,
    Optional[RageBaitValueNet],
    BanterEngine,
    ProbeBook,
    CadenceController,
    StockfishPool,
    int,
]:
    weights_path = _resolve_weights_path()
    if not weights_path.is_file():
        raise FileNotFoundError(f"Production weights not found: {weights_path}")

    device = resolve_device()
    if device.type == "cpu":
        torch_threads = _env_int("TORCH_NUM_THREADS", 2, min_val=1, max_val=8)
        try:
            torch.set_num_threads(torch_threads)
        except RuntimeError:
            pass
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    weights_sha256 = _sha256_file(weights_path)
    expected_sha = os.environ.get("EXPECTED_WEIGHTS_SHA256", "").strip().lower()
    if expected_sha and weights_sha256.lower() != expected_sha:
        raise RuntimeError(
            f"Weights SHA-256 mismatch for {weights_path.name}: expected {expected_sha}, got {weights_sha256}"
        )

    policy_net, value_net, _meta = load_checkpoint(weights_path, device=device)
    policy_net.eval()
    for p in policy_net.parameters():
        p.requires_grad_(False)
    if value_net is not None:
        value_net.eval()
        for p in value_net.parameters():
            p.requires_grad_(False)

    banter_engine = BanterEngine()
    probe_book = ProbeBook()
    cadence = CadenceController()

    sf_path = resolve_stockfish_path()
    pool_size = _resolve_pool_size()
    pool = StockfishPool(num_workers=pool_size, path=sf_path)
    return (
        device,
        weights_sha256,
        policy_net,
        value_net,
        banter_engine,
        probe_book,
        cadence,
        pool,
        pool_size,
    )


def _pin_cpu_torch_threads(torch_threads: int) -> None:
    try:
        torch.set_num_threads(torch_threads)
    except RuntimeError:
        pass
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    (
        device,
        weights_sha256,
        policy_net,
        value_net,
        banter_engine,
        probe_book,
        cadence,
        pool,
        pool_size,
    ) = await asyncio.to_thread(_init_runtime_components)

    torch_threads = _env_int("TORCH_NUM_THREADS", 2, min_val=1, max_val=8)
    if device.type == "cpu":
        _pin_cpu_torch_threads(torch_threads)

    state.device = device
    state.weights_sha256 = weights_sha256
    state.policy_net = policy_net
    state.value_net = value_net
    state.banter_engine = banter_engine
    state.probe_book = probe_book
    state.cadence = cadence
    state.pool_size = pool_size
    state.pool = pool
    state.engine_executor = ThreadPoolExecutor(
        max_workers=max(4, pool_size * 2),
        thread_name_prefix="ragebait-engine",
        initializer=_pin_cpu_torch_threads if device.type == "cpu" else None,
        initargs=(torch_threads,) if device.type == "cpu" else (),
    )
    state.engine_semaphore = asyncio.Semaphore(max(1, pool_size * 4))
    state.rate_limiter = SlidingWindowRateLimiter(
        new_game_per_min=_env_int("RATE_LIMIT_NEW_GAME_PER_MIN", 20, min_val=1, max_val=10000),
        move_per_min=_env_int("RATE_LIMIT_MOVE_PER_MIN", 90, min_val=1, max_val=10000),
        other_per_min=_env_int("RATE_LIMIT_OTHER_PER_MIN", 60, min_val=1, max_val=10000),
    )
    state.store = SessionStore(
        max_sessions=_env_int("MAX_SESSIONS", 64, min_val=1, max_val=512),
        ttl_sec=_env_float("SESSION_TTL_SEC", 1800.0, min_val=1.0, max_val=86400.0),
        max_sessions_per_ip=_env_int("MAX_SESSIONS_PER_IP", 8, min_val=1, max_val=64),
        finished_ttl_sec=_env_float(
            "FINISHED_SESSION_TTL_SEC", 120.0, min_val=1.0, max_val=86400.0
        ),
    )

    try:
        yield
    finally:
        state.store.clear()
        state.rate_limiter.clear()
        pool_ref = state.pool
        state.pool = None
        if pool_ref is not None:
            await asyncio.to_thread(pool_ref.close)
        exec_ref = state.engine_executor
        state.engine_executor = None
        if exec_ref is not None:
            await asyncio.to_thread(exec_ref.shutdown, True)
        state.engine_semaphore = None
        state.policy_net = None
        state.value_net = None
        state.banter_engine = None
        state.probe_book = None
        state.cadence = None


_ENABLE_API_DOCS = _env_bool("ENABLE_API_DOCS", default=False)

app = FastAPI(
    title="RageBaitChessRL",
    version=APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs" if _ENABLE_API_DOCS else None,
    redoc_url="/redoc" if _ENABLE_API_DOCS else None,
    openapi_url="/openapi.json" if _ENABLE_API_DOCS else None,
)
# Inner middleware: 32 KB body cap; Outer middleware: HF-safe security headers (covers 413 too)
app.add_middleware(MaxBodySizeMiddleware, max_body_bytes=MAX_REQUEST_BODY_BYTES)
app.add_middleware(SecurityHeadersMiddleware)


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    safe_errors = [
        {
            "loc": [
                part if isinstance(part, (str, int)) else str(part)
                for part in e.get("loc", ())
            ],
            "msg": str(e.get("msg", "Invalid input")),
            "type": str(e.get("type", "value_error")),
        }
        for e in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": safe_errors})


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception(
        "Unhandled server error on %s %s",
        request.method,
        request.url.path,
        exc_info=exc,
    )
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


class NewGameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    human_color: str = Field(default="white", pattern="^(white|black)$")
    mode: str = Field(default="ragebait", pattern="^(ragebait|serious)$")
    time_control_sec: float = Field(default=300.0, ge=10.0, le=3600.0, allow_inf_nan=False)
    increment_sec: float = Field(default=0.0, ge=0.0, le=60.0, allow_inf_nan=False)


class _SessionRefMixin(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: Optional[str] = Field(
        default=None, min_length=1, max_length=64, pattern="^[A-Za-z0-9_-]{1,64}$"
    )
    game_id: Optional[str] = Field(
        default=None, min_length=1, max_length=64, pattern="^[A-Za-z0-9_-]{1,64}$"
    )

    @model_validator(mode="after")
    def _ensure_session_id(self) -> "_SessionRefMixin":
        if not self.session_id and not self.game_id:
            raise ValueError("Either session_id or game_id is required")
        if self.session_id and self.game_id and self.session_id != self.game_id:
            raise ValueError("session_id and game_id must match when both are provided")
        return self

    @property
    def resolved_session_id(self) -> str:
        return self.session_id or self.game_id or ""


class MoveRequest(_SessionRefMixin):
    uci: str = Field(min_length=4, max_length=5, pattern="^[a-h][1-8][a-h][1-8][qrbnQRBN]?$")
    human_move_time_sec: Optional[float] = Field(
        default=None, ge=0.0, le=3600.0, allow_inf_nan=False
    )
    human_clock_sec: Optional[float] = Field(
        default=None, ge=0.0, le=86400.0, allow_inf_nan=False
    )
    bot_clock_sec: Optional[float] = Field(
        default=None, ge=0.0, le=86400.0, allow_inf_nan=False
    )


class ModeRequest(_SessionRefMixin):
    mode: str = Field(pattern="^(ragebait|serious)$")


class ResignRequest(_SessionRefMixin):
    pass


def _require_ready() -> StockfishPool:
    if (
        state.pool is None
        or state.policy_net is None
        or state.banter_engine is None
        or state.probe_book is None
        or state.cadence is None
    ):
        raise HTTPException(status_code=503, detail="Server not initialized")
    return state.pool


async def _run_engine_task(fn: Callable[..., T], *args: Any) -> T:
    sem = state.engine_semaphore
    if sem is not None and sem.locked():
        raise HTTPException(
            status_code=503,
            detail="Engine pool busy, please retry shortly",
            headers={"Retry-After": "2"},
        )
    loop = asyncio.get_running_loop()
    executor = state.engine_executor
    try:
        if sem is not None:
            async with sem:
                return await loop.run_in_executor(executor, fn, *args)
        return await loop.run_in_executor(executor, fn, *args)
    except (TimeoutError, queue.Empty) as exc:
        raise HTTPException(
            status_code=503,
            detail="Engine pool busy, please retry shortly",
            headers={"Retry-After": "2"},
        ) from exc


@app.get("/api/health")
async def health() -> JSONResponse:
    state.store.evict_expired()
    components_ok = all(
        c is not None
        for c in (
            state.pool,
            state.policy_net,
            state.banter_engine,
            state.probe_book,
            state.cadence,
        )
    )
    stockfish_ok = _is_pool_healthy(state.pool, state.pool_size) if state.pool is not None else False
    healthy = components_ok and stockfish_ok
    payload = {
        "status": "ok" if healthy else "degraded",
        "version": APP_VERSION,
        "device": str(state.device),
        "cuda": bool(state.device.type == "cuda" and torch.cuda.is_available()),
        "stockfish_ok": bool(stockfish_ok),
        "model_sha256": state.weights_sha256,
    }
    return JSONResponse(
        status_code=200 if healthy else 503,
        content=payload,
        headers={"Cache-Control": "no-store"},
    )


def _run_bot_opening_move(session: GameSession, pool: StockfishPool) -> None:
    clock = ClockTelemetry(
        opp_rem_s=session.human_clock_sec,
        agent_rem_s=session.bot_clock_sec,
        base_time_s=session.time_control_sec,
        inc_s=session.increment_sec,
        clock_enabled=True,
    )
    with session.thread_lock:
        t0 = time.monotonic()
        agent_snap = _snapshot_agent_state(session.agent)
        try:
            with _acquire_engine(pool) as engine:
                session.agent.engine = engine
                try:
                    decision = session.agent.select_move(session.board, clock=clock)
                finally:
                    session.agent.engine = None
        except BaseException:
            _restore_agent_state(session.agent, agent_snap)
            raise
        compute_s = max(0.0, time.monotonic() - t0)
        bot_rem_before_inc = max(0.0, session.bot_clock_sec - compute_s)
        session.bot_clock_sec = round(max(0.0, bot_rem_before_inc + session.increment_sec), 3)
        _apply_decision_to_session(session, decision, compute_s=compute_s)
        session.turn_started_mono = time.monotonic()


def _run_human_and_bot_turn(
    session: GameSession,
    pool: StockfishPool,
    human_move: chess.Move,
    human_move_time_sec: Optional[float],
    _client_human_clock_sec: Optional[float],
    _client_bot_clock_sec: Optional[float],
) -> Optional[str]:
    with session.thread_lock:
        # Re-validate state and legality inside thread_lock to prevent post-cancellation races
        if session.is_finished():
            raise HTTPException(status_code=400, detail="Game is already over")

        expected_turn = chess.WHITE if session.human_color == "white" else chess.BLACK
        if session.board.turn != expected_turn:
            raise HTTPException(status_code=400, detail="Not human's turn")

        if human_move not in session.board.legal_moves:
            raise HTTPException(status_code=400, detail=f"Illegal move: {human_move.uci()}")

        now_mono = time.monotonic()
        srv_elapsed = max(0.0, now_mono - session.turn_started_mono)

        # Server-authoritative human clock (never trusts spoofed client clocks)
        human_rem_before_inc = max(0.0, session.human_clock_sec - srv_elapsed)
        if human_rem_before_inc <= 0.0:
            session.human_clock_sec = 0.0
            session.time_forfeit = True
            session.forfeit_result = "0-1" if session.human_color == "white" else "1-0"
            session.finished_at = now_mono
            session.bot_delay_sec = 0.0
            session.bot_move_uci = None
            session.bot_move_san = None
            session.last_player_blunder = False
            return None

        max_allowed_dt = min(session.time_control_sec, max(srv_elapsed + 1.5, 5.0))
        if human_move_time_sec is not None and math.isfinite(human_move_time_sec):
            eff_move_time_sec = max(0.0, min(float(human_move_time_sec), max_allowed_dt))
        else:
            eff_move_time_sec = min(session.time_control_sec, srv_elapsed)

        eff_human_clock = round(max(0.0, human_rem_before_inc + session.increment_sec), 3)
        eff_bot_clock = float(session.bot_clock_sec)

        board_before = session.board.copy(stack=True)
        board_after_human = board_before.copy(stack=True)
        board_after_human.push(human_move)
        human_move_san = board_before.san(human_move)
        turn_before_human = board_before.turn
        prev_white_cp = int(session.eval_cp)

        decision = None
        agent_snap = _snapshot_agent_state(session.agent)
        bot_turn_start = time.monotonic()
        try:
            with _acquire_engine(pool) as engine:
                session.agent.engine = engine
                try:
                    precomputed_opp: Optional[dict[str, Any]] = None
                    if eff_bot_clock < EMERGENCY_SKIP_OBSERVE_SEC:
                        # Skip Stockfish observe search under extreme <5s flag pressure
                        prev_human_pov = (
                            prev_white_cp if turn_before_human == chess.WHITE else -prev_white_cp
                        )
                        precomputed_opp = {"best_cp": float(prev_human_pov), "raw_cpl_cp": 0.0}
                    elif eff_bot_clock < EMERGENCY_BLITZ_SEC:
                        fast_cands = engine.analyze_multipv(
                            board_before,
                            multipv=2,
                            nodes=EMERGENCY_OBSERVE_NODES,
                            populate_flags=False,
                        )
                        precomputed_opp = {"candidates": fast_cands}

                    session.agent.observe_opponent_move(
                        board_before=board_before,
                        opp_move=human_move,
                        move_time_sec=eff_move_time_sec,
                        base_time_sec=session.time_control_sec,
                        increment_sec=session.increment_sec,
                        precomputed_opp_eval=precomputed_opp,
                        opp_rem_sec=eff_human_clock,
                    )

                    if not board_after_human.is_game_over():
                        # Preserve live blunder_streak, panic_score, z_win, cadence_ratio, rolling_median_s
                        clock = dataclasses.replace(
                            session.agent.last_clock_telemetry,
                            opp_move_time_s=float(eff_move_time_sec),
                            opp_rem_s=eff_human_clock,
                            agent_rem_s=eff_bot_clock,
                            base_time_s=session.time_control_sec,
                            inc_s=session.increment_sec,
                            clock_enabled=True,
                            clock_tell=session.agent.last_clock_tell,
                        )
                        decision = session.agent.select_move(board_after_human, clock=clock)
                finally:
                    session.agent.engine = None
        except BaseException:
            _restore_agent_state(session.agent, agent_snap)
            raise

        compute_s = max(0.0, time.monotonic() - bot_turn_start)

        # Atomic commit to session state only after engine calls succeed
        session.human_clock_sec = eff_human_clock
        _record_capture(session, human_move)
        session.board.push(human_move)
        session.pgn_sans.append(human_move_san)
        human_ply = len(session.board.move_stack)

        # Post-human-move white-perspective eval (including terminal checkmate ±10990 / draw 0)
        human_term_cp = _terminal_white_cp(session.board, turn_before_human)
        if human_term_cp is not None:
            human_post_white_cp = human_term_cp
        elif decision is not None:
            human_post_white_cp = _to_white_cp(decision.best_eval_cp, board_after_human.turn)
        else:
            raw_best = float(getattr(session.agent, "last_opp_best_cp", 0.0) or 0.0)
            raw_cpl = float(getattr(session.agent, "last_opp_raw_cpl", 0.0) or 0.0)
            human_post_pov = int(round(raw_best - raw_cpl))
            human_post_white_cp = _to_white_cp(human_post_pov, turn_before_human)

        # Clamped human-adverse swing >= 150 cp -> player_blunder
        prev_clamped = _clamp_eval_for_blunder(prev_white_cp)
        curr_clamped = _clamp_eval_for_blunder(human_post_white_cp)
        human_adverse_swing = (
            (prev_clamped - curr_clamped)
            if session.human_color == "white"
            else (curr_clamped - prev_clamped)
        )
        is_human_blunder = bool(human_adverse_swing >= BLUNDER_SWING_CP)
        session.last_player_blunder = is_human_blunder
        if is_human_blunder:
            session.blunder_plies.append(human_ply)

        session.eval_cp = int(human_post_white_cp)
        session.eval_history.append(int(human_post_white_cp))
        session.clock_tell = str(session.agent.last_clock_tell or "any")
        session.opening_name = str(getattr(session.agent, "opening_name", session.opening_name))
        session.traps_sprung = int(getattr(session.agent, "traps_sprung", session.traps_sprung))

        if session.agent.belief_state.shark_lock and not session.shark_lock_triggered:
            session.shark_lock_triggered = True
            session.shark_lock_ply = human_ply

        session.move_history.append(
            {
                "ply": human_ply,
                "side": "human",
                "uci": human_move.uci(),
                "san": human_move_san,
                "eval_cp": int(human_post_white_cp),
                "is_human_blunder": is_human_blunder,
            }
        )

        if decision is not None:
            bot_rem_before_inc = max(0.0, eff_bot_clock - compute_s)
            if bot_rem_before_inc <= 0.0:
                session.bot_clock_sec = 0.0
                session.time_forfeit = True
                session.forfeit_result = "1-0" if session.human_color == "white" else "0-1"
                session.finished_at = time.monotonic()
                session.bot_delay_sec = 0.0
                session.bot_move_uci = None
                session.bot_move_san = None
            else:
                session.bot_clock_sec = round(
                    max(0.0, bot_rem_before_inc + session.increment_sec), 3
                )
                _apply_decision_to_session(session, decision, compute_s=compute_s)
                session.turn_started_mono = time.monotonic()
        else:
            session.bot_clock_sec = round(eff_bot_clock, 3)
            session.bot_delay_sec = 0.0
            session.bot_move_uci = None
            session.bot_move_san = None
            if session.board.is_game_over() and session.finished_at is None:
                session.finished_at = time.monotonic()

        return human_move_san


@app.post("/api/new_game")
async def new_game(req: NewGameRequest, request: Request) -> dict[str, Any]:
    pool = _require_ready()
    client_ip = _get_client_ip(request)
    state.rate_limiter.check("new_game", client_ip)
    state.store.ensure_can_add(client_ip)

    session_id = str(uuid.uuid4())
    agent = _create_session_agent()
    try:
        agent.reset_game(base_time_sec=req.time_control_sec)  # type: ignore[call-arg]
    except TypeError:
        agent.reset_game()
    agent.mode = req.mode
    agent.last_clock_telemetry = dataclasses.replace(
        agent.last_clock_telemetry,
        opp_rem_s=req.time_control_sec,
        agent_rem_s=req.time_control_sec,
        base_time_s=req.time_control_sec,
        inc_s=req.increment_sec,
    )
    serious = req.mode == "serious"
    session = GameSession(
        session_id=session_id,
        human_color=req.human_color,
        mode=req.mode,
        time_control_sec=req.time_control_sec,
        increment_sec=req.increment_sec,
        agent=agent,
        owner_ip=client_ip,
        human_clock_sec=req.time_control_sec,
        bot_clock_sec=req.time_control_sec,
        eval_history=[0],
        serious_mode=serious,
        internal_serious_mode=serious,
        bot_mood="serious" if serious else "smug",
    )

    try:
        if req.human_color == "black":
            await _run_engine_task(_run_bot_opening_move, session, pool)
        session.turn_started_mono = time.monotonic()
        # Register only after opening move succeeds so BaseException/CancelledError leaks 0 sessions
        state.store.add(session)
        return _session_snapshot(session, include_token=True)
    except BaseException:
        state.store.remove(session_id)
        raise


@app.post("/api/move")
async def make_move(req: MoveRequest, request: Request) -> dict[str, Any]:
    pool = _require_ready()
    state.rate_limiter.check("move", _get_client_ip(request))

    with state.store.checkout(req.resolved_session_id) as session:
        _verify_session_token(request, session)

        if session.lock.locked() or session.thread_lock.locked():
            raise HTTPException(
                status_code=409,
                detail="Move already in progress for this session",
            )

        async with session.lock:
            if session.thread_lock.locked():
                raise HTTPException(
                    status_code=409,
                    detail="Move already in progress for this session",
                )
            session.last_access = time.monotonic()
            if session.is_finished():
                raise HTTPException(status_code=400, detail="Game is already over")

            expected_turn = chess.WHITE if session.human_color == "white" else chess.BLACK
            if session.board.turn != expected_turn:
                raise HTTPException(status_code=400, detail="Not human's turn")

            uci_norm = req.uci.lower()
            try:
                human_move = chess.Move.from_uci(uci_norm)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid UCI move: {req.uci}") from exc

            if human_move not in session.board.legal_moves:
                raise HTTPException(status_code=400, detail=f"Illegal move: {req.uci}")

            human_move_san = await _run_engine_task(
                _run_human_and_bot_turn,
                session,
                pool,
                human_move,
                req.human_move_time_sec,
                req.human_clock_sec,
                req.bot_clock_sec,
            )
            return _session_snapshot(session, human_move_san=human_move_san)


@app.post("/api/mode")
async def set_mode(req: ModeRequest, request: Request) -> dict[str, Any]:
    _require_ready()
    state.rate_limiter.check("other", _get_client_ip(request))

    with state.store.checkout(req.resolved_session_id) as session:
        _verify_session_token(request, session)

        async with session.lock:
            if not session.thread_lock.acquire(blocking=False):
                raise HTTPException(status_code=409, detail="Session busy: turn in progress")
            try:
                session.last_access = time.monotonic()
                if session.is_finished():
                    raise HTTPException(status_code=400, detail="Game is already over")

                session.mode = req.mode
                session.agent.mode = req.mode
                session.internal_serious_mode = (req.mode == "serious") or bool(
                    session.agent.belief_state.shark_lock
                )
                session.serious_mode = req.mode == "serious"
                raw_mood = (
                    "serious"
                    if session.internal_serious_mode
                    else str(getattr(session.agent, "bot_mood", "smug"))
                )
                session.bot_mood = raw_mood if raw_mood in ALLOWED_BOT_MOODS else "smug"
                return {
                    "session_id": session.session_id,
                    "game_id": session.session_id,
                    "mode": session.mode,
                    "serious_mode": session.mode == "serious",
                    "bot_mood": _fog_safe_mood(session.bot_mood, session.mode),
                }
            finally:
                session.thread_lock.release()


@app.post("/api/resign")
async def resign_game(req: ResignRequest, request: Request) -> dict[str, Any]:
    _require_ready()
    state.rate_limiter.check("other", _get_client_ip(request))

    with state.store.checkout(req.resolved_session_id) as session:
        _verify_session_token(request, session)

        async with session.lock:
            if not session.thread_lock.acquire(blocking=False):
                raise HTTPException(status_code=409, detail="Session busy: turn in progress")
            try:
                now = time.monotonic()
                session.last_access = now
                if session.is_finished():
                    raise HTTPException(status_code=400, detail="Game is already over")

                session.resigned = True
                session.finished_at = now
                _emit_resignation_banter(session)
                return _session_snapshot(session, include_autopsy=True)
            finally:
                session.thread_lock.release()


@app.get("/api/pgn/{session_id}", response_class=PlainTextResponse)
async def get_pgn(
    request: Request,
    session_id: str = ApiPath(min_length=1, max_length=64, pattern="^[A-Za-z0-9_-]{1,64}$"),
) -> PlainTextResponse:
    state.rate_limiter.check("other", _get_client_ip(request))

    with state.store.checkout(session_id) as session:
        _verify_session_token(request, session)

        async with session.lock:
            if not session.thread_lock.acquire(blocking=False):
                raise HTTPException(status_code=409, detail="Session busy: turn in progress")
            try:
                session.last_access = time.monotonic()
                return PlainTextResponse(
                    _build_pgn(session),
                    headers={"X-Content-Type-Options": "nosniff"},
                )
            finally:
                session.thread_lock.release()


@app.get("/api/session/{session_id}")
async def get_session(
    request: Request,
    session_id: str = ApiPath(min_length=1, max_length=64, pattern="^[A-Za-z0-9_-]{1,64}$"),
) -> dict[str, Any]:
    state.rate_limiter.check("other", _get_client_ip(request))

    with state.store.checkout(session_id) as session:
        _verify_session_token(request, session)

        async with session.lock:
            if not session.thread_lock.acquire(blocking=False):
                raise HTTPException(status_code=409, detail="Session busy: turn in progress")
            try:
                session.last_access = time.monotonic()
                return _session_snapshot(session)
            finally:
                session.thread_lock.release()


@app.get("/api/autopsy/{session_id}")
async def get_autopsy(
    request: Request,
    session_id: str = ApiPath(min_length=1, max_length=64, pattern="^[A-Za-z0-9_-]{1,64}$"),
) -> dict[str, Any]:
    state.rate_limiter.check("other", _get_client_ip(request))

    with state.store.checkout(session_id) as session:
        _verify_session_token(request, session)

        async with session.lock:
            if not session.thread_lock.acquire(blocking=False):
                raise HTTPException(status_code=409, detail="Session busy: turn in progress")
            try:
                session.last_access = time.monotonic()
                return _session_snapshot(session, include_autopsy=True)
            finally:
                session.thread_lock.release()


@app.get("/")
async def index() -> FileResponse:
    idx = WEB_DIR / "index.html"
    if not idx.is_file():
        raise HTTPException(status_code=404, detail="Frontend bundle unavailable")
    return FileResponse(str(idx))


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    ico = WEB_DIR / "favicon.ico"
    if ico.is_file():
        return FileResponse(str(ico))
    return Response(status_code=204)


if WEB_DIR.exists():
    app.mount(
        "/static",
        StaticFiles(directory=str(WEB_DIR), follow_symlink=False),
        name="static",
    )


def main() -> None:
    default_host = os.environ.get("HOST", "").strip() or "127.0.0.1"
    default_port = _env_int("PORT", 8000, min_val=1, max_val=65535)
    parser = argparse.ArgumentParser(description="RageBaitChessRL FastAPI Web Server")
    parser.add_argument("--host", default=default_host)
    parser.add_argument("--port", type=int, default=default_port)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=6)


if __name__ == "__main__":
    main()
