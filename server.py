"""FastAPI Multi-User Web Server for RageBaitChessRL (v1.1)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import math
import os
import shutil
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chess  # noqa: E402
import chess.pgn  # noqa: E402
import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Path as ApiPath, Request  # noqa: E402
from fastapi.encoders import jsonable_encoder  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field, model_validator  # noqa: E402

from src.banter import BanterEngine  # noqa: E402
from src.cadence import CadenceController  # noqa: E402
from src.config import PIECE_VALUES  # noqa: E402
from src.policy_net import RageBaitPolicyNet, RageBaitValueNet, load_checkpoint  # noqa: E402
from src.probe_book import ProbeBook  # noqa: E402
from src.ragebait_agent import RageBaitAgent  # noqa: E402
from src.types import ClockTelemetry  # noqa: E402
from src.uci_pool import StockfishPool  # noqa: E402

APP_VERSION = "1.1.0"
WEIGHTS_REL = "models/ragebait_policy_cycle_3.pt"
WEIGHTS_PATH = PROJECT_ROOT / WEIGHTS_REL
WEB_DIR = PROJECT_ROOT / "web"

DEFAULT_POOL_SIZE = int(os.environ.get("STOCKFISH_POOL_SIZE", "4"))
DEFAULT_MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", "64"))
DEFAULT_SESSION_TTL_SEC = float(os.environ.get("SESSION_TTL_SEC", "1800"))


def resolve_stockfish_path() -> Path:
    """Resolve Stockfish binary path across Windows and Linux environments."""
    candidates: list[Path] = []
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path:
        candidates.append(Path(env_path))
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
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Stockfish binary not found. Set STOCKFISH_PATH or place binary in bin/stockfish.exe."
    )


def resolve_device() -> torch.device:
    """Select CUDA if available (or overridden by DEVICE env), else CPU."""
    env_dev = os.environ.get("DEVICE", "").strip().lower()
    if env_dev in ("cpu", "cuda"):
        if env_dev == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(env_dev)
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


def _build_pgn(session: "GameSession") -> str:
    game = chess.pgn.Game()
    game.headers["Event"] = "RageBaitChessRL Live Match"
    game.headers["Site"] = "RageBaitChessRL Web Arena"
    game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    game.headers["Round"] = "1"
    if session.human_color == "white":
        game.headers["White"] = "Human"
        game.headers["Black"] = f"RageBaitRL ({session.mode})"
    else:
        game.headers["White"] = f"RageBaitRL ({session.mode})"
        game.headers["Black"] = "Human"

    if session.resigned:
        game.headers["Result"] = "0-1" if session.human_color == "white" else "1-0"
    elif session.board.is_game_over():
        game.headers["Result"] = session.board.result()
    else:
        game.headers["Result"] = "*"

    node = game
    for move in session.board.move_stack:
        node = node.add_variation(move)

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return game.accept(exporter)


def _to_white_cp(eval_cp: int, side_to_move_before: chess.Color) -> int:
    return int(eval_cp) if side_to_move_before == chess.WHITE else -int(eval_cp)


def _extract_banter_payload(
    decision: Any, fallback_mood: str
) -> tuple[Optional[dict[str, str]], Optional[dict[str, Any]]]:
    banter_obj = getattr(decision, "banter", None)
    banter_text = str(getattr(decision, "banter_text", "") or "").strip()
    if not banter_text and banter_obj is not None:
        banter_text = str(getattr(banter_obj, "text", "") or "").strip()

    banter_payload: Optional[dict[str, str]] = None
    if banter_text:
        mood = str(getattr(banter_obj, "mood", "") or fallback_mood or "smug")
        banter_payload = {"text": banter_text, "mood": mood}

    banter_debug = getattr(decision, "banter_debug", None)
    if banter_debug is not None and not isinstance(banter_debug, dict):
        banter_debug = None

    return banter_payload, banter_debug


@dataclass
class GameSession:
    session_id: str
    human_color: str
    mode: str
    time_control_sec: float
    increment_sec: float
    agent: RageBaitAgent
    board: chess.Board = field(default_factory=chess.Board)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    thread_lock: threading.Lock = field(default_factory=threading.Lock)
    last_access: float = field(default_factory=time.monotonic)
    human_clock_sec: float = 300.0
    bot_clock_sec: float = 300.0
    eval_cp: int = 0
    eval_history: list[int] = field(default_factory=list)
    serious_mode: bool = False
    bot_mood: str = "smug"
    opening_name: str = ""
    bm_promotions_done: int = 0
    traps_sprung: int = 0
    clock_regime: str = "NORMAL"
    clock_tell: str = "any"
    bot_delay_sec: float = 0.0
    banter: Optional[dict[str, str]] = None
    banter_debug: Optional[dict[str, Any]] = None
    captured_white: list[str] = field(default_factory=list)
    captured_black: list[str] = field(default_factory=list)
    bot_move_uci: Optional[str] = None
    bot_move_san: Optional[str] = None
    move_history: list[dict[str, Any]] = field(default_factory=list)
    resigned: bool = False


class SessionStore:
    """Thread-safe multi-user session registry with TTL and max-capacity eviction."""

    def __init__(self, max_sessions: int = DEFAULT_MAX_SESSIONS, ttl_sec: float = DEFAULT_SESSION_TTL_SEC) -> None:
        self.max_sessions = max(1, int(max_sessions))
        self.ttl_sec = max(1.0, float(ttl_sec))
        self._lock = threading.Lock()
        self._sessions: dict[str, GameSession] = {}

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _evict_expired_locked(self, now: float) -> None:
        expired = [
            sid
            for sid, sess in self._sessions.items()
            if (not sess.lock.locked())
            and (not sess.thread_lock.locked())
            and ((now - sess.last_access) > self.ttl_sec)
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def evict_expired(self) -> int:
        with self._lock:
            before = len(self._sessions)
            self._evict_expired_locked(time.monotonic())
            return before - len(self._sessions)

    def add(self, session: GameSession) -> None:
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)
            if len(self._sessions) >= self.max_sessions:
                idle = [
                    s
                    for s in self._sessions.values()
                    if (not s.lock.locked()) and (not s.thread_lock.locked())
                ]
                if not idle:
                    raise HTTPException(
                        status_code=503,
                        detail="Server busy: maximum concurrent sessions reached",
                    )
                oldest = min(idle, key=lambda s: s.last_access)
                self._sessions.pop(oldest.session_id, None)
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
        self.store: SessionStore = SessionStore(
            max_sessions=DEFAULT_MAX_SESSIONS,
            ttl_sec=DEFAULT_SESSION_TTL_SEC,
        )


state = AppState()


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


def _session_snapshot(session: GameSession, human_move_san: Optional[str] = None) -> dict[str, Any]:
    game_over = session.resigned or session.board.is_game_over()
    if session.resigned:
        result = "0-1" if session.human_color == "white" else "1-0"
        termination: Optional[str] = "resignation"
    else:
        result = session.board.result() if game_over else "*"
        termination = _termination_reason(session.board)

    belief = [round(float(x), 4) for x in session.agent.belief_state.probs]
    payload: dict[str, Any] = {
        "session_id": session.session_id,
        "game_id": session.session_id,
        "fen": session.board.fen(),
        "legal_dests": {} if game_over else _legal_dests(session.board),
        "human_color": session.human_color,
        "mode": session.mode,
        "belief": belief,
        "map_tier": session.agent.belief_state.map_tier,
        "serious_mode": session.serious_mode,
        "bot_mood": session.bot_mood,
        "opening_name": session.opening_name,
        "bm_promotions_done": session.bm_promotions_done,
        "traps_sprung": session.traps_sprung,
        "eval_cp": session.eval_cp,
        "eval_history": list(session.eval_history),
        "cadence_delay_sec": session.bot_delay_sec,
        "bot_delay_sec": session.bot_delay_sec,
        "clock_regime": session.clock_regime,
        "clock_tell": session.clock_tell,
        "banter": session.banter,
        "banter_debug": session.banter_debug,
        "captured": {
            "white": list(session.captured_white),
            "black": list(session.captured_black),
            "material_diff": _compute_material_diff(session.board),
        },
        "bot_move_uci": session.bot_move_uci,
        "bot_move_san": session.bot_move_san,
        "human_clock_sec": session.human_clock_sec,
        "bot_clock_sec": session.bot_clock_sec,
        "pgn": _build_pgn(session),
        "move_history": list(session.move_history),
        "game_over": game_over,
        "result": result,
        "termination": termination,
    }
    if human_move_san is not None:
        payload["human_move_san"] = human_move_san
    return payload


def _apply_decision_to_session(session: GameSession, decision: Any) -> tuple[str, str]:
    bot_move = chess.Move.from_uci(decision.move_uci)
    bot_move_san = session.board.san(bot_move)
    turn_before = session.board.turn
    _record_capture(session, bot_move)
    session.board.push(bot_move)

    white_cp = _to_white_cp(decision.chosen_eval_cp, turn_before)
    session.eval_cp = white_cp
    session.eval_history.append(white_cp)
    session.serious_mode = bool(decision.serious_mode)
    session.bot_delay_sec = round(float(decision.delay_s), 3)
    session.clock_regime = str(getattr(decision, "clock_regime", "NORMAL"))

    default_mood = "serious" if session.serious_mode else "smug"
    session.bot_mood = str(
        getattr(decision, "bot_mood", getattr(session.agent, "bot_mood", default_mood))
    )
    session.opening_name = str(
        getattr(decision, "opening_name", getattr(session.agent, "opening_name", session.opening_name))
    )
    session.bm_promotions_done = int(
        getattr(decision, "bm_promotions_done", getattr(session.agent, "bm_promotions_done", session.bm_promotions_done))
    )
    session.traps_sprung = int(getattr(session.agent, "traps_sprung", session.traps_sprung))

    banter_payload, banter_debug = _extract_banter_payload(decision, session.bot_mood)
    if banter_payload is not None:
        session.banter = banter_payload
        session.banter_debug = banter_debug

    session.bot_move_uci = decision.move_uci
    session.bot_move_san = bot_move_san
    session.move_history.append(
        {
            "ply": len(session.board.move_stack),
            "side": "bot",
            "uci": decision.move_uci,
            "san": bot_move_san,
            "eval_cp": white_cp,
        }
    )
    return decision.move_uci, bot_move_san


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Production weights not found: {WEIGHTS_PATH}")

    state.device = resolve_device()
    state.weights_sha256 = _sha256_file(WEIGHTS_PATH)
    policy_net, value_net, _meta = load_checkpoint(WEIGHTS_PATH, device=state.device)
    policy_net.eval()
    for p in policy_net.parameters():
        p.requires_grad_(False)
    if value_net is not None:
        value_net.eval()
        for p in value_net.parameters():
            p.requires_grad_(False)

    state.policy_net = policy_net
    state.value_net = value_net
    state.banter_engine = BanterEngine()
    state.probe_book = ProbeBook()
    state.cadence = CadenceController()

    sf_path = resolve_stockfish_path()
    pool_size = max(1, int(os.environ.get("STOCKFISH_POOL_SIZE", str(DEFAULT_POOL_SIZE))))
    state.pool_size = pool_size
    state.store = SessionStore(
        max_sessions=int(os.environ.get("MAX_SESSIONS", str(DEFAULT_MAX_SESSIONS))),
        ttl_sec=float(os.environ.get("SESSION_TTL_SEC", str(DEFAULT_SESSION_TTL_SEC))),
    )
    state.pool = StockfishPool(num_workers=pool_size, path=sf_path)

    try:
        yield
    finally:
        state.store.clear()
        if state.pool is not None:
            state.pool.close()
            state.pool = None
        state.policy_net = None
        state.value_net = None
        state.banter_engine = None
        state.probe_book = None
        state.cadence = None


app = FastAPI(title="RageBaitChessRL", version=APP_VERSION, lifespan=lifespan)


@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next: Any) -> Any:
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    return response


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    safe_errors = jsonable_encoder(
        exc.errors(),
        custom_encoder={
            float: lambda v: str(v) if not math.isfinite(v) else v,
            Exception: str,
        },
    )
    return JSONResponse(status_code=422, content={"detail": safe_errors})


@app.exception_handler(Exception)
async def _unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


class NewGameRequest(BaseModel):
    human_color: str = Field(default="white", pattern="^(white|black)$")
    mode: str = Field(default="ragebait", pattern="^(ragebait|serious)$")
    time_control_sec: float = Field(default=300.0, ge=10.0, le=3600.0, allow_inf_nan=False)
    increment_sec: float = Field(default=0.0, ge=0.0, le=60.0, allow_inf_nan=False)


class _SessionRefMixin(BaseModel):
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
    if state.pool is None or state.policy_net is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    return state.pool


@app.get("/api/health")
async def health() -> dict[str, Any]:
    pool = _require_ready()
    state.store.evict_expired()
    pids = pool.worker_pids
    return {
        "status": "ok",
        "version": APP_VERSION,
        "cuda": bool(torch.cuda.is_available()),
        "device": str(state.device),
        "weights": WEIGHTS_REL,
        "weights_sha256": state.weights_sha256,
        "active_sessions": state.store.count(),
        "max_sessions": state.store.max_sessions,
        "engine_pool_size": state.pool_size,
        "stockfish_ok": len(pids) == state.pool_size,
    }


def _run_bot_opening_move(session: GameSession, pool: StockfishPool) -> None:
    clock = ClockTelemetry(
        opp_rem_s=session.human_clock_sec,
        agent_rem_s=session.bot_clock_sec,
        base_time_s=session.time_control_sec,
        inc_s=session.increment_sec,
        clock_enabled=True,
    )
    with session.thread_lock:
        with pool.acquire() as engine:
            session.agent.engine = engine
            try:
                decision = session.agent.select_move(session.board, clock=clock)
            finally:
                session.agent.engine = None
        _apply_decision_to_session(session, decision)


def _run_human_and_bot_turn(
    session: GameSession,
    pool: StockfishPool,
    human_move: chess.Move,
    human_move_time_sec: Optional[float],
    human_clock_sec: Optional[float],
    bot_clock_sec: Optional[float],
) -> str:
    with session.thread_lock:
        board_before = session.board.copy(stack=True)
        board_after_human = board_before.copy(stack=True)
        board_after_human.push(human_move)
        human_move_san = board_before.san(human_move)

        eff_human_clock = session.human_clock_sec if human_clock_sec is None else float(human_clock_sec)
        eff_bot_clock = session.bot_clock_sec if bot_clock_sec is None else float(bot_clock_sec)

        decision = None
        with pool.acquire() as engine:
            session.agent.engine = engine
            try:
                session.agent.observe_opponent_move(
                    board_before=board_before,
                    opp_move=human_move,
                    move_time_sec=human_move_time_sec,
                    base_time_sec=session.time_control_sec,
                    increment_sec=session.increment_sec,
                    opp_rem_sec=eff_human_clock,
                )
                if not board_after_human.is_game_over():
                    clock = ClockTelemetry(
                        opp_move_time_s=float(human_move_time_sec or 0.0),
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

        # Atomic commit to session state only after engine calls succeed
        session.human_clock_sec = eff_human_clock
        session.bot_clock_sec = eff_bot_clock
        _record_capture(session, human_move)
        session.board.push(human_move)
        session.clock_tell = session.agent.last_clock_tell
        session.opening_name = str(getattr(session.agent, "opening_name", session.opening_name))
        session.traps_sprung = int(getattr(session.agent, "traps_sprung", session.traps_sprung))
        session.move_history.append(
            {
                "ply": len(session.board.move_stack),
                "side": "human",
                "uci": human_move.uci(),
                "san": human_move_san,
                "eval_cp": session.eval_cp,
            }
        )

        if decision is not None:
            _apply_decision_to_session(session, decision)
        else:
            session.bot_delay_sec = 0.0
            session.bot_move_uci = None
            session.bot_move_san = None

        return human_move_san


@app.post("/api/new_game")
async def new_game(req: NewGameRequest) -> dict[str, Any]:
    pool = _require_ready()
    session_id = str(uuid.uuid4())
    agent = _create_session_agent()
    agent.reset_game()
    agent.mode = req.mode
    serious = req.mode == "serious"
    session = GameSession(
        session_id=session_id,
        human_color=req.human_color,
        mode=req.mode,
        time_control_sec=req.time_control_sec,
        increment_sec=req.increment_sec,
        agent=agent,
        human_clock_sec=req.time_control_sec,
        bot_clock_sec=req.time_control_sec,
        serious_mode=serious,
        bot_mood="serious" if serious else "smug",
    )

    state.store.add(session)
    try:
        async with session.lock:
            if req.human_color == "black":
                await asyncio.to_thread(_run_bot_opening_move, session, pool)
            else:
                session.eval_history.append(0)
            return _session_snapshot(session)
    except Exception:
        state.store.remove(session_id)
        raise


@app.post("/api/move")
async def make_move(req: MoveRequest) -> dict[str, Any]:
    pool = _require_ready()
    session = state.store.get(req.resolved_session_id)

    async with session.lock:
        session.last_access = time.monotonic()
        if session.resigned or session.board.is_game_over():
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

        human_move_san = await asyncio.to_thread(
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
async def set_mode(req: ModeRequest) -> dict[str, Any]:
    _require_ready()
    session = state.store.get(req.resolved_session_id)

    async with session.lock:
        session.last_access = time.monotonic()
        session.mode = req.mode
        session.agent.mode = req.mode
        session.serious_mode = (req.mode == "serious") or session.agent.belief_state.shark_lock
        session.bot_mood = "serious" if session.serious_mode else str(getattr(session.agent, "bot_mood", "smug"))
        return {
            "session_id": session.session_id,
            "game_id": session.session_id,
            "mode": session.mode,
            "serious_mode": session.serious_mode,
            "bot_mood": session.bot_mood,
        }


@app.post("/api/resign")
async def resign_game(req: ResignRequest) -> dict[str, Any]:
    _require_ready()
    session = state.store.get(req.resolved_session_id)

    async with session.lock:
        session.last_access = time.monotonic()
        session.resigned = True
        result = "0-1" if session.human_color == "white" else "1-0"
        return {
            "session_id": session.session_id,
            "game_id": session.session_id,
            "game_over": True,
            "result": result,
            "termination": "resignation",
            "banter": session.banter,
            "banter_debug": session.banter_debug,
            "pgn": _build_pgn(session),
        }


@app.get("/api/pgn/{session_id}", response_class=PlainTextResponse)
async def get_pgn(
    session_id: str = ApiPath(min_length=1, max_length=64, pattern="^[A-Za-z0-9_-]{1,64}$"),
) -> PlainTextResponse:
    session = state.store.get(session_id)
    async with session.lock:
        session.last_access = time.monotonic()
        return PlainTextResponse(
            _build_pgn(session),
            headers={"X-Content-Type-Options": "nosniff"},
        )


@app.get("/api/session/{session_id}")
async def get_session(
    session_id: str = ApiPath(min_length=1, max_length=64, pattern="^[A-Za-z0-9_-]{1,64}$"),
) -> dict[str, Any]:
    session = state.store.get(session_id)
    async with session.lock:
        session.last_access = time.monotonic()
        return _session_snapshot(session)


@app.get("/")
def index() -> FileResponse:
    idx = WEB_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return FileResponse(str(idx))


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


def main() -> None:
    parser = argparse.ArgumentParser(description="RageBaitChessRL FastAPI Web Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
