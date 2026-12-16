"""FastAPI Web Server for RageBaitChessRL (Phase 4)."""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import threading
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
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, PlainTextResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.config import StockfishConfig  # noqa: E402
from src.ragebait_agent import RageBaitAgent  # noqa: E402
from src.types import ClockTelemetry  # noqa: E402
from src.uci_pool import StockfishEngine  # noqa: E402

WEIGHTS_REL = "models/ragebait_policy_cycle_3.pt"
WEIGHTS_PATH = PROJECT_ROOT / WEIGHTS_REL
WEB_DIR = PROJECT_ROOT / "web"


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


def _build_pgn(session: "GameSession") -> str:
    game = chess.pgn.Game()
    game.headers["Event"] = "RageBaitChessRL Live Match"
    game.headers["Site"] = "Local Web Arena"
    game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    game.headers["Round"] = "1"
    if session.human_color == "white":
        game.headers["White"] = "Human"
        game.headers["Black"] = f"RageBaitRL ({session.mode})"
    else:
        game.headers["White"] = f"RageBaitRL ({session.mode})"
        game.headers["Black"] = "Human"
    game.headers["Result"] = session.board.result() if session.board.is_game_over() else "*"

    node = game
    for move in session.board.move_stack:
        node = node.add_variation(move)

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return game.accept(exporter)


def _banter_dict(banter: Any) -> Optional[dict[str, str]]:
    if banter is None:
        return None
    tone = ""
    if isinstance(getattr(banter, "metadata", None), dict):
        tone = str(banter.metadata.get("tone", ""))
    return {
        "text": str(banter.text),
        "trigger_event": str(banter.trigger_tag),
        "tone": tone,
    }


def _to_white_cp(eval_cp: int, side_to_move_before: chess.Color) -> int:
    return int(eval_cp) if side_to_move_before == chess.WHITE else -int(eval_cp)


@dataclass
class GameSession:
    game_id: str
    human_color: str
    mode: str
    time_control_sec: float
    increment_sec: float
    board: chess.Board = field(default_factory=chess.Board)
    human_clock_sec: float = 300.0
    bot_clock_sec: float = 300.0
    eval_cp: int = 0
    serious_mode: bool = False
    clock_tell: str = "any"
    bot_delay_sec: float = 0.0
    banter: Optional[dict[str, str]] = None
    move_history: list[dict[str, Any]] = field(default_factory=list)


class AppState:
    def __init__(self) -> None:
        self.engine: Optional[StockfishEngine] = None
        self.agent: Optional[RageBaitAgent] = None
        self.weights_sha256: str = ""
        self.lock = threading.Lock()
        self.sessions: dict[str, GameSession] = {}
        self.active_game_id: Optional[str] = None


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Production weights not found: {WEIGHTS_PATH}")
    state.weights_sha256 = _sha256_file(WEIGHTS_PATH)
    state.engine = StockfishEngine()
    state.agent = RageBaitAgent(
        engine=state.engine,
        weights_path=WEIGHTS_PATH,
        mode="ragebait",
        live_mode=True,
    )
    try:
        yield
    finally:
        if state.engine is not None:
            state.engine.close()
            state.engine = None
        state.agent = None


app = FastAPI(title="RageBaitChessRL", version="1.0.0", lifespan=lifespan)
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class NewGameRequest(BaseModel):
    human_color: str = Field(default="white", pattern="^(white|black)$")
    mode: str = Field(default="ragebait", pattern="^(ragebait|serious)$")
    time_control_sec: float = Field(default=300.0, ge=10.0, le=3600.0)
    increment_sec: float = Field(default=0.0, ge=0.0, le=60.0)


class MoveRequest(BaseModel):
    game_id: str
    uci: str
    human_move_time_sec: Optional[float] = Field(default=None, ge=0.0)
    human_clock_sec: Optional[float] = Field(default=None, ge=0.0)
    bot_clock_sec: Optional[float] = Field(default=None, ge=0.0)


class ModeRequest(BaseModel):
    game_id: str
    mode: str = Field(pattern="^(ragebait|serious)$")


@app.get("/")
def index() -> FileResponse:
    idx = WEB_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return FileResponse(str(idx))


@app.get("/api/health")
def health() -> dict[str, Any]:
    if state.agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    return {
        "status": "ok",
        "cuda": bool(torch.cuda.is_available()),
        "device": str(state.agent.device),
        "weights": WEIGHTS_REL,
        "weights_sha256": state.weights_sha256,
    }


@app.post("/api/new_game")
def new_game(req: NewGameRequest) -> dict[str, Any]:
    if state.agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    with state.lock:
        agent = state.agent
        agent.reset_game()
        agent.mode = req.mode
        game_id = uuid.uuid4().hex[:12]
        session = GameSession(
            game_id=game_id,
            human_color=req.human_color,
            mode=req.mode,
            time_control_sec=req.time_control_sec,
            increment_sec=req.increment_sec,
            human_clock_sec=req.time_control_sec,
            bot_clock_sec=req.time_control_sec,
            serious_mode=(req.mode == "serious"),
        )

        bot_move_uci: Optional[str] = None
        bot_move_san: Optional[str] = None
        if req.human_color == "black":
            clock = ClockTelemetry(
                opp_rem_s=session.human_clock_sec,
                agent_rem_s=session.bot_clock_sec,
                base_time_s=session.time_control_sec,
                inc_s=session.increment_sec,
                clock_enabled=True,
            )
            decision = agent.select_move(session.board, clock=clock)
            bot_move = chess.Move.from_uci(decision.move_uci)
            bot_move_san = session.board.san(bot_move)
            turn_before = session.board.turn
            session.board.push(bot_move)
            session.eval_cp = _to_white_cp(decision.chosen_eval_cp, turn_before)
            session.serious_mode = decision.serious_mode
            session.bot_delay_sec = round(float(decision.delay_s), 3)
            session.banter = _banter_dict(decision.banter)
            bot_move_uci = decision.move_uci
            session.move_history.append(
                {"ply": 1, "side": "bot", "uci": bot_move_uci, "san": bot_move_san}
            )

        state.sessions[game_id] = session
        state.active_game_id = game_id
        belief = [round(float(x), 4) for x in agent.belief_state.probs]
        return {
            "game_id": game_id,
            "fen": session.board.fen(),
            "legal_dests": _legal_dests(session.board),
            "belief": belief,
            "map_tier": agent.belief_state.map_tier,
            "serious_mode": session.serious_mode,
            "eval_cp": session.eval_cp,
            "banter": session.banter,
            "pgn": _build_pgn(session),
            "bot_move_uci": bot_move_uci,
            "bot_move_san": bot_move_san,
            "bot_delay_sec": session.bot_delay_sec,
            "clock_tell": session.clock_tell,
            "human_clock_sec": session.human_clock_sec,
            "bot_clock_sec": session.bot_clock_sec,
            "move_history": session.move_history,
        }


@app.post("/api/move")
def make_move(req: MoveRequest) -> dict[str, Any]:
    if state.agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    with state.lock:
        session = state.sessions.get(req.game_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Unknown game_id")
        if session.board.is_game_over():
            raise HTTPException(status_code=400, detail="Game is already over")

        expected_turn = chess.WHITE if session.human_color == "white" else chess.BLACK
        if session.board.turn != expected_turn:
            raise HTTPException(status_code=400, detail="Not human's turn")

        try:
            human_move = chess.Move.from_uci(req.uci)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid UCI move: {req.uci}") from exc

        if human_move not in session.board.legal_moves:
            raise HTTPException(status_code=400, detail=f"Illegal move: {req.uci}")

        agent = state.agent
        agent.mode = session.mode
        if req.human_clock_sec is not None:
            session.human_clock_sec = float(req.human_clock_sec)
        if req.bot_clock_sec is not None:
            session.bot_clock_sec = float(req.bot_clock_sec)

        board_before = session.board.copy(stack=True)
        human_move_san = session.board.san(human_move)
        agent.observe_opponent_move(
            board_before=board_before,
            opp_move=human_move,
            move_time_sec=req.human_move_time_sec,
            base_time_sec=session.time_control_sec,
            increment_sec=session.increment_sec,
            opp_rem_sec=session.human_clock_sec,
        )
        session.board.push(human_move)
        session.move_history.append(
            {
                "ply": len(session.board.move_stack),
                "side": "human",
                "uci": req.uci,
                "san": human_move_san,
            }
        )
        session.clock_tell = agent.last_clock_tell

        bot_move_uci: Optional[str] = None
        bot_move_san: Optional[str] = None

        if not session.board.is_game_over():
            clock = ClockTelemetry(
                opp_move_time_s=float(req.human_move_time_sec or 0.0),
                opp_rem_s=session.human_clock_sec,
                agent_rem_s=session.bot_clock_sec,
                base_time_s=session.time_control_sec,
                inc_s=session.increment_sec,
                clock_enabled=True,
                clock_tell=session.clock_tell,
            )
            decision = agent.select_move(session.board, clock=clock)
            bot_move = chess.Move.from_uci(decision.move_uci)
            bot_move_san = session.board.san(bot_move)
            turn_before = session.board.turn
            session.board.push(bot_move)

            bot_move_uci = decision.move_uci
            session.eval_cp = _to_white_cp(decision.chosen_eval_cp, turn_before)
            session.serious_mode = decision.serious_mode
            session.bot_delay_sec = round(float(decision.delay_s), 3)
            banter = _banter_dict(decision.banter)
            if banter is not None:
                session.banter = banter
            session.move_history.append(
                {
                    "ply": len(session.board.move_stack),
                    "side": "bot",
                    "uci": bot_move_uci,
                    "san": bot_move_san,
                }
            )
        else:
            session.bot_delay_sec = 0.0

        game_over = session.board.is_game_over()
        belief = [round(float(x), 4) for x in agent.belief_state.probs]
        return {
            "fen": session.board.fen(),
            "human_move_san": human_move_san,
            "bot_move_uci": bot_move_uci,
            "bot_move_san": bot_move_san,
            "eval_cp": session.eval_cp,
            "belief": belief,
            "map_tier": agent.belief_state.map_tier,
            "serious_mode": session.serious_mode,
            "clock_tell": session.clock_tell,
            "bot_delay_sec": session.bot_delay_sec,
            "banter": session.banter,
            "pgn": _build_pgn(session),
            "legal_dests": {} if game_over else _legal_dests(session.board),
            "game_over": game_over,
            "result": session.board.result() if game_over else "*",
            "termination": _termination_reason(session.board),
            "move_history": session.move_history,
        }


@app.post("/api/mode")
def set_mode(req: ModeRequest) -> dict[str, Any]:
    if state.agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    with state.lock:
        session = state.sessions.get(req.game_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Unknown game_id")
        session.mode = req.mode
        state.agent.mode = req.mode
        session.serious_mode = (req.mode == "serious") or state.agent.belief_state.shark_lock
        return {
            "game_id": req.game_id,
            "mode": session.mode,
            "serious_mode": session.serious_mode,
        }


@app.get("/api/pgn/{game_id}", response_class=PlainTextResponse)
def get_pgn(game_id: str) -> PlainTextResponse:
    with state.lock:
        session = state.sessions.get(game_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Unknown game_id")
        return PlainTextResponse(_build_pgn(session))


def main() -> None:
    parser = argparse.ArgumentParser(description="RageBaitChessRL FastAPI Web Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
