"""Windows-safe native Stockfish UCI engine wrapper, worker pool, and fast 2-stage Poisoned-Candy evaluator.

Implements ``research/RL_PSYCH_MATH.md`` v2.0 Section 2 (P0-4) with zero-zombie subprocess cleanup
via context managers and ``atexit`` tracking, plus thread-pooled persistent Stockfish processes
for zero-pickle Windows multi-core parallelism.
"""

from __future__ import annotations

import atexit
import logging
import math
import queue
import subprocess
import threading
import time
import weakref
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence, TypeVar

import chess

from src.config import (
    K_MULTIPV,
    PC_BAIT_MIN_CAP_VAL,
    PC_BAIT_MIN_OPP_BLUNDER_CP,
    PC_BETA_TEMPT_BY_TIER,
    PC_ETA_SELF_BY_TIER,
    PC_LAMBDA_BY_TIER,
    PC_MAX_CANDIDATES,
    PC_NARROW_WEIGHT,
    PC_TRAIN_BAIT_NODES,
    PC_TRAIN_BAIT_TOP_G,
    PC_TRAIN_CHILD_MULTIPV,
    PC_TRAIN_CHILD_NODES,
    PC_TRAIN_ROOT_NODES,
    PIECE_VALUES,
    UNIFORM_PRIOR,
    StockfishConfig,
    clamp_non_mate_cp,
    effective_cp_loss,
    mate_in_to_cp,
    resolve_stockfish_path,
)
from src.types import CandidateMove

logger = logging.getLogger("ragebait.uci_pool")

T = TypeVar("T")
R = TypeVar("R")

_UNSET: object = object()
_STDERR_TAIL_MAX_BYTES: int = 4096
_CREATE_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_ACTIVE_ENGINES: "weakref.WeakSet[StockfishEngine]" = weakref.WeakSet()
_ACTIVE_LOCK = threading.Lock()


def _cleanup_all_engines() -> None:
    """Best-effort interpreter-exit hook guaranteeing zero leftover stockfish.exe processes."""
    with _ACTIVE_LOCK:
        engines = list(_ACTIVE_ENGINES)
    for engine in engines:
        try:
            engine.close()
        except Exception:
            pass


atexit.register(_cleanup_all_engines)


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _captured_piece_value(board: chess.Board, move: chess.Move) -> float:
    if board.is_en_passant(move):
        return 1.0
    piece = board.piece_at(move.to_square)
    if piece is None:
        return 0.0
    return PIECE_VALUES.get(piece.piece_type, 0.0)


def _moved_piece_value(board: chess.Board, move: chess.Move) -> float:
    piece = board.piece_at(move.from_square)
    if piece is None:
        return 0.0
    return PIECE_VALUES.get(piece.piece_type, 0.0)


def _board_position_command(board: chess.Board) -> str:
    """Build UCI position command preserving move stack for repetition awareness."""
    if board.move_stack:
        root_fen = board.root().fen()
        moves_str = " ".join(m.uci() for m in board.move_stack)
        if root_fen == chess.STARTING_FEN:
            return f"position startpos moves {moves_str}"
        return f"position fen {root_fen} moves {moves_str}"
    return f"position fen {board.fen()}"


def _parse_info_line(line: str) -> Optional[dict[str, object]]:
    """Parse a UCI ``info`` line containing score, bound, and pv fields."""
    tokens = line.split()
    if not tokens or tokens[0] != "info":
        return None
    if "score" not in tokens or "pv" not in tokens:
        return None

    multipv = 1
    depth = 0
    nodes = 0
    score_cp: Optional[int] = None
    mate_in: Optional[int] = None
    bound: Optional[str] = None
    pv: list[str] = []

    i = 1
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "multipv" and i + 1 < n:
            try:
                multipv = int(tokens[i + 1])
            except ValueError:
                return None
            i += 2
        elif tok == "depth" and i + 1 < n:
            try:
                depth = int(tokens[i + 1])
            except ValueError:
                return None
            i += 2
        elif tok == "nodes" and i + 1 < n:
            try:
                nodes = int(tokens[i + 1])
            except ValueError:
                nodes = 0
            i += 2
        elif tok == "score" and i + 2 < n:
            kind = tokens[i + 1]
            try:
                val = int(tokens[i + 2])
            except ValueError:
                return None
            if kind == "cp":
                score_cp = clamp_non_mate_cp(val)
                mate_in = None
            elif kind == "mate":
                mate_in = val
                score_cp = mate_in_to_cp(val)
            i += 3
            if i < n and tokens[i] in ("upperbound", "lowerbound"):
                bound = tokens[i]
                i += 1
        elif tok == "pv":
            pv = tokens[i + 1 :]
            break
        else:
            i += 1

    if score_cp is None or not pv:
        return None
    return {
        "multipv": multipv,
        "depth": depth,
        "nodes": nodes,
        "score_cp": score_cp,
        "mate_in": mate_in,
        "bound": bound,
        "pv": pv,
    }


def _populate_move_flags(board: chess.Board, cand: CandidateMove) -> CandidateMove:
    """Enrich CandidateMove with python-chess tactical, promotion, and anti-draw flags."""
    move = chess.Move.from_uci(cand.uci)
    cand.san = board.san(move)
    cand.is_capture = board.is_capture(move)
    cand.is_en_passant = board.is_en_passant(move)
    cand.is_castling = board.is_castling(move)
    cand.is_underpromotion_knight = move.promotion == chess.KNIGHT
    cand.captured_value = _captured_piece_value(board, move)
    cand.moved_piece_value = _moved_piece_value(board, move)

    board.push(move)
    try:
        cand.is_check = board.is_check()
        cand.creates_repetition_2 = board.is_repetition(2)
        cand.is_stalemate_after = board.is_stalemate()
        cand.is_insufficient_after = board.is_insufficient_material()
    finally:
        board.pop()
    return cand


def _static_bait_score(
    board: chess.Board,
    cand: CandidateMove,
    best_eval_cp: int,
) -> float:
    """Zero-cost static pre-ranking heuristic psi_static(s_t, a_i) (Section 2.1)."""
    move = chess.Move.from_uci(cand.uci)
    agent_color = board.turn
    opp_color = not agent_color

    board.push(move)
    try:
        to_sq = move.to_square
        opp_attackers = board.attackers(opp_color, to_sq)
        agent_defenders = board.attackers(agent_color, to_sq)

        see_neg_2 = False
        if opp_attackers:
            min_opp_val = min(
                PIECE_VALUES.get(board.piece_type_at(sq) or 6, 9.0)
                for sq in opp_attackers
            )
            if not agent_defenders:
                see_approx = cand.captured_value - cand.moved_piece_value
            elif min_opp_val < cand.moved_piece_value:
                see_approx = cand.captured_value - cand.moved_piece_value + min_opp_val
            else:
                see_approx = cand.captured_value
            see_neg_2 = see_approx <= -2.0

        offers_hanging = False
        for piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
            val = PIECE_VALUES[piece_type]
            for sq in board.pieces(piece_type, agent_color):
                att = board.attackers(opp_color, sq)
                if not att:
                    continue
                defs = board.attackers(agent_color, sq)
                if not defs:
                    offers_hanging = True
                    break
                min_att = min(
                    PIECE_VALUES.get(board.piece_type_at(a_sq) or 6, 9.0)
                    for a_sq in att
                )
                if min_att < val:
                    offers_hanging = True
                    break
            if offers_hanging:
                break
    finally:
        board.pop()

    return (
        2.0 * float(see_neg_2)
        + 1.2 * float(offers_hanging)
        + 0.8 * float(cand.is_check)
        + 0.5 * float(cand.is_capture)
        - 0.01 * max(0.0, float(best_eval_cp - cand.score_cp))
    )


def phi_tempt(
    child_board: chess.Board,
    opp_move: chess.Move,
    agent_to_square: int,
    agent_was_capture: bool,
) -> float:
    """Human salience potential phi_tempt(s'_i, o) (RL_PSYCH_MATH.md v2.0 Section 2.2)."""
    is_cap = child_board.is_capture(opp_move)
    cap_val = _captured_piece_value(child_board, opp_move) if is_cap else 0.0
    is_chk = child_board.gives_check(opp_move)
    is_same_sq_cap = is_cap and (opp_move.to_square == agent_to_square)
    is_recap = is_same_sq_cap and agent_was_capture

    mover_color = child_board.turn
    piece = child_board.piece_at(opp_move.from_square)
    from_rank = chess.square_rank(opp_move.from_square)
    to_rank = chess.square_rank(opp_move.to_square)
    back_rank = 0 if mover_color == chess.WHITE else 7

    is_dev_or_castle = child_board.is_castling(opp_move) or (
        piece is not None
        and piece.piece_type in (chess.KNIGHT, chess.BISHOP)
        and from_rank == back_rank
        and to_rank != back_rank
    )

    moved_backward = (to_rank < from_rank) if mover_color == chess.WHITE else (to_rank > from_rank)
    is_quiet_retreat = (
        (not is_cap)
        and (not is_chk)
        and (not child_board.is_castling(opp_move))
        and moved_backward
    )

    return (
        0.45 * cap_val
        + 1.60 * float(is_same_sq_cap)
        + 0.85 * float(is_chk)
        + 1.10 * float(is_recap)
        + 0.35 * float(is_dev_or_castle)
        - 0.90 * float(is_quiet_retreat)
    )


class StockfishEngine:
    """Persistent, thread-safe cross-platform Stockfish UCI engine process."""

    def __init__(
        self,
        path: Optional[str | Path] = None,
        threads: int = 1,
        hash_mb: int = 32,
        config: Optional[StockfishConfig] = None,
    ) -> None:
        if config is not None:
            cfg = config
            resolved_path = Path(cfg.path)
        else:
            resolved_path = Path(path) if path is not None else resolve_stockfish_path()
            cfg = StockfishConfig(
                path=resolved_path,
                threads=threads,
                hash_mb=hash_mb,
            )
        self.path = resolved_path
        if not self.path.exists():
            raise FileNotFoundError(f"Stockfish binary not found at {self.path}")

        self.threads = max(1, int(cfg.threads))
        self.hash_mb = max(1, int(cfg.hash_mb))
        self.startup_timeout_s: float = max(0.5, float(cfg.startup_timeout_s))
        self.command_timeout_s: float = max(0.5, float(cfg.command_timeout_s))
        self._lock = threading.RLock()
        self._close_lock = threading.Lock()
        self._closed = False
        self._current_multipv: Optional[int] = None
        self._current_skill: Optional[int] = None
        self.id_name: str = ""
        self.options: dict[str, str] = {}
        self._stdout_queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stderr_lock = threading.Lock()
        self._stderr_chunks: deque[str] = deque()
        self._stderr_size: int = 0
        self._last_pid: Optional[int] = None

        self._proc = subprocess.Popen(
            [str(self.path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=_CREATE_NO_WINDOW,
        )
        self._last_pid = self._proc.pid
        self._stdout_thread = threading.Thread(
            target=self._pump_stdout,
            name=f"sf-stdout-{self._proc.pid}",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._pump_stderr,
            name=f"sf-stderr-{self._proc.pid}",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        with _ACTIVE_LOCK:
            _ACTIVE_ENGINES.add(self)

        try:
            self._handshake()
        except Exception:
            self.close()
            raise

    def _pump_stdout(self) -> None:
        proc = self._proc
        stream = proc.stdout if proc is not None else None
        if stream is None:
            self._stdout_queue.put(None)
            return
        try:
            while True:
                line = stream.readline()
                if line == "":
                    break
                self._stdout_queue.put(line)
        except Exception:
            pass
        finally:
            self._stdout_queue.put(None)

    def _pump_stderr(self) -> None:
        proc = self._proc
        stream = proc.stderr if proc is not None else None
        if stream is None:
            return
        try:
            while True:
                chunk = stream.readline()
                if chunk == "":
                    break
                with self._stderr_lock:
                    self._stderr_chunks.append(chunk)
                    self._stderr_size += len(chunk.encode("utf-8", errors="ignore"))
                    while self._stderr_size > _STDERR_TAIL_MAX_BYTES and self._stderr_chunks:
                        dropped = self._stderr_chunks.popleft()
                        self._stderr_size -= len(dropped.encode("utf-8", errors="ignore"))
        except Exception:
            pass

    def get_stderr_tail(self) -> str:
        """Return bounded (<=4 KB) captured stderr diagnostics from Stockfish."""
        with self._stderr_lock:
            text = "".join(self._stderr_chunks)
        encoded = text.encode("utf-8", errors="ignore")
        if len(encoded) > _STDERR_TAIL_MAX_BYTES:
            return encoded[-_STDERR_TAIL_MAX_BYTES :].decode("utf-8", errors="ignore").strip()
        return text.strip()

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid if (self.is_alive and self._proc is not None) else None

    @property
    def is_alive(self) -> bool:
        return (not self._closed) and (self._proc is not None) and (self._proc.poll() is None)

    def _send(self, cmd: str) -> None:
        if self._closed or self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            self._closed = True
            raise RuntimeError("StockfishEngine is closed")
        try:
            self._proc.stdin.write(cmd + "\n")
            self._proc.stdin.flush()
        except Exception as exc:
            self._closed = True
            self.close()
            raise RuntimeError(f"Failed writing UCI command {cmd!r} to Stockfish: {exc}") from exc

    def _readline(self, timeout_s: Optional[float] = None) -> str:
        if self._proc is None or self._proc.stdout is None:
            self._closed = True
            raise RuntimeError("StockfishEngine stdout unavailable")
        if self._closed:
            raise RuntimeError("StockfishEngine is closed")
        eff_timeout = self.command_timeout_s if timeout_s is None else max(0.005, float(timeout_s))
        try:
            line = self._stdout_queue.get(timeout=eff_timeout)
        except queue.Empty:
            # Timeout watchdog: try stopping, reap process, and report bounded stderr
            tail = self.get_stderr_tail()
            self._closed = True
            self.close()
            suffix = f" | stderr={tail!r}" if tail else ""
            raise TimeoutError(
                f"Stockfish timed out waiting for UCI output after {eff_timeout:.2f}s{suffix}"
            )
        if line is None or line == "":
            self._closed = True
            rc = self._proc.poll()
            tail = self.get_stderr_tail()
            self.close()
            suffix = f" | stderr={tail!r}" if tail else ""
            raise RuntimeError(
                f"Stockfish process terminated unexpectedly (exit code {rc}){suffix}"
            )
        return line.strip()

    def _handshake(self) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        self._send("uci")
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                self._closed = True
                self.close()
                raise TimeoutError(f"Stockfish UCI handshake exceeded {self.startup_timeout_s:.1f}s")
            line = self._readline(timeout_s=rem)
            if line.startswith("id name "):
                self.id_name = line[len("id name ") :].strip()
            elif line.startswith("option name "):
                rest = line[len("option name ") :]
                name = rest.split(" type ", 1)[0].strip()
                self.options[name] = rest
            elif line == "uciok":
                break

        self._send(f"setoption name Threads value {self.threads}")
        self._send(f"setoption name Hash value {self.hash_mb}")
        self._set_skill(20)
        self._set_multipv(1)
        rem = max(0.5, deadline - time.monotonic())
        self.isready(timeout_s=rem)

    def isready(self, timeout_s: Optional[float] = None) -> None:
        eff_timeout = self.command_timeout_s if timeout_s is None else max(0.1, float(timeout_s))
        deadline = time.monotonic() + eff_timeout
        with self._lock:
            self._send("isready")
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    self._closed = True
                    self.close()
                    raise TimeoutError(f"Stockfish isready exceeded {eff_timeout:.1f}s")
                if self._readline(timeout_s=rem) == "readyok":
                    return

    def new_game(self) -> None:
        """Reset engine transposition table between independent games."""
        with self._lock:
            self._send("ucinewgame")
            self.isready()

    def _set_multipv(self, multipv: int) -> None:
        mpv = max(1, int(multipv))
        if self._current_multipv != mpv:
            self._send(f"setoption name MultiPV value {mpv}")
            self._current_multipv = mpv

    def _set_skill(self, skill_level: int) -> None:
        lvl = max(0, min(20, int(skill_level)))
        if self._current_skill != lvl:
            self._send(f"setoption name Skill Level value {lvl}")
            self._current_skill = lvl

    def _build_go_command(
        self,
        nodes: Optional[int] = None,
        depth: Optional[int] = None,
        movetime_ms: Optional[int] = None,
        searchmoves: Optional[Sequence[str]] = None,
    ) -> str:
        parts = ["go"]
        if depth is not None:
            parts.extend(["depth", str(max(1, int(depth)))])
        if nodes is not None:
            parts.extend(["nodes", str(max(1, int(nodes)))])
        if movetime_ms is not None:
            parts.extend(["movetime", str(max(1, int(movetime_ms)))])
        if len(parts) == 1:
            parts.extend(["nodes", str(PC_TRAIN_ROOT_NODES)])
        if searchmoves:
            parts.append("searchmoves")
            parts.extend(searchmoves)
        return " ".join(parts)

    def analyze_multipv(
        self,
        board: chess.Board,
        multipv: int = K_MULTIPV,
        nodes: Any = _UNSET,
        depth: Optional[int] = None,
        movetime_ms: Optional[int] = None,
        searchmoves: Optional[Sequence[str]] = None,
        populate_flags: bool = True,
    ) -> list[CandidateMove]:
        """Run full-strength (Skill Level 20) MultiPV analysis from side-to-move POV."""
        if not board.is_valid():
            raise ValueError(f"Invalid chess position (board.is_valid() is False): {board.fen()}")
        if board.is_game_over():
            return []

        legal_ucis = {m.uci() for m in board.legal_moves}
        if not legal_ucis:
            return []

        filtered_searchmoves: Optional[list[str]] = None
        if searchmoves is not None:
            filtered_searchmoves = [u for u in searchmoves if u in legal_ucis]
            if not filtered_searchmoves:
                return []
            effective_multipv = min(int(multipv), len(filtered_searchmoves))
        else:
            effective_multipv = min(int(multipv), len(legal_ucis))

        # Private _UNSET sentinel preserves explicit integer `nodes` caps alongside depth/movetime_ms (T-004).
        if nodes is _UNSET:
            eff_nodes: Optional[int] = (
                PC_TRAIN_ROOT_NODES if (depth is None and movetime_ms is None) else None
            )
        else:
            eff_nodes = nodes

        cmd_timeout = self.command_timeout_s
        if movetime_ms is not None:
            cmd_timeout = max(cmd_timeout, (max(1, int(movetime_ms)) / 1000.0) + 5.0)
        deadline = time.monotonic() + cmd_timeout

        with self._lock:
            self._set_skill(20)
            self._set_multipv(effective_multipv)
            self._send(_board_position_command(board))
            self._send(
                self._build_go_command(
                    nodes=eff_nodes,
                    depth=depth,
                    movetime_ms=movetime_ms,
                    searchmoves=filtered_searchmoves,
                )
            )

            exact_by_depth: dict[int, dict[int, dict[str, object]]] = {}
            latest_exact_by_rank: dict[int, dict[str, object]] = {}
            latest_any_by_rank: dict[int, dict[str, object]] = {}
            latest_exact_by_uci: dict[str, dict[str, object]] = {}
            latest_any_by_uci: dict[str, dict[str, object]] = {}
            bestmove_uci = ""
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    self._closed = True
                    self.close()
                    raise TimeoutError(
                        f"Stockfish analyze_multipv exceeded {cmd_timeout:.1f}s command timeout"
                    )
                line = self._readline(timeout_s=rem)
                if line.startswith("info "):
                    parsed = _parse_info_line(line)
                    if parsed is not None:
                        rank = int(parsed["multipv"])
                        if 1 <= rank <= effective_multipv:
                            d = int(parsed["depth"])
                            pv_list = parsed["pv"]
                            first_uci = str(pv_list[0]) if pv_list else ""
                            latest_any_by_rank[rank] = parsed
                            if first_uci:
                                latest_any_by_uci[first_uci] = parsed
                            if parsed.get("bound") is None:
                                exact_by_depth.setdefault(d, {})[rank] = parsed
                                prev_exact = latest_exact_by_rank.get(rank)
                                if prev_exact is None or d >= int(prev_exact["depth"]):
                                    latest_exact_by_rank[rank] = parsed
                                if first_uci:
                                    prev_u = latest_exact_by_uci.get(first_uci)
                                    if prev_u is None or d >= int(prev_u["depth"]):
                                        latest_exact_by_uci[first_uci] = parsed
                elif line.startswith("bestmove "):
                    parts = line.split()
                    if len(parts) >= 2:
                        bestmove_uci = parts[1]
                    break

        candidates: list[CandidateMove] = []
        if effective_multipv == 1:
            # Lock multipv=1 strictly to bestmove_uci when legal (T-001)
            chosen_info: Optional[dict[str, object]] = None
            if bestmove_uci in legal_ucis:
                chosen_info = (
                    latest_exact_by_uci.get(bestmove_uci)
                    or latest_any_by_uci.get(bestmove_uci)
                )
                if chosen_info is not None:
                    pv = list(chosen_info["pv"])  # type: ignore[arg-type]
                    candidates.append(
                        CandidateMove(
                            uci=bestmove_uci,
                            multipv_rank=1,
                            score_cp=int(chosen_info["score_cp"]),  # type: ignore[arg-type]
                            mate_in=chosen_info["mate_in"],  # type: ignore[arg-type]
                            depth=int(chosen_info["depth"]),  # type: ignore[arg-type]
                            nodes=int(chosen_info["nodes"]),  # type: ignore[arg-type]
                            pv=pv,
                        )
                    )
                else:
                    candidates.append(
                        CandidateMove(
                            uci=bestmove_uci,
                            multipv_rank=1,
                            score_cp=0,
                            pv=[bestmove_uci],
                        )
                    )
            else:
                info = latest_exact_by_rank.get(1) or latest_any_by_rank.get(1)
                if info is not None:
                    pv = list(info["pv"])  # type: ignore[arg-type]
                    if pv and pv[0] in legal_ucis:
                        candidates.append(
                            CandidateMove(
                                uci=pv[0],
                                multipv_rank=1,
                                score_cp=int(info["score_cp"]),  # type: ignore[arg-type]
                                mate_in=info["mate_in"],  # type: ignore[arg-type]
                                depth=int(info["depth"]),  # type: ignore[arg-type]
                                nodes=int(info["nodes"]),  # type: ignore[arg-type]
                                pv=pv,
                            )
                        )
        else:
            # Prefer highest complete exact depth with all `effective_multipv` unique legal moves (T-001)
            selected_map: Optional[dict[int, dict[str, object]]] = None
            for d in sorted(exact_by_depth.keys(), reverse=True):
                depth_ranks = exact_by_depth[d]
                if len(depth_ranks) == effective_multipv:
                    ucis = [
                        str(depth_ranks[r]["pv"][0])  # type: ignore[index]
                        for r in range(1, effective_multipv + 1)
                        if r in depth_ranks and depth_ranks[r]["pv"]
                    ]
                    if (
                        len(ucis) == effective_multipv
                        and len(set(ucis)) == effective_multipv
                        and all(u in legal_ucis for u in ucis)
                    ):
                        selected_map = depth_ranks
                        break

            seen_ucis: set[str] = set()
            if selected_map is not None:
                for rank in range(1, effective_multipv + 1):
                    info = selected_map[rank]
                    pv = list(info["pv"])  # type: ignore[arg-type]
                    uci = pv[0]
                    seen_ucis.add(uci)
                    candidates.append(
                        CandidateMove(
                            uci=uci,
                            multipv_rank=rank,
                            score_cp=int(info["score_cp"]),  # type: ignore[arg-type]
                            mate_in=info["mate_in"],  # type: ignore[arg-type]
                            depth=int(info["depth"]),  # type: ignore[arg-type]
                            nodes=int(info["nodes"]),  # type: ignore[arg-type]
                            pv=pv,
                        )
                    )
            else:
                # Fallback when no single depth finished all ranks: latest exact per rank, then bound
                merged_ranks: dict[int, dict[str, object]] = dict(latest_any_by_rank)
                merged_ranks.update(latest_exact_by_rank)
                for rank in sorted(merged_ranks.keys()):
                    info = merged_ranks[rank]
                    pv = list(info["pv"])  # type: ignore[arg-type]
                    uci = pv[0]
                    if uci not in legal_ucis or uci in seen_ucis:
                        continue
                    seen_ucis.add(uci)
                    candidates.append(
                        CandidateMove(
                            uci=uci,
                            multipv_rank=rank,
                            score_cp=int(info["score_cp"]),  # type: ignore[arg-type]
                            mate_in=info["mate_in"],  # type: ignore[arg-type]
                            depth=int(info["depth"]),  # type: ignore[arg-type]
                            nodes=int(info["nodes"]),  # type: ignore[arg-type]
                            pv=pv,
                        )
                    )
                if len(candidates) < effective_multipv:
                    extra_pool = [
                        info
                        for u, info in latest_exact_by_uci.items()
                        if u in legal_ucis and u not in seen_ucis
                    ]
                    extra_pool.sort(
                        key=lambda inf: (-int(inf["depth"]), -int(inf["score_cp"]))  # type: ignore[arg-type]
                    )
                    for info in extra_pool:
                        if len(candidates) >= effective_multipv:
                            break
                        pv = list(info["pv"])  # type: ignore[arg-type]
                        uci = pv[0]
                        if uci in seen_ucis:
                            continue
                        seen_ucis.add(uci)
                        candidates.append(
                            CandidateMove(
                                uci=uci,
                                multipv_rank=len(candidates) + 1,
                                score_cp=int(info["score_cp"]),  # type: ignore[arg-type]
                                mate_in=info["mate_in"],  # type: ignore[arg-type]
                                depth=int(info["depth"]),  # type: ignore[arg-type]
                                nodes=int(info["nodes"]),  # type: ignore[arg-type]
                                pv=pv,
                            )
                        )

        # Fallback if a 1-ply forced move emitted no info line before bestmove
        if not candidates and bestmove_uci in legal_ucis:
            candidates.append(
                CandidateMove(
                    uci=bestmove_uci,
                    multipv_rank=1,
                    score_cp=0,
                    pv=[bestmove_uci],
                )
            )

        candidates.sort(key=lambda c: (-c.score_cp, c.multipv_rank))
        best_cp = candidates[0].score_cp if candidates else 0

        scratch = board.copy(stack=True) if populate_flags else None
        for idx, cand in enumerate(candidates, start=1):
            cand.multipv_rank = idx
            cand.delta_self_eff = effective_cp_loss(best_cp, cand.score_cp)
            if scratch is not None:
                _populate_move_flags(scratch, cand)
        return candidates

    def play_with_skill(
        self,
        board: chess.Board,
        skill_level: int,
        movetime_ms: Optional[int] = None,
        nodes: Optional[int] = None,
        depth: Optional[int] = None,
    ) -> tuple[str, int]:
        """Select a legal move using Stockfish UCI ``Skill Level`` (0..20)."""
        if not (0 <= int(skill_level) <= 20):
            raise ValueError(f"skill_level must be in [0, 20], got {skill_level}")
        if not board.is_valid():
            raise ValueError(f"Invalid chess position (board.is_valid() is False): {board.fen()}")
        if board.is_game_over():
            raise ValueError("Cannot call play_with_skill on a finished board")

        if movetime_ms is None and nodes is None and depth is None:
            nodes = 12000

        cmd_timeout = self.command_timeout_s
        if movetime_ms is not None:
            cmd_timeout = max(cmd_timeout, (max(1, int(movetime_ms)) / 1000.0) + 5.0)
        deadline = time.monotonic() + cmd_timeout

        with self._lock:
            self._set_skill(int(skill_level))
            self._set_multipv(1)
            self._send(_board_position_command(board))
            self._send(
                self._build_go_command(
                    nodes=nodes,
                    depth=depth,
                    movetime_ms=movetime_ms,
                )
            )

            last_exact_cp: Optional[int] = None
            last_score_cp = 0
            bestmove_uci = ""
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    self._closed = True
                    self.close()
                    raise TimeoutError(
                        f"Stockfish play_with_skill exceeded {cmd_timeout:.1f}s command timeout"
                    )
                line = self._readline(timeout_s=rem)
                if line.startswith("info "):
                    parsed = _parse_info_line(line)
                    if parsed is not None:
                        last_score_cp = int(parsed["score_cp"])  # type: ignore[arg-type]
                        if parsed.get("bound") is None:
                            last_exact_cp = last_score_cp
                elif line.startswith("bestmove "):
                    parts = line.split()
                    if len(parts) >= 2:
                        bestmove_uci = parts[1]
                    break

        move = chess.Move.from_uci(bestmove_uci)
        if move not in board.legal_moves:
            raise RuntimeError(f"Stockfish returned illegal move {bestmove_uci} for FEN {board.fen()}")
        return bestmove_uci, (last_exact_cp if last_exact_cp is not None else last_score_cp)

    def evaluate_poisoned_candy(
        self,
        board: chess.Board,
        candidates: list[CandidateMove],
        belief_probs: Sequence[float] = UNIFORM_PRIOR,
        delta_max_cp: float = 50.0,
        max_candidates: int = PC_MAX_CANDIDATES,
        child_multipv: int = PC_TRAIN_CHILD_MULTIPV,
        child_nodes: int = PC_TRAIN_CHILD_NODES,
        bait_top_g: int = PC_TRAIN_BAIT_TOP_G,
        bait_nodes: int = PC_TRAIN_BAIT_NODES,
        deadline_ms: Optional[float] = None,
    ) -> list[CandidateMove]:
        """Fast 2-stage node-budgeted Poisoned-Candy evaluator reusing engine TT (Section 2).

        Stage 1 pre-ranks safe non-PV1 candidates by ``psi_static`` and caps evaluated moves at
        ``M <= max_candidates``. Stage 2 runs Call A (MultiPV=3) + Call B (batched
        ``searchmoves`` for top-2 static-greedy replies) per selected candidate on the same engine,
        respecting an optional shared wall-clock ``deadline_ms`` budget (T-005).
        """
        if not candidates:
            return candidates

        t_start = time.perf_counter()
        deadline_s: Optional[float] = (
            max(0.01, float(deadline_ms) / 1000.0) if deadline_ms is not None else None
        )

        best_cp = candidates[0].score_cp
        scratch = board.copy(stack=True)

        # Reset PC fields on all candidates first
        for c in candidates:
            c.delta_self_eff = effective_cp_loss(best_cp, c.score_cp)
            c.expected_blunder = 0.0
            c.poisoned_candy = 0.0
            c.refutation_narrowness = 0.0
            c.max_greedy_prob = 0.0
            c.best_reply_prob = 0.0
            c.has_bait = False

        safe_others = [c for c in candidates[1:] if c.safe_mask]
        if not safe_others and len(candidates) == 1:
            return candidates

        # Stage 1: PV1 + top-(M-1) safe candidates by psi_static
        scored_others = sorted(
            safe_others,
            key=lambda c: _static_bait_score(scratch, c, best_cp),
            reverse=True,
        )
        selected: list[CandidateMove] = [candidates[0]] + scored_others[: max(0, max_candidates - 1)]

        belief = [float(p) for p in belief_probs]
        eta_mix = sum(b * eta for b, eta in zip(belief, PC_ETA_SELF_BY_TIER))

        # Stage 2: Shared-TT 2-call child evaluation per selected candidate
        for cand_idx, cand in enumerate(selected):
            call_a_mt: Optional[int] = None
            if deadline_s is not None:
                rem_s = deadline_s - (time.perf_counter() - t_start)
                if rem_s <= 0.015:
                    break
                rem_cands = max(1, len(selected) - cand_idx)
                call_a_mt = max(20, int((rem_s / rem_cands) * 600.0))

            agent_move = chess.Move.from_uci(cand.uci)
            agent_was_capture = scratch.is_capture(agent_move)
            agent_to_sq = agent_move.to_square

            scratch.push(agent_move)
            try:
                if scratch.is_game_over():
                    continue

                # Call A: Refutation Core (MultiPV=3, child_nodes)
                core_replies = self.analyze_multipv(
                    scratch,
                    multipv=child_multipv,
                    nodes=child_nodes,
                    movetime_ms=call_a_mt,
                    populate_flags=False,
                )
                core_ucis = {r.uci for r in core_replies}

                # Select top-G static-greedy replies NOT in MultiPV_3
                greedy_scored: list[tuple[float, chess.Move]] = []
                for opp_move in scratch.legal_moves:
                    u = opp_move.uci()
                    if u in core_ucis:
                        continue
                    pt = phi_tempt(scratch, opp_move, agent_to_sq, agent_was_capture)
                    greedy_scored.append((pt, opp_move))
                greedy_scored.sort(key=lambda pair: pair[0], reverse=True)
                bait_ucis = [m.uci() for _, m in greedy_scored[:bait_top_g]]

                # Call B: Single batched UCI searchmoves query for top-G greedy replies
                bait_replies: list[CandidateMove] = []
                if bait_ucis:
                    run_call_b = True
                    call_b_mt: Optional[int] = None
                    if deadline_s is not None:
                        rem_b_s = deadline_s - (time.perf_counter() - t_start)
                        if rem_b_s <= 0.015:
                            run_call_b = False
                        else:
                            call_b_mt = max(15, int(rem_b_s * 400.0))
                    if run_call_b:
                        bait_replies = self.analyze_multipv(
                            scratch,
                            multipv=len(bait_ucis),
                            nodes=bait_nodes,
                            movetime_ms=call_b_mt,
                            searchmoves=bait_ucis,
                            populate_flags=False,
                        )

                # Augmented reply set O_i = MultiPV_3 U {g1, g2}
                all_replies_map: dict[str, CandidateMove] = {}
                for r in core_replies:
                    all_replies_map[r.uci] = r
                for r in bait_replies:
                    all_replies_map.setdefault(r.uci, r)
                replies = list(all_replies_map.values())
                if not replies:
                    continue

                # Opponent best reply maximizes opponent POV score_cp (minimizes agent eval -score_cp)
                replies.sort(key=lambda r: -r.score_cp)
                best_opp_cp = replies[0].score_cp

                reply_deltas: list[float] = []
                reply_phis: list[float] = []
                reply_cap_vals: list[float] = []
                for r in replies:
                    om = chess.Move.from_uci(r.uci)
                    d_opp = effective_cp_loss(best_opp_cp, r.score_cp)
                    phi = phi_tempt(scratch, om, agent_to_sq, agent_was_capture)
                    cap_val = _captured_piece_value(scratch, om) if scratch.is_capture(om) else 0.0
                    reply_deltas.append(d_opp)
                    reply_phis.append(phi)
                    reply_cap_vals.append(cap_val)

                # Refutation narrowness nu(s'_i)
                delta_second = reply_deltas[1] if len(reply_deltas) >= 2 else 0.0
                nu = _sigmoid((delta_second - 80.0) / 40.0) * (1.0 - _sigmoid(reply_phis[0] - 1.0))

                # Quantal Response P_hum(o | s'_i, k) across all 4 tiers
                eb = 0.0
                agg_probs = [0.0] * len(replies)
                for k in range(4):
                    lam = PC_LAMBDA_BY_TIER[k]
                    beta = PC_BETA_TEMPT_BY_TIER[k]
                    logits = [-lam * d + beta * p for d, p in zip(reply_deltas, reply_phis)]
                    max_l = max(logits)
                    exps = [math.exp(l - max_l) for l in logits]
                    z = sum(exps) or 1.0
                    tier_probs = [e / z for e in exps]
                    bk = belief[k]
                    for j, prob in enumerate(tier_probs):
                        agg_probs[j] += bk * prob
                        eb += bk * prob * reply_deltas[j]

                pc_score = eb * (1.0 + PC_NARROW_WEIGHT * nu) - eta_mix * cand.delta_self_eff

                greedy_probs = [
                    agg_probs[j]
                    for j, r in enumerate(replies)
                    if r.uci in bait_ucis or reply_cap_vals[j] >= PC_BAIT_MIN_CAP_VAL
                ]
                has_bait = (cand.delta_self_eff <= delta_max_cp) and any(
                    reply_cap_vals[j] >= PC_BAIT_MIN_CAP_VAL
                    and reply_deltas[j] >= PC_BAIT_MIN_OPP_BLUNDER_CP
                    for j in range(len(replies))
                )

                cand.expected_blunder = eb
                cand.poisoned_candy = pc_score
                cand.refutation_narrowness = nu
                cand.best_reply_prob = agg_probs[0]
                cand.max_greedy_prob = max(greedy_probs) if greedy_probs else 0.0
                cand.has_bait = has_bait
            finally:
                scratch.pop()

        return candidates

    def close(self) -> None:
        """Idempotently terminate the Stockfish subprocess without deadlocking on search lock."""
        with self._close_lock:
            proc = self._proc
            if self._closed and (proc is None or proc.poll() is not None):
                return
            self._closed = True
            self._stdout_queue.put(None)
            if proc is None:
                return
            try:
                if proc.poll() is None:
                    if proc.stdin is not None:
                        try:
                            proc.stdin.write("stop\nquit\n")
                            proc.stdin.flush()
                        except Exception:
                            pass
                        try:
                            proc.stdin.close()
                        except Exception:
                            pass
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=0.8)
                        except subprocess.TimeoutExpired:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                            try:
                                proc.wait(timeout=0.7)
                            except Exception:
                                pass
            finally:
                self._stdout_queue.put(None)
                cur = threading.current_thread()
                for thr in (getattr(self, "_stdout_thread", None), getattr(self, "_stderr_thread", None)):
                    if thr is not None and thr is not cur and thr.is_alive():
                        thr.join(timeout=0.2)
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass

    def __enter__(self) -> "StockfishEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def create_worker_engine(
    path: Optional[str | Path] = None,
    threads: int = 1,
    hash_mb: int = 32,
) -> StockfishEngine:
    """Top-level picklable factory for Windows multiprocessing spawn workers."""
    return StockfishEngine(path=path, threads=threads, hash_mb=hash_mb)


class StockfishPool:
    """Thread-pooled collection of dedicated persistent Stockfish subprocesses.

    Each worker holds its own OS-level Stockfish process (``Threads=1``), delivering
    full multi-core parallelism without ``spawn`` pickling overhead, automatic dead-worker
    respawn, bounded acquire timeouts, and parallel shutdown (<=3s).
    """

    def __init__(
        self,
        num_workers: int = 6,
        path: Optional[str | Path] = None,
        threads_per_worker: int = 1,
        hash_mb: int = 32,
        startup_timeout_s: float = 10.0,
        command_timeout_s: float = 15.0,
    ) -> None:
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        self.num_workers = int(num_workers)
        self.path = Path(path) if path is not None else resolve_stockfish_path()
        self._threads_per_worker = max(1, int(threads_per_worker))
        self._hash_mb = max(1, int(hash_mb))
        self._startup_timeout_s = max(0.5, float(startup_timeout_s))
        self._command_timeout_s = max(0.5, float(command_timeout_s))
        self._engines: list[StockfishEngine] = []
        self._available: "queue.Queue[Optional[StockfishEngine]]" = queue.Queue()
        self._executor = ThreadPoolExecutor(
            max_workers=self.num_workers,
            thread_name_prefix="sf-pool",
        )
        self._closed = False
        self._close_lock = threading.Lock()
        self._pool_lock = threading.Lock()

        try:
            for _ in range(self.num_workers):
                eng = self._spawn_engine()
                self._engines.append(eng)
                self._available.put(eng)
        except Exception:
            self.close()
            raise

    def _spawn_engine(self) -> StockfishEngine:
        cfg = StockfishConfig(
            path=self.path,
            threads=self._threads_per_worker,
            hash_mb=self._hash_mb,
            startup_timeout_s=self._startup_timeout_s,
            command_timeout_s=self._command_timeout_s,
        )
        return StockfishEngine(config=cfg)

    def _respawn_dead_engine(self, dead_eng: StockfishEngine) -> Optional[StockfishEngine]:
        """Close a dead engine and attempt 1 clean replacement; shrink pool on failure."""
        dead_pid = dead_eng._last_pid
        rc = dead_eng._proc.poll() if dead_eng._proc is not None else None
        tail = dead_eng.get_stderr_tail()
        try:
            dead_eng.close()
        except Exception:
            pass
        logger.warning(
            "Respawning dead Stockfish worker (pid=%s, rc=%s, stderr=%r)",
            dead_pid,
            rc,
            tail,
        )
        if self._closed:
            with self._pool_lock:
                if dead_eng in self._engines:
                    self._engines.remove(dead_eng)
            return None
        try:
            replacement = self._spawn_engine()
        except Exception as exc:
            logger.error("Failed to respawn Stockfish worker: %s", exc)
            with self._pool_lock:
                if dead_eng in self._engines:
                    self._engines.remove(dead_eng)
            return None

        with self._pool_lock:
            if self._closed:
                replacement.close()
                if dead_eng in self._engines:
                    self._engines.remove(dead_eng)
                return None
            try:
                idx = self._engines.index(dead_eng)
                self._engines[idx] = replacement
            except ValueError:
                self._engines.append(replacement)
        return replacement

    @property
    def worker_pids(self) -> list[int]:
        with self._pool_lock:
            engines = list(self._engines)
        return [e.pid for e in engines if e.is_alive and e.pid is not None]

    @contextmanager
    def acquire(self, timeout: float = 12.0) -> Iterator[StockfishEngine]:
        """Borrow a live StockfishEngine with bounded timeout and automatic dead-worker respawn."""
        if self._closed:
            raise RuntimeError("StockfishPool is closed")
        eff_timeout = max(0.01, float(timeout))
        try:
            eng = self._available.get(timeout=eff_timeout)
        except queue.Empty:
            raise TimeoutError(
                f"Timed out after {eff_timeout:.2f}s waiting for an available Stockfish worker"
            )
        if eng is None or self._closed:
            if eng is not None:
                eng.close()
            raise RuntimeError("StockfishPool is closed")

        if not eng.is_alive:
            replacement = self._respawn_dead_engine(eng)
            if replacement is None:
                raise RuntimeError("Stockfish worker died and could not be respawned")
            eng = replacement

        try:
            yield eng
        finally:
            if self._closed:
                eng.close()
            elif not eng.is_alive:
                replacement = self._respawn_dead_engine(eng)
                if replacement is not None and not self._closed:
                    self._available.put(replacement)
                elif replacement is not None:
                    replacement.close()
            else:
                self._available.put(eng)

    def submit(self, fn: Callable[..., R], *args: object, **kwargs: object) -> Future[R]:
        """Run ``fn(engine, *args, **kwargs)`` asynchronously on a pooled Stockfish worker."""
        if self._closed:
            raise RuntimeError("StockfishPool is closed")

        def _wrapped() -> R:
            with self.acquire() as engine:
                return fn(engine, *args, **kwargs)

        return self._executor.submit(_wrapped)

    def map_tasks(self, fn: Callable[[StockfishEngine, T], R], items: Iterable[T]) -> list[R]:
        """Execute ``fn(engine, item)`` across the pool preserving input order."""
        futures = [self.submit(fn, item) for item in items]
        return [f.result() for f in futures]

    def map_analyze(
        self,
        boards: Sequence[chess.Board],
        multipv: int = K_MULTIPV,
        nodes: Any = _UNSET,
        depth: Optional[int] = None,
        movetime_ms: Optional[int] = None,
    ) -> list[list[CandidateMove]]:
        """Analyze a batch of boards in parallel across pooled Stockfish subprocesses."""
        return self.map_tasks(
            lambda eng, b: eng.analyze_multipv(
                b,
                multipv=multipv,
                nodes=nodes,
                depth=depth,
                movetime_ms=movetime_ms,
            ),
            boards,
        )

    def map_play_with_skill(
        self,
        tasks: Sequence[tuple[chess.Board, int]],
        movetime_ms: Optional[int] = None,
        nodes: Optional[int] = 12000,
        depth: Optional[int] = None,
    ) -> list[tuple[str, int]]:
        """Run ``play_with_skill`` across ``(board, skill_level)`` pairs in parallel."""
        return self.map_tasks(
            lambda eng, item: eng.play_with_skill(
                item[0],
                item[1],
                movetime_ms=movetime_ms,
                nodes=nodes,
                depth=depth,
            ),
            tasks,
        )

    def close(self) -> None:
        """Concurrently terminate all pooled Stockfish subprocesses (<=3s) and shut down threads."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True

        # Wake any threads blocked inside acquire()
        for _ in range(max(self.num_workers, 8)):
            try:
                self._available.put_nowait(None)
            except Exception:
                break

        with self._pool_lock:
            engines = list(self._engines)
            self._engines.clear()

        # Close all Stockfish subprocesses in parallel so active searches unblock & reap <=3s
        close_threads: list[threading.Thread] = []
        for idx, eng in enumerate(engines):
            thr = threading.Thread(
                target=eng.close,
                name=f"sf-close-{idx}",
                daemon=True,
            )
            thr.start()
            close_threads.append(thr)

        deadline = time.monotonic() + 2.8
        for thr in close_threads:
            rem = max(0.05, deadline - time.monotonic())
            thr.join(timeout=rem)

        self._executor.shutdown(wait=True)

    def __enter__(self) -> "StockfishPool":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
