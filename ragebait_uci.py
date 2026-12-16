"""Standard UCI CLI Engine wrapper for RageBaitChessRL (Phase 4)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chess  # noqa: E402

from src.config import StockfishConfig, TIERS  # noqa: E402
from src.ragebait_agent import RageBaitAgent  # noqa: E402
from src.types import ClockTelemetry  # noqa: E402
from src.uci_pool import StockfishEngine  # noqa: E402

DEFAULT_WEIGHTS = str(PROJECT_ROOT / "models" / "ragebait_policy_cycle_3.pt")


def _parse_position(tokens: list[str]) -> tuple[str, list[str]]:
    """Parse UCI `position` command into (root_fen, uci_moves)."""
    if len(tokens) < 2:
        return chess.STARTING_FEN, []
    idx = 1
    if tokens[idx] == "startpos":
        root_fen = chess.STARTING_FEN
        idx += 1
    elif tokens[idx] == "fen":
        idx += 1
        fen_parts: list[str] = []
        while idx < len(tokens) and tokens[idx] != "moves":
            fen_parts.append(tokens[idx])
            idx += 1
        root_fen = " ".join(fen_parts) if fen_parts else chess.STARTING_FEN
    else:
        return chess.STARTING_FEN, []

    moves: list[str] = []
    if idx < len(tokens) and tokens[idx] == "moves":
        moves = tokens[idx + 1 :]
    return root_fen, moves


def _parse_go(tokens: list[str]) -> dict[str, Optional[int]]:
    """Parse UCI `go` parameters."""
    params: dict[str, Optional[int]] = {
        "movetime": None,
        "wtime": None,
        "btime": None,
        "winc": None,
        "binc": None,
        "depth": None,
        "nodes": None,
    }
    i = 1
    while i < len(tokens):
        key = tokens[i]
        if key in params and i + 1 < len(tokens):
            try:
                params[key] = int(tokens[i + 1])
            except ValueError:
                pass
            i += 2
        else:
            i += 1
    return params


class RageBaitUCIEngine:
    """Stateful UCI loop managing StockfishEngine and RageBaitAgent."""

    def __init__(
        self,
        weights_path: str = DEFAULT_WEIGHTS,
        mode: str = "ragebait",
    ) -> None:
        self.weights_path = weights_path
        self.mode = mode
        self.engine: Optional[StockfishEngine] = None
        self.agent: Optional[RageBaitAgent] = None

        self.root_fen: str = chess.STARTING_FEN
        self.board: chess.Board = chess.Board()
        self.history_ucis: list[str] = []
        self.observed_plies: int = 0

    def ensure_initialized(self) -> RageBaitAgent:
        if self.engine is None:
            self.engine = StockfishEngine()
        if self.agent is None:
            self.agent = RageBaitAgent(
                engine=self.engine,
                weights_path=self.weights_path,
                mode=self.mode,
                live_mode=True,
            )
        return self.agent

    def close(self) -> None:
        if self.engine is not None:
            try:
                self.engine.close()
            finally:
                self.engine = None
                self.agent = None

    def _emit(self, line: str) -> None:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    def handle_position(self, tokens: list[str]) -> None:
        agent = self.ensure_initialized()
        new_root_fen, new_moves = _parse_position(tokens)

        same_prefix = (
            new_root_fen == self.root_fen
            and len(new_moves) >= len(self.history_ucis)
            and new_moves[: len(self.history_ucis)] == self.history_ucis
        )
        if not same_prefix:
            agent.reset_game()
            self.root_fen = new_root_fen
            self.board = chess.Board(new_root_fen)
            self.history_ucis = []
            self.observed_plies = 0

        # Advance board & observe newly arrived opponent moves.
        # In UCI, the side to move after all moves is the agent; moves at
        # indices where turn != agent_turn (i.e. the last move if new) are opponent moves.
        for uci_str in new_moves[len(self.history_ucis) :]:
            move = chess.Move.from_uci(uci_str)
            if move not in self.board.legal_moves:
                break
            board_before = self.board.copy(stack=True)
            is_last_or_opp = True
            # If we already had moves and this is the move just played by the opponent
            # (or replay of earlier opponent moves), observe every other move matching
            # the opponent's color. Determine opponent color from final turn:
            # final side to move is agent, so opponent is `not final_turn`.
            self.board.push(move)
            self.history_ucis.append(uci_str)
            self.observed_plies += 1
            # Observe if this move was played by the side that is NOT to move at the end
            final_agent_is_white = (chess.Board(new_root_fen).turn == chess.WHITE) ^ (len(new_moves) % 2 == 1)
            mover_was_white = board_before.turn == chess.WHITE
            if mover_was_white != final_agent_is_white and is_last_or_opp:
                agent.observe_opponent_move(board_before, move)

    def handle_go(self, tokens: list[str]) -> None:
        agent = self.ensure_initialized()
        if self.board.is_game_over():
            self._emit("bestmove 0000")
            return

        params = _parse_go(tokens)
        wtime = params["wtime"]
        btime = params["btime"]
        winc = params["winc"] or 0
        binc = params["binc"] or 0
        depth = params["depth"]
        nodes = params["nodes"]
        movetime = params["movetime"]

        clock: Optional[ClockTelemetry] = None
        if wtime is not None or btime is not None:
            is_white = self.board.turn == chess.WHITE
            agent_ms = wtime if is_white else btime
            opp_ms = btime if is_white else wtime
            inc_ms = winc if is_white else binc
            agent_s = max(0.05, (agent_ms or 60000) / 1000.0)
            opp_s = max(0.05, (opp_ms or 60000) / 1000.0)
            clock = ClockTelemetry(
                agent_rem_s=agent_s,
                opp_rem_s=opp_s,
                base_time_s=max(agent_s, opp_s),
                inc_s=inc_ms / 1000.0,
                clock_enabled=True,
                clock_tell=agent.last_clock_tell,
            )
        elif movetime is not None and depth is None and nodes is None:
            # Use movetime via agent_rem_s scaling or fast node budget
            nodes = max(1000, min(24000, movetime * 40))

        decision = agent.select_move(
            self.board,
            clock=clock,
            depth_override=depth,
            nodes_override=nodes,
        )

        probs = agent.belief_state.probs
        belief_str = ",".join(f"{t[0]}:{p:.3f}" for t, p in zip(TIERS, probs))
        banter_txt = decision.banter.text.replace("\n", " ") if decision.banter else ""
        self._emit(
            f"info string belief=[{belief_str}] tier={agent.belief_state.map_tier} "
            f"serious={decision.serious_mode} banter={banter_txt!r}"
        )
        self._emit(f"bestmove {decision.move_uci}")

    def run(self) -> None:
        try:
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                tokens = line.split()
                cmd = tokens[0].lower()

                if cmd == "uci":
                    self._emit("id name RageBaitChessRL-Cycle3")
                    self._emit("id author RageBaitChessRL")
                    self._emit("option name Mode type combo default ragebait var ragebait var serious var pv1")
                    self._emit(f"option name WeightsPath type string default {DEFAULT_WEIGHTS}")
                    self._emit("uciok")
                elif cmd == "isready":
                    self.ensure_initialized()
                    self._emit("readyok")
                elif cmd == "setoption":
                    # setoption name <Name> value <Value>
                    if "name" in tokens and "value" in tokens:
                        n_idx = tokens.index("name") + 1
                        v_idx = tokens.index("value")
                        opt_name = " ".join(tokens[n_idx:v_idx]).strip().lower()
                        opt_val = " ".join(tokens[v_idx + 1 :]).strip()
                        if opt_name == "mode" and opt_val in ("ragebait", "serious", "pv1", "untrained"):
                            self.mode = opt_val
                            if self.agent is not None:
                                self.agent.mode = opt_val
                        elif opt_name == "weightspath" and opt_val:
                            self.weights_path = opt_val
                            if self.agent is not None:
                                self.close()
                                self.ensure_initialized()
                elif cmd == "ucinewgame":
                    if self.agent is not None:
                        self.agent.reset_game()
                    self.root_fen = chess.STARTING_FEN
                    self.board = chess.Board()
                    self.history_ucis = []
                    self.observed_plies = 0
                elif cmd == "position":
                    self.handle_position(tokens)
                elif cmd == "go":
                    self.handle_go(tokens)
                elif cmd == "stop":
                    pass
                elif cmd == "quit":
                    break
        finally:
            self.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="RageBaitChessRL Standard UCI Engine")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Path to policy checkpoint")
    parser.add_argument("--mode", default="ragebait", choices=["ragebait", "serious", "pv1"])
    args = parser.parse_args()

    uci_engine = RageBaitUCIEngine(weights_path=args.weights, mode=args.mode)
    uci_engine.run()


if __name__ == "__main__":
    main()
