"""Parallel chess arena runner, exact RL_PSYCH_MATH v2.0 reward engine, and PGN exporter.

Implements:
- Exact Section 4 composite reward (WIN +100, LOSS -120, HARD-CODED -1000 Draw-From-Winning
  and -1200 Loss-From-Winning cliffs, Ng-Harada-Russell terminal-zeroed shaping, causally gated
  trap bonus <=20, capped drama <=8, safe BM bonus <=8, and continuous conversion tax).
- Thread-pooled parallel self-play / evaluation runner via ``StockfishPool``.
- Legal ``chess.pgn.Game`` export with custom forensic headers.
"""

from __future__ import annotations

import io
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import chess
import chess.pgn

import src.config as _cfg
from src.config import (
    BM_MAX_HALFMOVE,
    BM_MAX_MATE_MOVES,
    BM_MAX_PLIES_SINCE_700,
    BM_MAX_SHARK_PROB,
    BM_MIN_EVAL_CP,
    BM_MIN_Q_CP,
    BM_REWARD_CHECKMATE_MOTIF,
    BM_REWARD_EP_OR_UNDERPROMO,
    BM_REWARD_SAC_MATE,
    CONVERSION_TAX_CRUSHING,
    CONVERSION_TAX_CRUSHING_GRACE_PLIES,
    CONVERSION_TAX_WINNING,
    DRAW_FROM_WINNING_PENALTY,
    DRAW_NON_SHARK_PENALTY,
    DRAW_SHARK_BONUS,
    DRAMA_MAX_EVAL_CP,
    DRAMA_MAX_SELF_LOSS_CP,
    DRAMA_MIN_Q_CP,
    EPISODE_BM_CAP,
    EPISODE_DRAMA_CAP,
    EPISODE_TRAP_CAP,
    GAMMA_RL,
    LOSS_FROM_WINNING_PENALTY,
    LOSS_NORMAL_PENALTY,
    POTENTIAL_SCALE,
    QUICK_COLLAPSE_BONUS,
    QUICK_COLLAPSE_MAX_PLY,
    SELF_LOSS_COEF_HIGH,
    SELF_LOSS_COEF_LOW,
    SELF_LOSS_HIGH_EVAL_CP,
    STEP_TRAP_CAP,
    TRAP_MIN_NU,
    TRAP_MIN_OPP_BLUNDER_CP,
    TRAP_MIN_PC,
    WIN_REWARD,
    WINNING_PEAK_CP,
    WINNING_PEAK_INSTANT_CP,
    is_mate_cp,
    win_prob,
)
from src.human_sim import HumanSimOpponent
from src.types import (
    AgentDecision,
    BanterEvent,
    CandidateMove,
    ClockTelemetry,
    EpisodeResult,
    Transition,
)
from src.uci_pool import StockfishEngine, StockfishPool


def potential_phi(eval_cp: float) -> float:
    """Ng-Harada-Russell potential Phi(s) = 40.0 * (W(V*(s)) - 0.5)."""
    return POTENTIAL_SCALE * (win_prob(eval_cp) - 0.5)


def update_confirmed_peak(
    v_peak_conf: float,
    v_prev: Optional[float],
    v_curr: float,
) -> float:
    """Update 2-ply confirmed winning peak V_peak_conf (Section 4, P1-1)."""
    peak = float(v_peak_conf)
    if v_curr >= WINNING_PEAK_INSTANT_CP:
        peak = max(peak, float(v_curr))
    if v_prev is not None and v_prev >= WINNING_PEAK_CP and v_curr >= WINNING_PEAK_CP:
        peak = max(peak, min(float(v_prev), float(v_curr)))
    return peak


def is_winning_peak_reached(v_peak_conf: float, v_prev: Optional[float]) -> bool:
    """True iff max(V_peak_conf, V_{T-1}) >= +300 cp (Section 4.1)."""
    prev_val = float(v_prev) if v_prev is not None else -math.inf
    return max(float(v_peak_conf), prev_val) >= WINNING_PEAK_CP


def compute_terminal_reward(
    outcome: str,
    v_peak_conf: float,
    v_prev: Optional[float],
    final_ply: int,
    final_belief: Sequence[float],
) -> tuple[float, bool, bool]:
    """Compute exact Section 4.1 terminal reward and throw flags.

    Returns:
        ``(terminal_reward, draw_from_winning, loss_from_winning)``
    """
    winning_peak = is_winning_peak_reached(v_peak_conf, v_prev)
    b0 = float(final_belief[0]) if len(final_belief) > 0 else 0.25
    b1 = float(final_belief[1]) if len(final_belief) > 1 else 0.25
    b3 = float(final_belief[3]) if len(final_belief) > 3 else 0.25

    if outcome == "win":
        bonus = (
            QUICK_COLLAPSE_BONUS
            if (final_ply <= QUICK_COLLAPSE_MAX_PLY and (b0 + b1) >= 0.50)
            else 0.0
        )
        return WIN_REWARD + bonus, False, False

    if outcome == "loss":
        if winning_peak:
            return LOSS_FROM_WINNING_PENALTY, False, True
        return LOSS_NORMAL_PENALTY, False, False

    if outcome == "draw":
        if winning_peak:
            return DRAW_FROM_WINNING_PENALTY, True, False
        if b3 >= 0.50:
            return DRAW_SHARK_BONUS, False, False
        return DRAW_NON_SHARK_PENALTY, False, False

    raise ValueError(f"Invalid outcome '{outcome}'. Expected 'win', 'draw', or 'loss'.")


def _is_bm_eligible(
    board_after: chess.Board,
    v_best_cp: float,
    q_chosen_cp: float,
    mate_in_chosen: Optional[int],
    ply: int,
    ply_first_700: Optional[int],
    shark_prob: float,
) -> bool:
    """Check all 5 Safe BM Gate conditions G_BM(s_t, a_t) == 1 (Section 4.2.5)."""
    if v_best_cp < BM_MIN_EVAL_CP:
        return False
    mate_ok = mate_in_chosen is not None and 1 <= mate_in_chosen <= BM_MAX_MATE_MOVES
    if q_chosen_cp < BM_MIN_Q_CP and not mate_ok:
        return False
    if (
        board_after.is_stalemate()
        or board_after.is_insufficient_material()
        or board_after.is_repetition(2)
        or board_after.can_claim_threefold_repetition()
        or board_after.halfmove_clock >= BM_MAX_HALFMOVE
    ):
        return False
    if ply_first_700 is not None and (ply - ply_first_700) > BM_MAX_PLIES_SINCE_700:
        return False
    if shark_prob >= BM_MAX_SHARK_PROB:
        return False
    return True


def _is_smothered_mate(board_after: chess.Board, move: chess.Move) -> bool:
    """Detect knight checkmate where the losing king is boxed in on all 8 adjacent squares."""
    if not board_after.is_checkmate():
        return False
    moved_piece = board_after.piece_at(move.to_square)
    if moved_piece is None or moved_piece.piece_type != chess.KNIGHT:
        return False
    opp_king_sq = board_after.king(board_after.turn)
    if opp_king_sq is None:
        return False
    kf = chess.square_file(opp_king_sq)
    kr = chess.square_rank(opp_king_sq)
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if df == 0 and dr == 0:
                continue
            nf, nr = kf + df, kr + dr
            if 0 <= nf < 8 and 0 <= nr < 8:
                sq = chess.square(nf, nr)
                occ = board_after.piece_at(sq)
                if occ is None or occ.color != board_after.turn:
                    return False
    return True


@dataclass
class StepRewardTracker:
    """Stateful per-episode tracker computing exact Section 4 step & terminal rewards."""

    v_peak_conf: float = -math.inf
    v_prev: Optional[float] = None
    max_agent_eval_cp: float = -math.inf
    s_trap: float = 0.0
    s_drama: float = 0.0
    s_bm: float = 0.0
    ply_first_700: Optional[int] = None
    prev_mate_in: Optional[int] = None

    def compute_step(
        self,
        *,
        v_t: float,
        v_next: float,
        q_chosen: float,
        delta_self_eff: float,
        delta_max_cp: float,
        delta_opp_eff: float,
        cand: Optional[CandidateMove],
        board_before: Optional[chess.Board],
        board_after: Optional[chess.Board],
        move: Optional[chess.Move],
        ply: int,
        clock_tell: str,
        shark_prob: float,
        done: bool,
        outcome: Optional[str] = None,
        final_belief: Sequence[float] = (0.25, 0.25, 0.25, 0.25),
        sound_sac: bool = False,
    ) -> tuple[float, dict[str, float]]:
        """Compute exact Section 4 composite step reward ``R_t`` and component breakdown."""
        self.v_peak_conf = update_confirmed_peak(self.v_peak_conf, self.v_prev, v_t)
        self.max_agent_eval_cp = max(self.max_agent_eval_cp, float(v_t))
        if v_t >= BM_MIN_EVAL_CP and self.ply_first_700 is None:
            self.ply_first_700 = ply

        # 1. Potential-based win progress (terminal-zeroed via 1 - done)
        phi_curr = potential_phi(v_t)
        phi_next = 0.0 if done else potential_phi(v_next)
        r_win = (0.0 if done else GAMMA_RL * phi_next) - phi_curr

        # 2. Causally gated trap & blunder induction reward (capped <= 20.0 / ep)
        has_bait = bool(cand.has_bait) if cand is not None else False
        pc_score = float(cand.poisoned_candy) if cand is not None else 0.0
        nu_score = float(cand.refutation_narrowness) if cand is not None else 0.0
        trap_gate = (delta_self_eff <= delta_max_cp) and (
            has_bait or pc_score >= TRAP_MIN_PC or nu_score >= TRAP_MIN_NU
        )
        raw_trap = 0.0
        if trap_gate and delta_opp_eff > TRAP_MIN_OPP_BLUNDER_CP:
            trap_slope = float(getattr(_cfg, "TRAP_REWARD_SLOPE", 0.10))
            raw_trap = min(
                STEP_TRAP_CAP,
                trap_slope * max(0.0, delta_opp_eff - TRAP_MIN_OPP_BLUNDER_CP) * (1.0 + 0.5 * float(has_bait)),
            )
        r_trap = min(raw_trap, max(0.0, EPISODE_TRAP_CAP - self.s_trap))
        self.s_trap += r_trap

        # 3. Capped eval-drama & tension term (capped <= 8.0 / ep)
        raw_drama = 0.0
        if (
            delta_self_eff <= DRAMA_MAX_SELF_LOSS_CP
            and q_chosen >= DRAMA_MIN_Q_CP
            and v_t < DRAMA_MAX_EVAL_CP
        ):
            raw_drama = (
                1.0 * nu_score
                + 0.6 * float(clock_tell == "long_tank")
                + 0.8 * float(sound_sac)
            )
        r_drama = min(raw_drama, max(0.0, EPISODE_DRAMA_CAP - self.s_drama))
        self.s_drama += r_drama

        # 4. Safe endgame BM bonus (capped <= 8.0 / ep)
        raw_bm = 0.0
        g_bm = False
        mate_chosen = cand.mate_in if cand is not None else None
        if board_before is not None and board_after is not None and move is not None:
            g_bm = _is_bm_eligible(
                board_after=board_after,
                v_best_cp=v_t,
                q_chosen_cp=q_chosen,
                mate_in_chosen=mate_chosen,
                ply=ply,
                ply_first_700=self.ply_first_700,
                shark_prob=shark_prob,
            )
            if g_bm:
                is_ep = board_before.is_en_passant(move)
                is_underpromo_n = move.promotion == chess.KNIGHT
                is_checkmate = board_after.is_checkmate()
                is_smothered = _is_smothered_mate(board_after, move)
                moved_piece = board_before.piece_at(move.from_square)
                is_rq_sac = (
                    moved_piece is not None
                    and moved_piece.piece_type in (chess.ROOK, chess.QUEEN)
                    and mate_chosen is not None
                    and 1 <= mate_chosen <= BM_MAX_MATE_MOVES
                )
                if is_checkmate and (is_underpromo_n or is_ep or is_smothered):
                    raw_bm = BM_REWARD_CHECKMATE_MOTIF
                elif is_ep or is_underpromo_n:
                    raw_bm = BM_REWARD_EP_OR_UNDERPROMO
                elif is_rq_sac:
                    raw_bm = BM_REWARD_SAC_MATE
        r_bm = min(raw_bm, max(0.0, EPISODE_BM_CAP - self.s_bm))
        self.s_bm += r_bm

        # 5. Asymmetric self-loss penalty with Safe-BM waiver (P1-2)
        if g_bm and r_bm > 0.0:
            r_self_loss = 0.0
        else:
            coef = SELF_LOSS_COEF_HIGH if v_t >= SELF_LOSS_HIGH_EVAL_CP else SELF_LOSS_COEF_LOW
            r_self_loss = coef * max(0.0, float(delta_self_eff))

        # 6. Continuous winning conversion / stalling tax (P0-2)
        mate_progress = False
        if mate_chosen is not None and mate_chosen > 0:
            if self.prev_mate_in is None or mate_chosen < self.prev_mate_in:
                mate_progress = True
            self.prev_mate_in = mate_chosen
        elif is_mate_cp(v_next) and v_next > v_t:
            mate_progress = True

        r_stall = 0.0
        if not mate_progress:
            if WINNING_PEAK_CP <= v_t < BM_MIN_EVAL_CP:
                r_stall += CONVERSION_TAX_WINNING
            elif (
                v_t >= BM_MIN_EVAL_CP
                and self.ply_first_700 is not None
                and (ply - self.ply_first_700) > CONVERSION_TAX_CRUSHING_GRACE_PLIES
            ):
                r_stall += CONVERSION_TAX_CRUSHING

        # 7. Terminal cliff reward
        r_term = 0.0
        if done and outcome is not None:
            r_term, _, _ = compute_terminal_reward(
                outcome=outcome,
                v_peak_conf=self.v_peak_conf,
                v_prev=self.v_prev,
                final_ply=ply,
                final_belief=final_belief,
            )

        total = r_term + r_win + r_trap + r_drama + r_bm - r_self_loss - r_stall
        self.v_prev = float(v_t)
        return total, {
            "term": r_term,
            "win": r_win,
            "trap": r_trap,
            "drama": r_drama,
            "bm": r_bm,
            "self_loss": r_self_loss,
            "stall": r_stall,
        }


def build_pgn_string(
    board: chess.Board,
    headers: dict[str, str],
) -> str:
    """Export a legal ``chess.pgn.Game`` string from ``board.move_stack``."""
    game = chess.pgn.Game()
    for k, v in headers.items():
        game.headers[k] = str(v)

    node = game
    replay = board.root()
    for move in board.move_stack:
        if move not in replay.legal_moves:
            raise chess.IllegalMoveError(f"Illegal move {move.uci()} during PGN export")
        replay.push(move)
        node = node.add_variation(move)

    buf = io.StringIO()
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    buf.write(game.accept(exporter))
    return buf.getvalue()


@dataclass
class ArenaGameSpec:
    """Specification for a single arena game."""

    episode_id: str
    agent_color: chess.Color
    opponent_kind: str  # "human_sim" | "stockfish_skill"
    opponent_tier: str  # "Beginner" | "Intermediate" | "Club" | "Shark"
    opponent_skill: int = 20
    seed: int = 0
    base_time_sec: float = 300.0
    increment_sec: float = 0.0
    max_plies: int = 360
    timed: bool = True
    agent_mode: str = "ragebait"
    deterministic: bool = False
    use_poisoned_candy: bool = True
    opponent_nodes: int = 12000
    opening_uci: tuple[str, ...] = ()
    extra_headers: dict[str, str] = field(default_factory=dict)


def _board_outcome_for_agent(
    board: chess.Board,
    agent_color: chess.Color,
    agent_clock: float,
    opp_clock: float,
) -> tuple[str, str]:
    """Determine ``(outcome, termination)`` from the agent's perspective."""
    if agent_clock <= 0.0:
        return "loss", "Time forfeit"
    if opp_clock <= 0.0:
        return "win", "Opponent time forfeit"
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return "draw", "Max plies reached"
    term = outcome.termination.name.replace("_", " ").title()
    if outcome.winner is None:
        return "draw", term
    return ("win" if outcome.winner == agent_color else "loss"), term


def play_single_arena_game(
    engine: StockfishEngine,
    spec: ArenaGameSpec,
    agent_factory: Callable[[StockfishEngine], Any],
    collect_transitions: bool = True,
) -> EpisodeResult:
    """Play one complete legal chess game and return ``EpisodeResult`` with forensic metrics."""
    t0 = time.perf_counter()
    engine.new_game()
    rng = random.Random(spec.seed)
    board = chess.Board()

    agent = agent_factory(engine)
    agent.reset_game()

    human_opp: Optional[HumanSimOpponent] = None
    if spec.opponent_kind == "human_sim":
        human_opp = HumanSimOpponent(tier=spec.opponent_tier, engine=engine, rng=rng)

    tracker = StepRewardTracker()
    transitions: list[Transition] = []
    banter_events: list[BanterEvent] = []

    agent_clock = float(spec.base_time_sec)
    opp_clock = float(spec.base_time_sec)
    last_agent_move: Optional[chess.Move] = None
    last_agent_was_cap = False
    last_opp_cpl = 0.0
    last_clock_tell = "any"
    last_shark_prob = 0.25

    blunder_induced_count = 0
    trap_success_count = 0
    serious_mode_triggered = False
    illegal_moves = 0
    move10_predicted_tier: Optional[str] = None
    opp_full_moves = 0
    episode_total_reward: float = 0.0
    terminal_step_recorded: bool = False

    if spec.opening_uci:
        for uci_str in spec.opening_uci:
            mv = chess.Move.from_uci(uci_str)
            if mv not in board.legal_moves:
                raise chess.IllegalMoveError(f"Illegal opening move {uci_str} in {spec.episode_id}")
            if board.turn != spec.agent_color:
                board_before_open = board.copy(stack=True)
                agent.observe_opponent_move(
                    board_before_open,
                    mv,
                    move_time_sec=None,
                    base_time_sec=spec.base_time_sec,
                    increment_sec=spec.increment_sec,
                    precomputed_opp_eval=None,
                )
                opp_full_moves += 1
            else:
                last_agent_was_cap = board.is_capture(mv)
                last_agent_move = mv
            board.push(mv)

    def _effective_max_plies() -> int:
        if (
            spec.max_plies >= 200
            and tracker.v_prev is not None
            and tracker.v_prev >= WINNING_PEAK_CP
            and board.halfmove_clock < 96
        ):
            return spec.max_plies + 80
        return spec.max_plies

    # Pending agent step waiting for opponent reply to compute exact R_t
    pending: Optional[dict[str, Any]] = None

    while not board.is_game_over(claim_draw=True) and board.ply() < _effective_max_plies():
        if agent_clock <= 0.0 or opp_clock <= 0.0:
            break

        if board.turn == spec.agent_color:
            clock_arg = (
                ClockTelemetry(
                    agent_rem_s=agent_clock,
                    opp_rem_s=opp_clock,
                    base_time_s=spec.base_time_sec,
                    inc_s=spec.increment_sec,
                    clock_enabled=True,
                )
                if spec.timed
                else None
            )
            decision: AgentDecision = agent.select_move(
                board,
                clock=clock_arg,
                deterministic=spec.deterministic,
            )
            if decision.serious_mode:
                serious_mode_triggered = True
            if decision.banter is not None:
                banter_events.append(decision.banter)

            move = chess.Move.from_uci(decision.move_uci)
            if move not in board.legal_moves:
                illegal_moves += 1
                move = next(iter(board.legal_moves))

            if spec.timed:
                agent_clock = max(0.0, agent_clock - max(0.05, decision.compute_ms / 1000.0) + spec.increment_sec)

            chosen_cand: Optional[CandidateMove] = None
            if 0 <= decision.chosen_index < len(decision.candidates):
                chosen_cand = decision.candidates[decision.chosen_index]

            # Finalize previous pending step if opponent had no turn (e.g., first move) — not possible here,
            # pending is always finalized right after opponent's reply or at terminal.
            board_before = board.copy(stack=True)
            last_agent_was_cap = board.is_capture(move)
            last_agent_move = move
            board.push(move)

            # Extract features/masks if attached to agent or decision
            feats = getattr(decision, "features", None)
            vmask = getattr(decision, "valid_mask", None)
            smask = getattr(decision, "safe_mask", None)
            if feats is None and hasattr(agent, "last_features"):
                feats = agent.last_features
                vmask = agent.last_valid_mask
                smask = agent.last_safe_mask

            if hasattr(agent, "profiler") and hasattr(agent.profiler, "state"):
                last_shark_prob = float(agent.profiler.state.shark_prob)

            pending = {
                "v_t": float(decision.best_eval_cp),
                "q_chosen": float(decision.chosen_eval_cp),
                "delta_self_eff": float(chosen_cand.delta_self_eff) if chosen_cand else 0.0,
                "delta_max_cp": float(decision.delta_max_cp),
                "cand": chosen_cand,
                "board_before": board_before,
                "board_after": board.copy(stack=True),
                "move": move,
                "ply": board.ply(),
                "decision": decision,
                "features": feats,
                "valid_mask": vmask,
                "safe_mask": smask,
                "shark_prob": last_shark_prob,
            }
        else:
            board_before_opp = board.copy(stack=True)
            if human_opp is not None:
                opp_move, opp_cpl, opp_dt, opp_info = human_opp.select_move(
                    board,
                    last_agent_move=last_agent_move,
                    last_agent_was_capture=last_agent_was_cap,
                    base_time_sec=spec.base_time_sec,
                    increment_sec=spec.increment_sec,
                    rem_time_sec=opp_clock,
                )
                best_eval_cp = float(opp_info["best_eval_cp"])
                chosen_eval_cp = float(opp_info["chosen_eval_cp"])
                precomp_eval = {
                    "best_eval_cp": best_eval_cp,
                    "chosen_eval_cp": chosen_eval_cp,
                    "second_eval_cp": opp_info.get("second_eval_cp"),
                    "fourth_eval_cp": opp_info.get("fourth_eval_cp"),
                    "raw_cpl_cp": float(opp_info.get("raw_cpl_cp", max(0.0, best_eval_cp - chosen_eval_cp))),
                    "cpl_eff": opp_cpl,
                    "gamma_t": opp_info["gamma_t"],
                }
            else:
                opp_uci, opp_score = engine.play_with_skill(
                    board,
                    skill_level=spec.opponent_skill,
                    nodes=spec.opponent_nodes,
                )
                opp_move = chess.Move.from_uci(opp_uci)
                opp_cpl = 0.0
                opp_dt = 0.05
                precomp_eval = None

            if spec.timed:
                opp_clock = max(0.0, opp_clock - opp_dt + spec.increment_sec)

            obs = agent.observe_opponent_move(
                board_before_opp,
                opp_move,
                move_time_sec=(opp_dt if spec.timed else None),
                base_time_sec=spec.base_time_sec,
                increment_sec=spec.increment_sec,
                precomputed_opp_eval=precomp_eval,
            )
            opp_full_moves += 1
            if isinstance(obs, dict):
                last_opp_cpl = float(obs.get("cpl_eff", opp_cpl))
                last_clock_tell = str(obs.get("clock_tell", "any"))
            else:
                prof_delta = getattr(obs, "last_delta_eff", None)
                if prof_delta is None and hasattr(agent, "profiler"):
                    prof_delta = getattr(agent.profiler, "last_delta_eff", None)
                last_opp_cpl = float(prof_delta) if (human_opp is None and prof_delta is not None) else float(opp_cpl)
                tell_attr = getattr(obs, "last_clock_tell", None)
                if tell_attr is None and hasattr(agent, "last_clock_telemetry"):
                    tell_attr = getattr(agent.last_clock_telemetry, "clock_tell", "any")
                last_clock_tell = str(tell_attr or "any")

            if hasattr(agent, "profiler") and hasattr(agent.profiler, "state"):
                bstate = agent.profiler.state
                last_shark_prob = float(bstate.shark_prob)
                if opp_full_moves == 10:
                    move10_predicted_tier = bstate.map_tier

            if last_opp_cpl >= 150.0:
                blunder_induced_count += 1
            if pending is not None and pending["cand"] is not None:
                if (pending["cand"].has_bait or pending["cand"].poisoned_candy >= 25.0) and last_opp_cpl >= 100.0:
                    trap_success_count += 1

            board.push(opp_move)

            # Finalize pending agent transition now that s_{t+1} is reached (if game not over)
            if (
                pending is not None
                and not board.is_game_over(claim_draw=True)
                and board.ply() < _effective_max_plies()
                and opp_clock > 0.0
                and agent_clock > 0.0
            ):
                # Estimate v_next from opponent eval (negated from opp POV to agent POV)
                v_next_est = pending["v_t"]
                if precomp_eval is not None:
                    v_next_est = -float(precomp_eval["chosen_eval_cp"])
                step_r, breakdown = tracker.compute_step(
                    v_t=pending["v_t"],
                    v_next=v_next_est,
                    q_chosen=pending["q_chosen"],
                    delta_self_eff=pending["delta_self_eff"],
                    delta_max_cp=pending["delta_max_cp"],
                    delta_opp_eff=last_opp_cpl,
                    cand=pending["cand"],
                    board_before=pending["board_before"],
                    board_after=pending["board_after"],
                    move=pending["move"],
                    ply=pending["ply"],
                    clock_tell=last_clock_tell,
                    shark_prob=pending["shark_prob"],
                    done=False,
                )
                episode_total_reward += float(step_r)
                if collect_transitions and pending["features"] is not None:
                    dec = pending["decision"]
                    transitions.append(
                        Transition(
                            features=pending["features"],
                            valid_mask=pending["valid_mask"],
                            safe_mask=pending["safe_mask"],
                            action_idx=dec.chosen_index,
                            log_prob=dec.log_prob,
                            value_symlog=dec.value_symlog,
                            reward=step_r,
                            done=False,
                            free_choice=dec.free_choice,
                            reward_breakdown=breakdown,
                            ply=pending["ply"],
                            move_uci=dec.move_uci,
                        )
                    )
                pending = None

    outcome, termination = _board_outcome_for_agent(board, spec.agent_color, agent_clock, opp_clock)
    final_belief = (
        list(agent.profiler.state.probs)
        if hasattr(agent, "profiler") and hasattr(agent.profiler, "state")
        else [0.25, 0.25, 0.25, 0.25]
    )

    if pending is not None:
        step_r, breakdown = tracker.compute_step(
            v_t=pending["v_t"],
            v_next=0.0,
            q_chosen=pending["q_chosen"],
            delta_self_eff=pending["delta_self_eff"],
            delta_max_cp=pending["delta_max_cp"],
            delta_opp_eff=last_opp_cpl,
            cand=pending["cand"],
            board_before=pending["board_before"],
            board_after=pending["board_after"],
            move=pending["move"],
            ply=pending["ply"],
            clock_tell=last_clock_tell,
            shark_prob=pending["shark_prob"],
            done=True,
            outcome=outcome,
            final_belief=final_belief,
        )
        episode_total_reward += float(step_r)
        terminal_step_recorded = True
        if collect_transitions and pending["features"] is not None:
            dec = pending["decision"]
            transitions.append(
                Transition(
                    features=pending["features"],
                    valid_mask=pending["valid_mask"],
                    safe_mask=pending["safe_mask"],
                    action_idx=dec.chosen_index,
                    log_prob=dec.log_prob,
                    value_symlog=dec.value_symlog,
                    reward=step_r,
                    done=True,
                    free_choice=dec.free_choice,
                    reward_breakdown=breakdown,
                    ply=pending["ply"],
                    move_uci=dec.move_uci,
                )
            )

    term_r, draw_from_win, loss_from_win = compute_terminal_reward(
        outcome=outcome,
        v_peak_conf=tracker.v_peak_conf,
        v_prev=tracker.v_prev,
        final_ply=board.ply(),
        final_belief=final_belief,
    )
    if not terminal_step_recorded:
        episode_total_reward += float(term_r)
        if transitions and not transitions[-1].done:
            transitions[-1].done = True
            transitions[-1].reward += term_r

    total_reward = episode_total_reward
    max_eval = tracker.max_agent_eval_cp if tracker.max_agent_eval_cp > -1e9 else 0.0
    thrown_win = (max_eval >= WINNING_PEAK_INSTANT_CP and outcome != "win") or draw_from_win or loss_from_win

    result_str = (
        "1-0"
        if (outcome == "win" and spec.agent_color == chess.WHITE)
        or (outcome == "loss" and spec.agent_color == chess.BLACK)
        else (
            "0-1"
            if (outcome == "win" and spec.agent_color == chess.BLACK)
            or (outcome == "loss" and spec.agent_color == chess.WHITE)
            else "1/2-1/2"
        )
    )
    white_name = "RageBaitAgent" if spec.agent_color == chess.WHITE else f"{spec.opponent_kind}:{spec.opponent_tier}"
    black_name = f"{spec.opponent_kind}:{spec.opponent_tier}" if spec.agent_color == chess.WHITE else "RageBaitAgent"
    headers = {
        "Event": "RageBaitChessRL Arena",
        "Site": "Local",
        "White": white_name,
        "Black": black_name,
        "Result": result_str,
        "Termination": termination,
        "MaxAgentEvalCp": f"{max_eval:.1f}",
        "ThrownWin": str(thrown_win),
        "SeriousMode": str(serious_mode_triggered),
        "BlundersInduced": str(blunder_induced_count),
        "TrapsSprung": str(trap_success_count),
        "IllegalMoves": str(illegal_moves),
    }
    headers.update(spec.extra_headers)
    pgn = build_pgn_string(board, headers)

    return EpisodeResult(
        episode_id=spec.episode_id,
        opponent_tier=spec.opponent_tier,
        opponent_skill=spec.opponent_skill,
        agent_color="white" if spec.agent_color == chess.WHITE else "black",
        outcome=outcome,
        termination=termination,
        plies=board.ply(),
        total_reward=total_reward,
        terminal_reward=term_r,
        trap_reward=tracker.s_trap,
        drama_reward=tracker.s_drama,
        bm_reward=tracker.s_bm,
        confirmed_peak_cp=max_eval,
        draw_from_winning=draw_from_win,
        loss_from_winning=loss_from_win,
        final_belief=final_belief,
        move10_predicted_tier=move10_predicted_tier,
        pgn=pgn,
        transitions=transitions,
        banter_events=banter_events,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def run_arena_games(
    specs: Sequence[ArenaGameSpec],
    agent_factory: Callable[[StockfishEngine], Any],
    workers: int = 6,
    collect_transitions: bool = True,
) -> list[EpisodeResult]:
    """Run a batch of arena games in parallel using ``StockfishPool``."""
    if not specs:
        return []
    eff_workers = max(1, min(int(workers), len(specs)))
    with StockfishPool(num_workers=eff_workers) as pool:
        return pool.map_tasks(
            lambda eng, sp: play_single_arena_game(
                eng,
                sp,
                agent_factory=agent_factory,
                collect_transitions=collect_transitions,
            ),
            specs,
        )
