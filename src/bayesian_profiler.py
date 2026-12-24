"""Live 4-tier Bayesian Opponent Profiler with P0-3 Clock Gate & P1-3 Dual-Trigger CUSUM.

Implements ``research/RL_PSYCH_MATH.md`` v2.0 Sections 1.1–1.3 and 5.1 Shark hysteresis.
"""

from __future__ import annotations

import math
import statistics
from typing import Optional, Sequence

import chess

from src.config import (
    ACTIVE_PROBES,
    BAYES_EVAL_INFO_MIN,
    BELIEF_FLOOR_EPS,
    BELIEF_FLOOR_SUM,
    BOOK_EXIT_CENSOR_MOVE,
    BOOK_EXIT_MIN_LLR,
    BOOK_EXIT_MU,
    BOOK_EXIT_SIGMA,
    BOOK_EXIT_WEIGHT,
    CLOCK_CAD_CLIP,
    CLOCK_CADENCE_MOVE,
    CLOCK_MIN_MEDIAN_S,
    CLOCK_MIN_STD_S,
    CLOCK_MU_CAD,
    CLOCK_MU_MID,
    CLOCK_MU_OPEN,
    CLOCK_OPENING_MAX_MOVE,
    CLOCK_SIGMA_CAD,
    CLOCK_SIGMA_POOLED,
    CLOCK_STD_MIN_MOVES,
    CLOCK_WEIGHT_HUMAN,
    CLOCK_WIN_MAX,
    CLOCK_WIN_MIN,
    CP_MIX_BETA,
    CP_MIX_KAPPA,
    CP_MIX_PI_BASE,
    CUSUM_NONTRIVIAL_WEIGHT_MIN,
    CUSUM_POS_MAX_CP,
    CUSUM_POS_MEAN_CP,
    CUSUM_POS_WINDOW,
    CUSUM_SHARK_RESET,
    CUSUM_TAC_COUNT_MIN,
    CUSUM_TAC_GAMMA_MIN,
    CUSUM_TAC_MEAN_CP,
    CUSUM_TAC_MOVE_CP,
    CUSUM_TAC_WINDOW,
    GAMMA_BASE,
    GAMMA_MAX,
    GAMMA_MIN,
    HMM_DRIFT_ETA,
    HMM_DRIFT_PI,
    NONTRIVIAL_RECAPTURE_WEIGHT,
    OPENING_PRIOR_BLACK_VS_D4,
    OPENING_PRIOR_BLACK_VS_E4,
    OPENING_PRIOR_WHITE,
    PIECE_VALUES,
    PROBE_REFUTE_MAX_CP,
    PROBE_RESPONSE_LIKELIHOOD,
    PROBE_SIDELINE_MAX_CP,
    SHARK_LOCK_ENTER,
    SHARK_LOCK_ENTER_IMMEDIATE,
    SHARK_LOCK_ENTER_STREAK,
    SHARK_LOCK_EXIT,
    SHARK_LOCK_EXIT_STREAK,
    effective_cp_loss,
    win_prob,
)
from src.types import BayesianState

_LOG_SQRT_2PI: float = 0.5 * math.log(2.0 * math.pi)
_CUSUM_BUFFER_MAX: int = 24


def _log_normal(x: float, mu: float, sigma: float) -> float:
    z = (x - mu) / sigma
    return -_LOG_SQRT_2PI - math.log(sigma) - 0.5 * z * z


def _captured_value(board: chess.Board, move: chess.Move) -> float:
    if board.is_en_passant(move):
        return 1.0
    piece = board.piece_at(move.to_square)
    return PIECE_VALUES.get(piece.piece_type, 0.0) if piece is not None else 0.0


def _moved_value(board: chess.Board, move: chess.Move) -> float:
    piece = board.piece_at(move.from_square)
    return PIECE_VALUES.get(piece.piece_type, 0.0) if piece is not None else 0.0


def _is_trivial_recapture(board_before: chess.Board, move: chess.Move) -> bool:
    """True iff move recaptures on the last move's destination square with SEE >= 0."""
    if not board_before.move_stack:
        return False
    prev_move = board_before.peek()
    if not board_before.is_capture(move) or move.to_square != prev_move.to_square:
        return False

    cap_val = _captured_value(board_before, move)
    moved_val = _moved_value(board_before, move)
    if cap_val >= moved_val:
        return True

    mover = board_before.turn
    scratch = board_before.copy(stack=False)
    scratch.push(move)
    opp_attackers = scratch.attackers(not mover, move.to_square)
    if not opp_attackers:
        return True
    min_opp_att = min(
        PIECE_VALUES.get(scratch.piece_type_at(sq) or 6, 9.0)
        for sq in opp_attackers
    )
    return (cap_val - moved_val + min_opp_att) >= 0.0


def _detect_white_move_one(board_before: chess.Board) -> Optional[str]:
    """Identify White's Move 1 UCI from move stack or FEN pawn placement."""
    if board_before.move_stack:
        return board_before.move_stack[0].uci()
    if (
        board_before.piece_at(chess.E4) == chess.Piece(chess.PAWN, chess.WHITE)
        and board_before.piece_at(chess.E2) is None
    ):
        return "e2e4"
    if (
        board_before.piece_at(chess.D4) == chess.Piece(chess.PAWN, chess.WHITE)
        and board_before.piece_at(chess.D2) is None
    ):
        return "d2d4"
    return None


def _match_active_probe_likelihood(
    board_before: chess.Board,
    opp_uci: str,
    delta_eff: float,
) -> Optional[tuple[float, float, float, float]]:
    """Return 4-tier probe likelihood if board_before follows one of the 5 active probes."""
    if not board_before.move_stack:
        return None
    history = tuple(m.uci() for m in board_before.move_stack)
    for spec in ACTIVE_PROBES.values():
        prefix = tuple(spec["prefix"])  # type: ignore[arg-type]
        probe_move = str(spec["move"])
        if history == prefix + (probe_move,):
            refutations = tuple(spec["refutations"])  # type: ignore[arg-type]
            if opp_uci in refutations and delta_eff <= PROBE_REFUTE_MAX_CP:
                return PROBE_RESPONSE_LIKELIHOOD["Refute"]
            if delta_eff <= PROBE_SIDELINE_MAX_CP:
                return PROBE_RESPONSE_LIKELIHOOD["Sideline"]
            return PROBE_RESPONSE_LIKELIHOOD["FallIntoTrap"]
    return None


class BayesianOpponentProfiler:
    """Online 4-tier Bayesian opponent belief tracker (Beginner/Intermediate/Club/Shark)."""

    def __init__(self) -> None:
        self._state: BayesianState = BayesianState()
        self._move_times: list[float] = []
        self._open_move_times: list[float] = []
        self._mid_move_times: list[float] = []
        self._clock_z_win: float = -5.0
        self._cadence_ratio: float = 1.0
        self._cadence_recorded: bool = False
        self._blunder_streak: int = 0
        self._last_delta_eff: float = 0.0
        self._prev_delta_eff: float = 0.0
        self._last_gamma: float = GAMMA_BASE
        self._shark_enter_streak: int = 0
        self.reset()

    def reset(self) -> BayesianState:
        """Reset posterior to uniform prior and clear all telemetry/CUSUM buffers."""
        self._state = BayesianState()
        self._move_times = []
        self._open_move_times = []
        self._mid_move_times = []
        self._clock_z_win = -5.0
        self._cadence_ratio = 1.0
        self._cadence_recorded = False
        self._blunder_streak = 0
        self._last_delta_eff = 0.0
        self._prev_delta_eff = 0.0
        self._last_gamma = GAMMA_BASE
        self._shark_enter_streak = 0
        return self._state

    @property
    def state(self) -> BayesianState:
        return self._state

    @property
    def move_times(self) -> list[float]:
        return list(self._move_times)

    @property
    def blunder_streak(self) -> int:
        return self._blunder_streak

    @property
    def last_z_win(self) -> float:
        return self._clock_z_win

    @property
    def cadence_ratio(self) -> float:
        return self._cadence_ratio

    @property
    def last_delta_eff(self) -> float:
        return float(self._last_delta_eff)

    @property
    def prev_delta_eff(self) -> float:
        return self._prev_delta_eff

    @property
    def last_gamma(self) -> float:
        return self._last_gamma

    def update(
        self,
        board_before: chess.Board,
        opp_move: chess.Move | str,
        opp_cpl_cp: float,
        opp_best_cp: float,
        opp_second_cp: Optional[float] = None,
        move_time_sec: Optional[float] = None,
        base_time_sec: float = 300.0,
        increment_sec: float = 0.0,
        in_book: bool = False,
        agent_left_book_first: bool = False,
        probe_likelihood: Optional[Sequence[float]] = None,
        opp_fourth_cp: Optional[float] = None,
    ) -> BayesianState:
        """Apply one exact v2.0 P0-3 / P1-3 Bayesian posterior update for an opponent move."""
        move = chess.Move.from_uci(opp_move) if isinstance(opp_move, str) else opp_move
        opp_uci = move.uci()

        self._state.move_count += 1
        t = self._state.move_count
        if agent_left_book_first:
            self._state.agent_left_book_first = True

        # 1. Win-probability-linearized CPL Delta_eff in [0, 1086.342]
        raw_cpl = float(opp_cpl_cp) if math.isfinite(opp_cpl_cp) else 0.0
        raw_cpl = max(0.0, raw_cpl)
        best_cp = float(opp_best_cp) if math.isfinite(opp_best_cp) else 0.0
        delta_eff = effective_cp_loss(best_cp, best_cp - raw_cpl)

        # 2. Tactical complexity gamma_t in [0.5, 2.5]
        if opp_second_cp is None or not math.isfinite(opp_second_cp):
            gamma_t = GAMMA_BASE
        else:
            gap12 = max(0.0, best_cp - float(opp_second_cp))
            if opp_fourth_cp is not None and math.isfinite(opp_fourth_cp):
                gap14 = max(0.0, best_cp - float(opp_fourth_cp))
            else:
                gap14 = gap12
            gamma_t = max(GAMMA_MIN, min(GAMMA_MAX, (gap12 / 120.0) + 0.5 * (gap14 / 250.0)))

        # 3. Active probe / Move-1 opening term log P_open & mutual-exclusion weight omega_pos
        eff_probe: Optional[Sequence[float]] = probe_likelihood
        if eff_probe is None:
            eff_probe = _match_active_probe_likelihood(board_before, opp_uci, delta_eff)

        is_probe_reply = (
            eff_probe is not None
            and len(eff_probe) == 4
            and all(
                isinstance(p, (int, float)) and math.isfinite(float(p)) and float(p) >= 0.0
                for p in eff_probe
            )
            and sum(float(p) for p in eff_probe) > 0.0
        )
        is_move_one_opening = (t == 1) and (board_before.fullmove_number == 1)

        log_p_open = [0.0, 0.0, 0.0, 0.0]
        if is_probe_reply and eff_probe is not None:
            log_p_open = [math.log(max(1e-6, float(p))) for p in eff_probe]
        elif is_move_one_opening:
            if board_before.turn == chess.WHITE:
                probs_open = OPENING_PRIOR_WHITE.get(opp_uci, OPENING_PRIOR_WHITE["other"])
                log_p_open = [math.log(p) for p in probs_open]
            else:
                white_m1 = _detect_white_move_one(board_before)
                if white_m1 == "e2e4":
                    probs_open = OPENING_PRIOR_BLACK_VS_E4.get(
                        opp_uci, OPENING_PRIOR_BLACK_VS_E4["other"]
                    )
                    log_p_open = [math.log(p) for p in probs_open]
                elif white_m1 == "d2d4":
                    probs_open = OPENING_PRIOR_BLACK_VS_D4.get(
                        opp_uci, OPENING_PRIOR_BLACK_VS_D4["other"]
                    )
                    log_p_open = [math.log(p) for p in probs_open]

        num_legal = board_before.legal_moves.count()
        is_trivial_recap = _is_trivial_recapture(board_before, move)
        is_forced_or_recapture = (num_legal <= 1) or is_trivial_recap
        if num_legal <= 1 or is_probe_reply:
            omega_pos = 0.0
        elif is_trivial_recap:
            omega_pos = NONTRIVIAL_RECAPTURE_WEIGHT
        elif in_book:
            omega_pos = 0.25
        else:
            omega_pos = 1.0

        # Jacobian Fisher-information garbage-time gate with T-019 overrides (CQ-07):
        #  - Normal dead-lost blunders (eval_info < 0.50, delta_eff < 80, raw_cpl > 8) stay gated out.
        #  - Override 1: Winning blunder / missed mate (delta_eff >= 80) always updates CPL & shark_exit_streak.
        #  - Override 2: Losing sandbagger precision (best_cp > -950, raw_cpl <= 8, not in_book, not forced, eval_info >= 0.12)
        #                receives scaled omega_pos and CUSUM ingestion.
        w_best = win_prob(best_cp)
        eval_info = 4.0 * w_best * (1.0 - w_best)
        base_garbage_time = (
            (not is_move_one_opening)
            and (not is_probe_reply)
            and (eval_info < BAYES_EVAL_INFO_MIN)
        )
        override_winning_blunder = base_garbage_time and (delta_eff >= 80.0)
        override_losing_precision = (
            base_garbage_time
            and (best_cp > -950.0)
            and (raw_cpl <= 8.0)
            and (not in_book)
            and (not is_forced_or_recapture)
            and (eval_info >= 0.12)
        )
        garbage_time = (
            base_garbage_time
            and (not override_winning_blunder)
            and (not override_losing_precision)
        )
        if garbage_time:
            omega_pos = 0.0
        elif override_winning_blunder:
            omega_pos = max(omega_pos, 0.5)
        elif override_losing_precision:
            omega_pos = min(1.0, eval_info / BAYES_EVAL_INFO_MIN)

        # 4. Capped asymmetric Masters-book exit term ell_book (P0-3, at most once)
        ell_book = [0.0, 0.0, 0.0, 0.0]
        if (
            BOOK_EXIT_WEIGHT > 0.0
            and (not self._state.book_exit_recorded)
            and (not self._state.agent_left_book_first)
        ):
            should_score_book = (
                (not in_book and 1 <= t <= BOOK_EXIT_CENSOR_MOVE)
                or (in_book and t == BOOK_EXIT_CENSOR_MOVE)
            )
            if should_score_book:
                t_exit = float(min(t, BOOK_EXIT_CENSOR_MOVE))
                g_vals = [
                    _log_normal(t_exit, BOOK_EXIT_MU[k], BOOK_EXIT_SIGMA[k])
                    for k in range(4)
                ]
                g_max = max(g_vals)
                ell_book = [
                    BOOK_EXIT_WEIGHT * max(BOOK_EXIT_MIN_LLR, g_vals[k] - g_max)
                    for k in range(4)
                ]
                self._state.book_exit_recorded = True

        # 5. Complexity-conditioned 3-component hyperexponential CPL likelihood (Section 1.2B)
        log_p_cp = [0.0, 0.0, 0.0, 0.0]
        use_cp_term = (not is_move_one_opening) and (omega_pos > 0.0)
        if use_cp_term:
            gamma_excess = max(0.0, gamma_t - GAMMA_BASE)
            for k in range(4):
                pi0_b, pi1_b, pi2_b = CP_MIX_PI_BASE[k]
                b0, b1, b2 = CP_MIX_BETA[k]
                pi0 = pi0_b * math.exp(-CP_MIX_KAPPA[k] * gamma_excess)
                rem = 1.0 - pi0
                denom = pi1_b + pi2_b
                pi1 = rem * (pi1_b / denom)
                pi2 = rem * (pi2_b / denom)
                density = (
                    (pi0 / b0) * math.exp(-delta_eff / b0)
                    + (pi1 / b1) * math.exp(-delta_eff / b1)
                    + (pi2 / b2) * math.exp(-delta_eff / b2)
                )
                log_p_cp[k] = omega_pos * math.log(max(1e-300, density))

        # 6. Tail-safe, clock-gated telemetry likelihood (Section 1.2C, P0-3, T-019, T-024, T-025)
        log_p_clk = [0.0, 0.0, 0.0, 0.0]
        clock_inputs_valid = (
            move_time_sec is not None
            and math.isfinite(move_time_sec)
            and float(move_time_sec) > 0.0
            and float(move_time_sec) <= 3600.0
            and math.isfinite(base_time_sec)
            and 10.0 <= float(base_time_sec) <= 7200.0
            and math.isfinite(increment_sec)
            and 0.0 <= float(increment_sec) <= 300.0
        )
        if clock_inputs_valid and move_time_sec is not None:
            dt = float(move_time_sec)
            self._move_times.append(dt)
            if t <= CLOCK_OPENING_MAX_MOVE:
                self._open_move_times.append(dt)
            else:
                self._mid_move_times.append(dt)

            med_dt = statistics.median(self._move_times)
            low_std = (
                len(self._move_times) >= CLOCK_STD_MIN_MOVES
                and statistics.pstdev(self._move_times) < CLOCK_MIN_STD_S
            )
            clock_active = (med_dt >= CLOCK_MIN_MEDIAN_S) and (not low_std)
            self._state.clock_active = clock_active

            t_eff = max(1.0, float(base_time_sec) + 40.0 * max(0.0, float(increment_sec)))
            z_raw = math.log(max(0.05, dt) / t_eff)
            z_win = max(CLOCK_WIN_MIN, min(CLOCK_WIN_MAX, z_raw))
            self._clock_z_win = z_win

            # Gate log_p_clk OFF whenever omega_pos == 0.0 (T-019)
            if clock_active and omega_pos > 0.0:
                mu_tbl = CLOCK_MU_OPEN if t <= CLOCK_OPENING_MAX_MOVE else CLOCK_MU_MID
                for k in range(4):
                    log_p_clk[k] = CLOCK_WEIGHT_HUMAN * _log_normal(
                        z_win, mu_tbl[k], CLOCK_SIGMA_POOLED
                    )
                if (
                    t >= CLOCK_CADENCE_MOVE
                    and not self._cadence_recorded
                    and self._open_move_times
                    and len(self._mid_move_times) >= 5
                ):
                    open_med = max(0.05, statistics.median(self._open_move_times))
                    mid_med = max(0.05, statistics.median(self._mid_move_times))
                    rho = open_med / mid_med
                    self._cadence_ratio = rho
                    log_rho = max(
                        CLOCK_CAD_CLIP[0],
                        min(CLOCK_CAD_CLIP[1], math.log(max(1e-6, rho))),
                    )
                    for k in range(4):
                        log_p_clk[k] += CLOCK_WEIGHT_HUMAN * _log_normal(
                            log_rho, CLOCK_MU_CAD[k], CLOCK_SIGMA_CAD
                        )
                    self._cadence_recorded = True
        else:
            self._state.clock_active = False

        # 7. HMM Drift Prediction + Log-Space Bayes Update + Anti-Lockout Floor (Section 1.3)
        eta_eff = 0.0 if garbage_time else HMM_DRIFT_ETA
        b_bar = [
            (1.0 - eta_eff) * self._state.probs[k] + eta_eff * HMM_DRIFT_PI[k]
            for k in range(4)
        ]
        ell = [
            math.log(max(1e-12, b_bar[k]))
            + log_p_open[k]
            + ell_book[k]
            + log_p_cp[k]
            + log_p_clk[k]
            for k in range(4)
        ]
        if all(math.isfinite(v) for v in ell):
            max_ell = max(ell)
            exps = [math.exp(v - max_ell) for v in ell]
            z_norm = sum(exps) or 1.0
            b_hat = [e / z_norm for e in exps]
        else:
            b_sum = sum(b_bar) or 1.0
            b_hat = [v / b_sum for v in b_bar]

        probs = [
            (1.0 - BELIEF_FLOOR_SUM) * b_hat[k] + BELIEF_FLOOR_EPS[k]
            for k in range(4)
        ]

        # 8. Dual-Trigger Mid-Game Shark-Reveal CUSUM (P1-3, T-019, T-020)
        cusum_fired_now = False
        cusum_eligible = (
            (not is_move_one_opening)
            and (not in_book)
            and ((omega_pos >= CUSUM_NONTRIVIAL_WEIGHT_MIN) or override_losing_precision)
        )
        if cusum_eligible:
            self._state.nontrivial_deltas.append(delta_eff)
            self._state.nontrivial_gammas.append(gamma_t)
            if len(self._state.nontrivial_deltas) > _CUSUM_BUFFER_MAX:
                self._state.nontrivial_deltas = self._state.nontrivial_deltas[-_CUSUM_BUFFER_MAX:]
                self._state.nontrivial_gammas = self._state.nontrivial_gammas[-_CUSUM_BUFFER_MAX:]

            trigger_a = False
            if len(self._state.nontrivial_deltas) >= CUSUM_TAC_WINDOW:
                w5_d = self._state.nontrivial_deltas[-CUSUM_TAC_WINDOW:]
                w5_g = self._state.nontrivial_gammas[-CUSUM_TAC_WINDOW:]
                mean5 = sum(w5_d) / float(CUSUM_TAC_WINDOW)
                sharp_cnt = sum(
                    1
                    for d_i, g_i in zip(w5_d, w5_g)
                    if g_i >= CUSUM_TAC_GAMMA_MIN and d_i <= CUSUM_TAC_MOVE_CP
                )
                trigger_a = (mean5 <= CUSUM_TAC_MEAN_CP) and (sharp_cnt >= CUSUM_TAC_COUNT_MIN)

            trigger_b = False
            if len(self._state.nontrivial_deltas) >= CUSUM_POS_WINDOW:
                w_pos_d = self._state.nontrivial_deltas[-CUSUM_POS_WINDOW:]
                mean_pos = sum(w_pos_d) / float(CUSUM_POS_WINDOW)
                trigger_b = (mean_pos <= CUSUM_POS_MEAN_CP) and (max(w_pos_d) <= CUSUM_POS_MAX_CP)

            if trigger_a or trigger_b:
                cusum_fired_now = True
                self._state.cusum_triggered = True
                if probs[3] < CUSUM_SHARK_RESET:
                    non_shark = probs[0] + probs[1] + probs[2]
                    if non_shark > 1e-12:
                        scale = (1.0 - CUSUM_SHARK_RESET) / non_shark
                        probs = [
                            probs[0] * scale,
                            probs[1] * scale,
                            probs[2] * scale,
                            CUSUM_SHARK_RESET,
                        ]
                    else:
                        rem_each = (1.0 - CUSUM_SHARK_RESET) / 3.0
                        probs = [rem_each, rem_each, rem_each, CUSUM_SHARK_RESET]

        # Exact normalization safeguard
        total_p = sum(probs)
        if (not math.isfinite(total_p)) or total_p <= 1e-12:
            self._state.probs = [0.25, 0.25, 0.25, 0.25]
        else:
            self._state.probs = [p / total_p for p in probs]

        # 9. Shark Hysteresis (Section 5.1 + CQ-07 T-020: CUSUM or >=0.72 or 2-move confirm >=0.55; never enter on in_book)
        p_shark = self._state.probs[3]
        nontrivial_step = (
            (omega_pos >= CUSUM_NONTRIVIAL_WEIGHT_MIN)
            or override_winning_blunder
            or override_losing_precision
        )
        if not in_book:
            if cusum_fired_now or p_shark >= SHARK_LOCK_ENTER_IMMEDIATE:
                self._state.shark_lock = True
                self._state.shark_exit_streak = 0
                self._shark_enter_streak = 0
            elif p_shark >= SHARK_LOCK_ENTER:
                if nontrivial_step:
                    self._shark_enter_streak += 1
                    if self._shark_enter_streak >= SHARK_LOCK_ENTER_STREAK:
                        self._state.shark_lock = True
                        self._state.shark_exit_streak = 0
                if self._state.shark_lock:
                    self._state.shark_exit_streak = 0
            else:
                self._shark_enter_streak = 0
                if self._state.shark_lock and nontrivial_step:
                    if p_shark < SHARK_LOCK_EXIT:
                        self._state.shark_exit_streak += 1
                        if self._state.shark_exit_streak >= SHARK_LOCK_EXIT_STREAK:
                            self._state.shark_lock = False
                            self._state.shark_exit_streak = 0
                    else:
                        self._state.shark_exit_streak = 0

        # 10. Blunder streak & telemetry cache
        if delta_eff >= 120.0:
            self._blunder_streak += 1
        elif delta_eff < 50.0:
            self._blunder_streak = 0
        self._prev_delta_eff = self._last_delta_eff
        self._last_delta_eff = delta_eff
        self._last_gamma = gamma_t

        return self._state
