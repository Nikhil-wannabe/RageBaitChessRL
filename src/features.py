"""Exact 56-dim candidate & global context feature extractor (D_GLOBAL=32 + D_CAND=24).

Implements ``research/RL_PSYCH_MATH.md`` v2.0 Section 6.1 with guaranteed zero NaN/Inf.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import chess
import numpy as np

from src.config import (
    CLOCK_TELL_INDEX,
    D_GLOBAL,
    D_IN,
    EPISODE_DRAMA_CAP,
    GAMMA_MAX,
    GAMMA_MIN,
    K_MULTIPV,
    MATE_SCORE_BASE,
    PIECE_VALUES,
    compute_delta_max,
    win_prob,
)
from src.types import BayesianState, CandidateMove, ClockTelemetry

_LN4: float = math.log(4.0)
_NONPAWN_TYPES: tuple[int, ...] = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
_ALL_MAT_TYPES: tuple[int, ...] = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


def _safe_tanh(x: float) -> float:
    if not math.isfinite(x):
        return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)
    return math.tanh(x)


def _clip(x: float, lo: float, hi: float) -> float:
    if not math.isfinite(x):
        return lo if x < 0.0 else (hi if x > 0.0 else 0.0)
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _material_stats(board: chess.Board) -> tuple[float, float]:
    """Return (mover_material_delta, total_nonpawn_material) on board."""
    mover = board.turn
    opp = not mover
    my_mat = 0.0
    opp_mat = 0.0
    nonpawn = 0.0
    for pt in _ALL_MAT_TYPES:
        val = PIECE_VALUES[pt]
        n_my = len(board.pieces(pt, mover))
        n_opp = len(board.pieces(pt, opp))
        my_mat += n_my * val
        opp_mat += n_opp * val
        if pt in _NONPAWN_TYPES:
            nonpawn += (n_my + n_opp) * val
    return my_mat - opp_mat, nonpawn


def _estimate_ply(board: chess.Board) -> int:
    if board.move_stack:
        return len(board.move_stack)
    return max(0, 2 * (board.fullmove_number - 1) + (0 if board.turn == chess.WHITE else 1))


def _is_sound_sacrifice(board: chess.Board, cand: CandidateMove, move: chess.Move) -> bool:
    """True iff candidate offers material (undefended/cheaper attacker) while staying sound."""
    if cand.delta_self_eff > 25.0 or cand.score_cp < -30:
        return False
    if cand.has_bait:
        return True
    if cand.moved_piece_value < 3.0:
        return False
    mover = board.turn
    opp = not mover
    scratch = board.copy(stack=False)
    scratch.push(move)
    att = scratch.attackers(opp, move.to_square)
    if not att:
        return False
    defs = scratch.attackers(mover, move.to_square)
    if not defs:
        return (cand.captured_value - cand.moved_piece_value) <= -2.0
    min_att = min(PIECE_VALUES.get(scratch.piece_type_at(sq) or 6, 9.0) for sq in att)
    return (cand.captured_value - cand.moved_piece_value + min_att) <= -1.0


def extract_candidate_features(
    board: chess.Board,
    candidates: Sequence[CandidateMove],
    belief_state: BayesianState,
    clock: Optional[ClockTelemetry] = None,
    v_peak_conf: float = 0.0,
    drama_accumulated: float = 0.0,
    delta_max_cp: Optional[float] = None,
    probe_igs: Optional[Sequence[float]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``(features[8, 56] float32, valid_mask[8] bool)`` matching Section 6.1."""
    features = np.zeros((K_MULTIPV, D_IN), dtype=np.float32)
    valid_mask = np.zeros((K_MULTIPV,), dtype=np.bool_)

    n_cand = min(len(candidates), K_MULTIPV)
    if n_cand == 0:
        return features, valid_mask

    v1 = float(candidates[0].score_cp)
    v2 = float(candidates[1].score_cp) if n_cand >= 2 else v1
    v4 = float(candidates[3].score_cp) if n_cand >= 4 else float(candidates[n_cand - 1].score_cp)

    gap12 = max(0.0, v1 - v2)
    gap14 = max(0.0, v1 - v4)
    gamma_t = _clip((gap12 / 120.0) + 0.5 * (gap14 / 250.0), GAMMA_MIN, GAMMA_MAX)

    delta_mat, nonpawn_mat = _material_stats(board)
    ply = _estimate_ply(board)
    halfmove = float(board.halfmove_clock)
    in_check = 1.0 if board.is_check() else 0.0

    probs = list(belief_state.probs) if len(belief_state.probs) == 4 else [0.25, 0.25, 0.25, 0.25]
    d_max = float(delta_max_cp) if delta_max_cp is not None else compute_delta_max(probs, v1)

    if belief_state.nontrivial_deltas:
        recent5 = belief_state.nontrivial_deltas[-5:]
        mean_delta_5 = sum(recent5) / float(len(recent5))
    else:
        mean_delta_5 = 0.0

    if clock is not None:
        base_t = max(1.0, float(clock.base_time_s))
        opp_rem = max(0.0, float(clock.opp_rem_s))
        agent_rem = max(0.0, float(clock.agent_rem_s))
        z_win = float(clock.z_win)
        cad_ratio = float(clock.cadence_ratio)
        panic = float(clock.panic_score)
        tell_idx = CLOCK_TELL_INDEX.get(clock.clock_tell, CLOCK_TELL_INDEX["any"])
        blunder_streak = float(clock.blunder_streak)
    else:
        base_t = 300.0
        opp_rem = 300.0
        agent_rem = 300.0
        z_win = -5.0
        cad_ratio = 1.0
        panic = 0.0
        tell_idx = CLOCK_TELL_INDEX["any"]
        blunder_streak = 0.0

    # --- Global context x_ctx (indices 0..31, D_GLOBAL=32) ---
    ctx = np.zeros((D_GLOBAL,), dtype=np.float32)
    # 0..11: Board / Eval
    ctx[0] = win_prob(v1)
    ctx[1] = _safe_tanh(v1 / 400.0)
    ctx[2] = _safe_tanh(v_peak_conf / 400.0)
    ctx[3] = _safe_tanh(gap12 / 150.0)
    ctx[4] = _safe_tanh(gap14 / 250.0)
    ctx[5] = gamma_t / 2.5
    ctx[6] = _clip(delta_mat / 15.0, -1.0, 1.0)
    ctx[7] = _clip(nonpawn_mat / 62.0, 0.0, 1.5)
    ctx[8] = _clip(ply / 120.0, 0.0, 1.0)
    ctx[9] = _clip(halfmove / 100.0, 0.0, 1.5)
    ctx[10] = in_check
    ctx[11] = _clip(d_max / 100.0, 0.0, 2.0)

    # 12..19: Bayesian Belief
    ctx[12] = _clip(probs[0], 0.0, 1.0)
    ctx[13] = _clip(probs[1], 0.0, 1.0)
    ctx[14] = _clip(probs[2], 0.0, 1.0)
    ctx[15] = _clip(probs[3], 0.0, 1.0)
    ctx[16] = _clip(belief_state.entropy / _LN4, 0.0, 1.0)
    ctx[17] = _clip((belief_state.expected_elo - 600.0) / 1700.0, 0.0, 1.0)
    ctx[18] = _safe_tanh(mean_delta_5 / 150.0)
    ctx[19] = _clip(blunder_streak / 3.0, 0.0, 1.0)

    # 20..31: Clock & Tilt
    ctx[20] = _clip(opp_rem / base_t, 0.0, 1.5)
    ctx[21] = _clip(agent_rem / base_t, 0.0, 1.5)
    ctx[22] = _safe_tanh((agent_rem - opp_rem) / max(10.0, 0.25 * base_t))
    ctx[23] = _clip((z_win + 5.0) / 2.5, -2.0, 2.0)
    ctx[24] = _clip(cad_ratio / 2.0, 0.0, 1.0)
    ctx[25] = _clip(panic, 0.0, 1.0)
    ctx[26 + tell_idx] = 1.0
    ctx[31] = _clip((EPISODE_DRAMA_CAP - float(drama_accumulated)) / EPISODE_DRAMA_CAP, 0.0, 1.0)

    # --- Per-candidate features x_cand,i (indices 32..55, D_CAND=24) ---
    d_max_denom = max(1.0, d_max)
    for i in range(n_cand):
        cand = candidates[i]
        valid_mask[i] = True
        features[i, :D_GLOBAL] = ctx

        try:
            move = chess.Move.from_uci(cand.uci)
            to_sq = move.to_square
            piece_from = board.piece_at(move.from_square)
            is_king_move = (piece_from is not None) and (piece_from.piece_type == chess.KING)
            cheb = max(abs(chess.square_file(to_sq) - 3.5), abs(chess.square_rank(to_sq) - 3.5))
            sound_sac = _is_sound_sacrifice(board, cand, move)
        except Exception:
            is_king_move = False
            cheb = 3.5
            sound_sac = False

        quiet_devastating = (
            (not cand.is_capture)
            and (not cand.is_check)
            and (cand.score_cp >= 150)
            and (cand.refutation_narrowness >= 0.35 or (i == 0 and gap12 >= 100.0))
        )
        ig_val = float(probe_igs[i]) if (probe_igs is not None and i < len(probe_igs)) else 0.0

        # 32..37: MultiPV Eval
        features[i, 32] = float(i) / 7.0
        features[i, 33] = 1.0 if i == 0 else 0.0
        features[i, 34] = _safe_tanh(cand.delta_self_eff / 100.0)
        features[i, 35] = _clip(cand.delta_self_eff / d_max_denom, 0.0, 2.0)
        features[i, 36] = win_prob(cand.score_cp)
        features[i, 37] = 1.0 if cand.score_cp >= MATE_SCORE_BASE else 0.0

        # 38..43: Poisoned Candy
        features[i, 38] = _safe_tanh(cand.expected_blunder / 200.0)
        features[i, 39] = _safe_tanh(cand.poisoned_candy / 200.0)
        features[i, 40] = _clip(cand.refutation_narrowness, 0.0, 1.0)
        features[i, 41] = _clip(cand.max_greedy_prob, 0.0, 1.0)
        features[i, 42] = _clip(cand.best_reply_prob, 0.0, 1.0)
        features[i, 43] = 1.0 if cand.has_bait else 0.0

        # 44..55: Tactical / Meme Geometry
        features[i, 44] = 1.0 if cand.is_capture else 0.0
        features[i, 45] = 1.0 if cand.is_check else 0.0
        features[i, 46] = 1.0 if quiet_devastating else 0.0
        features[i, 47] = 1.0 if sound_sac else 0.0
        features[i, 48] = 1.0 if cand.is_en_passant else 0.0
        features[i, 49] = 1.0 if cand.is_underpromotion_knight else 0.0
        features[i, 50] = 1.0 if (is_king_move and not cand.is_castling and ply <= 12) else 0.0
        features[i, 51] = _clip(ig_val / _LN4, 0.0, 1.0)
        features[i, 52] = _clip(cand.moved_piece_value / 9.0, 0.0, 1.0)
        features[i, 53] = _clip(1.0 - cheb / 3.5, 0.0, 1.0)
        features[i, 54] = 1.0 if cand.creates_repetition_2 else 0.0
        features[i, 55] = 1.0 if cand.bm_eligible else 0.0

    np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0, copy=False)
    return features, valid_mask
