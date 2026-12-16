"""Tier-calibrated human-like opponent simulator for RageBaitChessRL.

Implements ``HumanSimOpponent`` across all 4 skill tiers (``Beginner``, ``Intermediate``,
``Club``, ``Shark``) using Stockfish MultiPV + human salience temptation bias (``phi_tempt``)
and clock telemetry calibrated to ``data/elo_tilt_stats.json`` / ``RL_PSYCH_MATH.md`` v2.0.
"""

from __future__ import annotations

import math
import random
from typing import Optional

import chess

from src.config import (
    CLOCK_MU_MID,
    CLOCK_MU_OPEN,
    CLOCK_OPENING_MAX_MOVE,
    CLOCK_SIGMA_POOLED,
    OPENING_PRIOR_BLACK_VS_D4,
    OPENING_PRIOR_BLACK_VS_E4,
    OPENING_PRIOR_WHITE,
    PC_BETA_TEMPT_BY_TIER,
    PC_LAMBDA_BY_TIER,
    PC_TRAIN_OPP_MULTIPV,
    PC_TRAIN_OPP_NODES,
    TIER_INDEX,
    TIERS,
    effective_cp_loss,
)
from src.types import CandidateMove
from src.uci_pool import StockfishEngine, phi_tempt

# Tier-specific temptation / temperature adjustments for realistic trap-biting
_TEMP_SCALE_BY_TIER: tuple[float, ...] = (1.15, 1.05, 1.00, 0.70)
_BLUNDER_GREED_BOOST_BY_TIER: tuple[float, ...] = (1.25, 1.10, 0.90, 0.15)


def _sample_opening_prior(
    board: chess.Board,
    tier_idx: int,
    rng: random.Random,
) -> Optional[chess.Move]:
    """Sample a Move-1 opening move from empirical Chess.com/Masters priors."""
    if board.fullmove_number != 1:
        return None

    legal_ucis = {m.uci(): m for m in board.legal_moves}
    table: Optional[dict[str, tuple[float, float, float, float]]] = None
    if board.turn == chess.WHITE and len(board.move_stack) == 0:
        table = OPENING_PRIOR_WHITE
    elif board.turn == chess.BLACK and len(board.move_stack) == 1:
        first_uci = board.move_stack[0].uci()
        if first_uci == "e2e4":
            table = OPENING_PRIOR_BLACK_VS_E4
        elif first_uci == "d2d4":
            table = OPENING_PRIOR_BLACK_VS_D4

    if table is None:
        return None

    named_ucis = [u for u in table.keys() if u != "other" and u in legal_ucis]
    other_ucis = [u for u in legal_ucis.keys() if u not in table]
    choices: list[str] = []
    weights: list[float] = []
    for u in named_ucis:
        choices.append(u)
        weights.append(float(table[u][tier_idx]))
    if other_ucis and "other" in table:
        other_w = float(table["other"][tier_idx])
        if other_w > 0.0:
            choices.append(rng.choice(other_ucis))
            weights.append(other_w)

    total = sum(weights)
    if total <= 0.0 or not choices:
        return None
    picked_uci = rng.choices(choices, weights=weights, k=1)[0]
    return legal_ucis.get(picked_uci)


class HumanSimOpponent:
    """Realistic human-like chess opponent across Beginner / Intermediate / Club / Shark tiers."""

    def __init__(
        self,
        tier: str,
        engine: StockfishEngine,
        rng: Optional[random.Random] = None,
    ) -> None:
        if tier not in TIER_INDEX:
            raise ValueError(f"Unknown tier '{tier}'. Expected one of {TIERS}.")
        self.tier: str = tier
        self.tier_idx: int = TIER_INDEX[tier]
        self.engine: StockfishEngine = engine
        self.rng: random.Random = rng if rng is not None else random.Random()
        self._lam: float = PC_LAMBDA_BY_TIER[self.tier_idx]
        self._beta: float = PC_BETA_TEMPT_BY_TIER[self.tier_idx]
        self._temp: float = _TEMP_SCALE_BY_TIER[self.tier_idx]
        self._greed_boost: float = _BLUNDER_GREED_BOOST_BY_TIER[self.tier_idx]

    def select_move(
        self,
        board: chess.Board,
        last_agent_move: Optional[chess.Move] = None,
        last_agent_was_capture: bool = False,
        base_time_sec: float = 300.0,
        increment_sec: float = 0.0,
        rem_time_sec: Optional[float] = None,
    ) -> tuple[chess.Move, float, float, dict[str, float]]:
        """Select a human-calibrated legal move, its effective CPL, and simulated clock time.

        Returns:
            ``(move, cpl_eff_cp, move_time_sec, info_dict)`` where ``info_dict`` includes
            ``best_eval_cp``, ``chosen_eval_cp``, ``gamma_t``, and ``phi_tempt``.
        """
        if board.is_game_over():
            raise ValueError("Cannot select_move on a finished board")

        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 1:
            only_move = legal_moves[0]
            dt = self.sample_move_time(
                board,
                only_move,
                cpl_cp=0.0,
                base_time_sec=base_time_sec,
                increment_sec=increment_sec,
                rem_time_sec=rem_time_sec,
            )
            return only_move, 0.0, dt, {
                "best_eval_cp": 0.0,
                "chosen_eval_cp": 0.0,
                "gamma_t": 0.5,
                "phi_tempt": 0.0,
            }

        # Unified opponent-turn Stockfish MultiPV=4, nodes=12000 search (Section 1.2B & 2.1)
        core_cands = self.engine.analyze_multipv(
            board,
            multipv=PC_TRAIN_OPP_MULTIPV,
            nodes=PC_TRAIN_OPP_NODES,
            populate_flags=False,
        )
        if not core_cands:
            fallback_move = legal_moves[0]
            dt = self.sample_move_time(
                board, fallback_move, 0.0, base_time_sec, increment_sec, rem_time_sec
            )
            return fallback_move, 0.0, dt, {
                "best_eval_cp": 0.0,
                "chosen_eval_cp": 0.0,
                "gamma_t": 0.5,
                "phi_tempt": 0.0,
            }

        best_cp = float(core_cands[0].score_cp)
        v2_cp = float(core_cands[1].score_cp) if len(core_cands) >= 2 else best_cp
        v4_cp = float(core_cands[-1].score_cp)
        gamma_t = max(0.5, min(2.5, (best_cp - v2_cp) / 120.0 + 0.5 * (best_cp - v4_cp) / 250.0))

        agent_to_sq = last_agent_move.to_square if last_agent_move is not None else -1

        # Move 1 empirical opening prior sampling
        opening_move = _sample_opening_prior(board, self.tier_idx, self.rng)
        if opening_move is not None:
            cand_map = {c.uci: c for c in core_cands}
            chosen_cand = cand_map.get(opening_move.uci())
            if chosen_cand is None:
                extra = self.engine.analyze_multipv(
                    board,
                    multipv=1,
                    nodes=4000,
                    searchmoves=[opening_move.uci()],
                    populate_flags=False,
                )
                chosen_cp = float(extra[0].score_cp) if extra else best_cp
            else:
                chosen_cp = float(chosen_cand.score_cp)
            cpl = effective_cp_loss(best_cp, chosen_cp)
            phi = phi_tempt(board, opening_move, agent_to_sq, last_agent_was_capture)
            dt = self.sample_move_time(
                board, opening_move, cpl, base_time_sec, increment_sec, rem_time_sec
            )
            return opening_move, cpl, dt, {
                "best_eval_cp": best_cp,
                "chosen_eval_cp": chosen_cp,
                "gamma_t": gamma_t,
                "phi_tempt": phi,
            }

        # For non-Shark tiers, also evaluate top-2 static-greedy moves outside MultiPV4
        # so Beginner/Intermediate/Club realistically bite on Poisoned-Candy traps.
        all_cands: list[CandidateMove] = list(core_cands)
        if self.tier != "Shark":
            core_ucis = {c.uci for c in core_cands}
            greedy_candidates: list[tuple[float, chess.Move]] = []
            for m in legal_moves:
                if m.uci() in core_ucis:
                    continue
                pt = phi_tempt(board, m, agent_to_sq, last_agent_was_capture)
                if pt >= 1.0:
                    greedy_candidates.append((pt, m))
            if greedy_candidates:
                greedy_candidates.sort(key=lambda pair: pair[0], reverse=True)
                bait_ucis = [m.uci() for _, m in greedy_candidates[:2]]
                extra_cands = self.engine.analyze_multipv(
                    board,
                    multipv=len(bait_ucis),
                    nodes=3000,
                    searchmoves=bait_ucis,
                    populate_flags=False,
                )
                seen = {c.uci for c in all_cands}
                for ec in extra_cands:
                    if ec.uci not in seen:
                        all_cands.append(ec)
                        seen.add(ec.uci)

        # Quantal Response move selection with tier-calibrated rationality & greed bias
        logits: list[float] = []
        phis: list[float] = []
        cpls: list[float] = []
        for cand in all_cands:
            m = chess.Move.from_uci(cand.uci)
            d_eff = effective_cp_loss(best_cp, float(cand.score_cp))
            phi = phi_tempt(board, m, agent_to_sq, last_agent_was_capture)
            # Shark refutes unsound traps; lower tiers feel temptation on captures/checks
            logit = (-self._lam * d_eff + self._beta * self._greed_boost * phi) / max(0.25, self._temp)
            logits.append(logit)
            phis.append(phi)
            cpls.append(d_eff)

        max_l = max(logits)
        weights = [math.exp(max(-40.0, l - max_l)) for l in logits]
        z = sum(weights) or 1.0
        probs = [w / z for w in weights]

        chosen_idx = self.rng.choices(range(len(all_cands)), weights=probs, k=1)[0]
        chosen_cand = all_cands[chosen_idx]
        chosen_move = chess.Move.from_uci(chosen_cand.uci)
        chosen_cpl = cpls[chosen_idx]
        chosen_phi = phis[chosen_idx]

        dt = self.sample_move_time(
            board,
            chosen_move,
            cpl_cp=chosen_cpl,
            base_time_sec=base_time_sec,
            increment_sec=increment_sec,
            rem_time_sec=rem_time_sec,
        )
        return chosen_move, chosen_cpl, dt, {
            "best_eval_cp": best_cp,
            "chosen_eval_cp": float(chosen_cand.score_cp),
            "gamma_t": gamma_t,
            "phi_tempt": chosen_phi,
        }

    def sample_move_time(
        self,
        board: chess.Board,
        move: chess.Move,
        cpl_cp: float = 0.0,
        base_time_sec: float = 300.0,
        increment_sec: float = 0.0,
        rem_time_sec: Optional[float] = None,
    ) -> float:
        """Sample realistic human move duration calibrated to ``elo_tilt_stats.json``.

        Uses empirical opening/middlegame log-time means (``CLOCK_MU_OPEN``, ``CLOCK_MU_MID``)
        and pooled sigma (``CLOCK_SIGMA_POOLED = 1.35``), plus panic snap-moves and long tanks.
        """
        t_eff = max(10.0, float(base_time_sec) + 40.0 * float(increment_sec))
        t_rem = float(base_time_sec) if rem_time_sec is None else max(0.5, float(rem_time_sec))

        is_opening = board.fullmove_number <= CLOCK_OPENING_MAX_MOVE
        mu_log = CLOCK_MU_OPEN[self.tier_idx] if is_opening else CLOCK_MU_MID[self.tier_idx]
        sigma = CLOCK_SIGMA_POOLED * 0.72  # slightly tighter than cross-game pooled for single-game realism

        # Panic snap-move when low on time or tilted blunder
        low_time = t_rem < 0.15 * max(1.0, float(base_time_sec))
        if (cpl_cp >= 120.0 and self.rng.random() < 0.40) or (low_time and self.rng.random() < 0.55):
            snap = self.rng.uniform(0.15, 0.90)
            return round(min(snap, max(0.15, 0.25 * t_rem)), 3)

        # Occasional long tank in non-opening tactical/complex positions
        if not is_opening and cpl_cp <= 40.0 and self.rng.random() < 0.08:
            tank_mult = self.rng.uniform(2.2, 3.8)
            base_dt = math.exp(mu_log) * t_eff * tank_mult
            return round(max(0.5, min(base_dt, 0.28 * t_rem)), 3)

        z = self.rng.gauss(mu_log, sigma)
        z = max(-6.8, min(-2.5, z))
        dt = math.exp(z) * t_eff

        # Recaptures & checks tend to be played slightly faster
        if board.is_capture(move) and not is_opening:
            dt *= 0.85

        dt = max(0.18, min(dt, max(0.20, 0.30 * t_rem)))
        return round(dt, 3)
