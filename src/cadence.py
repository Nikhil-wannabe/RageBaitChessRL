"""Clock tell classifier and cadence disrespect controller (RL_PSYCH_MATH.md v2.0 §3)."""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Optional, Sequence

from src.config import EMERGENCY_BLITZ_SEC, HARD_FLAG_SAFETY_SEC, NORMAL_CAP_MAX_SEC
from src.types import CandidateMove


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _truncated_normal(rng: random.Random, sigma: float) -> float:
    if sigma <= 0.0:
        return 0.0
    val = rng.gauss(0.0, sigma)
    bound = 2.0 * sigma
    return max(-bound, min(bound, val))


def _get_field(move_info: dict[str, Any] | CandidateMove, key: str, default: Any = False) -> Any:
    if isinstance(move_info, dict):
        return move_info.get(key, default)
    return getattr(move_info, key, default)


class CadenceController:
    """Classifies human clock tells and computes psychological bot move delays."""

    def classify_clock_tell(
        self,
        human_move_time_sec: Optional[float],
        base_time_sec: float = 300.0,
        increment_sec: float = 0.0,
        opp_cpl_cp: float = 0.0,
        prev_move_times: Sequence[float] = (),
        opp_rem_sec: Optional[float] = None,
        prev_opp_cpl_cp: float = 0.0,
        blunder_streak: int = 0,
        ply: int = 12,
        best_eval_cp: float = 0.0,
    ) -> str:
        """Classify opponent move timing into one of 5 canonical clock_tell tags."""
        if human_move_time_sec is None:
            return "any"

        dt = float(human_move_time_sec)
        t_eff = max(1.0, float(base_time_sec) + 40.0 * float(increment_sec))
        window = [float(x) for x in prev_move_times[-7:]]
        med = statistics.median(window) if window else 0.008 * t_eff
        opp_rem = float(opp_rem_sec) if opp_rem_sec is not None else float(base_time_sec)

        # Priority 1: rage_premove
        cond_rage_1 = dt <= 0.30 and opp_cpl_cp >= 100.0
        cond_rage_2 = (
            dt <= 0.30
            and len(prev_move_times) >= 1
            and float(prev_move_times[-1]) <= 0.50
            and prev_opp_cpl_cp >= 120.0
        )
        cond_rage_3 = (
            len(prev_move_times) >= 2
            and dt <= 0.35
            and float(prev_move_times[-1]) <= 0.35
            and float(prev_move_times[-2]) <= 0.35
            and best_eval_cp >= 200.0
        )
        if cond_rage_1 or cond_rage_2 or cond_rage_3:
            return "rage_premove"

        # Priority 2: blunder_panic
        low_clock = opp_rem < 0.15 * float(base_time_sec)
        fast_blunder = dt < 0.25 * med and opp_cpl_cp >= 80.0
        p_panic = _sigmoid(
            1.8 * (1.0 if low_clock else 0.0)
            + 1.5 * (float(opp_cpl_cp) / 150.0)
            + 1.4 * (1.0 if fast_blunder else 0.0)
            + 0.9 * float(blunder_streak)
            - 2.0
        )
        if p_panic >= 0.65 or (
            opp_cpl_cp >= 200.0 and opp_rem <= max(30.0, 0.20 * float(base_time_sec))
        ):
            return "blunder_panic"

        # Priority 3: long_tank
        opp_rem_prev = opp_rem + dt
        if dt >= max(12.0, 3.0 * med) or (opp_rem_prev > 0.0 and dt / max(1.0, opp_rem_prev) >= 0.10):
            return "long_tank"

        # Priority 4: snap_move
        if dt <= min(1.0, 0.35 * med) and ply > 10:
            return "snap_move"

        return "any"

    def compute_bot_delay(
        self,
        move_info: dict[str, Any] | CandidateMove,
        clock_tell: str = "any",
        belief: Sequence[float] = (0.25, 0.25, 0.25, 0.25),
        agent_clock_sec: Optional[float] = None,
        serious_mode: bool = False,
        rng: Optional[random.Random] = None,
    ) -> float:
        """Compute psychological bot delay in seconds with hard anti-flagging safety clamp."""
        # Hard anti-flagging clamp when agent_clock_sec < 15.0s
        if agent_clock_sec is not None and agent_clock_sec < EMERGENCY_BLITZ_SEC:
            jitter = _truncated_normal(rng, 0.01) if rng is not None else 0.0
            return max(0.01, min(0.05, 0.03 + jitter))

        is_ep = bool(_get_field(move_info, "is_en_passant", False))
        is_knight_up = bool(_get_field(move_info, "is_underpromotion_knight", False))
        mate_in = _get_field(move_info, "mate_in", None)
        is_check = bool(_get_field(move_info, "is_check", False))
        is_capture = bool(_get_field(move_info, "is_capture", False))
        opp_cpl_cp = float(_get_field(move_info, "opp_cpl_cp", 0.0))
        quiet_devastating = bool(_get_field(move_info, "quiet_devastating", False))
        trap_sprung = bool(_get_field(move_info, "trap_sprung", False))
        score_cp = float(_get_field(move_info, "score_cp", 0.0))
        gamma = float(_get_field(move_info, "gamma", 0.8))
        inc_sec = float(_get_field(move_info, "increment_sec", 0.0))
        opp_low_clock = bool(_get_field(move_info, "opp_low_clock", False))
        unexpected_capture = bool(_get_field(move_info, "unexpected_capture", is_capture))

        if serious_mode:
            t_ref = float(agent_clock_sec) if agent_clock_sec is not None else 120.0
            mu = min(1.20, 0.25 + 0.005 * t_ref)
            sigma = 0.10
            low, high = 0.15, 1.40
        elif (agent_clock_sec is None or agent_clock_sec >= 30.0) and (
            is_ep
            or is_knight_up
            or (mate_in is not None and int(mate_in) == 1 and clock_tell == "long_tank")
        ):
            # MOCK_THINK_BM: 4.50s before safe En Passant or Knight underpromotion
            mu, sigma, low, high = 4.50, 0.45, 3.60, 5.40
        elif (
            opp_cpl_cp >= 150.0
            or quiet_devastating
            or trap_sprung
            or (mate_in is not None and 0 < int(mate_in) <= 3)
        ):
            # SNAP_DISRESPECT: 0.15s snap on devastating quiet moves / trap punishes / blunders
            mu, sigma, low, high = 0.15, 0.04, 0.10, 0.25
        elif clock_tell == "rage_premove" and (is_check or is_ep or unexpected_capture):
            # PREMOVE_DISRUPT
            mu, sigma, low, high = 0.20, 0.05, 0.10, 0.30
        elif clock_tell in ("long_tank", "blunder_panic") and opp_low_clock and score_cp >= 0.0:
            # CLOCK_SQUEEZE
            mu, sigma, low, high = 0.40, 0.12, 0.20, 0.65
        else:
            # NORMAL
            mu = max(0.60, min(2.20, 0.60 + 0.65 * gamma))
            sigma, low, high = 0.25, 0.35, 2.70

        jitter = _truncated_normal(rng, sigma) if rng is not None else 0.0
        delay = max(low, min(high, mu + jitter))

        if agent_clock_sec is not None:
            if agent_clock_sec < HARD_FLAG_SAFETY_SEC:
                tau_cap = 0.05
            else:
                tau_cap = min(NORMAL_CAP_MAX_SEC, 0.04 * float(agent_clock_sec) + 0.50 * inc_sec)
            delay = min(delay, tau_cap)

        return float(delay)
