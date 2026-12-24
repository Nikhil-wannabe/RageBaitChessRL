"""Clock tell classifier and cadence disrespect controller (RL_PSYCH_MATH.md v2.0 §3)."""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Optional, Sequence

from src.config import EMERGENCY_BLITZ_SEC, NORMAL_CAP_MAX_SEC
from src.types import CandidateMove


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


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
        try:
            dt = float(human_move_time_sec)
            base = float(base_time_sec)
        except (TypeError, ValueError):
            return "any"
        if (not math.isfinite(dt)) or dt <= 0.0 or (not math.isfinite(base)) or base <= 0.0 or base > 7200.0:
            return "any"

        inc = _safe_float(increment_sec, 0.0)
        if inc < 0.0:
            inc = 0.0
        cpl = max(0.0, _safe_float(opp_cpl_cp, 0.0))
        prev_cpl = max(0.0, _safe_float(prev_opp_cpl_cp, 0.0))
        eval_cp = _safe_float(best_eval_cp, 0.0)
        t_eff = max(1.0, base + 40.0 * inc)

        clean_prev: list[float] = []
        for x in prev_move_times:
            fx = _safe_float(x, -1.0)
            if fx > 0.0:
                clean_prev.append(fx)
        window = clean_prev[-7:]
        med = statistics.median(window) if window else 0.008 * t_eff
        if opp_rem_sec is not None:
            raw_rem = _safe_float(opp_rem_sec, base)
            opp_rem = max(0.0, raw_rem)
        else:
            opp_rem = base

        # Priority 1: rage_premove
        cond_rage_1 = dt <= 0.30 and cpl >= 100.0
        cond_rage_2 = (
            dt <= 0.30
            and len(clean_prev) >= 1
            and clean_prev[-1] <= 0.50
            and prev_cpl >= 120.0
        )
        cond_rage_3 = (
            len(clean_prev) >= 2
            and dt <= 0.35
            and clean_prev[-1] <= 0.35
            and clean_prev[-2] <= 0.35
            and eval_cp >= 200.0
        )
        if cond_rage_1 or cond_rage_2 or cond_rage_3:
            return "rage_premove"

        # Priority 2: blunder_panic
        low_clock = (opp_rem > 0.0) and (opp_rem < 0.15 * base)
        fast_blunder = dt < 0.25 * med and cpl >= 80.0
        p_panic = _sigmoid(
            1.8 * (1.0 if low_clock else 0.0)
            + 1.5 * (cpl / 150.0)
            + 1.4 * (1.0 if fast_blunder else 0.0)
            + 0.9 * float(max(0, int(blunder_streak)))
            - 2.0
        )
        if p_panic >= 0.65 or (
            opp_rem > 0.0 and cpl >= 200.0 and opp_rem <= max(30.0, 0.20 * base)
        ):
            return "blunder_panic"

        # Priority 3: long_tank
        opp_rem_prev = opp_rem + dt
        if dt >= max(12.0, 3.0 * med) or (opp_rem > 0.0 and dt / max(1.0, opp_rem_prev) >= 0.10):
            return "long_tank"

        # Priority 4: snap_move
        if dt <= min(1.0, 0.35 * med) and ply > 10:
            return "snap_move"

        return "any"

    def compute_bot_regime_and_delay(
        self,
        move_info: dict[str, Any] | CandidateMove,
        clock_tell: str = "any",
        belief: Sequence[float] = (0.25, 0.25, 0.25, 0.25),
        agent_clock_sec: Optional[float] = None,
        serious_mode: bool = False,
        rng: Optional[random.Random] = None,
        compute_s: float = 0.0,
    ) -> tuple[str, float]:
        """Compute synchronized ``(clock_regime, delay_s)`` with strict anti-flagging clamps."""
        comp = max(0.0, _safe_float(compute_s, 0.0))

        eff_clock: Optional[float] = None
        if agent_clock_sec is not None:
            try:
                clk = float(agent_clock_sec)
            except (TypeError, ValueError):
                return "EMERGENCY_BLITZ", 0.0
            if (not math.isfinite(clk)) or clk <= 0.0:
                return "EMERGENCY_BLITZ", 0.0
            eff_clock = clk
            if eff_clock < EMERGENCY_BLITZ_SEC:
                max_allowed = min(0.05, 0.20 * eff_clock)
                jitter = _truncated_normal(rng, 0.01) if rng is not None else 0.0
                base_d = min(max_allowed, max(0.0, 0.03 + jitter))
                final_d = max(0.0, min(max_allowed, base_d - comp))
                return "EMERGENCY_BLITZ", float(final_d)

        is_ep = bool(_get_field(move_info, "is_en_passant", False))
        is_knight_up = bool(_get_field(move_info, "is_underpromotion_knight", False))
        mate_in_raw = _get_field(move_info, "mate_in", None)
        mate_in: Optional[int] = None
        if mate_in_raw is not None:
            try:
                m_int = int(mate_in_raw)
                mate_in = m_int
            except (TypeError, ValueError):
                mate_in = None
        is_check = bool(_get_field(move_info, "is_check", False))
        is_capture = bool(_get_field(move_info, "is_capture", False))
        opp_cpl_cp = max(0.0, _safe_float(_get_field(move_info, "opp_cpl_cp", 0.0), 0.0))
        quiet_devastating = bool(_get_field(move_info, "quiet_devastating", False))
        trap_sprung = bool(_get_field(move_info, "trap_sprung", False))
        score_cp = _safe_float(_get_field(move_info, "score_cp", 0.0), 0.0)
        gamma = max(0.0, min(3.0, _safe_float(_get_field(move_info, "gamma", 0.8), 0.8)))
        inc_sec = max(0.0, _safe_float(_get_field(move_info, "increment_sec", 0.0), 0.0))
        opp_low_clock = bool(_get_field(move_info, "opp_low_clock", False))
        unexpected_capture = bool(_get_field(move_info, "unexpected_capture", is_capture))

        if serious_mode:
            regime = "SERIOUS_FAST"
            t_ref = eff_clock if eff_clock is not None else 120.0
            mu = min(1.20, 0.25 + 0.005 * t_ref)
            sigma = 0.10
            low, high = 0.15, 1.40
        elif (eff_clock is None or eff_clock >= 30.0) and (
            is_ep
            or is_knight_up
            or (mate_in is not None and mate_in == 1 and clock_tell == "long_tank")
        ):
            # MOCK_THINK_BM: 4.50s before safe En Passant or Knight underpromotion
            regime = "MOCK_THINK_BM"
            mu, sigma, low, high = 4.50, 0.45, 3.60, 5.40
        elif (
            opp_cpl_cp >= 150.0
            or quiet_devastating
            or trap_sprung
            or (mate_in is not None and 0 < mate_in <= 3)
        ):
            # SNAP_DISRESPECT: 0.15s snap on devastating quiet moves / trap punishes / blunders
            regime = "SNAP_DISRESPECT"
            mu, sigma, low, high = 0.15, 0.04, 0.10, 0.25
        elif clock_tell == "rage_premove" and (is_check or is_ep or unexpected_capture):
            regime = "PREMOVE_DISRUPT"
            mu, sigma, low, high = 0.20, 0.05, 0.10, 0.30
        elif clock_tell in ("long_tank", "blunder_panic") and opp_low_clock and score_cp >= 0.0:
            regime = "CLOCK_SQUEEZE"
            mu, sigma, low, high = 0.40, 0.12, 0.20, 0.65
        else:
            regime = "NORMAL"
            mu = max(0.60, min(2.20, 0.60 + 0.65 * gamma))
            sigma, low, high = 0.25, 0.35, 2.70

        jitter = _truncated_normal(rng, sigma) if rng is not None else 0.0
        delay = max(low, min(high, mu + jitter))

        if eff_clock is not None:
            tau_cap = min(NORMAL_CAP_MAX_SEC, 0.04 * eff_clock + 0.50 * inc_sec)
            delay = min(delay, max(0.0, tau_cap))

        delay = max(0.0, delay - comp)
        return regime, float(delay)

    def compute_bot_delay(
        self,
        move_info: dict[str, Any] | CandidateMove,
        clock_tell: str = "any",
        belief: Sequence[float] = (0.25, 0.25, 0.25, 0.25),
        agent_clock_sec: Optional[float] = None,
        serious_mode: bool = False,
        rng: Optional[random.Random] = None,
    ) -> float:
        """Compute psychological bot delay in seconds (backwards-compatible float wrapper)."""
        _, delay_s = self.compute_bot_regime_and_delay(
            move_info=move_info,
            clock_tell=clock_tell,
            belief=belief,
            agent_clock_sec=agent_clock_sec,
            serious_mode=serious_mode,
            rng=rng,
            compute_s=0.0,
        )
        return delay_s
