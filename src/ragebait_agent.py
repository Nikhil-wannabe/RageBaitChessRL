"""Hybrid Search + RL Policy RageBaitAgent enforcing all v2.0 P0-5 & P0-6 safety invariants.

Integrates ``StockfishEngine``, ``BayesianOpponentProfiler``, ``extract_candidate_features``,
``RageBaitPolicyNet`` / ``RageBaitValueNet``, and (gracefully at runtime) ``ProbeBook``,
``BanterEngine``, and ``CadenceController``.
"""

from __future__ import annotations

import math
import random
import statistics
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import chess
import numpy as np
import torch

from src.bayesian_profiler import BayesianOpponentProfiler
from src.config import (
    ANTI_DRAW_MASK_MIN_EVAL_CP,
    BM_MAX_HALFMOVE,
    BM_MAX_MATE_MOVES,
    BM_MAX_PLIES_SINCE_700,
    BM_MAX_SHARK_PROB,
    BM_MIN_EVAL_CP,
    BM_MIN_Q_CP,
    EMERGENCY_BLITZ_SEC,
    HALFMOVE_GUARD_HARD,
    HALFMOVE_GUARD_WINNING,
    HALFMOVE_GUARD_WINNING_CP,
    HARD_FLAG_CAP_SEC,
    HARD_FLAG_SAFETY_SEC,
    K_MULTIPV,
    LIVE_ROOT_MOVETIME_MAX_MS,
    MATE_SCORE_BASE,
    NORMAL_CAP_MAX_SEC,
    PC_LIVE_BAIT_NODES,
    PC_LIVE_CHILD_NODES,
    PC_LIVE_OPP_NODES,
    PC_TRAIN_BAIT_NODES,
    PC_TRAIN_CHILD_NODES,
    PC_TRAIN_OPP_MULTIPV,
    PC_TRAIN_OPP_NODES,
    PC_TRAIN_ROOT_NODES,
    PROBE_BOOK_MAX_PLY,
    PROBE_MIN_EVAL_CP,
    RATCHET_FLOOR_CP,
    RATCHET_MAX_DROP_CP,
    RATCHET_PEAK_CP,
    SERIOUS_DEPTH_CAP,
    SERIOUS_DISADVANTAGE_CP,
    TAU_TAC_DEFAULT_CP,
    TAU_TAC_ENTROPY_FRAC,
    TAU_TAC_UNCALIBRATED_CP,
    WAC_DEPTH,
    WINNING_PEAK_CP,
    WINNING_PEAK_INSTANT_CP,
    compute_delta_max,
    compute_emergency_movetime_ms,
    compute_serious_movetime_ms,
    effective_cp_loss,
)
from src.features import extract_candidate_features
from src.policy_net import RageBaitPolicyNet, RageBaitValueNet, load_checkpoint
from src.types import (
    AgentDecision,
    BanterEvent,
    BayesianState,
    CandidateMove,
    ClockTelemetry,
)
from src.uci_pool import StockfishEngine

_LN4: float = math.log(4.0)
_TORCH_MOVE_LOCK = threading.Lock()
_VALID_MODES: tuple[str, ...] = ("ragebait", "serious", "pv1", "untrained")


def _ensure_module_on_device(module: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """Thread-safe device transfer preventing concurrent CPU->CUDA parameter copy races."""
    with _TORCH_MOVE_LOCK:
        first_param = next(module.parameters(), None)
        if first_param is None or first_param.device != device:
            module.to(device)
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(device)
    return module
_BEST_KEYS: tuple[str, ...] = ("best_eval_cp", "best_cp", "opp_best_cp")
_SEC_KEYS: tuple[str, ...] = ("second_eval_cp", "second_cp", "opp_second_cp")
_FTH_KEYS: tuple[str, ...] = ("fourth_eval_cp", "fourth_cp", "opp_fourth_cp")
_CHOSEN_KEYS: tuple[str, ...] = ("chosen_eval_cp", "move_cp")


def _first_present(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return None


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _load_optional_components() -> tuple[Any, Any, Any]:
    """Gracefully import & instantiate ProbeBook, BanterEngine, CadenceController."""
    probe_book = None
    banter_engine = None
    cadence_ctrl = None

    try:
        from src.probe_book import ProbeBook  # type: ignore[import-not-found]

        probe_book = ProbeBook()
    except Exception:
        probe_book = None

    try:
        from src.banter import BanterEngine  # type: ignore[import-not-found]

        banter_engine = BanterEngine()
    except Exception:
        banter_engine = None

    try:
        from src.cadence import CadenceController  # type: ignore[import-not-found]

        cadence_ctrl = CadenceController()
    except Exception:
        cadence_ctrl = None

    return probe_book, banter_engine, cadence_ctrl


def _estimate_ply(board: chess.Board) -> int:
    if board.move_stack:
        return len(board.move_stack)
    return max(0, 2 * (board.fullmove_number - 1) + (0 if board.turn == chess.WHITE else 1))


def _move_creates_structural_draw(board: chess.Board, uci: str) -> tuple[bool, bool, bool]:
    """Check (is_stalemate, is_insufficient, is_rep2_or_threefold) after pushing uci."""
    move = chess.Move.from_uci(uci)
    scratch = board.copy(stack=True)
    scratch.push(move)
    is_stale = scratch.is_stalemate()
    is_insuff = scratch.is_insufficient_material()
    is_rep = scratch.is_repetition(2) or scratch.can_claim_threefold_repetition()
    return is_stale, is_insuff, is_rep


def _fallback_clock_tell(
    dt: Optional[float],
    opp_rem_s: float,
    base_time_s: float,
    delta_eff: float,
    prev_dt: Optional[float],
    prev_delta_eff: float,
    recent_dts: Sequence[float],
    rolling_median_s: float,
    blunder_streak: int,
    ply: int,
    agent_eval_cp: float,
    clock_active: bool,
) -> tuple[str, float]:
    """Exact Section 3.1 fallback panic score & clock_tell detector."""
    if (not clock_active) or dt is None:
        return "any", 0.0

    z_panic = (
        1.8 * float(opp_rem_s < 0.15 * base_time_s)
        + 1.5 * (delta_eff / 150.0)
        + 1.4 * float(dt < 0.25 * rolling_median_s and delta_eff >= 80.0)
        + 0.9 * float(blunder_streak)
        - 2.0
    )
    panic = _sigmoid(z_panic)

    last3_fast = len(recent_dts) >= 3 and all(x <= 0.35 for x in recent_dts[-3:])
    if (
        (dt <= 0.30 and delta_eff >= 100.0)
        or (dt <= 0.30 and prev_dt is not None and prev_dt <= 0.50 and prev_delta_eff >= 120.0)
        or (last3_fast and agent_eval_cp >= 200.0)
    ):
        return "rage_premove", panic
    if panic >= 0.65 or (delta_eff >= 200.0 and opp_rem_s <= max(30.0, 0.20 * base_time_s)):
        return "blunder_panic", panic
    if dt >= max(12.0, 3.0 * rolling_median_s) or (dt / max(1.0, opp_rem_s + dt) >= 0.10):
        return "long_tank", panic
    if dt <= min(1.0, 0.35 * rolling_median_s) and ply > 10:
        return "snap_move", panic
    return "any", panic


def _fallback_regime_and_delay(
    cand: CandidateMove,
    clock_tell: str,
    agent_rem_s: Optional[float],
    opp_rem_s: float,
    base_time_s: float,
    inc_s: float,
    serious_mode: bool,
    last_opp_delta_eff: float,
    prev_agent_had_bait: bool,
    gamma_t: float,
    rng: random.Random,
) -> tuple[str, float]:
    """Exact Section 3.2 regime classifier and safety-capped delay generator."""
    t_agent = 300.0 if agent_rem_s is None else max(0.0, float(agent_rem_s))
    tau_cap = (
        HARD_FLAG_CAP_SEC
        if t_agent < HARD_FLAG_SAFETY_SEC
        else min(NORMAL_CAP_MAX_SEC, 0.04 * t_agent + 0.50 * inc_s)
    )

    mate_1 = cand.mate_in == 1
    mate_le_3 = cand.mate_in is not None and 0 < cand.mate_in <= 3
    quiet_dev = (not cand.is_capture) and (not cand.is_check) and cand.score_cp >= 150 and cand.refutation_narrowness >= 0.35

    if agent_rem_s is not None and t_agent < EMERGENCY_BLITZ_SEC:
        regime, mu, sigma = "EMERGENCY_BLITZ", 0.10, 0.02
    elif serious_mode:
        regime, mu, sigma = "SERIOUS_FAST", min(1.2, 0.25 + 0.005 * t_agent), 0.10
    elif (
        (not serious_mode)
        and t_agent >= 30.0
        and (
            cand.is_en_passant
            or cand.is_underpromotion_knight
            or (mate_1 and clock_tell == "long_tank")
        )
    ):
        regime, mu, sigma = "MOCK_THINK_BM", 4.50, 0.45
    elif last_opp_delta_eff >= 150.0 or quiet_dev or prev_agent_had_bait or mate_le_3:
        regime, mu, sigma = "SNAP_DISRESPECT", 0.15, 0.04
    elif clock_tell == "rage_premove" and (cand.is_check or cand.is_en_passant or cand.is_capture):
        regime, mu, sigma = "PREMOVE_DISRUPT", 0.20, 0.05
    elif clock_tell in ("long_tank", "blunder_panic") and opp_rem_s < 0.25 * base_time_s and cand.score_cp >= 0:
        regime, mu, sigma = "CLOCK_SQUEEZE", 0.40, 0.12
    else:
        regime = "NORMAL"
        mu = max(0.60, min(2.20, 0.60 + 0.65 * gamma_t))
        sigma = 0.25

    jitter = max(-2.0 * sigma, min(2.0 * sigma, rng.gauss(0.0, sigma)))
    delay = max(0.10, min(tau_cap, mu + jitter))
    return regime, delay


class RageBaitAgent:
    """Hybrid Stockfish + RL Policy Chess Agent with strict v2.0 safety guarantees."""

    def __init__(
        self,
        engine: StockfishEngine,
        policy_net: Optional[RageBaitPolicyNet] = None,
        value_net: Optional[RageBaitValueNet] = None,
        weights_path: Optional[str | Path] = None,
        device: Optional[str | torch.device] = None,
        mode: str = "ragebait",
        deterministic: bool = False,
        use_poisoned_candy: bool = True,
        live_mode: bool = False,
        allow_bongcloud_opening: bool = False,
        rng: Optional[random.Random] = None,
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")

        self.engine = engine
        self.mode = mode
        self.deterministic = bool(deterministic)
        self.use_poisoned_candy = bool(use_poisoned_candy)
        self.live_mode = bool(live_mode)
        self.allow_bongcloud_opening = bool(allow_bongcloud_opening)
        self.rng = rng or random.Random()

        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.checkpoint_metadata: dict[str, Any] = {}
        self.policy_net: Optional[RageBaitPolicyNet] = None
        self.value_net: Optional[RageBaitValueNet] = None

        if weights_path is not None and policy_net is None:
            loaded_p, loaded_v, meta = load_checkpoint(weights_path, device=self.device)
            self.policy_net = loaded_p
            self.value_net = (
                _ensure_module_on_device(value_net, self.device)
                if value_net is not None
                else loaded_v
            )
            self.checkpoint_metadata = meta
        elif policy_net is not None:
            self.policy_net = _ensure_module_on_device(policy_net, self.device)
            self.value_net = (
                _ensure_module_on_device(value_net, self.device)
                if value_net is not None
                else None
            )
        elif mode in ("ragebait", "untrained"):
            self.policy_net = RageBaitPolicyNet().to(self.device)
            self.value_net = (
                _ensure_module_on_device(value_net, self.device)
                if value_net is not None
                else RageBaitValueNet().to(self.device)
            )
        else:
            self.value_net = (
                _ensure_module_on_device(value_net, self.device)
                if value_net is not None
                else None
            )

        self.probe_book, self.banter_engine, self.cadence = _load_optional_components()

        self.profiler = BayesianOpponentProfiler()
        self.v_peak_conf: float = float("-inf")
        self.prev_agent_eval: Optional[float] = None
        self.ply_first_700: Optional[int] = None
        self.drama_accumulated: float = 0.0
        self.agent_left_book_first: bool = False
        self.prev_agent_had_bait: bool = False
        self.last_opp_delta_eff: float = 0.0
        self.last_opp_move_time_s: Optional[float] = None
        self.last_clock_tell: str = "any"
        self.last_clock_telemetry: ClockTelemetry = ClockTelemetry()
        self.last_features: Optional[np.ndarray] = None
        self.last_valid_mask: Optional[np.ndarray] = None
        self.last_safe_mask: Optional[np.ndarray] = None
        self.last_decision: Optional[AgentDecision] = None

    def reset_game(self) -> None:
        """Reset all per-game Bayesian, ratchet, clock, and telemetry state."""
        self.profiler.reset()
        self.v_peak_conf = float("-inf")
        self.prev_agent_eval = None
        self.ply_first_700 = None
        self.drama_accumulated = 0.0
        self.agent_left_book_first = False
        self.prev_agent_had_bait = False
        self.last_opp_delta_eff = 0.0
        self.last_opp_move_time_s = None
        self.last_clock_tell = "any"
        self.last_clock_telemetry = ClockTelemetry()
        self.last_features = None
        self.last_valid_mask = None
        self.last_safe_mask = None
        self.last_decision = None

    @property
    def belief_state(self) -> BayesianState:
        return self.profiler.state

    def observe_opponent_move(
        self,
        board_before: chess.Board,
        opp_move: chess.Move | str,
        move_time_sec: Optional[float] = None,
        base_time_sec: float = 300.0,
        increment_sec: float = 0.0,
        precomputed_opp_eval: Optional[dict[str, Any] | list[CandidateMove]] = None,
        opp_rem_sec: Optional[float] = None,
    ) -> BayesianState:
        """Analyze opponent move, update Bayesian belief state & clock telemetry."""
        move = chess.Move.from_uci(opp_move) if isinstance(opp_move, str) else opp_move
        opp_uci = move.uci()

        opp_best_cp: float = 0.0
        opp_second_cp: Optional[float] = None
        opp_fourth_cp: Optional[float] = None
        opp_cpl_cp: float = 0.0

        used_precomputed = False
        if isinstance(precomputed_opp_eval, dict):
            if "candidates" in precomputed_opp_eval and isinstance(
                precomputed_opp_eval["candidates"], list
            ):
                opp_best_cp, opp_second_cp, opp_fourth_cp, opp_cpl_cp = (
                    self._extract_opp_metrics_from_candidates(
                        board_before, opp_uci, precomputed_opp_eval["candidates"]
                    )
                )
                used_precomputed = True
            else:
                best_val = _first_present(precomputed_opp_eval, _BEST_KEYS)
                if best_val is not None:
                    opp_best_cp = float(best_val)
                    sec_val = _first_present(precomputed_opp_eval, _SEC_KEYS)
                    opp_second_cp = float(sec_val) if sec_val is not None else None
                    fth_val = _first_present(precomputed_opp_eval, _FTH_KEYS)
                    opp_fourth_cp = float(fth_val) if fth_val is not None else None

                    # Pass RAW CPL to profiler.update() so effective_cp_loss is applied strictly once
                    if precomputed_opp_eval.get("raw_cpl_cp") is not None:
                        opp_cpl_cp = max(0.0, float(precomputed_opp_eval["raw_cpl_cp"]))
                    elif (chosen_val := _first_present(precomputed_opp_eval, _CHOSEN_KEYS)) is not None:
                        opp_cpl_cp = max(0.0, opp_best_cp - float(chosen_val))
                    elif (legacy_cpl := _first_present(precomputed_opp_eval, ("cpl_cp", "opp_cpl_cp"))) is not None:
                        opp_cpl_cp = max(0.0, float(legacy_cpl))
                    elif precomputed_opp_eval.get("cpl_eff") is not None:
                        opp_cpl_cp = max(0.0, float(precomputed_opp_eval["cpl_eff"]))
                    else:
                        opp_cpl_cp = 0.0
                    used_precomputed = True
        elif isinstance(precomputed_opp_eval, list):
            opp_best_cp, opp_second_cp, opp_fourth_cp, opp_cpl_cp = (
                self._extract_opp_metrics_from_candidates(
                    board_before, opp_uci, precomputed_opp_eval
                )
            )
            used_precomputed = True

        if not used_precomputed:
            opp_nodes = PC_LIVE_OPP_NODES if self.live_mode else PC_TRAIN_OPP_NODES
            cands = self.engine.analyze_multipv(
                board_before,
                multipv=PC_TRAIN_OPP_MULTIPV,
                nodes=opp_nodes,
                populate_flags=False,
            )
            opp_best_cp, opp_second_cp, opp_fourth_cp, opp_cpl_cp = (
                self._extract_opp_metrics_from_candidates(board_before, opp_uci, cands)
            )

        in_book = False
        probe_likelihood: Optional[Sequence[float]] = None
        if self.probe_book is not None:
            try:
                probe_likelihood = self.probe_book.get_probe_likelihood(opp_uci, board_before)
            except Exception:
                probe_likelihood = None
            try:
                scratch = board_before.copy(stack=True)
                scratch.push(move)
                in_book = bool(self.probe_book.is_in_book(scratch))
            except Exception:
                in_book = False

        prev_dts = self.profiler.move_times
        prev_dt = prev_dts[-1] if prev_dts else None
        t_eff = max(1.0, float(base_time_sec) + 40.0 * max(0.0, float(increment_sec)))
        rolling_med = (
            statistics.median(prev_dts[-7:]) if prev_dts else (0.008 * t_eff)
        )

        state = self.profiler.update(
            board_before=board_before,
            opp_move=move,
            opp_cpl_cp=opp_cpl_cp,
            opp_best_cp=opp_best_cp,
            opp_second_cp=opp_second_cp,
            opp_fourth_cp=opp_fourth_cp,
            move_time_sec=move_time_sec,
            base_time_sec=base_time_sec,
            increment_sec=increment_sec,
            in_book=in_book,
            agent_left_book_first=self.agent_left_book_first,
            probe_likelihood=probe_likelihood,
        )

        self.last_opp_delta_eff = self.profiler.last_delta_eff
        self.last_opp_move_time_s = move_time_sec

        rem_s = (
            float(opp_rem_sec)
            if opp_rem_sec is not None
            else max(
                0.0,
                self.last_clock_telemetry.opp_rem_s
                - (float(move_time_sec) if move_time_sec is not None else 0.0)
                + float(increment_sec),
            )
        )

        tell = "any"
        panic = 0.0
        if state.clock_active and move_time_sec is not None:
            _, panic = _fallback_clock_tell(
                dt=move_time_sec,
                opp_rem_s=rem_s,
                base_time_s=base_time_sec,
                delta_eff=self.last_opp_delta_eff,
                prev_dt=prev_dt,
                prev_delta_eff=self.profiler.prev_delta_eff,
                recent_dts=self.profiler.move_times,
                rolling_median_s=rolling_med,
                blunder_streak=self.profiler.blunder_streak,
                ply=_estimate_ply(board_before),
                agent_eval_cp=self.prev_agent_eval or 0.0,
                clock_active=state.clock_active,
            )
            if self.cadence is not None:
                try:
                    tell = str(
                        self.cadence.classify_clock_tell(
                            human_move_time_sec=move_time_sec,
                            base_time_sec=base_time_sec,
                            increment_sec=increment_sec,
                            opp_cpl_cp=self.last_opp_delta_eff,
                            prev_move_times=prev_dts,
                        )
                    )
                except Exception:
                    tell, panic = _fallback_clock_tell(
                        dt=move_time_sec,
                        opp_rem_s=rem_s,
                        base_time_s=base_time_sec,
                        delta_eff=self.last_opp_delta_eff,
                        prev_dt=prev_dt,
                        prev_delta_eff=self.profiler.prev_delta_eff,
                        recent_dts=self.profiler.move_times,
                        rolling_median_s=rolling_med,
                        blunder_streak=self.profiler.blunder_streak,
                        ply=_estimate_ply(board_before),
                        agent_eval_cp=self.prev_agent_eval or 0.0,
                        clock_active=state.clock_active,
                    )
            else:
                tell, panic = _fallback_clock_tell(
                    dt=move_time_sec,
                    opp_rem_s=rem_s,
                    base_time_s=base_time_sec,
                    delta_eff=self.last_opp_delta_eff,
                    prev_dt=prev_dt,
                    prev_delta_eff=self.profiler.prev_delta_eff,
                    recent_dts=self.profiler.move_times,
                    rolling_median_s=rolling_med,
                    blunder_streak=self.profiler.blunder_streak,
                    ply=_estimate_ply(board_before),
                    agent_eval_cp=self.prev_agent_eval or 0.0,
                    clock_active=state.clock_active,
                )

        self.last_clock_telemetry = ClockTelemetry(
            opp_move_time_s=float(move_time_sec) if move_time_sec is not None else 0.0,
            opp_rem_s=rem_s,
            agent_rem_s=self.last_clock_telemetry.agent_rem_s,
            base_time_s=float(base_time_sec),
            inc_s=float(increment_sec),
            clock_enabled=move_time_sec is not None,
            rolling_median_s=rolling_med,
            blunder_streak=self.profiler.blunder_streak,
            panic_score=panic,
            clock_tell=tell,
            z_win=self.profiler.last_z_win,
            cadence_ratio=self.profiler.cadence_ratio,
        )
        setattr(state, "last_clock_tell", tell)
        setattr(state, "last_delta_eff", float(self.profiler.last_delta_eff))
        self.last_clock_tell = tell
        return state

    def _extract_opp_metrics_from_candidates(
        self,
        board_before: chess.Board,
        opp_uci: str,
        cands: Sequence[CandidateMove],
    ) -> tuple[float, Optional[float], Optional[float], float]:
        if not cands:
            return 0.0, None, None, 0.0
        best_cp = float(cands[0].score_cp)
        second_cp = float(cands[1].score_cp) if len(cands) >= 2 else None
        fourth_cp = (
            float(cands[3].score_cp)
            if len(cands) >= 4
            else (float(cands[-1].score_cp) if len(cands) >= 2 else None)
        )

        matched = next((c for c in cands if c.uci == opp_uci), None)
        if matched is not None:
            move_cp = float(matched.score_cp)
        else:
            eval_list = self.engine.analyze_multipv(
                board_before,
                multipv=1,
                nodes=PC_TRAIN_CHILD_NODES,
                searchmoves=[opp_uci],
                populate_flags=False,
            )
            move_cp = float(eval_list[0].score_cp) if eval_list else best_cp
        cpl_cp = max(0.0, best_cp - move_cp)
        return best_cp, second_cp, fourth_cp, cpl_cp

    def _update_confirmed_peak(self, v1: float, ply: int) -> None:
        if v1 >= WINNING_PEAK_INSTANT_CP:
            self.v_peak_conf = max(self.v_peak_conf, v1)
        if (
            self.prev_agent_eval is not None
            and self.prev_agent_eval >= WINNING_PEAK_CP
            and v1 >= WINNING_PEAK_CP
        ):
            self.v_peak_conf = max(self.v_peak_conf, min(self.prev_agent_eval, v1))
        self.prev_agent_eval = v1
        if v1 >= BM_MIN_EVAL_CP and self.ply_first_700 is None:
            self.ply_first_700 = ply

    def select_move(
        self,
        board: chess.Board,
        clock: Optional[ClockTelemetry] = None,
        deterministic: Optional[bool] = None,
        is_wac: bool = False,
        depth_override: Optional[int] = None,
        nodes_override: Optional[int] = None,
    ) -> AgentDecision:
        """Select a 100% legal FIDE move enforcing all P0-5, P0-6, P1-2 invariants."""
        t0 = time.perf_counter()
        if board.is_game_over():
            raise ValueError("Cannot call select_move on a finished board")

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("No legal moves available")

        use_det = self.deterministic if deterministic is None else bool(deterministic)
        eff_clock = clock if clock is not None else self.last_clock_telemetry
        agent_rem_s: Optional[float] = (
            float(clock.agent_rem_s)
            if (clock is not None and clock.clock_enabled)
            else None
        )
        inc_s = float(eff_clock.inc_s) if eff_clock.clock_enabled else 0.0
        emergency_blitz = (agent_rem_s is not None) and (agent_rem_s < EMERGENCY_BLITZ_SEC)
        is_pv1_only = self.mode in ("pv1", "serious")

        # 1. Root Stockfish Search (node-budgeted or decoupled movetime-capped)
        used_focused_pv1 = False
        if is_wac:
            used_focused_pv1 = True
            wac_depth = depth_override if depth_override is not None else WAC_DEPTH
            candidates = self.engine.analyze_multipv(
                board,
                multipv=1,
                nodes=nodes_override,
                depth=wac_depth if nodes_override is None else depth_override,
                populate_flags=True,
            )
        elif emergency_blitz and agent_rem_s is not None:
            used_focused_pv1 = True
            mt_ms = compute_emergency_movetime_ms(agent_rem_s, inc_s)
            candidates = self.engine.analyze_multipv(
                board,
                multipv=1,
                nodes=None,
                depth=None,
                movetime_ms=mt_ms,
                populate_flags=True,
            )
        elif is_pv1_only or self.profiler.state.shark_lock:
            used_focused_pv1 = True
            if self.live_mode and agent_rem_s is not None and depth_override is None and nodes_override is None:
                mt_ms = compute_serious_movetime_ms(agent_rem_s, inc_s)
                candidates = self.engine.analyze_multipv(
                    board,
                    multipv=1,
                    nodes=None,
                    depth=SERIOUS_DEPTH_CAP,
                    movetime_ms=mt_ms,
                    populate_flags=True,
                )
            else:
                candidates = self.engine.analyze_multipv(
                    board,
                    multipv=1,
                    nodes=nodes_override if nodes_override is not None else (None if depth_override is not None else PC_TRAIN_ROOT_NODES),
                    depth=depth_override,
                    populate_flags=True,
                )
        else:
            if self.live_mode and agent_rem_s is not None and depth_override is None and nodes_override is None:
                mt_ms = min(
                    LIVE_ROOT_MOVETIME_MAX_MS,
                    max(40, int(round(0.025 * agent_rem_s * 1000.0))),
                )
                candidates = self.engine.analyze_multipv(
                    board,
                    multipv=K_MULTIPV,
                    nodes=None,
                    depth=None,
                    movetime_ms=mt_ms,
                    populate_flags=True,
                )
            else:
                candidates = self.engine.analyze_multipv(
                    board,
                    multipv=K_MULTIPV,
                    nodes=nodes_override if nodes_override is not None else (None if depth_override is not None else PC_TRAIN_ROOT_NODES),
                    depth=depth_override,
                    populate_flags=True,
                )

        if not candidates:
            m0 = legal_moves[0]
            candidates = [
                CandidateMove(
                    uci=m0.uci(),
                    san=board.san(m0),
                    multipv_rank=1,
                    score_cp=0,
                    pv=[m0.uci()],
                    safe_mask=True,
                )
            ]

        v1 = float(candidates[0].score_cp)
        ply = _estimate_ply(board)
        if not is_wac:
            self._update_confirmed_peak(v1, ply)

        # 2. Serious-Mode Kill-Switch S_serious (Section 5.1, P0-5 / P0-6)
        disadvantage = v1 < SERIOUS_DISADVANTAGE_CP
        shark_lock = bool(self.profiler.state.shark_lock)
        ratchet_tripped = (not is_wac) and (
            (self.v_peak_conf >= RATCHET_PEAK_CP)
            and ((v1 < RATCHET_FLOOR_CP) or ((self.v_peak_conf - v1) >= RATCHET_MAX_DROP_CP))
        )
        halfmove_guard = (
            (board.halfmove_clock >= HALFMOVE_GUARD_WINNING and v1 >= HALFMOVE_GUARD_WINNING_CP)
            or (board.halfmove_clock >= HALFMOVE_GUARD_HARD)
        )
        serious_mode = (
            (self.mode == "serious")
            or disadvantage
            or shark_lock
            or emergency_blitz
            or ratchet_tripped
            or halfmove_guard
        )

        # Post-search focused MultiPV=1 re-search when serious_mode trips after an initial MultiPV=8 search
        if serious_mode and (not used_focused_pv1) and (not is_wac) and (not emergency_blitz):
            if self.live_mode and agent_rem_s is not None and depth_override is None and nodes_override is None:
                mt_ms = compute_serious_movetime_ms(agent_rem_s, inc_s)
                focused = self.engine.analyze_multipv(
                    board,
                    multipv=1,
                    nodes=None,
                    depth=SERIOUS_DEPTH_CAP,
                    movetime_ms=mt_ms,
                    populate_flags=True,
                )
            else:
                focused = self.engine.analyze_multipv(
                    board,
                    multipv=1,
                    nodes=nodes_override if nodes_override is not None else (None if depth_override is not None else PC_TRAIN_ROOT_NODES),
                    depth=depth_override,
                    populate_flags=True,
                )
            if focused:
                candidates = focused
                v1 = float(candidates[0].score_cp)
                if v1 >= WINNING_PEAK_INSTANT_CP:
                    self.v_peak_conf = max(self.v_peak_conf, v1)
                self.prev_agent_eval = v1
                if v1 >= BM_MIN_EVAL_CP and self.ply_first_700 is None:
                    self.ply_first_700 = ply

        # Anti-draw MultiPV=3 escalation when focused PV1 repeats/stalemates while winning
        if (
            (not is_wac)
            and len(candidates) == 1
            and v1 >= ANTI_DRAW_MASK_MIN_EVAL_CP
            and len(legal_moves) >= 2
        ):
            pv1_stale, pv1_insuff, pv1_rep = _move_creates_structural_draw(board, candidates[0].uci)
            if pv1_stale or pv1_insuff or pv1_rep:
                def _run_antidraw_search(mpv: int) -> list[CandidateMove]:
                    if emergency_blitz and agent_rem_s is not None:
                        return self.engine.analyze_multipv(
                            board,
                            multipv=mpv,
                            nodes=None,
                            depth=None,
                            movetime_ms=compute_emergency_movetime_ms(agent_rem_s, inc_s),
                            populate_flags=True,
                        )
                    if self.live_mode and agent_rem_s is not None and depth_override is None and nodes_override is None:
                        return self.engine.analyze_multipv(
                            board,
                            multipv=mpv,
                            nodes=None,
                            depth=SERIOUS_DEPTH_CAP,
                            movetime_ms=compute_serious_movetime_ms(agent_rem_s, inc_s),
                            populate_flags=True,
                        )
                    return self.engine.analyze_multipv(
                        board,
                        multipv=mpv,
                        nodes=nodes_override if nodes_override is not None else (None if depth_override is not None else PC_TRAIN_ROOT_NODES),
                        depth=depth_override,
                        populate_flags=True,
                    )

                esc_mpv = min(3, len(legal_moves))
                esc_cands = _run_antidraw_search(esc_mpv)
                if esc_cands:
                    candidates = esc_cands
                    if len(legal_moves) > esc_mpv and all(
                        any(_move_creates_structural_draw(board, c.uci)) for c in candidates
                    ):
                        wide_mpv = min(K_MULTIPV, len(legal_moves))
                        wide_cands = _run_antidraw_search(wide_mpv)
                        if wide_cands:
                            candidates = wide_cands
                    v1 = float(candidates[0].score_cp)
                    self.prev_agent_eval = v1

        v2 = float(candidates[1].score_cp) if len(candidates) >= 2 else v1

        # 3. Structural Anti-Draw & Safe Endgame BM Gate G_BM (P0-6, P1-2)
        draw_flags: list[bool] = []
        bm_window_ok = (
            (not is_wac)
            and (not serious_mode)
            and (self.mode in ("ragebait", "untrained"))
            and (v1 >= BM_MIN_EVAL_CP)
            and (board.halfmove_clock < BM_MAX_HALFMOVE)
            and (self.profiler.state.shark_prob < BM_MAX_SHARK_PROB)
            and (
                self.ply_first_700 is None
                or (ply - self.ply_first_700) <= BM_MAX_PLIES_SINCE_700
            )
        )

        for cand in candidates:
            is_stale, is_insuff, is_rep = _move_creates_structural_draw(board, cand.uci)
            cand.is_stalemate_after = is_stale
            cand.is_insufficient_after = is_insuff
            cand.creates_repetition_2 = is_rep
            creates_draw = is_stale or is_insuff or is_rep
            draw_flags.append(creates_draw)

            mate_le_5 = cand.mate_in is not None and 0 < cand.mate_in <= BM_MAX_MATE_MOVES
            is_bm_motif = cand.is_underpromotion_knight or cand.is_en_passant or mate_le_5
            eval_bm_ok = (cand.score_cp >= BM_MIN_Q_CP) or mate_le_5
            cand.bm_eligible = bool(bm_window_ok and (not creates_draw) and eval_bm_ok and is_bm_motif)

        # 4. Monotone Eval Safety Floor delta_max(b_t, V_1) & Single-Best-Move Tactical Override S_tac
        delta_max = compute_delta_max(self.profiler.state.probs, v1)
        uncalibrated = is_wac or (self.profiler.state.entropy > TAU_TAC_ENTROPY_FRAC * _LN4)
        tau_tac = TAU_TAC_UNCALIBRATED_CP if uncalibrated else TAU_TAC_DEFAULT_CP
        effective_tau_tac = (
            max(tau_tac, delta_max + 1.0)
            if ((not is_wac) and (not serious_mode) and (delta_max > 0.0))
            else tau_tac
        )
        forced_mate = v1 >= MATE_SCORE_BASE
        sharp_gap = (len(candidates) >= 2) and ((v1 - v2) >= effective_tau_tac)
        tactical_override = is_wac or forced_mate or sharp_gap

        # 5. Safe Mask with Universal Structural Anti-Draw Protection (Section 5.3, P0-6)
        need_anti_draw = (not is_wac) and (v1 >= ANTI_DRAW_MASK_MIN_EVAL_CP)
        best_non_draw_idx: Optional[int] = None
        if need_anti_draw and draw_flags[0]:
            non_draw = [
                j for j, c in enumerate(candidates)
                if (not draw_flags[j]) and c.score_cp >= 0
            ]
            if not non_draw:
                non_draw = [
                    j for j, c in enumerate(candidates)
                    if (not draw_flags[j]) and c.score_cp >= SERIOUS_DISADVANTAGE_CP
                ]
            if non_draw:
                best_non_draw_idx = max(non_draw, key=lambda j: candidates[j].score_cp)

        for i, cand in enumerate(candidates):
            cand.delta_self_eff = effective_cp_loss(v1, cand.score_cp)
            if is_pv1_only or serious_mode:
                target_idx = best_non_draw_idx if best_non_draw_idx is not None else 0
                cand.safe_mask = (i == target_idx)
            elif tactical_override:
                if is_wac:
                    cand.safe_mask = (i == 0)
                else:
                    target_idx = best_non_draw_idx if best_non_draw_idx is not None else 0
                    cand.safe_mask = (i == target_idx) or (
                        cand.bm_eligible and (not draw_flags[i])
                    )
            else:
                within_eval = ((v1 - cand.score_cp) <= delta_max) and (
                    cand.score_cp >= SERIOUS_DISADVANTAGE_CP
                )
                anti_draw_ok = (not draw_flags[i]) if need_anti_draw else True
                underpromo_ok = cand.bm_eligible if cand.is_underpromotion_knight else True
                if i == 0:
                    cand.safe_mask = anti_draw_ok
                else:
                    cand.safe_mask = bool(
                        (within_eval or cand.bm_eligible) and anti_draw_ok and underpromo_ok
                    )

        if (
            (not is_pv1_only)
            and (not serious_mode)
            and (not tactical_override)
            and need_anti_draw
            and draw_flags[0]
            and best_non_draw_idx is not None
        ):
            candidates[best_non_draw_idx].safe_mask = True

        # Guaranteed legal fallback: prefer best_non_draw_idx over drawing PV1 if safe_mask is ever empty
        if not any(c.safe_mask for c in candidates):
            fallback_idx = best_non_draw_idx if best_non_draw_idx is not None else 0
            candidates[fallback_idx].safe_mask = True

        # 6. Optional Safe Diagnostic Probe Book Lookup (Moves 1-4)
        probe_selected_idx: Optional[int] = None
        probe_banter_trigger: Optional[str] = None
        if (
            (not is_wac)
            and (not serious_mode)
            and (self.mode == "ragebait")
            and (self.probe_book is not None)
            and (v1 >= PROBE_MIN_EVAL_CP)
            and (ply <= PROBE_BOOK_MAX_PLY)
        ):
            try:
                probe_hit = self.probe_book.lookup(
                    board, belief=self.profiler.state, serious_mode=serious_mode
                )
            except Exception:
                probe_hit = None
            if isinstance(probe_hit, dict) and isinstance(probe_hit.get("uci"), str):
                p_uci = probe_hit["uci"]
                for idx, cand in enumerate(candidates):
                    if cand.uci == p_uci and cand.safe_mask:
                        probe_selected_idx = idx
                        probe_banter_trigger = str(probe_hit.get("banter_trigger", "") or "")
                        break
                if (
                    probe_selected_idx is None
                    and self.allow_bongcloud_opening
                    and p_uci == "e1e2"
                    and ply <= 4
                    and self.profiler.state.shark_prob < 0.15
                ):
                    try:
                        m_bc = chess.Move.from_uci(p_uci)
                        if m_bc in board.legal_moves:
                            candidates.append(
                                CandidateMove(
                                    uci=p_uci,
                                    san=board.san(m_bc),
                                    multipv_rank=len(candidates) + 1,
                                    score_cp=int(v1 - 140),
                                    pv=[p_uci],
                                    safe_mask=True,
                                )
                            )
                            probe_selected_idx = len(candidates) - 1
                            probe_banter_trigger = str(probe_hit.get("banter_trigger", "") or "")
                    except Exception:
                        pass

        num_safe = sum(1 for c in candidates if c.safe_mask)
        free_choice = (
            (probe_selected_idx is None)
            and (not is_wac)
            and (not serious_mode)
            and (not tactical_override or any(c.bm_eligible for c in candidates[1:]))
            and (self.mode in ("ragebait", "untrained"))
            and (num_safe >= 2)
        )

        # 7. Fast Node-Budgeted 2-Stage Poisoned-Candy Evaluation (Skip Gate — P0-4)
        if self.use_poisoned_candy and free_choice and (not emergency_blitz):
            self.engine.evaluate_poisoned_candy(
                board=board,
                candidates=candidates,
                belief_probs=self.profiler.state.probs,
                delta_max_cp=delta_max,
                child_nodes=PC_LIVE_CHILD_NODES if self.live_mode else PC_TRAIN_CHILD_NODES,
                bait_nodes=PC_LIVE_BAIT_NODES if self.live_mode else PC_TRAIN_BAIT_NODES,
            )

        # 8. Feature Extraction & Decoupled Actor/Critic Inference
        features, valid_mask = extract_candidate_features(
            board=board,
            candidates=candidates,
            belief_state=self.profiler.state,
            clock=eff_clock,
            v_peak_conf=self.v_peak_conf,
            drama_accumulated=self.drama_accumulated,
            delta_max_cp=delta_max,
        )
        safe_mask_arr = np.zeros((K_MULTIPV,), dtype=np.bool_)
        for i, cand in enumerate(candidates[:K_MULTIPV]):
            safe_mask_arr[i] = bool(cand.safe_mask) and bool(valid_mask[i])
        if not safe_mask_arr.any():
            safe_mask_arr[0] = True

        self.last_features = features
        self.last_valid_mask = valid_mask
        self.last_safe_mask = safe_mask_arr

        chosen_idx = 0
        log_prob = 0.0
        entropy = 0.0
        value_symlog = 0.0

        with torch.no_grad():
            x_t = torch.from_numpy(features).to(device=self.device, dtype=torch.float32)
            valid_t = torch.from_numpy(valid_mask).to(device=self.device)
            safe_t = torch.from_numpy(safe_mask_arr).to(device=self.device)

            if self.value_net is not None and (not is_wac) and (not emergency_blitz):
                value_symlog = float(self.value_net(x_t, valid_mask=valid_t).item())

            if probe_selected_idx is not None:
                chosen_idx = probe_selected_idx
            elif free_choice and self.policy_net is not None:
                act_t, lp_t, ent_t, _ = self.policy_net.act(
                    x_t,
                    safe_t,
                    deterministic=use_det,
                    valid_mask=valid_t,
                )
                chosen_idx = int(act_t.item())
                log_prob = float(lp_t.item())
                entropy = float(ent_t.item())
            else:
                # Pick first safe candidate (PV1 unless PV1 created a draw while another was safe)
                chosen_idx = next((i for i, c in enumerate(candidates) if c.safe_mask), 0)

        # Final 100% FIDE legality safeguard
        if not (0 <= chosen_idx < len(candidates)):
            chosen_idx = 0
        chosen_cand = candidates[chosen_idx]
        try:
            chosen_move = chess.Move.from_uci(chosen_cand.uci)
            if chosen_move not in board.legal_moves:
                chosen_idx = 0
                chosen_cand = candidates[0]
                chosen_move = chess.Move.from_uci(chosen_cand.uci)
                if chosen_move not in board.legal_moves:
                    chosen_move = legal_moves[0]
                    chosen_cand = CandidateMove(
                        uci=chosen_move.uci(),
                        san=board.san(chosen_move),
                        multipv_rank=1,
                        score_cp=int(v1),
                        pv=[chosen_move.uci()],
                        safe_mask=True,
                    )
        except Exception:
            chosen_move = legal_moves[0]
            chosen_cand = CandidateMove(
                uci=chosen_move.uci(),
                san=board.san(chosen_move),
                multipv_rank=1,
                score_cp=int(v1),
                pv=[chosen_move.uci()],
                safe_mask=True,
            )

        # Track whether agent deviated from book first
        if self.probe_book is not None and not self.agent_left_book_first and ply <= 18:
            try:
                was_in = bool(self.probe_book.is_in_book(board))
                if was_in:
                    sc = board.copy(stack=True)
                    sc.push(chosen_move)
                    if not self.probe_book.is_in_book(sc):
                        self.agent_left_book_first = True
            except Exception:
                pass

        # 9. Cadence Regime, Delay & Optional Banter Selection
        regime, delay_s = _fallback_regime_and_delay(
            cand=chosen_cand,
            clock_tell=eff_clock.clock_tell,
            agent_rem_s=agent_rem_s,
            opp_rem_s=eff_clock.opp_rem_s,
            base_time_s=eff_clock.base_time_s,
            inc_s=inc_s,
            serious_mode=serious_mode,
            last_opp_delta_eff=self.last_opp_delta_eff,
            prev_agent_had_bait=self.prev_agent_had_bait,
            gamma_t=self.profiler.last_gamma,
            rng=self.rng,
        )
        if self.cadence is not None and not is_wac:
            try:
                delay_s = float(
                    self.cadence.compute_bot_delay(
                        move_info=chosen_cand,
                        clock_tell=eff_clock.clock_tell,
                        belief=self.profiler.state.probs,
                        agent_clock_sec=agent_rem_s,
                        serious_mode=serious_mode,
                        rng=self.rng,
                    )
                )
            except Exception:
                pass

        banter: Optional[BanterEvent] = None
        if self.banter_engine is not None and (not is_wac) and (not emergency_blitz):
            trigger = self._select_banter_trigger(
                chosen_cand=chosen_cand,
                serious_mode=serious_mode,
                probe_trigger=probe_banter_trigger,
            )
            if trigger is not None:
                try:
                    banter = self.banter_engine.select_banter(
                        trigger_event=trigger,
                        target_tier=self.profiler.state.map_tier,
                        clock_tell=eff_clock.clock_tell,
                        rng=self.rng,
                    )
                    if isinstance(banter, BanterEvent):
                        banter.ply = ply
                        banter.move_uci = chosen_cand.uci
                        banter.eval_cp = chosen_cand.score_cp
                except Exception:
                    banter = None

        self.prev_agent_had_bait = bool(chosen_cand.has_bait)
        compute_ms = (time.perf_counter() - t0) * 1000.0

        decision = AgentDecision(
            move_uci=chosen_cand.uci,
            move_san=chosen_cand.san or board.san(chosen_move),
            chosen_index=chosen_idx,
            candidates=candidates,
            serious_mode=serious_mode,
            tactical_override=tactical_override,
            free_choice=free_choice,
            delta_max_cp=delta_max,
            best_eval_cp=int(v1),
            chosen_eval_cp=int(chosen_cand.score_cp),
            log_prob=log_prob,
            value_symlog=value_symlog,
            entropy=entropy,
            delay_s=delay_s,
            clock_regime=regime,
            banter=banter,
            compute_ms=compute_ms,
        )
        self.last_decision = decision
        return decision

    def _select_banter_trigger(
        self,
        chosen_cand: CandidateMove,
        serious_mode: bool,
        probe_trigger: Optional[str],
    ) -> Optional[str]:
        if probe_trigger:
            return probe_trigger
        if chosen_cand.is_underpromotion_knight and chosen_cand.bm_eligible:
            return "knight_underpromotion"
        if chosen_cand.is_en_passant and chosen_cand.bm_eligible:
            return "en_passant_bm"
        if chosen_cand.mate_in is not None and 0 < chosen_cand.mate_in <= 3:
            return "mate_threat"
        if chosen_cand.has_bait and not serious_mode:
            return "poisoned_candy_bait"
        if self.last_opp_delta_eff >= 180.0:
            return "blunder_punish"
        if serious_mode and self.profiler.state.shark_lock:
            return "serious_mode_shark"
        return None
