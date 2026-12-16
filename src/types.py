"""Canonical shared dataclass contracts for RageBaitChessRL."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from src.config import TIER_ELO_MIDPOINTS, TIERS, UNIFORM_PRIOR


@dataclass
class CandidateMove:
    """A single Stockfish MultiPV candidate move with tactical & Poisoned-Candy features."""

    uci: str
    san: str = ""
    multipv_rank: int = 1
    score_cp: int = 0
    mate_in: Optional[int] = None
    depth: int = 0
    nodes: int = 0
    pv: list[str] = field(default_factory=list)

    # Tactical / board geometry flags
    is_capture: bool = False
    is_check: bool = False
    is_en_passant: bool = False
    is_castling: bool = False
    is_underpromotion_knight: bool = False
    captured_value: float = 0.0
    moved_piece_value: float = 0.0
    creates_repetition_2: bool = False
    is_stalemate_after: bool = False
    is_insufficient_after: bool = False

    # Poisoned-Candy & safety mask outputs
    delta_self_eff: float = 0.0
    expected_blunder: float = 0.0
    poisoned_candy: float = 0.0
    refutation_narrowness: float = 0.0
    max_greedy_prob: float = 0.0
    best_reply_prob: float = 0.0
    has_bait: bool = False
    safe_mask: bool = True
    bm_eligible: bool = False


@dataclass
class BayesianState:
    """Live 4-tier Bayesian opponent belief state with Shark hysteresis & CUSUM buffers."""

    probs: list[float] = field(default_factory=lambda: list(UNIFORM_PRIOR))
    shark_lock: bool = False
    shark_exit_streak: int = 0
    move_count: int = 0
    nontrivial_deltas: list[float] = field(default_factory=list)
    nontrivial_gammas: list[float] = field(default_factory=list)
    book_exit_recorded: bool = False
    agent_left_book_first: bool = False
    cusum_triggered: bool = False
    clock_active: bool = False

    @property
    def shark_prob(self) -> float:
        return float(self.probs[3])

    @property
    def expected_elo(self) -> float:
        return sum(p * mu for p, mu in zip(self.probs, TIER_ELO_MIDPOINTS))

    @property
    def entropy(self) -> float:
        return -sum(p * math.log(p) for p in self.probs if p > 1e-12)

    @property
    def map_tier_index(self) -> int:
        return max(range(len(self.probs)), key=lambda i: self.probs[i])

    @property
    def map_tier(self) -> str:
        return TIERS[self.map_tier_index]


@dataclass
class ClockTelemetry:
    """Opponent & agent clock telemetry, panic score, and cadence regime."""

    opp_move_time_s: float = 0.0
    opp_rem_s: float = 300.0
    agent_rem_s: float = 300.0
    base_time_s: float = 300.0
    inc_s: float = 0.0
    clock_enabled: bool = True
    rolling_median_s: float = 2.4
    blunder_streak: int = 0
    panic_score: float = 0.0
    clock_tell: str = "any"
    z_win: float = -5.0
    cadence_ratio: float = 1.0
    agent_regime: str = "NORMAL"
    agent_delay_s: float = 0.0


@dataclass
class BanterEvent:
    """Structured psychological banter trigger emitted during live or simulated play."""

    ply: int
    trigger_tag: str
    clock_tell: str = "any"
    tier_estimate: str = "Intermediate"
    text: str = ""
    move_uci: str = ""
    eval_cp: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    mood: str = "smug"
    pillar: str = ""


@dataclass
class AgentDecision:
    """Complete decision record produced by the hybrid search + RL policy brain."""

    move_uci: str
    move_san: str = ""
    chosen_index: int = 0
    candidates: list[CandidateMove] = field(default_factory=list)
    serious_mode: bool = False
    tactical_override: bool = False
    free_choice: bool = False
    delta_max_cp: float = 0.0
    best_eval_cp: int = 0
    chosen_eval_cp: int = 0
    log_prob: float = 0.0
    value_symlog: float = 0.0
    entropy: float = 0.0
    delay_s: float = 0.0
    clock_regime: str = "NORMAL"
    banter: Optional[BanterEvent] = None
    compute_ms: float = 0.0
    opening_name: str = ""
    bot_mood: str = "smug"
    bm_promotions_done: int = 0
    banter_text: str = ""
    banter_debug: Optional[dict[str, Any]] = None


@dataclass
class Transition:
    """Single RL rollout transition for decoupled Actor-Critic PPO training."""

    features: Any  # np.ndarray of shape (K_MULTIPV, D_IN), float32
    valid_mask: Any  # np.ndarray of shape (K_MULTIPV,), bool
    safe_mask: Any  # np.ndarray of shape (K_MULTIPV,), bool
    action_idx: int
    log_prob: float
    value_symlog: float
    reward: float
    done: bool
    free_choice: bool
    reward_breakdown: dict[str, float] = field(default_factory=dict)
    ply: int = 0
    move_uci: str = ""


@dataclass
class EpisodeResult:
    """End-of-game episode summary, forensic metrics, and legal PGN record."""

    episode_id: str
    opponent_tier: str
    opponent_skill: int
    agent_color: str
    outcome: str  # "win" | "draw" | "loss"
    termination: str
    plies: int
    total_reward: float
    terminal_reward: float
    trap_reward: float = 0.0
    drama_reward: float = 0.0
    bm_reward: float = 0.0
    confirmed_peak_cp: float = -10000.0
    draw_from_winning: bool = False
    loss_from_winning: bool = False
    final_belief: list[float] = field(default_factory=lambda: list(UNIFORM_PRIOR))
    move10_predicted_tier: Optional[str] = None
    pgn: str = ""
    transitions: list[Transition] = field(default_factory=list)
    banter_events: list[BanterEvent] = field(default_factory=list)
    elapsed_s: float = 0.0
