"""Canonical shared configuration and mathematical constants for RageBaitChessRL.

Directly encodes ``research/RL_PSYCH_MATH.md`` v2.0 (all P0-1..P0-7 and P1-1..P1-4 invariants).
"""

from __future__ import annotations

import math
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Filesystem Paths & Cross-Platform Stockfish Resolution (T-095)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
BIN_DIR: Path = PROJECT_ROOT / "bin"


def _is_executable_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if not sys.platform.startswith("win"):
        return os.access(str(path), os.X_OK)
    return True


def resolve_stockfish_path(
    env_path: Optional[str] = None,
    *,
    strict: bool = True,
) -> Path:
    """Resolve Stockfish binary path across Windows and POSIX/Docker environments.

    Fail-fast when ``STOCKFISH_PATH`` is explicitly set to a missing or non-executable path.
    """
    raw_env = os.environ.get("STOCKFISH_PATH") if env_path is None else env_path
    if raw_env is not None and raw_env.strip() != "":
        explicit = Path(raw_env.strip())
        if not explicit.is_file():
            if strict:
                raise FileNotFoundError(
                    f"Explicit STOCKFISH_PATH does not exist or is not a file: {explicit}"
                )
            return explicit
        if not sys.platform.startswith("win") and not os.access(str(explicit), os.X_OK):
            if strict:
                raise PermissionError(
                    f"Explicit STOCKFISH_PATH is not executable: {explicit}"
                )
            return explicit
        return explicit

    candidates: list[Path] = []
    if sys.platform.startswith("win"):
        candidates.append(BIN_DIR / "stockfish.exe")
        which_win = shutil.which("stockfish")
        if which_win:
            candidates.append(Path(which_win))
    else:
        which_posix = shutil.which("stockfish")
        if which_posix:
            candidates.append(Path(which_posix))
        candidates.extend(
            [
                Path("/usr/games/stockfish"),
                Path("/usr/bin/stockfish"),
                Path("/usr/local/bin/stockfish"),
                BIN_DIR / "stockfish",
            ]
        )

    for candidate in candidates:
        if _is_executable_file(candidate):
            return candidate

    for fallback in (BIN_DIR / "stockfish", BIN_DIR / "stockfish.exe"):
        if _is_executable_file(fallback):
            return fallback

    if strict:
        raise FileNotFoundError(
            "Stockfish binary not found. Set STOCKFISH_PATH, install stockfish on PATH "
            "(/usr/games/stockfish), or place binary in bin/."
        )
    return BIN_DIR / ("stockfish.exe" if sys.platform.startswith("win") else "stockfish")


def _default_stockfish_path() -> Path:
    try:
        return resolve_stockfish_path(strict=False)
    except Exception:
        return BIN_DIR / ("stockfish.exe" if sys.platform.startswith("win") else "stockfish")


STOCKFISH_PATH: Path = _default_stockfish_path()
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
GAOKAO_GAMES_DIR: Path = ARTIFACTS_DIR / "gaokao_games"
ELO_TILT_STATS_PATH: Path = DATA_DIR / "elo_tilt_stats.json"
TRANSCRIPT_CORPUS_PATH: Path = DATA_DIR / "transcript_corpus.json"

# ---------------------------------------------------------------------------
# Skill Tiers & Win-Probability Linearization (Section 1.1)
# ---------------------------------------------------------------------------
TIERS: tuple[str, ...] = ("Beginner", "Intermediate", "Club", "Shark")
NUM_TIERS: int = len(TIERS)
TIER_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(TIERS)}
TIER_ELO_MIDPOINTS: tuple[float, ...] = (600.0, 1100.0, 1700.0, 2300.0)
TIER_ELO_BANDS: tuple[tuple[int, int], ...] = (
    (400, 800),
    (800, 1400),
    (1400, 2000),
    (2000, 3500),
)
UNIFORM_PRIOR: tuple[float, ...] = (0.25, 0.25, 0.25, 0.25)

# Lichess win-probability sigmoid W(v) = 1 / (1 + exp(-WIN_PROB_K * v))
WIN_PROB_K: float = 0.00368208
WIN_PROB_SCALE: float = 4.0 / WIN_PROB_K  # 1086.34249...

# Mate score mapping: forced mates ALWAYS satisfy abs(score_cp) >= MATE_SCORE_BASE (10000),
# while non-mate centipawn scores are clamped to [-9999, +9999].
# Shorter forced mates score strictly higher (e.g. M1 -> +10990, M2 -> +10980, M100+ -> +10000).
MATE_SCORE_BASE: int = 10000
MATE_SCORE_BONUS_MAX: int = 1000
MATE_SCORE_STEP: int = 10
CP_NON_MATE_CLAMP: int = 9999

# Standard piece values indexed by python-chess PieceType (1=P, 2=N, 3=B, 4=R, 5=Q, 6=K)
PIECE_VALUES: dict[int, float] = {
    1: 1.0,
    2: 3.0,
    3: 3.0,
    4: 5.0,
    5: 9.0,
    6: 0.0,
}

# ---------------------------------------------------------------------------
# Feature Tensor Dimensions & MultiPV Width (Section 6.1)
# ---------------------------------------------------------------------------
D_GLOBAL: int = 32
D_CAND: int = 24
D_IN: int = D_GLOBAL + D_CAND  # 56
K_MULTIPV: int = 8

assert D_IN == 56, "D_IN must equal D_GLOBAL (32) + D_CAND (24) = 56"

# ---------------------------------------------------------------------------
# Bayesian Opponent Calibration Tables (Sections 1.2 - 1.3, P0-3 / P1-3)
# ---------------------------------------------------------------------------
OPENING_PRIOR_WHITE: dict[str, tuple[float, float, float, float]] = {
    "e2e4": (0.700, 0.625, 0.592, 0.388),
    "d2d4": (0.120, 0.228, 0.318, 0.365),
    "c2c4": (0.118, 0.032, 0.025, 0.042),
    "g1f3": (0.015, 0.040, 0.025, 0.080),
    "b2b3": (0.007, 0.015, 0.010, 0.105),
    "other": (0.040, 0.060, 0.030, 0.020),
}

OPENING_PRIOR_BLACK_VS_E4: dict[str, tuple[float, float, float, float]] = {
    "e7e5": (0.655, 0.361, 0.233, 0.280),
    "c7c5": (0.024, 0.072, 0.122, 0.360),
    "e7e6": (0.048, 0.337, 0.078, 0.090),
    "c7c6": (0.143, 0.096, 0.189, 0.075),
    "d7d6": (0.048, 0.048, 0.289, 0.035),
    "g7g6": (0.012, 0.024, 0.033, 0.115),
    "other": (0.070, 0.062, 0.056, 0.045),
}

OPENING_PRIOR_BLACK_VS_D4: dict[str, tuple[float, float, float, float]] = {
    "d7d5": (0.680, 0.530, 0.310, 0.240),
    "g8f6": (0.100, 0.200, 0.250, 0.620),
    "d7d6": (0.060, 0.080, 0.210, 0.030),
    "b7b6": (0.030, 0.030, 0.160, 0.020),
    "e7e6": (0.040, 0.060, 0.030, 0.050),
    "other": (0.090, 0.100, 0.040, 0.040),
}

# Active diagnostic probes (Moves 2-6): prefix UCI tuple -> (probe_move_uci, refutation_ucis, max_shark_prob)
ACTIVE_PROBES: dict[str, dict[str, object]] = {
    "vienna_gambit": {
        "prefix": ("e2e4", "e7e5", "b1c3", "g8f6"),
        "move": "f2f4",
        "refutations": ("d7d5",),
        "max_shark_prob": 1.0,
    },
    "fried_liver": {
        "prefix": ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"),
        "move": "f3g5",
        "refutations": ("d7d5",),
        "max_shark_prob": 1.0,
    },
    "scotch_gambit": {
        "prefix": ("e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4"),
        "move": "f1c4",
        "refutations": ("g8f6", "f8c5"),
        "max_shark_prob": 1.0,
    },
    "smith_morra": {
        "prefix": ("e2e4", "c7c5", "d2d4", "c5d4"),
        "move": "c2c3",
        "refutations": ("d4c3", "g8f6"),
        "max_shark_prob": 1.0,
    },
    "wayward_queen": {
        "prefix": ("e2e4", "e7e5"),
        "move": "d1h5",
        "refutations": ("b8c6",),
        "max_shark_prob": 0.25,
    },
}

PROBE_RESPONSE_LIKELIHOOD: dict[str, tuple[float, float, float, float]] = {
    "Refute": (0.100, 0.320, 0.720, 0.960),
    "Sideline": (0.280, 0.400, 0.220, 0.036),
    "FallIntoTrap": (0.620, 0.280, 0.060, 0.004),
}
PROBE_REFUTE_MAX_CP: float = 15.0
PROBE_SIDELINE_MAX_CP: float = 100.0
PROBE_MIN_EVAL_CP: float = -40.0

# Capped asymmetric Masters-book exit term (P0-3)
# Disabled while ProbeBook only indexes 24 lines (re-enable only with ECO/Polyglot book)
BOOK_EXIT_MU: tuple[float, ...] = (2.6, 4.3, 6.5, 9.4)
BOOK_EXIT_SIGMA: tuple[float, ...] = (1.1, 1.3, 1.5, 1.7)
BOOK_EXIT_WEIGHT: float = 0.0
BOOK_EXIT_MIN_LLR: float = -1.2
BOOK_EXIT_CENSOR_MOVE: int = 10

# Jacobian Fisher-information floor for CPL/CUSUM updates: 4*W(v)*(1-W(v)) >= 0.50 <=> |best_cp| <= 480 cp
BAYES_EVAL_INFO_MIN: float = 0.50

# Complexity-conditioned 3-component hyperexponential CP-loss mixture (Section 1.2B)
# Calibrated in win-prob-linearized delta_eff space (bayesian_profiler.py:250):
#   Beginner (~111 cp) | Intermediate (~61 cp) | Club (~21 cp) | Shark/SF20 (~2.7 cp)
#   Outlier-safe b2 tails prevent single QRE blunders from flipping Club/Intermediate.
CP_MIX_PI_BASE: tuple[tuple[float, float, float], ...] = (
    (0.17, 0.09, 0.74),  # Beginner (600 Elo)
    (0.03, 0.90, 0.07),  # Intermediate (1100 Elo)
    (0.32, 0.63, 0.05),  # Club (1700 Elo)
    (0.90, 0.09, 0.01),  # Shark / Stockfish Skill 20
)
CP_MIX_BETA: tuple[tuple[float, float, float], ...] = (
    (2.0, 39.0, 145.0),  # E[Delta_eff] = 111.2 cp
    (2.5, 53.0, 185.0),  # E[Delta_eff] =  60.7 cp
    (1.0, 22.0, 130.0),  # E[Delta_eff] =  20.7 cp
    (2.2, 10.5, 75.0),   # Widened Shark tail (T-020) reducing Club FP
)
CP_MIX_KAPPA: tuple[float, ...] = (0.55, 0.35, 0.15, 0.03)
GAMMA_MIN: float = 0.5
GAMMA_MAX: float = 2.5
GAMMA_BASE: float = 0.8

# Tail-safe, clock-gated telemetry likelihood (Section 1.2C, P0-3, T-024)
CLOCK_WEIGHT_HUMAN: float = 0.12
CLOCK_MIN_MEDIAN_S: float = 0.25
CLOCK_MIN_STD_S: float = 0.15
CLOCK_STD_MIN_MOVES: int = 3
CLOCK_WIN_MIN: float = -6.8
CLOCK_WIN_MAX: float = -2.5
CLOCK_SIGMA_POOLED: float = 1.35
CLOCK_MU_OPEN: tuple[float, ...] = (-5.09, -5.07, -5.01, -5.73)
CLOCK_MU_MID: tuple[float, ...] = (-4.86, -4.78, -4.82, -4.75)
CLOCK_MU_CAD: tuple[float, ...] = (-0.17, -0.51, 0.04, -0.94)
CLOCK_SIGMA_CAD: float = 0.45
CLOCK_CAD_CLIP: tuple[float, float] = (-2.0, 1.0)
CLOCK_CADENCE_MOVE: int = 13
CLOCK_OPENING_MAX_MOVE: int = 8

# HMM drift, anti-lockout floor, and Dual-Trigger Shark CUSUM (Section 1.3, P1-3, T-020)
HMM_DRIFT_ETA: float = 0.035
HMM_DRIFT_PI: tuple[float, ...] = (0.20, 0.25, 0.25, 0.30)
BELIEF_FLOOR_EPS: tuple[float, ...] = (0.01, 0.01, 0.01, 0.02)
BELIEF_FLOOR_SUM: float = sum(BELIEF_FLOOR_EPS)  # 0.05
NONTRIVIAL_RECAPTURE_WEIGHT: float = 0.20
CUSUM_NONTRIVIAL_WEIGHT_MIN: float = 0.50
CUSUM_TAC_WINDOW: int = 5
CUSUM_TAC_MEAN_CP: float = 5.5
CUSUM_TAC_GAMMA_MIN: float = 1.10
CUSUM_TAC_MOVE_CP: float = 5.5
CUSUM_TAC_COUNT_MIN: int = 4
CUSUM_POS_WINDOW: int = 7
CUSUM_POS_MEAN_CP: float = 4.0
CUSUM_POS_MAX_CP: float = 12.0
CUSUM_SHARK_RESET: float = 0.65

# ---------------------------------------------------------------------------
# Node-Budgeted 2-Stage Poisoned-Candy Budgets & QRE Params (Section 2, P0-4)
# ---------------------------------------------------------------------------
PC_MAX_CANDIDATES: int = 6  # M <= 6 (PV1 + up to 5 pre-ranked safe candidates)
PROBE_BOOK_MAX_PLY: int = 8  # Moves 1-4 only; frees Moves 5+ for RL policy_net
PC_TRAIN_ROOT_NODES: int = 24000
PC_TRAIN_CHILD_MULTIPV: int = 3
PC_TRAIN_CHILD_NODES: int = 3500
PC_TRAIN_BAIT_TOP_G: int = 2
PC_TRAIN_BAIT_NODES: int = 3000
PC_TRAIN_OPP_MULTIPV: int = 4
PC_TRAIN_OPP_NODES: int = 12000

PC_LIVE_MAX_CANDIDATES: int = 3
PC_LIVE_CHILD_NODES: int = 4000
PC_LIVE_BAIT_NODES: int = 2500
PC_LIVE_OPP_NODES: int = 15000
PC_LIVE_DEADLINE_MS: float = 400.0
PC_LIVE_MIN_CLOCK_SEC: float = 30.0

PC_LAMBDA_BY_TIER: tuple[float, ...] = (0.004, 0.010, 0.022, 0.055)
PC_BETA_TEMPT_BY_TIER: tuple[float, ...] = (1.40, 1.05, 0.65, 0.20)
PC_ETA_SELF_BY_TIER: tuple[float, ...] = (0.60, 1.00, 1.80, 4.00)
PC_NARROW_WEIGHT: float = 0.35
PC_BAIT_MIN_CAP_VAL: float = 3.0
PC_BAIT_MIN_OPP_BLUNDER_CP: float = 180.0

# ---------------------------------------------------------------------------
# Clock & Cadence Disrespect Policy (Section 3, P0-4 / P0-5)
# ---------------------------------------------------------------------------
CLOCK_TELLS: tuple[str, ...] = (
    "rage_premove",
    "blunder_panic",
    "long_tank",
    "snap_move",
    "any",
)
CLOCK_TELL_INDEX: dict[str, int] = {t: i for i, t in enumerate(CLOCK_TELLS)}
CLOCK_REGIMES: tuple[str, ...] = (
    "EMERGENCY_BLITZ",
    "SERIOUS_FAST",
    "MOCK_THINK_BM",
    "SNAP_DISRESPECT",
    "PREMOVE_DISRUPT",
    "CLOCK_SQUEEZE",
    "NORMAL",
)

EMERGENCY_BLITZ_SEC: float = 15.0
HARD_FLAG_SAFETY_SEC: float = 10.0
HARD_FLAG_CAP_SEC: float = 0.10
NORMAL_CAP_MAX_SEC: float = 6.0
EMERGENCY_MOVETIME_MIN_MS: int = 40
EMERGENCY_MOVETIME_MAX_MS: int = 200
SERIOUS_MOVETIME_MAX_MS: int = 1500
SERIOUS_DEPTH_CAP: int = 18
LIVE_ROOT_MOVETIME_MAX_MS: int = 350
SNAP_MOVETIME_MS: int = 60

# ---------------------------------------------------------------------------
# Composite Reward & Anti-Reward-Hacking (Section 4, P0-1 / P0-2 / P1-1 / P1-2)
# ---------------------------------------------------------------------------
WIN_REWARD: float = 100.0
QUICK_COLLAPSE_BONUS: float = 12.0
QUICK_COLLAPSE_MAX_PLY: int = 24
DRAW_FROM_WINNING_PENALTY: float = -1000.0
LOSS_FROM_WINNING_PENALTY: float = -1200.0  # Strictly worse than DRAW_FROM_WINNING_PENALTY
LOSS_NORMAL_PENALTY: float = -120.0
DRAW_NON_SHARK_PENALTY: float = -15.0
DRAW_SHARK_BONUS: float = 10.0

assert LOSS_FROM_WINNING_PENALTY < DRAW_FROM_WINNING_PENALTY < LOSS_NORMAL_PENALTY < WIN_REWARD

WINNING_PEAK_CP: float = 300.0
WINNING_PEAK_INSTANT_CP: float = 500.0
POTENTIAL_SCALE: float = 40.0
GAMMA_RL: float = 0.99
GAE_LAMBDA: float = 0.95

SELF_LOSS_COEF_LOW: float = 0.02
SELF_LOSS_COEF_HIGH: float = 0.15
SELF_LOSS_HIGH_EVAL_CP: float = 500.0

# Episode style caps (total <= 51.0 << +100.0 Win; -1000 + 51 = -949 << +100)
EPISODE_TRAP_CAP: float = 35.0
EPISODE_DRAMA_CAP: float = 8.0
EPISODE_BM_CAP: float = 8.0
EPISODE_STYLE_CAP: float = EPISODE_TRAP_CAP + EPISODE_DRAMA_CAP + EPISODE_BM_CAP  # 51.0
STEP_TRAP_CAP: float = 15.0
TRAP_REWARD_SLOPE: float = 0.10
TRAP_MIN_OPP_BLUNDER_CP: float = 30.0
TRAP_MIN_PC: float = 20.0
TRAP_MIN_NU: float = 0.30

DRAMA_MAX_SELF_LOSS_CP: float = 25.0
DRAMA_MIN_Q_CP: float = -30.0
DRAMA_MAX_EVAL_CP: float = 350.0

BM_MIN_EVAL_CP: float = 700.0
BM_MIN_Q_CP: float = 650.0
BM_MAX_MATE_MOVES: int = 5
BM_MAX_PLIES_SINCE_700: int = 16
BM_MAX_HALFMOVE: int = 35
BM_MAX_SHARK_PROB: float = 0.35
BM_REWARD_CHECKMATE_MOTIF: float = 8.0
BM_REWARD_EP_OR_UNDERPROMO: float = 5.0
BM_REWARD_SAC_MATE: float = 4.0

# Continuous winning conversion / stalling tax (P0-2)
CONVERSION_TAX_WINNING: float = 0.15  # +300 <= V < +700
CONVERSION_TAX_CRUSHING: float = 0.75  # V >= +700 and ply - ply_first_700 > 8
CONVERSION_TAX_CRUSHING_GRACE_PLIES: int = 8

# ---------------------------------------------------------------------------
# Hard Eval Safety Floor, Serious Mode Kill-Switch, & WAC Override (Section 5)
# ---------------------------------------------------------------------------
SERIOUS_DISADVANTAGE_CP: float = -50.0
SHARK_LOCK_ENTER: float = 0.55
SHARK_LOCK_ENTER_IMMEDIATE: float = 0.72
SHARK_LOCK_ENTER_STREAK: int = 2
SHARK_LOCK_EXIT: float = 0.35
SHARK_LOCK_EXIT_STREAK: int = 2
RATCHET_PEAK_CP: float = 300.0
RATCHET_FLOOR_CP: float = 250.0
RATCHET_MAX_DROP_CP: float = 120.0
HALFMOVE_GUARD_WINNING: int = 50
HALFMOVE_GUARD_WINNING_CP: float = 200.0
HALFMOVE_GUARD_HARD: int = 70

TAU_TAC_DEFAULT_CP: float = 100.0
TAU_TAC_UNCALIBRATED_CP: float = 70.0
TAU_TAC_ENTROPY_FRAC: float = 0.90
WAC_DEPTH: int = 16
WAC_DEPTH_MAX: int = 18
WAC_MOVETIME_MIN_MS: int = 250

DELTA_TIER_CP: tuple[float, ...] = (90.0, 65.0, 40.0, 0.0)
ANTI_DRAW_MASK_MIN_EVAL_CP: float = 150.0


# ---------------------------------------------------------------------------
# Structured Model, PPO, & Engine Config Dataclasses (Section 6, P0-7 / P1-4)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PolicyNetConfig:
    """Decoupled Actor (RageBaitPolicyNet): 297,857 exact parameters."""

    d_in: int = D_IN
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 256
    head_hidden: int = 64
    dropout: float = 0.0
    activation: str = "gelu"
    norm_first: bool = True
    enable_nested_tensor: bool = False


@dataclass(frozen=True)
class ValueNetConfig:
    """Decoupled Symlog Critic (RageBaitValueNet): 87,010 exact parameters."""

    d_in: int = D_IN
    d_model: int = 96
    nhead: int = 4
    num_layers: int = 1
    dim_feedforward: int = 192
    head_hidden: int = 64
    dropout: float = 0.0
    activation: str = "gelu"
    norm_first: bool = True
    enable_nested_tensor: bool = False
    use_symlog: bool = True


@dataclass(frozen=True)
class PPOConfig:
    """Outlier-safe decoupled PPO / REINFORCE-with-baseline hyperparameters."""

    games_per_cycle: int = 512
    max_cycles: int = 4
    batch_size: int = 256
    critic_batch_size: int = 512
    critic_prefit_epochs: int = 4
    ppo_epochs: int = 8
    clip_eps: float = 0.20
    gamma: float = GAMMA_RL
    gae_lambda: float = GAE_LAMBDA
    actor_lr: float = 5e-4
    actor_lr_min: float = 1e-4
    critic_lr: float = 1e-3
    critic_lr_min: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip: float = 0.5
    entropy_coef_start: float = 0.020
    entropy_coef_end: float = 0.005
    target_kl: float = 0.035
    huber_delta: float = 1.0
    adv_clip_low: float = -8.0
    adv_clip_high: float = 5.0
    adv_inlier_sigma: float = 4.0
    adv_scale_floor: float = 1.0
    max_vram_gb: float = 2.0
    num_workers: int = 6


@dataclass(frozen=True)
class StockfishConfig:
    """Native Windows Stockfish subprocess & worker pool configuration."""

    path: Path = STOCKFISH_PATH
    threads: int = 1
    hash_mb: int = 32
    default_multipv: int = K_MULTIPV
    default_nodes: int = PC_TRAIN_ROOT_NODES
    startup_timeout_s: float = 10.0
    command_timeout_s: float = 15.0
    skill_min: int = 0
    skill_max: int = 20


DEFAULT_POLICY_CONFIG = PolicyNetConfig()
DEFAULT_VALUE_CONFIG = ValueNetConfig()
DEFAULT_PPO_CONFIG = PPOConfig()
DEFAULT_STOCKFISH_CONFIG = StockfishConfig()


# ---------------------------------------------------------------------------
# Canonical Pure-Math Helpers Shared Across All Modules
# ---------------------------------------------------------------------------
def win_prob(score_cp: float) -> float:
    """Lichess win-probability sigmoid W(v) in (0, 1)."""
    val = float(score_cp)
    if not math.isfinite(val):
        if math.isnan(val):
            return 0.5
        return 1.0 if val > 0.0 else 0.0
    z = WIN_PROB_K * val
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def effective_cp_loss(best_cp: float, move_cp: float) -> float:
    """Win-probability-linearized centipawn loss in [0, 1086.342]."""
    diff = win_prob(best_cp) - win_prob(move_cp)
    if diff <= 0.0:
        return 0.0
    return WIN_PROB_SCALE * diff


def mate_in_to_cp(mate_in: int) -> int:
    """Map UCI ``score mate N`` to signed ±10000 scale preserving M1 > M2 > M3 order."""
    if mate_in == 0:
        return MATE_SCORE_BASE
    sign = 1 if mate_in > 0 else -1
    bonus = max(0, MATE_SCORE_BONUS_MAX - MATE_SCORE_STEP * abs(mate_in))
    return sign * (MATE_SCORE_BASE + bonus)


def clamp_non_mate_cp(cp: int) -> int:
    """Clamp non-mate centipawn scores strictly below MATE_SCORE_BASE."""
    if cp > CP_NON_MATE_CLAMP:
        return CP_NON_MATE_CLAMP
    if cp < -CP_NON_MATE_CLAMP:
        return -CP_NON_MATE_CLAMP
    return int(cp)


def is_mate_cp(score_cp: float) -> bool:
    """Return True iff score_cp encodes a forced mate on the ±10000 scale."""
    return abs(score_cp) >= MATE_SCORE_BASE


def compute_delta_max(belief_probs: tuple[float, ...] | list[float], best_eval_cp: float) -> float:
    """Monotone tier-adaptive eval safety margin delta_max(b_t, V_1) (Section 5.3)."""
    if (not math.isfinite(best_eval_cp)) or len(belief_probs) != NUM_TIERS:
        return 0.0
    b_vals = [float(b) for b in belief_probs]
    if any(not math.isfinite(b) for b in b_vals):
        return 0.0
    if best_eval_cp < SERIOUS_DISADVANTAGE_CP:
        return 0.0
    delta_raw = sum(b * d for b, d in zip(b_vals, DELTA_TIER_CP))
    shark_p = b_vals[3]
    if best_eval_cp < 200.0:
        return max(0.0, min(delta_raw, best_eval_cp + 50.0))
    if best_eval_cp < 350.0:
        return max(0.0, min(0.60 * delta_raw, 45.0))
    if best_eval_cp < 500.0:
        return max(0.0, min(20.0, best_eval_cp - 300.0))
    if best_eval_cp < 700.0:
        return max(0.0, min(25.0, best_eval_cp - 500.0))
    if shark_p < BM_MAX_SHARK_PROB:
        return max(0.0, min(100.0, best_eval_cp - 650.0))
    return 15.0


def compute_emergency_movetime_ms(agent_rem_s: float, inc_s: float = 0.0) -> int:
    """Decoupled emergency blitz UCI movetime cap (Section 5.1, P0-5)."""
    ms = int(round((0.025 * max(0.0, agent_rem_s) + 0.40 * max(0.0, inc_s)) * 1000.0))
    return max(EMERGENCY_MOVETIME_MIN_MS, min(EMERGENCY_MOVETIME_MAX_MS, ms))


def compute_serious_movetime_ms(agent_rem_s: float, inc_s: float = 0.0) -> int:
    """Time-safe Serious Mode UCI movetime cap when T_agent >= 15s (Section 5.1)."""
    ms = int(round((0.04 * max(0.0, agent_rem_s) + 0.50 * max(0.0, inc_s)) * 1000.0))
    return max(EMERGENCY_MOVETIME_MIN_MS, min(SERIOUS_MOVETIME_MAX_MS, ms))


# ---------------------------------------------------------------------------
# Phase 1 v1.1 Additions: Humiliation Banter, Bot Moods & Endgame BM Farming
# ---------------------------------------------------------------------------
HUMILIATION_CORPUS_PATH: Path = DATA_DIR / "humiliation_corpus.json"

BOT_MOODS: tuple[str, ...] = (
    "smug",
    "scheming",
    "mocking",
    "predator",
    "serious",
    "sadistic_bm",
)

HUMILIATION_TRIGGERS: tuple[str, ...] = (
    "opening_shame",
    "opening_blunder",
    "inaccuracy_20cp",
    "mistake_80cp",
    "blunder_200cp",
    "hung_piece",
    "missed_mate",
    "passive_retreat",
    "long_tank",
    "rage_premove",
    "clock_panic",
    "poisoned_candy_accepted",
    "check_delivered",
    "bm_promotion_farm",
    "underpromotion_bm",
    "multi_queen_bm",
    "quiet_move_taunt",
    "serious_mode_activated",
    "checkmate_execution",
    "resignation",
)

BM_FARM_MIN_EVAL_CP: float = 900.0
BM_FARM_POST_MIN_EVAL_CP: float = 800.0
BM_FARM_MAX_HALFMOVE: int = 35
BM_FARM_MAX_PROMOTIONS: int = 3
BANTER_DEDUP_WINDOW: int = 40
