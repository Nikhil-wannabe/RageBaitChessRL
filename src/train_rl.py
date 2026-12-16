"""RTX 4050 CUDA Masked Clipped PPO + Decoupled Symlog Critic RL trainer.

Implements ``RL_PSYCH_MATH.md`` v2.0 Section 6 (P0-7 & P1-4):
- Decoupled ``RageBaitPolicyNet`` (Actor) & ``RageBaitValueNet`` (DreamerV3 ``symlog`` Critic)
- Independent ``AdamW`` optimizers + cosine LR schedule
- Global-buffer MAD/IQR robust advantage scaling ``clip((A - mu) / s_A, -8.0, +5.0)``
- FP16/BF16-safe logit masking (``torch.finfo(dtype).min``) and masked entropy hygiene
"""

from __future__ import annotations

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if sys.path and os.path.normcase(os.path.abspath(sys.path[0])) == os.path.normcase(_THIS_DIR):
    sys.path[0] = _PROJECT_ROOT
elif _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from pathlib import Path

import argparse
import hashlib
import inspect
import json
import math
import random
import time
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.arena import ArenaGameSpec, run_arena_games
from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_PPO_CONFIG,
    MODELS_DIR,
    TIERS,
)
from src.policy_net import (
    RageBaitPolicyNet,
    RageBaitValueNet,
    load_checkpoint,
    save_checkpoint,
    symexp,
    symlog,
)
from src.ragebait_agent import RageBaitAgent
from src.types import EpisodeResult, Transition
from src.uci_pool import StockfishEngine

import chess


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_curriculum_specs(
    num_games: int,
    cycle: int,
    seed: int,
    curriculum: str = "balanced",
) -> list[ArenaGameSpec]:
    """Build deterministic, color-balanced training episode specs."""
    rng = random.Random(seed + cycle * 10007)
    specs: list[ArenaGameSpec] = []

    if curriculum == "human":
        human_weights = [("Beginner", 0.30), ("Intermediate", 0.35), ("Club", 0.25), ("Shark", 0.10)]
    elif curriculum == "ladder":
        human_weights = []
    else:  # balanced
        human_weights = [("Beginner", 0.24), ("Intermediate", 0.28), ("Club", 0.22), ("Shark", 0.08)]

    skill_levels = (5, 10, 15, 20)

    for i in range(num_games):
        agent_color = chess.WHITE if (i % 2 == 0) else chess.BLACK
        ep_seed = seed + cycle * 100000 + i * 31
        use_skill = (curriculum == "ladder") or (curriculum == "balanced" and (i % 5 == 4))

        if use_skill:
            skill = skill_levels[(i // 5) % len(skill_levels)]
            tier = "Shark" if skill >= 18 else ("Club" if skill >= 12 else ("Intermediate" if skill >= 8 else "Beginner"))
            specs.append(
                ArenaGameSpec(
                    episode_id=f"c{cycle}_g{i:04d}",
                    agent_color=agent_color,
                    opponent_kind="stockfish_skill",
                    opponent_tier=tier,
                    opponent_skill=skill,
                    seed=ep_seed,
                    timed=(skill < 20),
                    deterministic=False,
                    use_poisoned_candy=True,
                )
            )
        else:
            tiers = [t for t, _ in human_weights]
            weights = [w for _, w in human_weights]
            tier = rng.choices(tiers, weights=weights, k=1)[0]
            specs.append(
                ArenaGameSpec(
                    episode_id=f"c{cycle}_g{i:04d}",
                    agent_color=agent_color,
                    opponent_kind="human_sim",
                    opponent_tier=tier,
                    opponent_skill=0,
                    seed=ep_seed,
                    timed=True,
                    deterministic=False,
                    use_poisoned_candy=True,
                )
            )
    return specs


def _call_policy_logits(
    policy_net: torch.nn.Module,
    features: torch.Tensor,
    valid_mask: torch.Tensor,
    safe_mask: torch.Tensor,
) -> torch.Tensor:
    """Invoke ``policy_net`` compatibly regardless of optional mask kwargs."""
    sig = inspect.signature(policy_net.forward)
    kwargs: dict[str, Any] = {}
    if "valid_mask" in sig.parameters:
        kwargs["valid_mask"] = valid_mask
    if "safe_mask" in sig.parameters:
        kwargs["safe_mask"] = safe_mask
    out = policy_net(features, **kwargs)
    if isinstance(out, tuple):
        out = out[0]
    return out


def _call_value_symlog(
    value_net: torch.nn.Module,
    features: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Invoke ``value_net`` compatibly and return shape ``(B,)`` symlog predictions."""
    sig = inspect.signature(value_net.forward)
    kwargs: dict[str, Any] = {}
    if "valid_mask" in sig.parameters:
        kwargs["valid_mask"] = valid_mask
    out = value_net(features, **kwargs)
    if isinstance(out, tuple):
        out = out[0]
    return out.squeeze(-1)


def _compute_gae_and_returns(
    episodes: Sequence[EpisodeResult],
    gamma: float,
    gae_lambda: float,
    v_lin_override: Optional[np.ndarray] = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Flatten episode transitions and compute GAE advantages & value targets."""
    feat_list: list[np.ndarray] = []
    vmask_list: list[np.ndarray] = []
    smask_list: list[np.ndarray] = []
    act_list: list[int] = []
    old_lp_list: list[float] = []
    adv_list: list[float] = []
    ret_list: list[float] = []
    free_list: list[bool] = []
    offset = 0

    for ep in episodes:
        trs: list[Transition] = ep.transitions
        if not trs:
            continue
        n = len(trs)
        rewards = np.array([t.reward for t in trs], dtype=np.float64)
        dones = np.array([1.0 if t.done else 0.0 for t in trs], dtype=np.float64)
        if v_lin_override is not None:
            v_lin = v_lin_override[offset : offset + n].astype(np.float64)
        else:
            # Convert stored symlog value predictions back to linear reward scale for GAE
            v_symlog = torch.tensor([t.value_symlog for t in trs], dtype=torch.float32)
            v_lin = symexp(v_symlog).numpy().astype(np.float64)
        offset += n

        adv = np.zeros(n, dtype=np.float64)
        gae = 0.0
        for t in reversed(range(n)):
            next_v = 0.0 if (t == n - 1 or dones[t] > 0.5) else v_lin[t + 1]
            delta = rewards[t] + gamma * next_v * (1.0 - dones[t]) - v_lin[t]
            gae = delta + gamma * gae_lambda * (1.0 - dones[t]) * gae
            adv[t] = gae
        ret = adv + v_lin

        for idx, tr in enumerate(trs):
            feat_list.append(np.asarray(tr.features, dtype=np.float32))
            vmask_list.append(np.asarray(tr.valid_mask, dtype=bool))
            smask_list.append(np.asarray(tr.safe_mask, dtype=bool))
            act_list.append(int(tr.action_idx))
            old_lp_list.append(float(tr.log_prob))
            adv_list.append(float(adv[idx]))
            ret_list.append(float(ret[idx]))
            free_list.append(bool(tr.free_choice))

    if not feat_list:
        raise RuntimeError("No transitions collected across arena episodes!")

    return (
        np.stack(feat_list, axis=0),
        np.stack(vmask_list, axis=0),
        np.stack(smask_list, axis=0),
        np.array(act_list, dtype=np.int64),
        np.array(old_lp_list, dtype=np.float32),
        np.array(adv_list, dtype=np.float32),
        np.array(ret_list, dtype=np.float32),
        np.array(free_list, dtype=bool),
    )


def _robust_scale_advantages(
    adv: np.ndarray,
    clip_low: float,
    clip_high: float,
    inlier_sigma: float,
    scale_floor: float,
    free_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Global-buffer MAD/IQR outlier-safe advantage scaling (P0-7), restricted to free_mask."""
    if adv.size == 0:
        return adv.astype(np.float32)
    if free_mask is not None:
        mask = np.asarray(free_mask, dtype=bool)
        if not mask.any():
            return np.zeros_like(adv, dtype=np.float32)
        sub = adv[mask]
        med = float(np.median(sub))
        mad = float(np.median(np.abs(sub - med)))
        q75, q25 = np.percentile(sub, [75.0, 25.0])
        iqr_scale = float(q75 - q25) / 1.349
        mad_scale = 1.4826 * mad
        s_robust = max(scale_floor, mad_scale, iqr_scale)
        inliers = sub[np.abs(sub - med) <= inlier_sigma * s_robust]
        mu = float(np.mean(inliers)) if inliers.size > 0 else med
        out = np.zeros_like(adv, dtype=np.float32)
        out[mask] = np.clip((sub - mu) / s_robust, clip_low, clip_high).astype(np.float32)
        return out
    med = float(np.median(adv))
    mad = float(np.median(np.abs(adv - med)))
    q75, q25 = np.percentile(adv, [75.0, 25.0])
    iqr_scale = float(q75 - q25) / 1.349
    mad_scale = 1.4826 * mad
    s_robust = max(scale_floor, mad_scale, iqr_scale)
    inliers = adv[np.abs(adv - med) <= inlier_sigma * s_robust]
    mu = float(np.mean(inliers)) if inliers.size > 0 else med
    scaled = (adv - mu) / s_robust
    return np.clip(scaled, clip_low, clip_high).astype(np.float32)


def train_cycle(
    *,
    cycle: int,
    games: int,
    init_weights: Path,
    out_weights: Path,
    metrics_out: Path,
    seed: int = 101,
    workers: int = 6,
    curriculum: str = "balanced",
) -> dict[str, Any]:
    """Run one complete RL self-play + CUDA PPO update cycle."""
    t_start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for RTX 4050 RL training, but torch.cuda.is_available() is False.")
    device = torch.device("cuda")
    torch.manual_seed(seed + cycle)
    np.random.seed(seed + cycle)
    random.seed(seed + cycle)

    cfg = DEFAULT_PPO_CONFIG
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    # Load or initialize decoupled Actor & Critic
    if init_weights.exists():
        policy_net, value_net, prev_meta = load_checkpoint(init_weights, device=device)
        if value_net is None:
            value_net = RageBaitValueNet()
    else:
        policy_net = RageBaitPolicyNet()
        value_net = RageBaitValueNet()
        save_checkpoint(
            init_weights,
            policy_net,
            value_net=value_net,
            metadata={"cycle": 0, "note": "auto-initialized"},
        )
        prev_meta = {}

    policy_net = policy_net.to(device)
    value_net = value_net.to(device)
    assert next(policy_net.parameters()).is_cuda, "PolicyNet must reside on CUDA!"
    assert next(value_net.parameters()).is_cuda, "ValueNet must reside on CUDA!"

    init_sha256 = _sha256_file(init_weights)

    # 1. Parallel Arena Self-Play Rollouts (CPU StockfishPool + CUDA Actor inference)
    policy_net.eval()
    specs = _build_curriculum_specs(games, cycle=cycle, seed=seed, curriculum=curriculum)

    def _agent_factory(engine: StockfishEngine) -> RageBaitAgent:
        return RageBaitAgent(
            engine=engine,
            policy_net=policy_net,
            value_net=value_net,
            device=device,
            mode="ragebait",
            deterministic=False,
            use_poisoned_candy=True,
            live_mode=False,
        )

    t_rollout_start = time.perf_counter()
    episodes = run_arena_games(
        specs,
        agent_factory=_agent_factory,
        workers=workers,
        collect_transitions=True,
    )
    rollout_sec = time.perf_counter() - t_rollout_start

    # 2. Initial GAE & Move Rollout Buffer onto RTX 4050 GPU
    feats_np, vmask_np, smask_np, act_np, old_lp_np, adv_raw, ret_np, free_np = _compute_gae_and_returns(
        episodes,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
    )

    torch.cuda.reset_peak_memory_stats(device)
    feats_t = torch.from_numpy(feats_np).to(device)
    vmask_t = torch.from_numpy(vmask_np).to(device)
    smask_t = torch.from_numpy(smask_np).to(device)
    act_t = torch.from_numpy(act_np).to(device)
    old_lp_t = torch.from_numpy(old_lp_np).to(device)
    ret_symlog_t = symlog(torch.from_numpy(ret_np).to(device))
    free_t = torch.from_numpy(free_np).to(device)

    # 3. Decoupled Critic Pre-Fit + GAE Recomputation + Masked Clipped PPO
    actor_opt = torch.optim.AdamW(policy_net.parameters(), lr=cfg.actor_lr, weight_decay=cfg.weight_decay)
    critic_opt = torch.optim.AdamW(value_net.parameters(), lr=cfg.critic_lr, weight_decay=cfg.weight_decay)

    ent_frac = min(1.0, max(0.0, (cycle - 1) / max(1, cfg.max_cycles - 1)))
    entropy_coef = cfg.entropy_coef_start + ent_frac * (cfg.entropy_coef_end - cfg.entropy_coef_start)

    n_steps = feats_t.shape[0]
    batch_size = min(cfg.batch_size, n_steps)
    critic_prefit_epochs = int(getattr(cfg, "critic_prefit_epochs", 4))

    t_ppo_start = time.perf_counter()
    value_net.train()
    for _ in range(critic_prefit_epochs):
        perm = torch.randperm(n_steps, device=device)
        for start in range(0, n_steps, batch_size):
            idx = perm[start : start + batch_size]
            v_pred = _call_value_symlog(value_net, feats_t[idx], vmask_t[idx])
            v_loss = F.huber_loss(v_pred, ret_symlog_t[idx], delta=cfg.huber_delta)
            critic_opt.zero_grad(set_to_none=True)
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(value_net.parameters(), cfg.grad_clip)
            critic_opt.step()

    if critic_prefit_epochs > 0:
        value_net.eval()
        with torch.no_grad():
            v_lin_list: list[np.ndarray] = []
            for start in range(0, n_steps, batch_size):
                v_sym = _call_value_symlog(value_net, feats_t[start : start + batch_size], vmask_t[start : start + batch_size])
                v_lin_list.append(symexp(v_sym).detach().cpu().numpy().astype(np.float64))
            v_lin_prefit = np.concatenate(v_lin_list, axis=0)
        _, _, _, _, _, adv_raw, ret_np, _ = _compute_gae_and_returns(
            episodes,
            gamma=cfg.gamma,
            gae_lambda=cfg.gae_lambda,
            v_lin_override=v_lin_prefit,
        )
        ret_symlog_t = symlog(torch.from_numpy(ret_np).to(device))

    adv_scaled = _robust_scale_advantages(
        adv_raw,
        clip_low=cfg.adv_clip_low,
        clip_high=cfg.adv_clip_high,
        inlier_sigma=cfg.adv_inlier_sigma,
        scale_floor=cfg.adv_scale_floor,
        free_mask=free_np,
    )
    adv_t = torch.from_numpy(adv_scaled).to(device)

    policy_net.train()
    value_net.train()

    policy_losses: list[float] = []
    value_losses: list[float] = []
    entropies: list[float] = []
    kls: list[float] = []
    epochs_run = 0
    actor_updates = 0

    # Critic updates over all n_steps transitions
    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(n_steps, device=device)
        for start in range(0, n_steps, batch_size):
            idx = perm[start : start + batch_size]
            v_pred = _call_value_symlog(value_net, feats_t[idx], vmask_t[idx])
            v_loss = F.huber_loss(v_pred, ret_symlog_t[idx], delta=cfg.huber_delta)
            critic_opt.zero_grad(set_to_none=True)
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(value_net.parameters(), cfg.grad_clip)
            critic_opt.step()
            value_losses.append(float(v_loss.item()))

    # Actor updates strictly over free_choice transitions
    free_idx = torch.nonzero(free_t, as_tuple=False).squeeze(-1)
    if free_idx.numel() > 0:
        actor_epochs = int(getattr(cfg, "actor_ppo_epochs", cfg.ppo_epochs))
        actor_bs = min(256, max(32, int(free_idx.numel()) // 4), int(free_idx.numel()))
        for _ in range(actor_epochs):
            perm_f = free_idx[torch.randperm(free_idx.numel(), device=device)]
            epoch_kls: list[float] = []
            for start in range(0, perm_f.numel(), actor_bs):
                idx = perm_f[start : start + actor_bs]
                a_feat = feats_t[idx]
                a_vmask = vmask_t[idx]
                a_smask = smask_t[idx]
                a_act = act_t[idx]
                a_old_lp = old_lp_t[idx]
                a_adv = adv_t[idx]

                raw_logits = _call_policy_logits(policy_net, a_feat, a_vmask, a_smask)
                neg_inf = torch.finfo(raw_logits.dtype).min
                masked_logits = raw_logits.masked_fill(~a_smask, neg_inf)
                log_probs_all = torch.log_softmax(masked_logits.float(), dim=-1)
                probs_all = torch.softmax(masked_logits.float(), dim=-1)
                new_lp = log_probs_all.gather(1, a_act.unsqueeze(1)).squeeze(1)
                entropy = -(probs_all * log_probs_all).masked_fill(~a_smask, 0.0).sum(dim=-1).mean()

                log_ratio = new_lp - a_old_lp
                ratio = torch.exp(log_ratio)
                surr1 = ratio * a_adv
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * a_adv
                p_loss = -torch.min(surr1, surr2).mean() - entropy_coef * entropy

                actor_opt.zero_grad(set_to_none=True)
                p_loss.backward()
                torch.nn.utils.clip_grad_norm_(policy_net.parameters(), cfg.grad_clip)
                actor_opt.step()

                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                policy_losses.append(float(p_loss.item()))
                entropies.append(float(entropy.item()))
                kls.append(approx_kl)
                epoch_kls.append(approx_kl)
                actor_updates += 1

            epochs_run += 1
            if epoch_kls and (sum(epoch_kls) / len(epoch_kls)) > 1.5 * cfg.target_kl:
                break

    ppo_sec = time.perf_counter() - t_ppo_start
    peak_vram_bytes = int(torch.cuda.max_memory_allocated(device))

    # 4. Save checkpoint & forensic metrics
    wins = sum(1 for e in episodes if e.outcome == "win")
    draws = sum(1 for e in episodes if e.outcome == "draw")
    losses = sum(1 for e in episodes if e.outcome == "loss")
    thrown_wins = sum(1 for e in episodes if e.draw_from_winning or e.loss_from_winning or (e.confirmed_peak_cp >= 500.0 and e.outcome != "win"))
    trap_eps = sum(1 for e in episodes if e.trap_reward > 0.0)

    metadata = {
        "cycle": cycle,
        "games": len(episodes),
        "seed": seed,
        "curriculum": curriculum,
        "init_weights": str(init_weights),
        "init_sha256": init_sha256,
        "mean_reward": float(np.mean([e.total_reward for e in episodes])),
        "win_rate": wins / max(1, len(episodes)),
        "thrown_win_rate": thrown_wins / max(1, len(episodes)),
        "prev_cycle": prev_meta.get("cycle", 0) if isinstance(prev_meta, dict) else 0,
    }
    save_checkpoint(out_weights, policy_net, value_net=value_net, metadata=metadata)
    out_sha256 = _sha256_file(out_weights)

    free_adv_vals = adv_raw[free_np] if free_np.any() else np.array([0.0], dtype=np.float32)
    free_adv_med = float(np.median(free_adv_vals))
    free_adv_mad = float(np.median(np.abs(free_adv_vals - free_adv_med)))

    metrics: dict[str, Any] = {
        "cycle": cycle,
        "games": len(episodes),
        "transitions": int(n_steps),
        "free_choice_transitions": int(free_np.sum()),
        "free_choice_pct": round(100.0 * float(free_np.mean()), 2),
        "actor_updates": actor_updates,
        "free_adv_median": round(free_adv_med, 4),
        "free_adv_mad": round(free_adv_mad, 4),
        "cuda_verified": bool(next(policy_net.parameters()).is_cuda),
        "device_name": torch.cuda.get_device_name(device),
        "peak_vram_bytes": peak_vram_bytes,
        "peak_vram_mb": round(peak_vram_bytes / (1024.0 * 1024.0), 2),
        "init_weights": str(init_weights),
        "init_sha256": init_sha256,
        "out_weights": str(out_weights),
        "out_sha256": out_sha256,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": round(wins / max(1, len(episodes)), 4),
        "thrown_wins": thrown_wins,
        "thrown_win_rate": round(thrown_wins / max(1, len(episodes)), 4),
        "blunder_induction_rate": round(trap_eps / max(1, len(episodes)), 4),
        "mean_reward": round(float(np.mean([e.total_reward for e in episodes])), 4),
        "mean_trap_reward": round(float(np.mean([e.trap_reward for e in episodes])), 4),
        "mean_drama_reward": round(float(np.mean([e.drama_reward for e in episodes])), 4),
        "mean_bm_reward": round(float(np.mean([e.bm_reward for e in episodes])), 4),
        "ppo_epochs_run": epochs_run,
        "ppo_policy_loss": round(float(np.mean(policy_losses)), 6) if policy_losses else 0.0,
        "ppo_value_loss": round(float(np.mean(value_losses)), 6) if value_losses else 0.0,
        "ppo_entropy": round(float(np.mean(entropies)), 6) if entropies else 0.0,
        "ppo_approx_kl": round(float(np.mean(kls)), 6) if kls else 0.0,
        "rollout_time_s": round(rollout_sec, 2),
        "ppo_time_s": round(ppo_sec, 3),
        "wall_time_s": round(time.perf_counter() - t_start, 2),
    }

    with metrics_out.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RageBaitChessRL via CUDA Masked PPO")
    parser.add_argument("--cycle", type=int, default=1)
    parser.add_argument("--games", type=int, default=512)
    parser.add_argument("--init-weights", type=Path, default=MODELS_DIR / "init.pt")
    parser.add_argument("--out-weights", type=Path, default=MODELS_DIR / "ragebait_policy_cycle_1.pt")
    parser.add_argument("--metrics-out", type=Path, default=ARTIFACTS_DIR / "train_metrics_cycle_1.json")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--curriculum", type=str, default="balanced", choices=["balanced", "human", "ladder"])
    args = parser.parse_args()

    metrics = train_cycle(
        cycle=args.cycle,
        games=args.games,
        init_weights=args.init_weights,
        out_weights=args.out_weights,
        metrics_out=args.metrics_out,
        seed=args.seed,
        workers=args.workers,
        curriculum=args.curriculum,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
