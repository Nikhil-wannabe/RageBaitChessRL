"""Decoupled Cross-Candidate Set-Transformer Actor & Symlog Critic for RTX 4050 CUDA.

Implements ``research/RL_PSYCH_MATH.md`` v2.0 Section 6.2 (P0-7 & P1-4):
- ``RageBaitPolicyNet``: 297,857 exact parameters, FP16/BF16-safe logit masking.
- ``RageBaitValueNet``: 87,010 exact parameters, DreamerV3 ``symlog`` scalar critic.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from src.config import MODELS_DIR, PolicyNetConfig, ValueNetConfig

NumericLike = Union[torch.Tensor, np.ndarray, float, int]


def symlog(x: NumericLike) -> NumericLike:
    """DreamerV3 symmetric log transform: sign(x) * log(1 + |x|)."""
    if isinstance(x, torch.Tensor):
        return torch.sign(x) * torch.log1p(torch.abs(x))
    if isinstance(x, np.ndarray):
        return np.sign(x) * np.log1p(np.abs(x))
    xf = float(x)
    return math.copysign(math.log1p(abs(xf)), xf)


def symexp(x: NumericLike) -> NumericLike:
    """Inverse of symlog: sign(x) * (exp(|x|) - 1), clamped safely against overflow."""
    if isinstance(x, torch.Tensor):
        xc = torch.clamp(x, -30.0, 30.0)
        return torch.sign(xc) * torch.expm1(torch.abs(xc))
    if isinstance(x, np.ndarray):
        xc = np.clip(x, -30.0, 30.0)
        return np.sign(xc) * np.expm1(np.abs(xc))
    xf = max(-30.0, min(30.0, float(x)))
    return math.copysign(math.expm1(abs(xf)), xf)


def _ensure_nonempty_mask(mask: torch.Tensor) -> torch.Tensor:
    """Ensure every row in a [B, K] boolean mask has at least slot 0 unmasked (branchless, zero D2H sync)."""
    mask_bool = mask.bool()
    if mask_bool.shape[-1] == 0:
        raise ValueError("Candidate dimension K must be >= 1, got 0")
    empty = ~mask_bool.any(dim=-1, keepdim=True)
    slot0 = torch.zeros_like(mask_bool)
    slot0[..., 0] = True
    return mask_bool | (empty & slot0)


class RageBaitPolicyNet(nn.Module):
    """Decoupled 2-layer Pre-LN Cross-Candidate Set-Transformer Actor (297,857 params)."""

    def __init__(self, config: Optional[PolicyNetConfig] = None) -> None:
        super().__init__()
        self.config = config or PolicyNetConfig()
        c = self.config

        self.cand_encoder = nn.Sequential(
            nn.Linear(c.d_in, c.d_model),
            nn.LayerNorm(c.d_model),
            nn.GELU(),
            nn.Linear(c.d_model, c.d_model),
            nn.LayerNorm(c.d_model),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.nhead,
            dim_feedforward=c.dim_feedforward,
            dropout=c.dropout,
            activation=c.activation,
            batch_first=True,
            norm_first=c.norm_first,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=c.num_layers,
            enable_nested_tensor=c.enable_nested_tensor,
        )
        self.final_ln = nn.LayerNorm(c.d_model)
        self.policy_head = nn.Sequential(
            nn.Linear(c.d_model, c.head_hidden),
            nn.GELU(),
            nn.Linear(c.head_hidden, 1),
        )

    def _raw_logits(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_clean = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        if valid_mask is not None:
            v_mask = _ensure_nonempty_mask(valid_mask.to(device=x_clean.device))
            x_clean = x_clean.masked_fill(~v_mask.unsqueeze(-1), 0.0)
            h = self.cand_encoder(x_clean)
            h = self.encoder(h, src_key_padding_mask=~v_mask)
        else:
            h = self.cand_encoder(x_clean)
            h = self.encoder(h)
        h = self.final_ln(h)
        return self.policy_head(h).squeeze(-1)

    def forward(
        self,
        x: torch.Tensor,
        safe_mask: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return candidate logits of shape ``[B, K]`` (or ``[K]`` for unbatched input)."""
        squeeze = x.ndim == 2
        if squeeze:
            x = x.unsqueeze(0)
            if safe_mask is not None and safe_mask.ndim == 1:
                safe_mask = safe_mask.unsqueeze(0)
            if valid_mask is not None and valid_mask.ndim == 1:
                valid_mask = valid_mask.unsqueeze(0)

        raw_logits = self._raw_logits(x, valid_mask=valid_mask)
        if safe_mask is not None:
            mask_bool = safe_mask.to(device=raw_logits.device).bool()
            if valid_mask is not None:
                v_bool = _ensure_nonempty_mask(valid_mask.to(device=raw_logits.device))
                inter = mask_bool & v_bool
                mask_bool = torch.where(inter.any(dim=-1, keepdim=True), inter, v_bool)
            mask_bool = _ensure_nonempty_mask(mask_bool)
            neg_inf = torch.finfo(raw_logits.dtype).min
            logits = raw_logits.masked_fill(~mask_bool, neg_inf)
        else:
            logits = raw_logits

        return logits.squeeze(0) if squeeze else logits

    def _masked_distribution(
        self,
        raw_logits: torch.Tensor,
        safe_mask: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mask_bool = safe_mask.to(device=raw_logits.device).bool()
        if valid_mask is not None:
            v_bool = _ensure_nonempty_mask(valid_mask.to(device=raw_logits.device))
            inter = mask_bool & v_bool
            mask_bool = torch.where(inter.any(dim=-1, keepdim=True), inter, v_bool)
        mask_bool = _ensure_nonempty_mask(mask_bool)

        # FP32 sanitization, finite clamping, and -1e9 mask for strict FP16/BF16/CUDA safety (T-029)
        logits_f32 = torch.nan_to_num(
            raw_logits.float(), nan=0.0, posinf=50.0, neginf=-50.0
        ).clamp(-50.0, 50.0)
        masked_logits_f32 = logits_f32.masked_fill(~mask_bool, -1e9)
        log_probs_all = torch.log_softmax(masked_logits_f32, dim=-1)
        probs = torch.softmax(masked_logits_f32, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).masked_fill(~mask_bool, 0.0)
        row_sum = probs.sum(dim=-1, keepdim=True)
        bad_row = (~torch.isfinite(row_sum)) | (row_sum <= 1e-12)
        uniform = mask_bool.float()
        uniform = uniform / uniform.sum(dim=-1, keepdim=True).clamp_min(1.0)
        probs = torch.where(bad_row, uniform, probs / row_sum.clamp_min(1e-12))
        safe_uniform_lp = torch.where(
            mask_bool,
            torch.log(uniform.clamp_min(1e-12)),
            torch.full_like(log_probs_all, -1e9),
        )
        log_probs_all = torch.where(bad_row, safe_uniform_lp, log_probs_all)
        entropy = -(probs * log_probs_all).masked_fill(~mask_bool, 0.0).sum(dim=-1)
        entropy = torch.nan_to_num(entropy, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        neg_inf = torch.finfo(raw_logits.dtype).min
        masked_logits = logits_f32.to(raw_logits.dtype).masked_fill(~mask_bool, neg_inf)
        return masked_logits, log_probs_all, probs, entropy

    def act(
        self,
        x: torch.Tensor,
        safe_mask: torch.Tensor,
        deterministic: bool = False,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or argmax a safe candidate: returns ``(action_idx, log_prob, entropy, probs)``."""
        squeeze = x.ndim == 2
        if squeeze:
            x = x.unsqueeze(0)
            if safe_mask.ndim == 1:
                safe_mask = safe_mask.unsqueeze(0)
            if valid_mask is not None and valid_mask.ndim == 1:
                valid_mask = valid_mask.unsqueeze(0)

        raw_logits = self._raw_logits(x, valid_mask=valid_mask)
        masked_logits, log_probs_all, probs, entropy = self._masked_distribution(
            raw_logits, safe_mask, valid_mask=valid_mask
        )

        if deterministic:
            action_idx = torch.argmax(masked_logits, dim=-1)
        else:
            action_idx = torch.distributions.Categorical(probs=probs).sample()

        log_prob = log_probs_all.gather(-1, action_idx.unsqueeze(-1)).squeeze(-1)

        if squeeze:
            return (
                action_idx.squeeze(0),
                log_prob.squeeze(0),
                entropy.squeeze(0),
                probs.squeeze(0),
            )
        return action_idx, log_prob, entropy, probs

    def evaluate_actions(
        self,
        x: torch.Tensor,
        safe_mask: torch.Tensor,
        actions: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate ``(log_prob, entropy, probs)`` for PPO updates on batched actions."""
        raw_logits = self._raw_logits(x, valid_mask=valid_mask)
        _, log_probs_all, probs, entropy = self._masked_distribution(
            raw_logits, safe_mask, valid_mask=valid_mask
        )
        log_prob = log_probs_all.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
        return log_prob, entropy, probs


class RageBaitValueNet(nn.Module):
    """Decoupled 1-layer Set-Attention Symlog Critic (87,010 exact parameters)."""

    def __init__(self, config: Optional[ValueNetConfig] = None) -> None:
        super().__init__()
        self.config = config or ValueNetConfig()
        c = self.config

        self.cand_encoder = nn.Sequential(
            nn.Linear(c.d_in, c.d_model),
            nn.LayerNorm(c.d_model),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.nhead,
            dim_feedforward=c.dim_feedforward,
            dropout=c.dropout,
            activation=c.activation,
            batch_first=True,
            norm_first=c.norm_first,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=c.num_layers,
            enable_nested_tensor=c.enable_nested_tensor,
        )
        self.final_ln = nn.LayerNorm(c.d_model)
        self.pool_attn = nn.Linear(c.d_model, 1)
        self.value_head = nn.Sequential(
            nn.Linear(c.d_model, c.head_hidden),
            nn.GELU(),
            nn.Linear(c.head_hidden, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict DreamerV3 ``symlog(V)`` scalar of shape ``[B]`` (or ``()`` if unbatched)."""
        squeeze = x.ndim == 2
        if squeeze:
            x = x.unsqueeze(0)
            if valid_mask is not None and valid_mask.ndim == 1:
                valid_mask = valid_mask.unsqueeze(0)

        x_clean = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        if valid_mask is not None:
            v_mask = _ensure_nonempty_mask(valid_mask.to(device=x_clean.device))
            x_clean = x_clean.masked_fill(~v_mask.unsqueeze(-1), 0.0)
            h = self.cand_encoder(x_clean)
            h = self.encoder(h, src_key_padding_mask=~v_mask)
        else:
            v_mask = torch.ones(x_clean.shape[:-1], dtype=torch.bool, device=x_clean.device)
            h = self.cand_encoder(x_clean)
            h = self.encoder(h)

        h = self.final_ln(h)
        h = torch.nan_to_num(h, nan=0.0, posinf=50.0, neginf=-50.0).masked_fill(~v_mask.unsqueeze(-1), 0.0)
        attn_logits = torch.nan_to_num(
            self.pool_attn(h).squeeze(-1).float(), nan=0.0, posinf=50.0, neginf=-50.0
        ).clamp(-50.0, 50.0)
        attn_w = torch.softmax(attn_logits.masked_fill(~v_mask, -1e9), dim=-1)
        attn_w = torch.nan_to_num(attn_w, nan=0.0, posinf=0.0, neginf=0.0).masked_fill(~v_mask, 0.0)
        attn_w = (attn_w / attn_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(h.dtype)

        pooled = (h * attn_w.unsqueeze(-1)).sum(dim=-2)
        val_symlog = self.value_head(pooled).squeeze(-1)
        return val_symlog.squeeze(0) if squeeze else val_symlog


def count_parameters(module: nn.Module) -> int:
    """Count exact trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in module.parameters())


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint(
    path: str | Path,
    policy_net: RageBaitPolicyNet,
    value_net: Optional[RageBaitValueNet] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> Path:
    """Persist decoupled Actor (+ optional Critic) weights, configs, and metadata."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "policy_state_dict": policy_net.state_dict(),
        "policy_config": asdict(policy_net.config),
        "value_state_dict": value_net.state_dict() if value_net is not None else None,
        "value_config": asdict(value_net.config) if value_net is not None else None,
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, str(target))
    return target


def load_checkpoint(
    path: str | Path,
    device: Optional[str | torch.device] = None,
) -> tuple[RageBaitPolicyNet, Optional[RageBaitValueNet], dict[str, Any]]:
    """Load decoupled Actor (+ optional Critic) checkpoint onto target device."""
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    payload = torch.load(str(path), map_location=dev, weights_only=True)

    policy_cfg_raw = payload.get("policy_config")
    policy_cfg = PolicyNetConfig(**policy_cfg_raw) if isinstance(policy_cfg_raw, dict) else PolicyNetConfig()
    policy_net = RageBaitPolicyNet(policy_cfg).to(dev)
    policy_net.load_state_dict(payload["policy_state_dict"], strict=True)

    value_net: Optional[RageBaitValueNet] = None
    if payload.get("value_state_dict") is not None:
        value_cfg_raw = payload.get("value_config")
        value_cfg = ValueNetConfig(**value_cfg_raw) if isinstance(value_cfg_raw, dict) else ValueNetConfig()
        value_net = RageBaitValueNet(value_cfg).to(dev)
        value_net.load_state_dict(payload["value_state_dict"], strict=True)

    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    return policy_net, value_net, metadata


def create_initial_checkpoint(
    path: str | Path = MODELS_DIR / "init.pt",
    seed: int = 42,
) -> tuple[Path, str, int]:
    """Deterministically generate & save untrained initial checkpoint ``models/init.pt``."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    policy_net = RageBaitPolicyNet()
    value_net = RageBaitValueNet()
    meta = {
        "seed": seed,
        "stage": "init_untrained",
        "actor_params": count_parameters(policy_net),
        "critic_params": count_parameters(value_net),
    }
    saved = save_checkpoint(path, policy_net, value_net, metadata=meta)
    return saved, sha256_file(saved), saved.stat().st_size
