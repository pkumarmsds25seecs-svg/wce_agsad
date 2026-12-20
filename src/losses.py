"""Loss functions for E0, E1, E2, E3, E4, and Fold-0 ablations (E4_no_attn, E4_no_cbkl).

Components:
  1. LogitAdjustedCE (Menon et al., ICLR 2021):
     Adds tau * log(pi_y) to training logits to counter severe WCE class imbalance.
  2. ClassBalancedKL:
     Standard Hinton KL distillation weighted per-sample by w_y proportional to
     pi_y^(-gamma) (normalized to mean 1 over classes) so rare lesions are not
     drowned out by Normal Clean Mucosa.
  3. GlobalFeatureCosineLoss (for E2 / E3):
     1 - cos(proj(f_student_global), f_teacher_cls).
  4. SpatialPatchCosineLoss (for E4 / E4_no_attn):
     7x7 token-wise cosine loss weighted either by teacher's [CLS]-to-patch
     self-attention (E4) or uniform 1/49 weights (E4_no_attn).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitAdjustedCrossEntropy(nn.Module):
    """Training-time logit adjustment for long-tailed classification (Menon et al., 2021)."""

    def __init__(self, class_counts: np.ndarray, tau: float = 1.0) -> None:
        super().__init__()
        counts = np.asarray(class_counts, dtype=np.float64)
        priors = np.clip(counts / max(counts.sum(), 1.0), 1e-12, 1.0)
        log_priors = np.log(priors).astype(np.float32)
        self.tau = float(tau)
        self.register_buffer("log_priors", torch.from_numpy(log_priors))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adjusted = logits + self.tau * self.log_priors.unsqueeze(0)
        return F.cross_entropy(adjusted, targets)


class ClassBalancedKLLoss(nn.Module):
    """KL divergence distillation with optional inverse-frequency class weighting."""

    def __init__(
        self,
        class_counts: np.ndarray,
        temperature: float = 4.0,
        use_class_balance: bool = True,
        gamma: float = 0.35,
    ) -> None:
        super().__init__()
        self.T = float(temperature)
        self.use_class_balance = bool(use_class_balance)

        counts = np.asarray(class_counts, dtype=np.float64)
        priors = np.clip(counts / max(counts.sum(), 1.0), 1e-12, 1.0)
        if self.use_class_balance:
            weights = priors ** (-float(gamma))
            weights = weights / weights.mean()
        else:
            weights = np.ones_like(priors)
        self.register_buffer("class_weights", torch.from_numpy(weights.astype(np.float32)))

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        log_p_s = F.log_softmax(student_logits / self.T, dim=-1)
        p_t = F.softmax(teacher_logits.detach() / self.T, dim=-1)
        # Per-sample KL: sum over class dimension -> shape (B,)
        kl_per_sample = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (self.T ** 2)
        if self.use_class_balance:
            w = self.class_weights[targets]
            return (kl_per_sample * w).mean()
        return kl_per_sample.mean()


def global_feature_cosine_loss(
    student_proj_global: torch.Tensor,
    teacher_global: torch.Tensor,
) -> torch.Tensor:
    """1 - cosine_similarity between projected student global vector and teacher [CLS]."""
    s_norm = F.normalize(student_proj_global, dim=-1)
    t_norm = F.normalize(teacher_global.detach(), dim=-1)
    return (1.0 - (s_norm * t_norm).sum(dim=-1)).mean()


def spatial_patch_cosine_loss(
    student_proj_spatial: torch.Tensor,
    teacher_spatial: torch.Tensor,
    attn_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """7x7 patch-level cosine distillation loss, optionally weighted by teacher attention.

    Args:
        student_proj_spatial: (B, D, H, W)
        teacher_spatial: (B, D, H, W)
        attn_weights: Optional (B, H, W) non-negative weights summing to 1 per image.
    """
    s_norm = F.normalize(student_proj_spatial, dim=1)
    t_norm = F.normalize(teacher_spatial.detach(), dim=1)
    # Token-wise cosine distance: shape (B, H, W)
    cos_dist = 1.0 - (s_norm * t_norm).sum(dim=1)

    if attn_weights is not None:
        w = attn_weights.detach()
        w = w / (w.flatten(1).sum(dim=1, keepdim=True).view(-1, 1, 1) + 1e-8)
        return (cos_dist * w).flatten(1).sum(dim=1).mean()
    return cos_dist.mean()


class WCEExperimentLoss(nn.Module):
    """Unified loss dispatcher covering E0, E1, E2, E3, E4, E4_no_attn, and E4_no_cbkl."""

    def __init__(
        self,
        class_counts: np.ndarray,
        use_logit_adj: bool,
        use_teacher: bool,
        spatial_patch_kd: bool,
        use_attention_weights: bool,
        use_class_balanced_kl: bool,
        tau: float = 1.0,
        temperature: float = 4.0,
        cb_kl_gamma: float = 0.35,
        lambda_ce: float = 1.0,
        lambda_kl: float = 1.0,
        lambda_feat: float = 2.0,
    ) -> None:
        super().__init__()
        self.use_teacher = use_teacher
        self.spatial_patch_kd = spatial_patch_kd
        self.use_attention_weights = use_attention_weights
        self.lambda_ce = float(lambda_ce)
        self.lambda_kl = float(lambda_kl)
        self.lambda_feat = float(lambda_feat)

        self.ce_loss = (
            LogitAdjustedCrossEntropy(class_counts, tau=tau)
            if use_logit_adj
            else nn.CrossEntropyLoss()
        )
        self.kl_loss = (
            ClassBalancedKLLoss(
                class_counts=class_counts,
                temperature=temperature,
                use_class_balance=use_class_balanced_kl,
                gamma=cb_kl_gamma,
            )
            if use_teacher
            else None
        )

    def forward(
        self,
        student_out: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        teacher_out: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        loss_ce = self.ce_loss(student_out["logits"], targets)
        total = self.lambda_ce * loss_ce
        logs = {"loss_ce": loss_ce.detach()}

        if self.use_teacher:
            if teacher_out is None or self.kl_loss is None:
                raise ValueError("teacher_out must be provided when use_teacher=True")
            loss_kl = self.kl_loss(student_out["logits"], teacher_out["logits"], targets)

            if self.spatial_patch_kd:
                attn = teacher_out["attn_weights"] if self.use_attention_weights else None
                loss_feat = spatial_patch_cosine_loss(
                    student_out["proj_spatial"],
                    teacher_out["spatial_feat"],
                    attn_weights=attn,
                )
            else:
                loss_feat = global_feature_cosine_loss(
                    student_out["proj_global"],
                    teacher_out["global_feat"],
                )

            total = total + self.lambda_kl * loss_kl + self.lambda_feat * loss_feat
            logs["loss_kl"] = loss_kl.detach()
            logs["loss_feat"] = loss_feat.detach()

        logs["loss_total"] = total.detach()
        return {"loss": total, **logs}
