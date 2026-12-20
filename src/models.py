"""Teacher (DINOv2 ViT-B/14 with 4 registers) and Student (TinyViT-5M) models.

Key implementation details:
  1. Teacher (`vit_base_patch14_reg4_dinov2.lvd142m`, Darcet et al., ICLR 2024):
     - Eliminates background outlier/artifact tokens present in vanilla DINOv2.
     - Explicitly handles `num_prefix_tokens` (1 [CLS] + 4 registers = 5).
     - Computes exact last-block [CLS]-to-patch self-attention directly from QKV
       projections (immune to `timm` `fused_attn` version differences).
     - Pools 16x16 patch tokens and [CLS] attention weights to 7x7 to align
       with TinyViT-5M's final spatial stage.
  2. Student (`tiny_vit_5m_224.dist_in22k_ft_in1k`, Wu et al., ECCV 2022):
     - Extracts unpooled 7x7x320 spatial feature map and 320-d global pooled feature.
     - Lightweight training-only projectors (1x1 conv for spatial 320->768, linear
       for global 320->768); both are discarded at inference so deployment stays 5.4M.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv2RegTeacher(nn.Module):
    """DINOv2 ViT-B/14 + 4 register tokens teacher with clean attention extraction."""

    def __init__(
        self,
        model_name: str = "vit_base_patch14_reg4_dinov2.lvd142m",
        num_classes: int = 11,
        img_size: int = 224,
        pretrained: bool = True,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            img_size=img_size,
            dynamic_img_size=True,
        )
        self.embed_dim: int = int(self.backbone.num_features)  # 768 for ViT-B
        self.num_prefix_tokens: int = int(getattr(self.backbone, "num_prefix_tokens", 5))
        self.head = nn.Sequential(
            nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity(),
            nn.Linear(self.embed_dim, num_classes),
        )

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

    def unfreeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True

    def _extract_last_block_cls_attention(self, x_tokens: torch.Tensor) -> torch.Tensor:
        """Compute [CLS]-to-spatial-patch attention weights from the final ViT block.

        Args:
            x_tokens: Token sequence entering the final block, shape (B, N_total, D).

        Returns:
            cls_attn_grid: Normalized attention map over spatial patches, shape (B, H, W).
        """
        last_block = self.backbone.blocks[-1]
        attn = last_block.attn
        x_norm = last_block.norm1(x_tokens)
        B, N, C = x_norm.shape

        qkv = attn.qkv(x_norm).reshape(B, N, 3, attn.num_heads, C // attn.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
        q, k = qkv[0], qkv[1]
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q = attn.q_norm(q)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k = attn.k_norm(k)

        # Only need [CLS] query (index 0) attending to all keys -> (B, heads, 1, N)
        q_cls = q[:, :, 0:1, :] * attn.scale
        attn_logits = torch.matmul(q_cls, k.transpose(-2, -1))  # (B, heads, 1, N)
        attn_probs = attn_logits.softmax(dim=-1).squeeze(2)     # (B, heads, N)

        # Drop [CLS] and 4 register tokens -> keep only spatial patch tokens
        patch_attn = attn_probs[:, :, self.num_prefix_tokens:].mean(dim=1)  # (B, N_patch)
        patch_attn = patch_attn / (patch_attn.sum(dim=-1, keepdim=True) + 1e-8)

        grid_size = int(math.isqrt(patch_attn.shape[1]))
        return patch_attn.reshape(B, grid_size, grid_size)

    def forward(
        self,
        x: torch.Tensor,
        return_distill_features: bool = False,
        target_grid_size: int = 7,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        When `return_distill_features=True`, returns:
          - logits: (B, num_classes)
          - global_feat: (B, 768) [CLS] token representation
          - spatial_feat: (B, 768, 7, 7) pooled spatial patch tokens
          - attn_weights: (B, 7, 7) normalized [CLS]-to-patch attention weights
        """
        if not return_distill_features:
            tokens = self.backbone.forward_features(x)
            cls_feat = tokens[:, 0]
            logits = self.head(cls_feat)
            return {"logits": logits, "global_feat": cls_feat}

        # Step through ViT manually up to last block to capture clean QKV attention
        x_tok = self.backbone.patch_embed(x)
        x_tok = self.backbone._pos_embed(x_tok)
        x_tok = self.backbone.patch_drop(x_tok)
        x_tok = self.backbone.norm_pre(x_tok)

        for blk in self.backbone.blocks[:-1]:
            x_tok = blk(x_tok)

        cls_attn_16 = self._extract_last_block_cls_attention(x_tok)  # (B, 16, 16)
        x_tok = self.backbone.blocks[-1](x_tok)
        x_tok = self.backbone.norm(x_tok)

        cls_feat = x_tok[:, 0]  # (B, 768)
        patch_tokens = x_tok[:, self.num_prefix_tokens:]  # (B, 256, 768)
        B, N_patch, D = patch_tokens.shape
        g = int(math.isqrt(N_patch))
        patch_map = patch_tokens.transpose(1, 2).reshape(B, D, g, g)  # (B, 768, 16, 16)

        # Pool 16x16 -> 7x7 to match TinyViT-5M final stage spatial grid
        spatial_7 = F.adaptive_avg_pool2d(patch_map, (target_grid_size, target_grid_size))
        attn_7 = F.adaptive_avg_pool2d(
            cls_attn_16.unsqueeze(1), (target_grid_size, target_grid_size)
        ).squeeze(1)
        attn_7 = attn_7 / (attn_7.flatten(1).sum(dim=1, keepdim=True).view(B, 1, 1) + 1e-8)

        logits = self.head(cls_feat)
        return {
            "logits": logits,
            "global_feat": cls_feat,
            "spatial_feat": spatial_7,
            "attn_weights": attn_7,
        }


class TinyViTStudent(nn.Module):
    """TinyViT-5M student with training-only distillation projectors."""

    def __init__(
        self,
        model_name: str = "tiny_vit_5m_224.dist_in22k_ft_in1k",
        num_classes: int = 11,
        teacher_dim: int = 768,
        pretrained: bool = True,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )
        self.embed_dim: int = int(self.backbone.num_features)  # 320 for TinyViT-5M
        # Training-only projectors (discarded during deployment/inference)
        self.global_proj = nn.Linear(self.embed_dim, teacher_dim)
        self.spatial_proj = nn.Conv2d(self.embed_dim, teacher_dim, kernel_size=1, bias=True)

    def _to_nchw(self, feat: torch.Tensor) -> torch.Tensor:
        """Handle both NCHW (B, 320, 7, 7) and NHWC (B, 7, 7, 320) timm outputs."""
        if feat.ndim != 4:
            raise ValueError(f"Expected 4D spatial feature map, got {feat.shape}")
        if feat.shape[1] == self.embed_dim:
            return feat
        if feat.shape[-1] == self.embed_dim:
            return feat.permute(0, 3, 1, 2).contiguous()
        raise ValueError(
            f"Cannot infer channel dimension for embed_dim={self.embed_dim} in {feat.shape}"
        )

    def forward(
        self,
        x: torch.Tensor,
        return_distill_features: bool = False,
    ) -> Dict[str, torch.Tensor]:
        raw_feat = self.backbone.forward_features(x)
        spatial_nchw = self._to_nchw(raw_feat)  # (B, 320, 7, 7)
        logits = self.backbone.forward_head(raw_feat, pre_logits=False)
        global_feat = spatial_nchw.mean(dim=(2, 3))  # (B, 320)

        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "global_feat": global_feat,
            "spatial_raw": spatial_nchw,
        }
        if return_distill_features:
            out["proj_global"] = self.global_proj(global_feat)     # (B, 768)
            out["proj_spatial"] = self.spatial_proj(spatial_nchw)  # (B, 768, 7, 7)
        return out
