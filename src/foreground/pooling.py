from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn


class ForegroundAwarePooling(nn.Module):
    def __init__(
        self,
        mode: str = "cls_plus_fg",
        alpha: float = 0.5,
        learnable_alpha: bool = False,
    ):
        super().__init__()
        self.mode = mode
        if learnable_alpha:
            self.alpha = nn.Parameter(torch.tensor(alpha))
        else:
            self.register_buffer("alpha", torch.tensor(alpha))

    def forward(
        self,
        cls_token: torch.Tensor,
        patch_tokens: torch.Tensor,
        fg_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.mode == "cls_only":
            return cls_token

        weights = fg_mask.unsqueeze(-1)
        weight_sum = weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
        fg_mean = (patch_tokens * weights).sum(dim=1) / weight_sum.squeeze(-1)

        if self.mode == "fg_mean":
            return fg_mean

        alpha = self.alpha.clamp(0.0, 1.0)
        return alpha * cls_token + (1.0 - alpha) * fg_mean


class ForegroundModulation(nn.Module):
    def __init__(self, eps: float = 0.1):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        feat_map: torch.Tensor,
        fg_mask: torch.Tensor,
    ) -> torch.Tensor:
        modulation = self.eps + (1.0 - self.eps) * fg_mask
        return feat_map * modulation


def prepare_fg_mask_for_pooling(
    binary_mask: np.ndarray,
    Hf: int,
    Wf: int,
) -> torch.Tensor:
    resized = cv2.resize(
        binary_mask, (Wf, Hf), interpolation=cv2.INTER_AREA
    )
    return torch.from_numpy(resized.astype(np.float32) / 255.0).reshape(-1)


def prepare_fg_mask_for_modulation(
    binary_mask: np.ndarray,
    Hf: int,
    Wf: int,
) -> torch.Tensor:
    resized = cv2.resize(
        binary_mask, (Wf, Hf), interpolation=cv2.INTER_AREA
    )
    return torch.from_numpy(resized.astype(np.float32) / 255.0).unsqueeze(0)
