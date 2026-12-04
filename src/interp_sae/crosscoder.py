from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Crosscoder(nn.Module):
    def __init__(self, d_model: int = 768, d_dict: int = 6144, k: int = 48):
        super().__init__()
        self.d_model = d_model
        self.d_dict = d_dict
        self.k = k

        self.encoder = nn.Linear(2 * d_model, d_dict, bias=True)

        self.decoder_base = nn.Linear(d_dict, d_model, bias=True)
        self.decoder_orgfm = nn.Linear(d_dict, d_model, bias=True)

        with torch.no_grad():
            self.decoder_base.weight.data = F.normalize(self.decoder_base.weight.data, dim=0)
            self.decoder_orgfm.weight.data = F.normalize(self.decoder_orgfm.weight.data, dim=0)

        self.register_buffer("feature_freq", torch.zeros(d_dict))
        self.register_buffer("n_forward", torch.tensor(0, dtype=torch.long))

    def encode(self, x_base: torch.Tensor, x_orgfm: torch.Tensor) -> torch.Tensor:
        x_cat = torch.cat([
            x_base - self.decoder_base.bias,
            x_orgfm - self.decoder_orgfm.bias,
        ], dim=-1)
        z_pre = self.encoder(x_cat)
        topk_vals, topk_idx = z_pre.topk(self.k, dim=-1)
        z = torch.zeros_like(z_pre)
        z.scatter_(-1, topk_idx, F.relu(topk_vals))
        return z

    def forward(
        self, x_base: torch.Tensor, x_orgfm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        x_cat = torch.cat([
            x_base - self.decoder_base.bias,
            x_orgfm - self.decoder_orgfm.bias,
        ], dim=-1)
        z_pre = self.encoder(x_cat)
        topk_vals, topk_idx = z_pre.topk(self.k, dim=-1)
        z = torch.zeros_like(z_pre)
        z.scatter_(-1, topk_idx, F.relu(topk_vals))

        x_hat_base = self.decoder_base(z)
        x_hat_orgfm = self.decoder_orgfm(z)

        recon_base = F.mse_loss(x_hat_base, x_base)
        recon_orgfm = F.mse_loss(x_hat_orgfm, x_orgfm)
        recon_loss = recon_base + recon_orgfm

        if self.training:
            active = (z > 0).float()
            self.feature_freq += active.sum(dim=0).detach()
            self.n_forward += x_base.shape[0]

        dead_mask = self.get_dead_mask()

        aux_loss = torch.tensor(0.0, device=x_base.device)
        if dead_mask.any() and self.training:
            residual_base = (x_base - x_hat_base.detach()).norm(dim=-1, keepdim=True)
            residual_orgfm = (x_orgfm - x_hat_orgfm.detach()).norm(dim=-1, keepdim=True)
            residual = residual_base + residual_orgfm
            dead_pre = z_pre[:, dead_mask]
            aux_loss = -(dead_pre * residual).mean() * 0.001

        total_loss = recon_loss + aux_loss

        info = {
            "recon_loss": recon_loss,
            "aux_loss": aux_loss,
            "recon_base": recon_base,
            "recon_orgfm": recon_orgfm,
            "loss": total_loss,
            "l0": (z > 0).float().sum(dim=-1).mean(),
            "dead_frac": dead_mask.float().mean(),
            "explained_var_base": 1.0 - recon_base / x_base.var(),
            "explained_var_orgfm": 1.0 - recon_orgfm / x_orgfm.var(),
        }

        return x_hat_base, x_hat_orgfm, z, info

    def get_dead_mask(self, threshold: float = 1e-5) -> torch.Tensor:
        if self.n_forward == 0:
            return torch.zeros(self.d_dict, dtype=torch.bool, device=self.feature_freq.device)
        freq = self.feature_freq / self.n_forward.float()
        return freq < threshold

    def normalize_decoders(self) -> None:
        with torch.no_grad():
            self.decoder_base.weight.data = F.normalize(self.decoder_base.weight.data, dim=0)
            self.decoder_orgfm.weight.data = F.normalize(self.decoder_orgfm.weight.data, dim=0)

    def classify_features(self, freq_threshold: float = 1e-5) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            base_norm = self.decoder_base.weight.norm(dim=0)
            orgfm_norm = self.decoder_orgfm.weight.norm(dim=0)
            ratio = orgfm_norm / (base_norm + 1e-8)

        dead = self.get_dead_mask(freq_threshold)
        alive = ~dead

        shared = alive & (ratio > 0.5) & (ratio < 2.0)
        orgfm_specific = alive & (ratio >= 2.0)
        base_specific = alive & (ratio <= 0.5)

        return {
            "base_norm": base_norm,
            "orgfm_norm": orgfm_norm,
            "ratio": ratio,
            "alive": alive,
            "dead": dead,
            "shared": shared,
            "orgfm_specific": orgfm_specific,
            "base_specific": base_specific,
        }
