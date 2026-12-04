from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 2, alpha: float | None = None,
                 dropout: float = 0.0):
        super().__init__()
        assert isinstance(base, nn.Linear), type(base)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.alpha = float(alpha) if alpha is not None else float(r)
        self.scaling = self.alpha / self.r
        in_f, out_f = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.empty(self.r, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (self.drop(x) @ self.lora_A.t()) @ self.lora_B.t()
        return base_out + self.scaling * lora_out

    @torch.no_grad()
    def merge_into_base(self) -> None:
        delta = self.scaling * (self.lora_B @ self.lora_A)
        self.base.weight.data.add_(delta.to(self.base.weight.dtype))
        self.lora_B.zero_()


def inject_lora(backbone: nn.Module, r: int = 2, targets: str = "qkv",
                alpha: float | None = None) -> list[LoRALinear]:
    tgt = {t.strip() for t in targets.split(",") if t.strip()}
    loras: list[LoRALinear] = []
    for block in backbone.blocks:
        attn = block.attn
        for name in ("qkv", "proj"):
            if name in tgt and isinstance(getattr(attn, name, None), nn.Linear):
                lin = getattr(attn, name)
                lora = LoRALinear(lin, r=r, alpha=alpha)
                setattr(attn, name, lora)
                loras.append(lora)
    return loras


@torch.no_grad()
def merge_lora(backbone: nn.Module) -> int:
    n = 0
    for block in backbone.blocks:
        attn = block.attn
        for name in ("qkv", "proj"):
            m = getattr(attn, name, None)
            if isinstance(m, LoRALinear):
                m.merge_into_base()
                setattr(attn, name, m.base)
                n += 1
    return n
