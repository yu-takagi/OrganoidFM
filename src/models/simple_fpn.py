from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleFPN(nn.Module):
    def __init__(
        self,
        in_channels: int = 768,
        out_channels: int = 256,
        num_outs: int = 4,
        use_last_only: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_outs = num_outs
        self.use_last_only = use_last_only

        num_groups = 32 if out_channels >= 32 else out_channels

        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.GroupNorm(num_groups, out_channels),
        )

        self.lateral = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.GroupNorm(num_groups, out_channels),
        )

        self.down1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_groups, out_channels),
        )

        self.down2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_groups, out_channels),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_groups, out_channels),
        )

    def forward(self, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        if self.use_last_only:
            x = inputs[-1]
            outs = [
                self.up(x),
                self.lateral(x),
                self.down1(x),
                self.down2(x),
            ]
        else:
            assert len(inputs) >= self.num_outs, (
                f"Expected >= {self.num_outs} inputs, got {len(inputs)}"
            )
            outs = [
                self.up(inputs[0]),
                self.lateral(inputs[1]),
                self.down1(inputs[2]),
                self.down2(inputs[3]),
            ]
        return tuple(outs[:self.num_outs])


class ChannelProjection(nn.Module):
    def __init__(
        self,
        in_channels: int = 768,
        out_channels: list[int] = [192, 384, 768, 768],
    ):
        super().__init__()
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, oc, kernel_size=1),
                nn.BatchNorm2d(oc),
                nn.ReLU(inplace=True),
            )
            for oc in out_channels
        ])

    def forward(self, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        assert len(inputs) == len(self.projections)
        return tuple(proj(x) for proj, x in zip(self.projections, inputs))


def _register():
    try:
        from mmdet.registry import MODELS
        if not MODELS.module_dict.get("SimpleFPN"):
            MODELS.register_module(module=SimpleFPN)
        if not MODELS.module_dict.get("ChannelProjection"):
            MODELS.register_module(module=ChannelProjection)
    except ImportError:
        pass


_register()
