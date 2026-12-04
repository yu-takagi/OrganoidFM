from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from adapter import Adapter


def _make_adapter_forward_dinov2(block):
    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        if self.adapter_attn is not None:
            x = self.adapter_attn(x)
        x = x + self.ls2(self.mlp(self.norm2(x)))
        if self.adapter_ffn is not None:
            x = self.adapter_ffn(x)
        return x

    block.forward = types.MethodType(forward, block)


def _make_adapter_forward_dinov3(block):
    def _forward_list(self, x_list, rope_list):
        x_out = []
        for x, rope in zip(x_list, rope_list):
            x = x + self.ls1(self.attn(self.norm1(x), rope=rope))
            if self.adapter_attn is not None:
                x = self.adapter_attn(x)
            x = x + self.ls2(self.mlp(self.norm2(x)))
            if self.adapter_ffn is not None:
                x = self.adapter_ffn(x)
            x_out.append(x)
        return x_out

    block._forward_list = types.MethodType(_forward_list, block)


def _make_adapter_forward_timm(block):
    def forward(self, x):
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        if self.adapter_attn is not None:
            x = self.adapter_attn(x)
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        if self.adapter_ffn is not None:
            x = self.adapter_ffn(x)
        return x

    block.forward = types.MethodType(forward, block)


def _make_adapter_forward_sam(block):
    def forward(self, x):
        assert self.window_size == 0, "SAM adapter routing assumes global attention"
        x = x + self.attn(self.norm1(x))
        if self.adapter_attn is not None:
            x = self.adapter_attn(x)
        x = x + self.mlp(self.norm2(x))
        if self.adapter_ffn is not None:
            x = self.adapter_ffn(x)
        return x

    block.forward = types.MethodType(forward, block)


def _make_adapter_forward_clip(block):
    def forward(self, q_x, k_x=None, v_x=None, attn_mask=None):
        x = q_x + self.ls_1(self.attention(q_x=self.ln_1(q_x), k_x=k_x, v_x=v_x, attn_mask=attn_mask))
        if self.adapter_attn is not None:
            x = self.adapter_attn(x)
        x = x + self.ls_2(self.mlp(self.ln_2(x)))
        if self.adapter_ffn is not None:
            x = self.adapter_ffn(x)
        return x

    block.forward = types.MethodType(forward, block)


class LightMetaArch(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        adapter_bottleneck: int = 2,
        proj_dim: int = 128,
        temperature: float = 0.07,
        adapt_mode: str = "adapter",
        lora_rank: int = 2,
        lora_targets: str = "qkv",
        lora_alpha: float | None = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.temperature = temperature
        self.adapt_mode = adapt_mode

        if hasattr(backbone, "embed_dim"):
            embed_dim = backbone.embed_dim
        elif hasattr(backbone, "num_features"):
            embed_dim = backbone.num_features
        elif hasattr(backbone, "EMBED_DIM"):
            embed_dim = backbone.EMBED_DIM
        elif hasattr(backbone, "output_dim"):
            embed_dim = backbone.output_dim
        else:
            embed_dim = 768
        self.embed_dim = embed_dim

        if hasattr(backbone, "rope_embed"):
            self._kind = "dinov3"
            _make_fn = _make_adapter_forward_dinov3
            adapter_dim = embed_dim
        elif type(backbone).__name__ == "DinoVisionTransformer":
            self._kind = "dinov2"
            _make_fn = _make_adapter_forward_dinov2
            adapter_dim = embed_dim
        elif type(backbone).__name__ == "CellposeSAMEncoder":
            self._kind = "sam"
            _make_fn = _make_adapter_forward_sam
            adapter_dim = embed_dim
        elif hasattr(backbone, "transformer") and hasattr(backbone.transformer, "resblocks"):
            self._kind = "clip"
            _make_fn = _make_adapter_forward_clip
            adapter_dim = backbone.transformer.width
        else:
            self._kind = "timm"
            _make_fn = _make_adapter_forward_timm
            adapter_dim = embed_dim
        self.adapter_dim = adapter_dim
        backbone_name = {"dinov3": "DINOv3", "timm": "timm/MAE", "dinov2": "DINOv2",
                         "sam": "CellPose-SAM", "clip": "CLIP"}[self._kind]

        adapter_blocks = (self.backbone.encoder.blocks if self._kind == "sam"
                          else self.backbone.transformer.resblocks if self._kind == "clip"
                          else self.backbone.blocks)
        self.adapters = nn.ModuleList()
        if adapt_mode == "adapter":
            for p in self.backbone.parameters():
                p.requires_grad = False
            for block in adapter_blocks:
                adapter_attn = Adapter(adapter_dim, adapter_bottleneck)
                adapter_ffn = Adapter(adapter_dim, adapter_bottleneck)
                block.adapter_attn = adapter_attn
                block.adapter_ffn = adapter_ffn
                _make_fn(block)
                self.adapters.append(adapter_attn)
                self.adapters.append(adapter_ffn)
        elif adapt_mode == "lora":
            from lora import inject_lora
            for p in self.backbone.parameters():
                p.requires_grad = False
            for m in inject_lora(self.backbone, r=lora_rank, targets=lora_targets, alpha=lora_alpha):
                self.adapters.append(m)
        elif adapt_mode == "fullft":
            for p in self.backbone.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unknown adapt_mode: {adapt_mode!r}")

        self.projector = nn.Sequential(
            nn.Linear(embed_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )

        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_proj = sum(p.numel() for p in self.projector.parameters())
        n_encoder_trainable = n_trainable - n_proj
        print(f"LightMetaArch ({backbone_name}, adapt_mode={adapt_mode}): "
              f"{n_encoder_trainable:,} trainable encoder params "
              f"+ {n_proj:,} projector params (discarded) = {n_trainable:,} total trainable")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self._kind == "timm":
            feats = self.backbone.forward_features(x)
            cls_token = feats[:, 0]
        elif self._kind == "clip":
            cls_token = self.backbone(x)
        else:
            out = self.backbone.forward_features(x)
            cls_token = out["x_norm_clstoken"]
        z = self.projector(cls_token)
        return F.normalize(z, dim=-1)

    def forward(
        self, view1: torch.Tensor, view2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z1 = self.encode(view1)
        z2 = self.encode(view2)
        return z1, z2

    @staticmethod
    def info_nce_loss(
        z1: torch.Tensor,
        z2: torch.Tensor,
        temperature: float = 0.07,
    ) -> torch.Tensor:
        if dist.is_initialized() and dist.get_world_size() > 1:
            z1_all = _gather_with_grad(z1)
            z2_all = _gather_with_grad(z2)
        else:
            z1_all = z1
            z2_all = z2

        B = z1.shape[0]
        N = z1_all.shape[0]
        rank = dist.get_rank() if dist.is_initialized() else 0

        sim_12 = z1 @ z2_all.T / temperature
        sim_21 = z2 @ z1_all.T / temperature

        pos_idx = torch.arange(B, device=z1.device) + rank * B

        loss_12 = F.cross_entropy(sim_12, pos_idx)
        loss_21 = F.cross_entropy(sim_21, pos_idx)

        return (loss_12 + loss_21) / 2

    def get_adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return self.backbone.state_dict()


class _GatherWithGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        world_size = dist.get_world_size()
        output = [torch.zeros_like(x) for _ in range(world_size)]
        dist.all_gather(output, x)
        return torch.cat(output, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        B = grad_output.shape[0] // world_size
        return grad_output[rank * B : (rank + 1) * B]


def _gather_with_grad(x: torch.Tensor) -> torch.Tensor:
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return x
    return _GatherWithGrad.apply(x)
