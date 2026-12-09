from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import timm
import torch
import torch.nn as nn
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


@dataclass
class BackboneInfo:
    name: str
    category: str
    embed_dim: int
    patch_size: int
    image_size: int
    num_patches: int = 0
    feature_map_dim: int = 0

    def __post_init__(self):
        if self.num_patches == 0:
            self.num_patches = (self.image_size // self.patch_size) ** 2
        if self.feature_map_dim == 0:
            self.feature_map_dim = self.embed_dim


class BackboneWrapper(nn.Module):
    def __init__(self, model: nn.Module, info: BackboneInfo):
        super().__init__()
        self.model = model
        self.info = info
        self._frozen = False

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if isinstance(out, dict):
            if "x_norm_clstoken" in out:
                return out["x_norm_clstoken"]
            elif "cls_token" in out:
                return out["cls_token"]
        if isinstance(out, torch.Tensor):
            if out.dim() == 2:
                return out
            elif out.dim() == 3:
                return out[:, 0]
        raise ValueError(f"Cannot extract features from output type: {type(out)}")

    def extract_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "trunk") and hasattr(self.model.trunk, "forward_features"):
            out = self.model.trunk.forward_features(x)
        elif hasattr(self.model, "forward_intermediates") and not hasattr(self.model, "forward_features"):
            intermediates = self.model.forward_intermediates(
                x, indices=[-1], output_fmt="NLC",
            )
            tokens = intermediates["image_intermediates"][-1]
            B, N, D = tokens.shape
            h = w = int(N**0.5)
            assert h * w == N, (
                f"Non-square feature map: N={N} (expected {self.info.num_patches}). "
                f"Check image_size={self.info.image_size} / patch_size={self.info.patch_size}"
            )
            return tokens.permute(0, 2, 1).reshape(B, D, h, w)
        elif hasattr(self.model, "forward_features"):
            out = self.model.forward_features(x)
        else:
            out = self.model(x)
        if isinstance(out, dict):
            if "x_norm_patchtokens" in out:
                tokens = out["x_norm_patchtokens"]
            elif "patch_tokens" in out:
                tokens = out["patch_tokens"]
            else:
                raise ValueError(f"Cannot extract feature map from dict keys: {out.keys()}")
        elif isinstance(out, torch.Tensor):
            if out.dim() == 3:
                trunk = getattr(self.model, "trunk", self.model)
                n_prefix = getattr(trunk, "num_prefix_tokens", 1)
                tokens = out[:, n_prefix:]
            else:
                return out
        else:
            raise ValueError(f"Unexpected output type: {type(out)}")

        B, N, D = tokens.shape
        h = w = int(N**0.5)
        assert h * w == N, (
            f"Non-square feature map: N={N} (expected {self.info.num_patches}). "
            f"Check image_size={self.info.image_size} / patch_size={self.info.patch_size}"
        )
        return tokens.permute(0, 2, 1).reshape(B, D, h, w)

    def freeze(self) -> None:
        for p in self.model.parameters():
            p.requires_grad = False
        self._frozen = True
        logger.info(f"Backbone {self.info.name} frozen.")

    def unfreeze(self) -> None:
        for p in self.model.parameters():
            p.requires_grad = True
        self._frozen = False
        logger.info(f"Backbone {self.info.name} unfrozen.")

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def load_backbone(cfg: DictConfig) -> BackboneWrapper:
    name = cfg.name
    category = cfg.category
    logger.info(f"Loading backbone: {name} (category {category})")

    if name == "dinov2":
        return _load_dinov2(cfg)
    elif name == "dinov3":
        return _load_dinov3(cfg)
    elif name.startswith("mae_adapter"):
        return _load_mae_adapter(cfg)
    elif name == "mae":
        return _load_mae(cfg)
    elif name.startswith("clip_adapter"):
        return _load_clip_adapter(cfg)
    elif name == "clip":
        return _load_clip(cfg)
    elif name == "conch":
        return _load_conch(cfg)
    elif name == "virchow":
        return _load_pathology(cfg)
    elif name == "biomedclip":
        return _load_biomedclip(cfg)
    elif name.startswith(("orgfm_", "dinov2_lora", "dinov2_fullft")):
        return _load_organoid_fm(cfg)
    elif name == "scratch_dinov2":
        return _load_scratch_dinov2(cfg)
    elif name == "scratch_dinov3":
        return _load_scratch_dinov3(cfg)
    elif name.startswith("cellpose_adapter"):
        return _load_cellpose_adapter(cfg)
    elif name == "cellpose":
        return _load_cellpose(cfg)
    elif name in ("resnet50", "convnextv2_base"):
        return _load_timm_cnn(cfg)
    else:
        raise ValueError(f"Unknown backbone: {name}")


def _load_dinov2(cfg: DictConfig) -> BackboneWrapper:
    model = torch.hub.load("facebookresearch/dinov2", cfg.model_name)
    info = BackboneInfo(
        name="dinov2",
        category="A",
        embed_dim=cfg.embed_dim,
        patch_size=cfg.patch_size,
        image_size=cfg.image_size,
    )
    return BackboneWrapper(model, info)


def _load_dinov3(cfg: DictConfig) -> BackboneWrapper:
    weights_path = cfg.weights_url
    model = torch.hub.load(
        "facebookresearch/dinov3", cfg.model_name,
        pretrained=False,
    )
    if not weights_path or not Path(weights_path).exists():
        raise FileNotFoundError(f"DINOv3 weights not found at {weights_path} (see README)")
    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state_dict)
    logger.info(f"Loaded DINOv3 weights from {weights_path}")
    info = BackboneInfo(
        name="dinov3",
        category="A",
        embed_dim=cfg.embed_dim,
        patch_size=cfg.patch_size,
        image_size=cfg.image_size,
    )
    return BackboneWrapper(model, info)


def _load_mae(cfg: DictConfig) -> BackboneWrapper:
    model = timm.create_model(
        "vit_base_patch16_224.mae",
        pretrained=True,
        num_classes=0,
    )
    info = BackboneInfo(
        name="mae", category="A",
        embed_dim=768, patch_size=16, image_size=224,
    )
    return BackboneWrapper(model, info)


def _load_mae_adapter(cfg: DictConfig) -> BackboneWrapper:
    import types

    model = timm.create_model("vit_base_patch16_224.mae", pretrained=False, num_classes=0)
    adapter_bottleneck = int(getattr(cfg, "adapter_bottleneck", 2))
    if adapter_bottleneck > 0:
        from src.backbones.adapter import Adapter

        def _adapter_forward(self, x):
            x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
            if self.adapter_attn is not None:
                x = self.adapter_attn(x)
            x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
            if self.adapter_ffn is not None:
                x = self.adapter_ffn(x)
            return x

        for block in model.blocks:
            block.adapter_attn = Adapter(cfg.embed_dim, adapter_bottleneck)
            block.adapter_ffn = Adapter(cfg.embed_dim, adapter_bottleneck)
            block.forward = types.MethodType(_adapter_forward, block)
        logger.info(f"Injected adapters (MAE): bottleneck={adapter_bottleneck}, "
                    f"{len(model.blocks) * 2} adapters")

    if not cfg.weights_url or not Path(cfg.weights_url).exists():
        raise FileNotFoundError(f"MAE-adapter weights not found at {cfg.weights_url} (see README)")
    state_dict = torch.load(cfg.weights_url, map_location="cpu")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logger.info(f"Loaded MAE-adapter weights from {cfg.weights_url} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})")

    info = BackboneInfo(
        name=cfg.name, category="A",
        embed_dim=768, patch_size=16, image_size=224,
    )
    return BackboneWrapper(model, info)


def _load_clip(cfg: DictConfig) -> BackboneWrapper:
    try:
        import open_clip
    except ImportError:
        raise ImportError("Install open_clip_torch: pip install open_clip_torch")

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained="openai"
    )
    visual = model.visual
    info = BackboneInfo(
        name="clip", category=cfg.category,
        embed_dim=cfg.embed_dim, patch_size=cfg.patch_size, image_size=cfg.image_size,
        feature_map_dim=768,
    )
    return BackboneWrapper(visual, info)


def _load_clip_adapter(cfg: DictConfig) -> BackboneWrapper:
    import types

    try:
        import open_clip
    except ImportError:
        raise ImportError("Install open_clip_torch: pip install open_clip_torch")

    model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    visual = model.visual
    adapter_bottleneck = int(getattr(cfg, "adapter_bottleneck", 2))
    if adapter_bottleneck > 0:
        from src.backbones.adapter import Adapter

        width = visual.transformer.width

        def _adapter_forward(self, q_x, k_x=None, v_x=None, attn_mask=None):
            x = q_x + self.ls_1(self.attention(q_x=self.ln_1(q_x), k_x=k_x, v_x=v_x, attn_mask=attn_mask))
            if self.adapter_attn is not None:
                x = self.adapter_attn(x)
            x = x + self.ls_2(self.mlp(self.ln_2(x)))
            if self.adapter_ffn is not None:
                x = self.adapter_ffn(x)
            return x

        for block in visual.transformer.resblocks:
            block.adapter_attn = Adapter(width, adapter_bottleneck)
            block.adapter_ffn = Adapter(width, adapter_bottleneck)
            block.forward = types.MethodType(_adapter_forward, block)
        logger.info(f"Injected adapters (CLIP): bottleneck={adapter_bottleneck}, "
                    f"{len(visual.transformer.resblocks) * 2} adapters")

    if not cfg.weights_url or not Path(cfg.weights_url).exists():
        raise FileNotFoundError(f"CLIP-adapter weights not found at {cfg.weights_url} (see README)")
    state_dict = torch.load(cfg.weights_url, map_location="cpu")
    missing, unexpected = visual.load_state_dict(state_dict, strict=False)
    logger.info(f"Loaded CLIP-adapter weights from {cfg.weights_url} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})")

    def _forward_features_patch(self, x):
        x = self._embeds(x)
        x = self.transformer(x)
        x = self.ln_post(x)
        return x

    visual.forward_features_patch = types.MethodType(_forward_features_patch, visual)

    info = BackboneInfo(
        name=cfg.name, category="A",
        embed_dim=getattr(cfg, "embed_dim", 512),
        patch_size=getattr(cfg, "patch_size", 16),
        image_size=getattr(cfg, "image_size", 224),
        feature_map_dim=768,
    )
    return BackboneWrapper(visual, info)


def _load_pathology(cfg: DictConfig) -> BackboneWrapper:
    try:
        extra_kwargs = {}
        if cfg.name == "virchow":
            extra_kwargs["mlp_layer"] = timm.layers.SwiGLUPacked
            extra_kwargs["act_layer"] = torch.nn.SiLU
        model = timm.create_model(
            f"hf_hub:{cfg.hf_repo}",
            pretrained=True,
            num_classes=0,
            **extra_kwargs,
        )
    except Exception as e:
        logger.error(
            f"Failed to load {cfg.name} from {cfg.hf_repo}. "
            f"You may need to accept the license on HuggingFace and set HF_TOKEN. "
            f"Error: {e}"
        )
        raise

    info = BackboneInfo(
        name=cfg.name, category="B",
        embed_dim=cfg.embed_dim, patch_size=cfg.patch_size, image_size=cfg.image_size,
    )
    return BackboneWrapper(model, info)


class _ConchVisualWrapper(nn.Module):
    def __init__(self, conch_model: nn.Module):
        super().__init__()
        self.conch_model = conch_model
        self.trunk = conch_model.visual.trunk

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conch_model.encode_image(
            x, proj_contrast=False, normalize=False,
        )


def _load_conch(cfg: DictConfig) -> BackboneWrapper:
    try:
        from conch.open_clip_custom import create_model_from_pretrained
    except ImportError:
        raise ImportError(
            "Install conch: pip install git+https://github.com/mahmoodlab/CONCH.git"
        )

    model, _ = create_model_from_pretrained(
        "conch_ViT-B-16", "hf_hub:MahmoodLab/conch",
    )
    wrapped = _ConchVisualWrapper(model)
    info = BackboneInfo(
        name="conch", category="B",
        embed_dim=cfg.embed_dim, patch_size=cfg.patch_size,
        image_size=cfg.image_size,
        feature_map_dim=768,
    )
    return BackboneWrapper(wrapped, info)


def _load_biomedclip(cfg: DictConfig) -> BackboneWrapper:
    try:
        import open_clip
    except ImportError:
        raise ImportError("Install open_clip_torch")

    model, _, preprocess = open_clip.create_model_and_transforms(
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    )
    visual = model.visual
    info = BackboneInfo(
        name="biomedclip", category=cfg.category,
        embed_dim=cfg.embed_dim, patch_size=cfg.patch_size, image_size=cfg.image_size,
        feature_map_dim=768,
    )
    return BackboneWrapper(visual, info)


def _load_organoid_fm(cfg: DictConfig) -> BackboneWrapper:
    import types

    base_model = getattr(cfg, "base_model", "dinov2")

    if base_model == "dinov3":
        cache_dir = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov3_main"
        if cache_dir.exists():
            model = torch.hub.load(
                str(cache_dir), cfg.model_name,
                pretrained=False, source="local",
            )
        else:
            model = torch.hub.load(
                "facebookresearch/dinov3", cfg.model_name,
                pretrained=False,
            )
        dinov3_base = Path("pretrained/dinov3_vitb16_pretrain_lvd1689m.pth")
        if not dinov3_base.exists():
            raise FileNotFoundError(f"DINOv3 base weights not found at {dinov3_base} (see README)")
        base_sd = torch.load(dinov3_base, map_location="cpu")
        model.load_state_dict(base_sd, strict=False)
        logger.info(f"Loaded DINOv3 base weights from {dinov3_base}")
    else:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")

    adapter_bottleneck = getattr(cfg, "adapter_bottleneck", 0)
    if adapter_bottleneck > 0:
        from src.backbones.adapter import Adapter

        if base_model == "dinov3":
            def _adapter_forward_list(self, x_list, rope_list):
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

            for block in model.blocks:
                block.adapter_attn = Adapter(cfg.embed_dim, adapter_bottleneck)
                block.adapter_ffn = Adapter(cfg.embed_dim, adapter_bottleneck)
                block._forward_list = types.MethodType(_adapter_forward_list, block)
        else:
            def _adapter_forward(self, x):
                x = x + self.ls1(self.attn(self.norm1(x)))
                if self.adapter_attn is not None:
                    x = self.adapter_attn(x)
                x = x + self.ls2(self.mlp(self.norm2(x)))
                if self.adapter_ffn is not None:
                    x = self.adapter_ffn(x)
                return x

            for block in model.blocks:
                block.adapter_attn = Adapter(cfg.embed_dim, adapter_bottleneck)
                block.adapter_ffn = Adapter(cfg.embed_dim, adapter_bottleneck)
                block.forward = types.MethodType(_adapter_forward, block)

        logger.info(f"Injected adapters ({base_model}): bottleneck={adapter_bottleneck}, "
                     f"{len(model.blocks) * 2} adapters")

    if not cfg.weights_url or not Path(cfg.weights_url).exists():
        raise FileNotFoundError(f"Adapted backbone weights not found at {cfg.weights_url} (see README)")
    state_dict = torch.load(cfg.weights_url, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    logger.info(f"Loaded Organoid-FM weights from {cfg.weights_url}")

    info = BackboneInfo(
        name=cfg.name, category="C",
        embed_dim=cfg.embed_dim, patch_size=cfg.patch_size, image_size=cfg.image_size,
    )
    return BackboneWrapper(model, info)


def _vit_scratch_init(model: nn.Module) -> None:
    from torch.nn.init import trunc_normal_

    for m in model.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    for tok_name in ("cls_token", "mask_token", "register_tokens", "pos_embed"):
        tok = getattr(model, tok_name, None)
        if tok is not None:
            trunc_normal_(tok, std=0.02)


def _load_scratch_dinov2(cfg: DictConfig) -> BackboneWrapper:
    model = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vitb14",
        pretrained=False,
    )
    _vit_scratch_init(model)
    logger.info("scratch_dinov2: all parameters truly randomized (trunc_normal std=0.02, LN=1)")
    info = BackboneInfo(
        name="scratch_dinov2", category="E",
        embed_dim=cfg.embed_dim, patch_size=cfg.patch_size, image_size=cfg.image_size,
    )
    return BackboneWrapper(model, info)


def _load_cellpose(cfg: DictConfig) -> BackboneWrapper:
    from src.backbones.cellpose_backbone import CellposeSAMEncoder

    img_size = getattr(cfg, "image_size", 256)
    model = CellposeSAMEncoder(pretrained=True, img_size=img_size)
    info = BackboneInfo(
        name="cellpose", category="D",
        embed_dim=1024, patch_size=8, image_size=img_size,
    )
    return BackboneWrapper(model, info)


def _load_cellpose_adapter(cfg: DictConfig) -> BackboneWrapper:
    import types
    from src.backbones.cellpose_backbone import CellposeSAMEncoder

    img_size = getattr(cfg, "image_size", 256)
    model = CellposeSAMEncoder(pretrained=True, img_size=img_size)
    adapter_bottleneck = int(getattr(cfg, "adapter_bottleneck", 2))
    if adapter_bottleneck > 0:
        from src.backbones.adapter import Adapter

        def _adapter_forward(self, x):
            x = x + self.attn(self.norm1(x))
            if self.adapter_attn is not None:
                x = self.adapter_attn(x)
            x = x + self.mlp(self.norm2(x))
            if self.adapter_ffn is not None:
                x = self.adapter_ffn(x)
            return x

        for block in model.encoder.blocks:
            block.adapter_attn = Adapter(1024, adapter_bottleneck)
            block.adapter_ffn = Adapter(1024, adapter_bottleneck)
            block.forward = types.MethodType(_adapter_forward, block)
        logger.info(f"Injected adapters (CellPose-SAM): bottleneck={adapter_bottleneck}, "
                    f"{len(model.encoder.blocks) * 2} adapters")

    if not cfg.weights_url or not Path(cfg.weights_url).exists():
        raise FileNotFoundError(f"CellPose-SAM-adapter weights not found at {cfg.weights_url} (see README)")
    state_dict = torch.load(cfg.weights_url, map_location="cpu")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logger.info(f"Loaded CellPose-SAM-adapter weights from {cfg.weights_url} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})")

    info = BackboneInfo(
        name=cfg.name, category="D",
        embed_dim=1024, patch_size=8, image_size=img_size,
    )
    return BackboneWrapper(model, info)


def _load_scratch_dinov3(cfg: DictConfig) -> BackboneWrapper:
    cache_dir = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov3_main"
    if cache_dir.exists():
        model = torch.hub.load(
            str(cache_dir), cfg.model_name,
            pretrained=False, source="local",
        )
    else:
        model = torch.hub.load(
            "facebookresearch/dinov3", cfg.model_name,
            pretrained=False,
        )
    _vit_scratch_init(model)
    logger.info("scratch_dinov3: all parameters truly randomized (trunc_normal std=0.02, LN=1)")
    info = BackboneInfo(
        name="scratch_dinov3", category="E",
        embed_dim=cfg.embed_dim, patch_size=cfg.patch_size, image_size=cfg.image_size,
    )
    return BackboneWrapper(model, info)


def _load_timm_cnn(cfg: DictConfig) -> BackboneWrapper:
    model = timm.create_model(
        cfg.model_name,
        pretrained=cfg.get("pretrained", True),
        num_classes=0,
    )
    info = BackboneInfo(
        name=cfg.name, category=cfg.category,
        embed_dim=cfg.embed_dim, patch_size=cfg.patch_size, image_size=cfg.image_size,
    )
    return BackboneWrapper(model, info)
