from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import timm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BACKBONE_CONFIGS = {
    "dinov2": dict(
        model_name="vit_base_patch14_dinov2.lvd142m",
        pretrained=True,
        img_size=518,
        embed_dim=768,
        patch_size=14,
    ),
    "mae": dict(
        model_name="vit_base_patch16_224.mae",
        pretrained=True,
        img_size=224,
        embed_dim=768,
        patch_size=16,
    ),
    "clip": dict(
        model_name="vit_base_patch16_clip_224.openai",
        pretrained=True,
        img_size=224,
        embed_dim=768,
        patch_size=16,
    ),
    "biomedclip": dict(
        model_name="vit_base_patch16_clip_224.openai",
        pretrained=False,
        img_size=224,
        embed_dim=768,
        patch_size=16,
        checkpoint_path="weights/biomedclip_vit_b16.pth",
    ),
    "virchow": dict(
        model_name="hf_hub:paige-ai/Virchow2",
        pretrained=True,
        img_size=224,
        embed_dim=1280,
        patch_size=14,
        virchow=True,
    ),
    "scratch_dinov2": dict(
        model_name="vit_base_patch14_dinov2.lvd142m",
        pretrained=False,
        img_size=518,
        embed_dim=768,
        patch_size=14,
    ),
    "scratch_dinov3": dict(
        model_name="dinov3_vitb16",
        pretrained=False,
        img_size=518,
        embed_dim=768,
        patch_size=16,
        scratch_dinov3=True,
    ),
    "conch": dict(
        model_name="conch_vit_base",
        pretrained=True,
        img_size=224,
        embed_dim=512,
        patch_embed_dim=768,
        patch_size=16,
        conch=True,
    ),
    "cellpose": dict(
        model_name="cpsam",
        pretrained=True,
        img_size=256,
        embed_dim=1024,
        patch_size=8,
        cellpose=True,
    ),
    "resnet50": dict(
        model_name="resnet50.a1_in1k",
        pretrained=True,
        img_size=224,
        embed_dim=2048,
        patch_size=32,
        timm_cnn=True,
    ),
    "convnextv2_base": dict(
        model_name="convnextv2_base.fcmae_ft_in22k_in1k",
        pretrained=True,
        img_size=224,
        embed_dim=1024,
        patch_size=32,
        timm_cnn=True,
    ),
    "dinov3": dict(
        model_name="dinov3_vitb16",
        pretrained=False,
        img_size=518,
        embed_dim=768,
        patch_size=16,
        dinov3_weights="pretrained/dinov3_vitb16_pretrain_lvd1689m.pth",
    ),
}

_ORGFM_DIR = Path("pretrain/out/orgfm")

def _register_orgfm_configs():
    if not _ORGFM_DIR.exists():
        return
    for run_dir in _ORGFM_DIR.iterdir():
        if not run_dir.is_dir():
            continue
        rn = run_dir.name
        is_dinov3 = rn.startswith("d3_")
        for wt in run_dir.glob("adapter_*.pth"):
            name = "orgfm_" + wt.stem.replace("adapter_", "")
            if is_dinov3:
                BACKBONE_CONFIGS[name] = dict(
                    model_name="dinov3_vitb16",
                    pretrained=False,
                    img_size=518,
                    embed_dim=768,
                    patch_size=16,
                    adapter_dinov3_weights=str(wt),
                    adapter_bottleneck=2,
                )
            else:
                BACKBONE_CONFIGS[name] = dict(
                    model_name="dinov2_vitb14",
                    pretrained=True,
                    img_size=518,
                    embed_dim=768,
                    patch_size=14,
                    adapter_weights=str(wt),
                    adapter_bottleneck=2,
                )

_register_orgfm_configs()

DATA_ROOT = "data/processed/afting/t4_seq"
SPLITS_DIR = "data/processed/afting/splits"
SPLIT_FILE = "t4_seq.json"
MANIFEST_CSV = "data/processed/afting/t4_seq/manifest.csv"
MAX_LOOP_IDX = 143
NUM_CLASSES = 4


def resplit_train_val(
    split_data: dict,
    target: str,
    mode: str,
    seed: int = 42,
    val_ratio: float = 0.15,
) -> dict:
    manifest = pd.read_csv(MANIFEST_CSV)
    oid_to_label = dict(zip(manifest["organoid_id"], manifest[target]))

    all_ntest = [
        str(g) for g in
        split_data["splits"]["train"] + split_data["splits"]["val"]
    ]

    rng = np.random.RandomState(seed)

    if mode == "balanced":
        label_to_oids = {}
        for oid in all_ntest:
            label_to_oids.setdefault(oid_to_label[oid], []).append(oid)

        min_cls_count = min(len(v) for v in label_to_oids.values())
        n_val_per_class = max(1, int(min_cls_count * val_ratio))

        new_val, new_train = [], []
        for label in sorted(label_to_oids):
            oids = label_to_oids[label]
            perm = rng.permutation(len(oids))
            new_val.extend(oids[perm[i]] for i in range(n_val_per_class))
            new_train.extend(oids[perm[i]] for i in range(n_val_per_class, len(oids)))

    else:
        raise ValueError(f"Unknown val-split mode: {mode}")

    out = json.loads(json.dumps(split_data))
    out["splits"]["train"] = new_train
    out["splits"]["val"] = new_val
    out["val_split_mode"] = mode
    out["val_split_seed"] = seed

    train_labels = [oid_to_label[o] for o in new_train]
    val_labels = [oid_to_label[o] for o in new_val]
    from collections import Counter
    logger.info(
        f"  resplit_train_val(mode={mode}, target={target}): "
        f"train={len(new_train)}, val={len(new_val)}"
    )
    logger.info(f"    train class dist: {dict(sorted(Counter(train_labels).items()))}")
    logger.info(f"    val   class dist: {dict(sorted(Counter(val_labels).items()))}")

    return out


class FrameDataset(Dataset):
    def __init__(self, h5_path: str, img_size: int = 518,
                 mask_norm: bool = False, return_mask: bool = False,
                 bbox_crop: bool = False):
        self.h5_path = h5_path
        self.img_size = img_size
        self.mask_norm = mask_norm
        self.return_mask = return_mask
        self.bbox_crop = bbox_crop
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        with h5py.File(h5_path, "r") as f:
            self.n_frames = f["images"].shape[0]

    def __len__(self):
        return self.n_frames

    def __getitem__(self, idx):
        with h5py.File(self.h5_path, "r") as f:
            img = f["images"][idx]

        raw_mask = img[0] > 0

        if self.bbox_crop:
            ys, xs = np.nonzero(raw_mask)
            if len(ys) > 0:
                y0, y1 = ys.min(), ys.max()
                x0, x1 = xs.min(), xs.max()
                pad = int(max(y1 - y0, x1 - x0) * 0.1)
                y0, y1 = max(0, y0 - pad), min(img.shape[1] - 1, y1 + pad)
                x0, x1 = max(0, x0 - pad), min(img.shape[2] - 1, x1 + pad)
                img = img[:, y0:y1+1, x0:x1+1]
                raw_mask = raw_mask[y0:y1+1, x0:x1+1]

        img = np.repeat(img, 3, axis=0)
        img_t = torch.from_numpy(img).float() / 255.0

        if img_t.shape[1] != self.img_size or img_t.shape[2] != self.img_size:
            img_t = F.interpolate(
                img_t.unsqueeze(0),
                size=(self.img_size, self.img_size),
                mode="bilinear", align_corners=False,
            ).squeeze(0)

        if self.mask_norm:
            mask_t = torch.from_numpy(raw_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
            if mask_t.shape[-1] != self.img_size:
                mask_t = F.interpolate(mask_t, size=(self.img_size, self.img_size),
                                       mode="nearest")
            fg_mask = mask_t.squeeze() > 0.5
            for c in range(3):
                img_t[c][fg_mask] = (img_t[c][fg_mask] - self.mean[c, 0, 0]) / self.std[c, 0, 0]
                img_t[c][~fg_mask] = 0.0
        else:
            img_t = (img_t - self.mean) / self.std

        if self.return_mask:
            mask_t = torch.from_numpy(raw_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
            if mask_t.shape[-1] != self.img_size:
                mask_t = F.interpolate(mask_t, size=(self.img_size, self.img_size),
                                       mode="nearest")
            fg_mask = (mask_t.squeeze() > 0.5)
            return img_t, idx, fg_mask

        return img_t, idx


def build_backbone(bb_cfg: dict, device: torch.device) -> nn.Module:
    import types
    wiseft_weights = bb_cfg.get("wiseft_weights")
    adapter_weights = bb_cfg.get("adapter_weights")
    adapter_dinov3_weights = bb_cfg.get("adapter_dinov3_weights")
    dinov3_weights = bb_cfg.get("dinov3_weights")

    if adapter_dinov3_weights:
        from src.backbones.adapter import Adapter

        model = torch.hub.load("facebookresearch/dinov3", bb_cfg["model_name"], pretrained=False)

        dinov3_base = Path("pretrained/dinov3_vitb16_pretrain_lvd1689m.pth")
        if dinov3_base.exists():
            base_sd = torch.load(dinov3_base, map_location="cpu", weights_only=True)
            model.load_state_dict(base_sd, strict=False)
            logger.info(f"Loaded DINOv3 base weights from {dinov3_base}")

        bottleneck = bb_cfg.get("adapter_bottleneck", 2)
        embed_dim = bb_cfg["embed_dim"]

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
            block.adapter_attn = Adapter(embed_dim, bottleneck)
            block.adapter_ffn = Adapter(embed_dim, bottleneck)
            block._forward_list = types.MethodType(_adapter_forward_list, block)

        state_dict = torch.load(adapter_dinov3_weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=False)
        logger.info(f"Loaded light DINOv3 weights: {adapter_dinov3_weights} (adapters: bottleneck={bottleneck})")
    elif dinov3_weights:
        model = torch.hub.load("facebookresearch/dinov3", bb_cfg["model_name"], pretrained=False)
        state_dict = torch.load(dinov3_weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        logger.info(f"Loaded DINOv3 weights: {dinov3_weights}")
    elif bb_cfg.get("scratch_dinov3"):
        model = torch.hub.load("facebookresearch/dinov3", "dinov3_vitb16", pretrained=False)
        logger.info("Loaded scratch_dinov3 (random init)")
    elif bb_cfg.get("conch"):
        from conch.open_clip_custom import create_model_from_pretrained
        conch_model, _ = create_model_from_pretrained("conch_ViT-B-16", "hf_hub:MahmoodLab/conch")
        class _ConchFeatureWrapper(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m
            def forward_features(self, x):
                return self.m.encode_image(x, proj_contrast=False, normalize=False)
            def forward_features_patch(self, x):
                return self.m.visual.trunk.forward_features(x)
        model = _ConchFeatureWrapper(conch_model)
        logger.info("Loaded CONCH model")
    elif adapter_weights:
        from src.backbones.adapter import Adapter

        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        bottleneck = bb_cfg.get("adapter_bottleneck", 2)
        embed_dim = bb_cfg["embed_dim"]

        def _adapter_forward(self, x):
            x = x + self.ls1(self.attn(self.norm1(x)))
            if self.adapter_attn is not None:
                x = self.adapter_attn(x)
            x = x + self.ls2(self.mlp(self.norm2(x)))
            if self.adapter_ffn is not None:
                x = self.adapter_ffn(x)
            return x

        for block in model.blocks:
            block.adapter_attn = Adapter(embed_dim, bottleneck)
            block.adapter_ffn = Adapter(embed_dim, bottleneck)
            block.forward = types.MethodType(_adapter_forward, block)

        state_dict = torch.load(adapter_weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=False)
        logger.info(f"Loaded light weights: {adapter_weights} (adapters: bottleneck={bottleneck})")
    elif wiseft_weights:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        state_dict = torch.load(wiseft_weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=False)
        logger.info(f"Loaded WiSE-FT weights: {wiseft_weights}")
    elif bb_cfg.get("virchow"):
        model = timm.create_model(
            bb_cfg["model_name"],
            pretrained=True,
            mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=torch.nn.SiLU,
            num_classes=0,
        )
        logger.info("Loaded Virchow2 model")
    elif bb_cfg.get("cellpose"):
        from src.backbones.cellpose_backbone import CellposeSAMEncoder
        model = CellposeSAMEncoder(pretrained=True, img_size=bb_cfg["img_size"])
        logger.info("Loaded Cellpose-SAM (CPSam) encoder")
    elif bb_cfg.get("timm_cnn"):
        model = timm.create_model(
            bb_cfg["model_name"],
            pretrained=bb_cfg["pretrained"],
            num_classes=0,
        )
        logger.info(f"Loaded timm CNN: {bb_cfg['model_name']}")
    else:
        model = timm.create_model(
            bb_cfg["model_name"],
            pretrained=bb_cfg["pretrained"],
            img_size=bb_cfg["img_size"],
            num_classes=0,
        )

        checkpoint_path = bb_cfg.get("checkpoint_path")
        if checkpoint_path and Path(checkpoint_path).exists():
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if "state_dict" in state:
                state = state["state_dict"]
            cleaned = {
                k.replace("visual.trunk.", "").replace("module.", ""): v
                for k, v in state.items()
            }
            missing, _ = model.load_state_dict(cleaned, strict=False)
            logger.info(f"Loaded checkpoint: {checkpoint_path}, missing={len(missing)}")

    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


@torch.no_grad()
def extract_features_patchtokens(
    backbone_name: str, data_root: str, batch_size: int = 64,
    feature_name: str | None = None, mask_norm: bool = False,
    bbox_crop: bool = False, pool_mode: str = "patchmean",
):
    bb_cfg = BACKBONE_CONFIGS[backbone_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embed_dim = bb_cfg.get("patch_embed_dim", bb_cfg["embed_dim"])
    patch_size = bb_cfg["patch_size"]
    img_size = bb_cfg["img_size"]

    _dim_mult = {"patchmean": 1, "patchstats": 3, "cls_patchstats": 4}
    out_dim = embed_dim * _dim_mult.get(pool_mode, 1)
    fname = feature_name or f"{backbone_name}__{pool_mode}"
    h5_path = Path(data_root) / "frames.h5"
    out_dir = Path(data_root) / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{fname}.h5"

    if out_path.exists():
        logger.info(f"Features already exist: {out_path}")
        return

    logger.info(
        f"Extracting patch features: {backbone_name} → {out_path} "
        f"(pool={pool_mode}, mask_norm={mask_norm}, out_dim={out_dim})"
    )
    model = build_backbone(bb_cfg, device)

    dataset = FrameDataset(str(h5_path), img_size=img_size,
                           mask_norm=mask_norm, bbox_crop=bbox_crop,
                           return_mask=True)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    n_frames = len(dataset)
    grid_size = img_size // patch_size
    logger.info(
        f"  Total frames: {n_frames}, embed_dim: {embed_dim}, "
        f"grid: {grid_size}x{grid_size} = {grid_size**2} patches"
    )

    with h5py.File(out_path, "w") as f:
        emb_ds = f.create_dataset(
            "embeddings",
            shape=(n_frames, out_dim),
            dtype=np.float16,
            chunks=(min(1024, n_frames), out_dim),
            compression="gzip", compression_opts=4,
        )
        f.attrs["backbone"] = backbone_name
        f.attrs["embed_dim"] = out_dim
        f.attrs["pool_mode"] = pool_mode
        f.attrs["n_frames"] = n_frames

        offset = 0
        t0 = time.time()
        for batch_data in loader:
            batch_imgs, batch_indices, batch_masks = batch_data
            batch_imgs = batch_imgs.to(device)

            with torch.amp.autocast("cuda"):
                if hasattr(model, "forward_features_patch"):
                    features = model.forward_features_patch(batch_imgs)
                else:
                    features = model.forward_features(batch_imgs)
                if isinstance(features, dict):
                    patch_tokens = features["x_norm_patchtokens"]
                    cls_token = features["x_norm_clstoken"]
                elif features.dim() == 4:
                    B, C, H, W = features.shape
                    patch_tokens = features.flatten(2).transpose(1, 2)
                    cls_token = features.mean(dim=(2, 3))
                elif features.dim() == 3:
                    patch_tokens = features[:, 1:]
                    cls_token = features[:, 0]
                else:
                    logger.warning("No patch tokens available, using full features")
                    patch_tokens = features.unsqueeze(1)
                    cls_token = features

            mask_float = batch_masks.float().unsqueeze(1).to(device)
            patch_mask = F.avg_pool2d(mask_float, kernel_size=patch_size,
                                       stride=patch_size)
            patch_mask = (patch_mask > 0.3).view(batch_imgs.shape[0], -1)

            no_fg = patch_mask.sum(dim=1) == 0
            if no_fg.any():
                patch_mask[no_fg] = True

            n_grid = patch_mask.shape[1]
            if patch_tokens.shape[1] != n_grid:
                patch_tokens = patch_tokens[:, -n_grid:]

            patch_mask_f = patch_mask.unsqueeze(-1).float()
            tokens_f = patch_tokens.float()

            if pool_mode == "patchmean":
                pooled = (tokens_f * patch_mask_f).sum(dim=1) / patch_mask_f.sum(dim=1).clamp(min=1)
            elif pool_mode in ("patchstats", "cls_patchstats"):
                counts = patch_mask_f.sum(dim=1).clamp(min=1)
                mean_feat = (tokens_f * patch_mask_f).sum(dim=1) / counts
                diff = (tokens_f - mean_feat.unsqueeze(1)) * patch_mask_f
                std_feat = (diff.pow(2).sum(dim=1) / counts).sqrt()
                masked_for_max = tokens_f + (1 - patch_mask_f) * (-1e9)
                max_feat = masked_for_max.max(dim=1).values
                if pool_mode == "cls_patchstats":
                    pooled = torch.cat([cls_token.float(), mean_feat, std_feat, max_feat], dim=-1)
                else:
                    pooled = torch.cat([mean_feat, std_feat, max_feat], dim=-1)

            emb_np = pooled.cpu().to(torch.float16).numpy()
            bs = emb_np.shape[0]
            emb_ds[offset:offset + bs] = emb_np
            offset += bs

            if offset % (batch_size * 20) == 0 or offset == n_frames:
                elapsed = time.time() - t0
                logger.info(f"  [{offset}/{n_frames}] {offset / elapsed:.0f} frames/s")

    logger.info(f"Patch features saved: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


def temporal_collate(batch):
    features = torch.stack([b[0] for b in batch])
    masks = torch.stack([b[1] for b in batch])
    positions = torch.stack([b[2] for b in batch])
    labels = torch.stack([b[3] for b in batch])
    return features, masks, positions, labels


class TemporalTransformer(nn.Module):
    def __init__(
        self,
        embed_dim: int = 768,
        num_classes: int = 4,
        max_pos: int = 144,
        n_heads: int = 8,
        n_layers: int = 4,
        d_model: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(embed_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.pos_embed = nn.Embedding(max_pos + 1, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers,
        )

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, features, mask, positions):
        x = self.input_proj(features) + self.pos_embed(positions)

        if x.shape[1] > 1:
            padding_mask = ~mask
            x = self.transformer(x, src_key_padding_mask=padding_mask)

        mask_f = mask.unsqueeze(-1).float()
        x = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)

        return self.head(x)


