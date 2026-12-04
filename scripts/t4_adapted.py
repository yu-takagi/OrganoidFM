#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from omegaconf import OmegaConf
import train_temporal as tt


def _register_yaml_backbone(name: str) -> None:
    yaml_path = REPO / "configs" / "backbone" / f"{name}.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"backbone yaml not found: {yaml_path}")
    if name in tt.BACKBONE_CONFIGS:
        return
    cfg = OmegaConf.load(str(yaml_path))
    conf = dict(
        model_name=str(cfg.get("model_name", "dinov2_vitb14")),
        pretrained=True,
        img_size=int(cfg.image_size),
        embed_dim=int(cfg.embed_dim),
        patch_size=int(cfg.patch_size),
        registry_yaml=str(yaml_path),
    )
    if "clip" in name:
        conf["patch_embed_dim"] = 768
    tt.BACKBONE_CONFIGS[name] = conf


_orig_build_backbone = tt.build_backbone


def _patched_build_backbone(bb_cfg, device):
    yaml_path = bb_cfg.get("registry_yaml") if isinstance(bb_cfg, dict) else None
    if yaml_path:
        from src.backbones.registry import load_backbone

        cfg = OmegaConf.load(yaml_path)
        wrapper = load_backbone(cfg)
        model = wrapper.model.to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        return model
    return _orig_build_backbone(bb_cfg, device)


tt.build_backbone = _patched_build_backbone


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--backbone", required=True)
    known, _ = pre.parse_known_args()
    _register_yaml_backbone(known.backbone)

    import train_temporal_allwindow as twa

    twa.main()


if __name__ == "__main__":
    main()
