#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from train import build_backbone
from model import LightMetaArch
from lora import merge_lora


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--adapt-mode", required=True, choices=["adapter", "lora", "fullft"])
    ap.add_argument("--backbone", default="dinov2")
    ap.add_argument("--adapter-bottleneck", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=2)
    ap.add_argument("--lora-targets", default="qkv")
    args = ap.parse_args()

    bb = build_backbone(args.backbone, None)
    m = LightMetaArch(
        bb, adapter_bottleneck=args.adapter_bottleneck, adapt_mode=args.adapt_mode,
        lora_rank=args.lora_rank, lora_targets=args.lora_targets,
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    sd = ckpt.get("model_state_dict", ckpt)
    sd = {k: v for k, v in sd.items() if not k.startswith("projector.")}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print(f"load: missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        bad = [k for k in missing if not k.startswith("projector.")]
        assert not bad, f"unexpected missing backbone/adapter keys: {bad[:10]}"

    if args.adapt_mode == "lora":
        n = merge_lora(m.backbone)
        print(f"merged {n} LoRA layers into base weights")

    out_sd = m.backbone.state_dict()
    has_lora = any("lora" in k for k in out_sd)
    assert not has_lora, "LoRA keys leaked into exported backbone"
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_sd, args.output)
    print(f"saved {len(out_sd)} keys -> {args.output}")


if __name__ == "__main__":
    main()
