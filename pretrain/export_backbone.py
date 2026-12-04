#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def export(
    checkpoint_path: str,
    output_path: str,
    adapter_bottleneck: int = 2,
    backbone_type: str = "auto",
    adapter_only: bool = False,
):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model_state = ckpt["model_state_dict"]

    backbone_state = {}
    prefix = "backbone."
    for k, v in model_state.items():
        if k.startswith(prefix):
            backbone_state[k[len(prefix):]] = v

    if not backbone_state:
        raise ValueError(
            f"No backbone.* keys found in checkpoint. "
            f"Keys: {list(model_state.keys())[:10]}..."
        )

    if backbone_type == "auto":
        backbone_type = "dinov3" if "rope_embed.periods" in backbone_state else "dinov2"

    n_adapter = 0
    n_frozen = 0
    for k, v in backbone_state.items():
        if "adapter" in k:
            n_adapter += v.numel()
        else:
            n_frozen += v.numel()

    print(f"Backbone: {backbone_type}")
    print(f"Backbone params: {n_frozen:,} (frozen) + {n_adapter:,} (adapters)")
    print(f"Adapter bottleneck: {adapter_bottleneck}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if adapter_only:
        adapter_state = {k: v for k, v in backbone_state.items() if "adapter" in k}
        assert len(adapter_state) > 0, "No adapter keys found in backbone state_dict"
        torch.save(adapter_state, out)
        print(f"Exported adapter-only to {out} ({out.stat().st_size / 1e3:.1f} KB, {len(adapter_state)} tensors)")
    else:
        torch.save(backbone_state, out)
        print(f"Exported to {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Export backbone weights")
    parser.add_argument("--checkpoint", required=True, help="Training checkpoint path")
    parser.add_argument("--output", required=True, help="Output backbone weights path")
    parser.add_argument("--adapter_bottleneck", type=int, default=2)
    parser.add_argument("--backbone_type", type=str, default="auto",
                        choices=["auto", "dinov2", "dinov3"],
                        help="Backbone type (auto-detected from checkpoint by default)")
    parser.add_argument("--adapter-only", action="store_true",
                        help="Save only adapter weights (~368KB instead of ~330MB)")
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.adapter_bottleneck, args.backbone_type,
           adapter_only=args.adapter_only)


if __name__ == "__main__":
    main()
