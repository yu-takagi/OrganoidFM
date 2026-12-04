#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image
from rich.console import Console
from rich.progress import Progress
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

console = Console()

OUT_DIR = Path("runs/interp_sae/activations")
PRETRAIN_ROOT = Path("data/pretrain_pool/organoid_pretrain")

SHORT_NAMES = {
    "dinov2": "dinov2",
    "orgfm_d2_lr1e-4_t10_p128_bs128_sqrt_ep25": "orgfm_p128sqrt",
}


class PretrainImageDataset(Dataset):
    def __init__(self, metadata: pd.DataFrame, transform=None):
        self.df = metadata.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        source_type = row["source_type"]
        sample_id = row["sample_id"]

        if source_type in ("disk_image", "tiled", "hdf5_extracted"):
            img = Image.open(row["resolved_path"]).convert("RGB")
        elif source_type == "hdf5":
            import h5py as h5
            with h5.File(row["h5_path"], "r") as f:
                frame = f["frames"][int(row["frame_idx"])]
                if frame.ndim == 2:
                    frame = np.stack([frame] * 3, axis=-1)
                img = Image.fromarray(frame.astype(np.uint8))
        else:
            raise ValueError(f"Unknown source_type: {source_type}")

        if self.transform:
            img = self.transform(img)
        return img, idx


def load_backbone(backbone_name: str, device: str):
    from omegaconf import OmegaConf
    from src.backbones.registry import load_backbone as _load

    cfg = OmegaConf.load(f"configs/backbone/{backbone_name}.yaml")
    backbone = _load(cfg)
    backbone = backbone.to(device)
    backbone.freeze()
    backbone.eval()
    return backbone.model, backbone.info


def extract_for_backbone(
    backbone_name: str,
    layers: list[int],
    metadata: pd.DataFrame,
    device: str,
    batch_size: int = 32,
):
    short = SHORT_NAMES.get(backbone_name, backbone_name)
    console.print(f"\n[bold]Extracting: {backbone_name} ({short})[/]")

    model, info = load_backbone(backbone_name, device)
    image_size = info.image_size

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    ds = PretrainImageDataset(metadata, transform=transform)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=4, pin_memory=True)
    N = len(ds)
    n_patches = (image_size // info.patch_size) ** 2
    D = info.embed_dim

    console.print(f"  Images: {N}, Patches/img: {n_patches}, Dim: {D}")

    features: dict[int, torch.Tensor] = {}
    hooks = []
    final_norm = model.norm if hasattr(model, "norm") else torch.nn.Identity()

    for layer in layers:
        def _make_hook(layer_idx):
            def hook_fn(module, input, output):
                features[layer_idx] = output
            return hook_fn
        h = model.blocks[layer].register_forward_hook(_make_hook(layer))
        hooks.append(h)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    h5_files = {}
    sample_ids = metadata["sample_id"].values

    for layer in layers:
        out_path = OUT_DIR / f"{short}_layer{layer:02d}.h5"
        if out_path.exists():
            console.print(f"  [yellow]Already exists: {out_path}, skipping layer {layer}[/]")
            continue
        f = h5py.File(out_path, "w")
        f.create_dataset(
            "activations", shape=(N, n_patches, D), dtype=np.float16,
            chunks=(min(64, N), n_patches, D),
        )
        f.create_dataset("image_ids", data=sample_ids.astype("S"))
        f.attrs["backbone"] = backbone_name
        f.attrs["layer"] = layer
        f.attrs["n_images"] = N
        f.attrs["n_patches"] = n_patches
        f.attrs["d_model"] = D
        f.attrs["image_size"] = image_size
        f.attrs["patch_size"] = info.patch_size
        h5_files[layer] = f

    if not h5_files:
        console.print("  All layers already extracted, nothing to do.")
        for h in hooks:
            h.remove()
        return

    t0 = time.time()
    with torch.no_grad():
        with Progress() as progress:
            task = progress.add_task("Extracting", total=len(loader))
            for batch_imgs, batch_indices in loader:
                batch_imgs = batch_imgs.to(device, non_blocking=True)
                features.clear()

                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    model.forward_features(batch_imgs)

                for layer in layers:
                    if layer not in h5_files:
                        continue
                    raw = features[layer]
                    if isinstance(raw, (list, tuple)):
                        raw = raw[0]

                    normed = final_norm(raw.float())
                    patches = normed[:, 1:, :]

                    for i, idx in enumerate(batch_indices):
                        h5_files[layer]["activations"][idx.item()] = (
                            patches[i].cpu().numpy().astype(np.float16)
                        )

                progress.advance(task)

    elapsed = time.time() - t0
    console.print(f"  Extraction done: {elapsed:.1f}s ({N / elapsed:.0f} img/s)")

    for layer, f in h5_files.items():
        size_gb = f["activations"].id.get_storage_size() / 1e9
        path = OUT_DIR / f"{short}_layer{layer:02d}.h5"
        f.close()
        actual_gb = path.stat().st_size / 1e9
        console.print(f"  [green]Saved: {path} ({actual_gb:.2f} GB)[/]")

    for h in hooks:
        h.remove()


def main():
    parser = argparse.ArgumentParser(description="Extract patch activations for SAE")
    parser.add_argument(
        "--backbone", type=str, required=True,
        help="Backbone name (e.g. dinov2, orgfm_d2_lr1e-4_t10_p128_bs128_sqrt_ep25)",
    )
    parser.add_argument("--layers", type=int, nargs="+", default=[3, 7, 11])
    parser.add_argument("--n-images", type=int, default=5000, help="Number of images to sample")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta = pd.read_csv(PRETRAIN_ROOT / "metadata.csv", dtype=str).fillna("")
    pretrain_ids = set((PRETRAIN_ROOT / "pretrain.txt").read_text().strip().split("\n"))
    meta = meta[meta["sample_id"].isin(pretrain_ids)].reset_index(drop=True)

    meta = meta[meta["source_type"].isin(["disk_image", "tiled", "hdf5_extracted"])]

    if args.n_images < len(meta):
        meta = meta.sample(n=args.n_images, random_state=args.seed).reset_index(drop=True)

    console.print(f"Sampled {len(meta)} images from the pre-training pool ({len(pretrain_ids)} total)")

    extract_for_backbone(
        args.backbone, args.layers, meta, args.device, args.batch_size,
    )

    console.print("\n[bold green]Done.[/]")


if __name__ == "__main__":
    main()
