from __future__ import annotations

import logging
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from rich.console import Console
from rich.progress import Progress
from torch.utils.data import DataLoader, Dataset
from PIL import Image

logger = logging.getLogger(__name__)
console = Console()


class ImageListDataset(Dataset):
    def __init__(self, image_paths: list[Path], transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, idx


class FrameListDataset(Dataset):
    def __init__(self, frame_paths: list[Path], organoid_ids: list[str],
                 timepoints: list[float], transform=None):
        self.frame_paths = frame_paths
        self.organoid_ids = organoid_ids
        self.timepoints = timepoints
        self.transform = transform

    def __len__(self):
        return len(self.frame_paths)

    def __getitem__(self, idx):
        img = Image.open(self.frame_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, idx


def dispatch_embed(args):
    if args.embed_command == "extract":
        _extract_embeddings(args)
    else:
        console.print("[yellow]Usage: orgfm embed extract ...[/]")








def _extract_embeddings(args):
    import pandas as pd
    from torchvision import transforms

    dataset = args.dataset
    backbone_name = args.backbone
    device = args.device
    batch_size = args.batch_size

    for task in ["t3_class", "t1_detect", "t2_sem_seg"]:
        manifest_path = Path("data/processed") / dataset / task / "manifest.csv"
        if manifest_path.exists():
            break
    else:
        console.print(f"[red]No manifest found for {dataset}. Run `orgfm data build` first.[/]")
        return

    df = pd.read_csv(manifest_path)
    console.print(f"Dataset: {dataset}, {len(df)} samples")

    flatfield = getattr(args, "flatfield", False)
    embed_dir = Path("data/processed") / dataset / "embeddings"
    embed_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_flatfield" if flatfield else ""
    output_path = embed_dir / f"{backbone_name}{suffix}.h5"

    if output_path.exists():
        console.print(f"[yellow]Embeddings already exist: {output_path}[/]")
        console.print("Delete to re-extract.")
        return

    console.print(f"Loading backbone: {backbone_name}...")
    from src.backbones.registry import load_backbone
    from omegaconf import OmegaConf

    backbone_cfg = OmegaConf.load(f"configs/backbone/{backbone_name}.yaml")
    backbone = load_backbone(backbone_cfg)
    backbone = backbone.to(device)
    backbone.freeze()
    backbone.eval()

    embed_dim = backbone.info.embed_dim
    image_size = backbone.info.image_size

    steps = [transforms.Resize((image_size, image_size))]
    if flatfield:
        from src.data.flatfield import flatfield_correct
        steps.append(transforms.Lambda(flatfield_correct))
        console.print("[cyan]Flat-field illumination correction: ON[/]")
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    transform = transforms.Compose(steps)

    manifest_dir = manifest_path.parent
    image_paths = [manifest_dir / p for p in df["path"]]
    ds = ImageListDataset(image_paths, transform=transform)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=4, pin_memory=True)

    all_embeddings = np.zeros((len(df), embed_dim), dtype=np.float32)

    console.print(f"Extracting embeddings ({len(df)} images, dim={embed_dim})...")
    console.print(f"Device: {device}, AMP: {'enabled' if device != 'cpu' else 'disabled'}")
    t0 = time.time()

    use_amp = (device != "cpu" and torch.cuda.is_available())

    with torch.no_grad():
        with Progress() as progress:
            task_bar = progress.add_task("Extracting", total=len(loader))
            for batch_imgs, batch_idx in loader:
                batch_imgs = batch_imgs.to(device, non_blocking=True)

                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        feats = backbone.extract_features(batch_imgs)
                else:
                    feats = backbone.extract_features(batch_imgs)

                feats = feats.float().cpu().numpy()

                for i, idx in enumerate(batch_idx):
                    all_embeddings[idx] = feats[i]

                progress.advance(task_bar)

    elapsed = time.time() - t0
    console.print(f"Extraction done: {elapsed:.1f}s ({len(df)/elapsed:.0f} img/s)")

    with h5py.File(output_path, "w") as f:
        f.create_dataset("embeddings", data=all_embeddings, compression="gzip")
        if "group_id" in df.columns:
            ids = df["group_id"].astype(str).values
        elif "organoid_id" in df.columns:
            ids = df["organoid_id"].astype(str).values
        else:
            ids = np.arange(len(df)).astype(str)
        f.create_dataset("ids", data=ids.astype("S"))
        f.attrs["backbone"] = backbone_name
        f.attrs["embed_dim"] = embed_dim
        f.attrs["n_samples"] = len(df)
        f.attrs["dataset"] = dataset

    console.print(f"[green]✓ Saved: {output_path} ({output_path.stat().st_size / 1e6:.1f} MB)[/]")


