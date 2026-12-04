#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler, WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler

import yaml

from dataset import OrganoidLightDataset
from model import LightMetaArch

logger = logging.getLogger("orgfm-pretrain")


class DistributedWeightedSampler(Sampler):
    def __init__(
        self,
        weights: torch.Tensor,
        num_samples: int,
        world_size: int,
        rank: int,
        replacement: bool = True,
        seed: int = 0,
    ):
        self.weights = weights
        self.world_size = world_size
        self.rank = rank
        self.replacement = replacement
        self.seed = seed
        self.epoch = 0
        self.num_samples_per_rank = math.ceil(num_samples / world_size)
        self.total_size = self.num_samples_per_rank * world_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights, self.total_size,
            replacement=self.replacement, generator=g,
        )
        indices = indices[self.rank :: self.world_size]
        return iter(indices.tolist())

    def __len__(self) -> int:
        return self.num_samples_per_rank


def parse_args():
    parser = argparse.ArgumentParser(description="OrgFM continual pre-training")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size_per_gpu", type=int, default=None)
    parser.add_argument("--adapter_bottleneck", type=int, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--include-datasets", nargs="*", default=None,
                        help="Only include these datasets (by name in metadata.csv)")
    parser.add_argument("--exclude-datasets", nargs="*", default=None,
                        help="Exclude these datasets")
    parser.add_argument("--num-samples-per-epoch", type=int, default=None,
                        help="Fix num_samples for sampler (for ablation: use 133632)")
    parser.add_argument("--warmup-epochs", type=int, default=None,
                        help="Override warmup_epochs from config")
    parser.add_argument("--constant-lr", action="store_true",
                        help="Use constant lr instead of cosine schedule")
    parser.add_argument("--equal-dataset-sampling", action="store_true",
                        help="Sample equally from each dataset (instead of sqrt(N) balanced)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Pretraining seed (controls init + sampler order)")
    parser.add_argument("--adapt-mode", type=str, default=None,
                        choices=["adapter", "lora", "fullft"],
                        help="Adaptation method: bottleneck adapter (OrgFM), LoRA, or full fine-tune")
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--lora-targets", type=str, default=None,
                        help="Comma-separated attn Linear names for LoRA (e.g. 'qkv' or 'qkv,proj')")
    parser.add_argument("--backbone", type=str, default=None,
                        help="Backbone: dinov2 (default) / dinov3 / mae")
    return parser.parse_args()


def load_config(args) -> dict:
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for key in ("epochs", "lr", "batch_size_per_gpu", "adapter_bottleneck", "data_root", "output_dir", "run_name"):
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    for attr, key in [
        ("include_datasets", "include_datasets"),
        ("exclude_datasets", "exclude_datasets"),
        ("num_samples_per_epoch", "num_samples_per_epoch"),
        ("warmup_epochs", "warmup_epochs"),
        ("seed", "seed"),
        ("adapt_mode", "adapt_mode"),
        ("lora_rank", "lora_rank"),
        ("lora_targets", "lora_targets"),
        ("backbone", "backbone"),
    ]:
        val = getattr(args, attr, None)
        if val is not None:
            cfg[key] = val
    for attr, key in [
        ("constant_lr", "constant_lr"),
        ("equal_dataset_sampling", "equal_dataset_sampling"),
    ]:
        if getattr(args, attr, False):
            cfg[key] = True
    return cfg


def setup_distributed():
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    else:
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        return 0, 0, 1


def build_backbone(
    backbone_type: str = "dinov2",
    pretrained_weights: str | None = None,
) -> nn.Module:
    if backbone_type == "dinov3":
        backbone = torch.hub.load("facebookresearch/dinov3", "dinov3_vitb16", pretrained=False)
        logger.info("Loaded DINOv3 ViT-B/16 backbone")
    elif backbone_type == "mae":
        import timm
        backbone = timm.create_model("vit_base_patch16_224.mae", pretrained=True, num_classes=0)
        logger.info("Loaded MAE ViT-B/16 backbone (timm)")
    elif backbone_type == "clip":
        import open_clip
        _clip, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
        backbone = _clip.visual
        logger.info("Loaded CLIP ViT-B/16 visual encoder (open_clip, openai)")
    elif backbone_type in ("cellpose", "sam"):
        import sys
        _orgfm_root = str(Path(__file__).resolve().parent.parent)
        if _orgfm_root not in sys.path:
            sys.path.insert(0, _orgfm_root)
        from src.backbones.cellpose_backbone import CellposeSAMEncoder
        backbone = CellposeSAMEncoder(pretrained=True, img_size=256)
        logger.info("Loaded CellPose-SAM ViT-L encoder (1024D, img_size=256, patch=8)")
    else:
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        logger.info("Loaded DINOv2 ViT-B/14 backbone")
    if pretrained_weights and Path(pretrained_weights).exists():
        state_dict = torch.load(pretrained_weights, map_location="cpu")
        backbone.load_state_dict(state_dict, strict=False)
        logger.info(f"Loaded pretrained weights from {pretrained_weights}")
    return backbone


def build_dataloader(cfg: dict, world_size: int, rank: int) -> DataLoader:
    dataset = OrganoidLightDataset(
        root=cfg["data_root"],
        crop_size=cfg.get("crop_size", 224),
        crop_scale=tuple(cfg.get("crop_scale", [0.32, 1.0])),
        include_datasets=cfg.get("include_datasets"),
        exclude_datasets=cfg.get("exclude_datasets"),
        equal_dataset_sampling=cfg.get("equal_dataset_sampling", False),
    )

    batch_size = cfg.get("batch_size_per_gpu", 128)
    num_workers = cfg.get("num_workers", 8)
    num_samples = cfg.get("num_samples_per_epoch") or len(dataset)

    if world_size > 1:
        if cfg.get("sqrt_sampling", True):
            sampler = DistributedWeightedSampler(
                dataset.sample_weights,
                num_samples=num_samples,
                world_size=world_size,
                rank=rank,
                replacement=True,
                seed=cfg.get("seed", 0),
            )
        else:
            sampler = DistributedSampler(
                dataset, num_replicas=world_size, rank=rank, shuffle=True
            )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=num_workers > 0,
        )
    else:
        if cfg.get("sqrt_sampling", True):
            sampler = WeightedRandomSampler(
                dataset.sample_weights,
                num_samples=num_samples,
                replacement=True,
            )
        else:
            sampler = None
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=num_workers > 0,
        )

    return loader


def cosine_lr_schedule(
    optimizer: torch.optim.Optimizer,
    epoch: int,
    total_epochs: int,
    warmup_epochs: int,
    base_lr: float,
    min_lr: float = 1e-6,
):
    if epoch < warmup_epochs:
        lr = base_lr * (epoch + 1) / warmup_epochs
    else:
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


def save_checkpoint(
    model: LightMetaArch | DDP,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    output_dir: str,
):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    m = model.module if isinstance(model, DDP) else model
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": m.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    path = out / f"checkpoint_ep{epoch:03d}.pth"
    torch.save(checkpoint, path)
    logger.info(f"Saved checkpoint: {path}")


def _get_git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return "unknown"


def _collect_run_info(cfg: dict, world_size: int) -> dict:
    info = {
        "command": " ".join(sys.argv),
        "start_time": datetime.datetime.now().isoformat(),
        "hostname": platform.node(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "N/A",
        "cudnn": str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "N/A",
        "world_size": world_size,
        "git_hash": _get_git_hash(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_memory_mb"] = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
    return info


def _setup_output_dir(output_dir: str, cfg: dict, run_info: dict):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "config.json", "w") as f:
        json.dump(cfg, f, indent=2, default=str)

    with open(out / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

    return out


def _setup_file_logger(output_dir: Path, rank: int):
    fh = logging.FileHandler(output_dir / "train.log", mode="a")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter(
        f"[%(asctime)s][Rank {rank}] %(message)s", datefmt="%H:%M:%S"
    ))
    logger.addHandler(fh)


def train():
    args = parse_args()
    cfg = load_config(args)

    rank, local_rank, world_size = setup_distributed()
    is_main = rank == 0

    logging.basicConfig(
        level=logging.INFO if is_main else logging.WARNING,
        format=f"[%(asctime)s][Rank {rank}] %(message)s",
        datefmt="%H:%M:%S",
    )

    if is_main:
        logger.info(f"Config: {cfg}")
        logger.info(f"World size: {world_size}")

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    import random as _random
    import numpy as _np
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    _np.random.seed(seed)
    _random.seed(seed)
    if is_main:
        logger.info(f"Pretraining seed={seed}, adapt_mode={cfg.get('adapt_mode', 'adapter')}")

    backbone = build_backbone(cfg.get("backbone", "dinov2"), cfg.get("pretrained_weights"))
    model = LightMetaArch(
        backbone=backbone,
        adapter_bottleneck=cfg.get("adapter_bottleneck", 2),
        proj_dim=cfg.get("proj_dim", 128),
        temperature=cfg.get("temperature", 0.07),
        adapt_mode=cfg.get("adapt_mode", "adapter"),
        lora_rank=cfg.get("lora_rank", 2),
        lora_targets=cfg.get("lora_targets", "qkv"),
        lora_alpha=cfg.get("lora_alpha"),
    )
    model = model.to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.get("lr", 1e-3),
        weight_decay=cfg.get("weight_decay", 0.01),
        betas=(0.9, 0.999),
    )

    use_fp16 = cfg.get("fp16", True) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    start_epoch = 0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location="cpu")
        m = model.module if isinstance(model, DDP) else model
        m.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        logger.info(f"Resumed from epoch {start_epoch}")

    loader = build_dataloader(cfg, world_size, rank)

    epochs = cfg.get("epochs", 50)
    warmup_epochs = cfg.get("warmup_epochs", 5)
    base_lr = cfg.get("lr", 1e-3)
    use_constant_lr = cfg.get("constant_lr", False)
    output_dir = str(Path(cfg.get("output_dir", "out")) / cfg.get("run_name", "default"))
    temperature = cfg.get("temperature", 0.07)
    save_every = cfg.get("save_every", 1)
    log_every = cfg.get("log_every", 50)

    if is_main:
        run_info = _collect_run_info(cfg, world_size)
        out_path = _setup_output_dir(output_dir, cfg, run_info)
        _setup_file_logger(out_path, rank)

        metrics_path = out_path / "metrics.csv"
        metrics_existed = metrics_path.exists()
        metrics_file = open(metrics_path, "a", newline="")
        metrics_writer = csv.writer(metrics_file)
        if not metrics_existed:
            metrics_writer.writerow(["epoch", "avg_loss", "lr", "epoch_time_s"])

        logger.info(f"Output directory: {output_dir}")
        logger.info(f"Training for {epochs} epochs, {len(loader)} iters/epoch")

    train_start = time.time()

    for epoch in range(start_epoch, epochs):
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)

        if use_constant_lr:
            lr = base_lr
        else:
            lr = cosine_lr_schedule(optimizer, epoch, epochs, warmup_epochs, base_lr)

        model.train()
        loss_sum = 0.0
        n_batches = 0
        t0 = time.time()

        for step, (view1, view2) in enumerate(loader):
            view1 = view1.to(device, non_blocking=True)
            view2 = view2.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_fp16):
                m = model.module if isinstance(model, DDP) else model
                z1, z2 = model(view1, view2)
                loss = m.info_nce_loss(z1, z2, temperature)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=3.0)
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item()
            n_batches += 1

            if is_main and step % log_every == 0:
                avg = loss_sum / max(n_batches, 1)
                logger.info(
                    f"Epoch {epoch}/{epochs} step {step}/{len(loader)} "
                    f"loss={loss.item():.4f} avg={avg:.4f} lr={lr:.2e}"
                )

        elapsed = time.time() - t0
        avg_loss = loss_sum / max(n_batches, 1)
        if is_main:
            logger.info(
                f"Epoch {epoch} done in {elapsed:.1f}s, avg_loss={avg_loss:.4f}"
            )
            metrics_writer.writerow([epoch, f"{avg_loss:.6f}", f"{lr:.6e}", f"{elapsed:.1f}"])
            metrics_file.flush()

        if is_main and (epoch % save_every == 0 or epoch == epochs - 1):
            save_checkpoint(
                model, optimizer, epoch, output_dir
            )

    total_time = time.time() - train_start
    if is_main:
        metrics_file.close()
        run_info["end_time"] = datetime.datetime.now().isoformat()
        run_info["total_time_s"] = round(total_time, 1)
        run_info["total_epochs"] = epochs
        run_info["final_loss"] = round(avg_loss, 6)
        with open(Path(output_dir) / "run_info.json", "w") as f:
            json.dump(run_info, f, indent=2)
        logger.info(f"Training complete. Total time: {total_time:.0f}s ({total_time/3600:.1f}h)")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    train()
