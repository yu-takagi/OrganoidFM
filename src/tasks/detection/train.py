from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.backbones.registry import BackboneWrapper
from src.tasks.detection.dataset import (
    CocoDetectionDataset,
    collate_fn,
    load_detection_datasets,
)
from src.tasks.detection.model import build_detection_model

logger = logging.getLogger(__name__)


def train_detection(
    dataset_name: str,
    backbone: BackboneWrapper,
    *,
    epochs: int = 50,
    batch_size: int = 4,
    lr: float = 1e-4,
    weight_decay: float = 0.05,
    seed: int = 0,
    freeze_backbone: bool = False,
    device: str = "cuda",
    output_dir: str | Path | None = None,
    use_fg_mod: bool = False,
    augment: bool = True,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    if output_dir is None:
        output_dir = (
            Path("runs/t1_detect") / dataset_name /
            backbone.info.name / f"seed{seed}"
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _train_log = output_dir / "train.log"
    if _train_log.exists():
        import datetime, os as _os
        _mtime = datetime.datetime.fromtimestamp(_os.path.getmtime(_train_log))
        _train_log.rename(output_dir / f"train_{_mtime.strftime('%Y%m%d_%H%M')}.log")
    _fh = logging.FileHandler(_train_log, mode="w")
    _fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S"
    ))
    logging.getLogger().addHandler(_fh)

    image_size = backbone.info.image_size
    patch_size = backbone.info.patch_size
    train_ds, val_ds, test_ds = load_detection_datasets(
        dataset_name, image_size=image_size,
        use_fg_mod=use_fg_mod, patch_size=patch_size,
        augment=augment,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=4, collate_fn=collate_fn, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn, pin_memory=True,
    )
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=4, collate_fn=collate_fn, pin_memory=True,
        )

    num_classes = train_ds.num_classes
    model = build_detection_model(
        backbone, num_classes,
        freeze_backbone=freeze_backbone,
        use_fg_mod=use_fg_mod,
    )
    model = model.to(device)

    logger.info(
        f"Detection model: {num_classes} classes, "
        f"freeze_backbone={freeze_backbone}, use_fg_mod={use_fg_mod}, device={device}"
    )

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_map = -1.0
    t_start = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
        for images, targets in pbar:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in t.items()} for t in targets]

            if use_fg_mod and "fg_mask_feat" in targets[0]:
                fg_masks = torch.stack([t["fg_mask_feat"] for t in targets])
                model.backbone.set_fg_masks(fg_masks)

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            total_loss += losses.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{losses.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        logger.info(f"Epoch {epoch+1}/{epochs} | loss={avg_loss:.4f}")

        if val_loader is not None and ((epoch + 1) % 5 == 0 or epoch == epochs - 1):
            val_results = _evaluate_coco(model, val_loader, device, val_ds)
            val_map = val_results.get("mAP_50_95", 0.0)
            logger.info(f"  val mAP@50:95={val_map:.4f}")

            if val_map > best_map:
                best_map = val_map
                if output_dir:
                    torch.save(model.state_dict(), Path(output_dir) / "best.pt")

    elapsed = time.time() - t_start
    logger.info(f"Training done: {elapsed:.1f}s")

    if output_dir:
        best_path = Path(output_dir) / "best.pt"
        if best_path.exists():
            model.load_state_dict(torch.load(best_path, weights_only=True, map_location="cpu"))

    test_results = _evaluate_coco(model, test_loader, device, test_ds)

    logger.info(f"\nTest results ({backbone.info.name} / {dataset_name}):")
    for k, v in test_results.items():
        logger.info(f"  {k}: {v:.4f}")

    metrics_dict = {
        "backbone": backbone.info.name,
        "dataset": dataset_name,
        "task": "t1_detect",
        "seed": seed,
        "epochs": epochs,
        "freeze_backbone": freeze_backbone,
        "use_fg_mod": use_fg_mod,
        "augment": augment,
        "train_time_sec": elapsed,
        "n_train": len(train_ds),
        "n_test": len(test_ds),
        "metrics": {k: {"value": float(v)} for k, v in test_results.items()},
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics_dict, f, indent=2)

    _freeze_str = " --freeze-backbone" if freeze_backbone else ""
    _fgmod_str = " --use-fg-mod" if use_fg_mod else ""
    _noaug_str = " --no-augment" if not augment else ""
    config = {
        "command": (
            f"orgfm run t1-detect {dataset_name} --backbone {backbone.info.name} "
            f"--epochs {epochs} --batch-size {batch_size} --lr {lr} --seed {seed}"
            f"{_freeze_str}{_fgmod_str}{_noaug_str}"
        ),
        "params": {
            "dataset": dataset_name,
            "backbone": backbone.info.name,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed": seed,
            "freeze_backbone": freeze_backbone,
            "use_fg_mod": use_fg_mod,
            "augment": augment,
        },
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    logger.info(f"Results saved: {output_dir}")
    logging.getLogger().removeHandler(_fh)
    _fh.close()
    return test_results


@torch.no_grad()
def _evaluate_coco(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str,
    dataset: CocoDetectionDataset,
) -> dict[str, float]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    model.eval()

    _id_to_size = {img["id"]: (img["width"], img["height"]) for img in dataset.images}
    input_size = dataset.image_size

    all_preds = []
    for images, targets in tqdm(loader, desc="Evaluating", leave=False):
        images = [img.to(device) for img in images]

        if targets and "fg_mask_feat" in targets[0]:
            fg_masks = torch.stack([t["fg_mask_feat"] for t in targets]).to(device)
            model.backbone.set_fg_masks(fg_masks)

        outputs = model(images)

        for target, output in zip(targets, outputs):
            img_id = target["image_id"]
            if isinstance(img_id, torch.Tensor):
                img_id = img_id.item()

            boxes = output["boxes"].cpu().numpy()
            scores = output["scores"].cpu().numpy()
            labels = output["labels"].cpu().numpy()

            orig_w, orig_h = _id_to_size.get(img_id, (input_size, input_size))
            scale_x = orig_w / input_size
            scale_y = orig_h / input_size

            for box, score, label in zip(boxes, scores, labels):
                x1, y1, x2, y2 = box
                x1 *= scale_x
                y1 *= scale_y
                x2 *= scale_x
                y2 *= scale_y
                all_preds.append({
                    "image_id": img_id,
                    "category_id": _idx_to_cat_id(label, dataset),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score),
                })

    if not all_preds:
        logger.warning("No predictions generated.")
        return {"mAP_50_95": 0.0, "mAP_50": 0.0, "mAP_75": 0.0, "AR_max100": 0.0}

    coco_gt = COCO()
    coco_gt.dataset = {
        "images": dataset.images,
        "annotations": [],
        "categories": dataset.categories,
    }
    for img_info in dataset.images:
        anns = dataset._ann_map.get(img_info["id"], [])
        coco_gt.dataset["annotations"].extend(anns)
    coco_gt.createIndex()

    coco_dt = coco_gt.loadRes(all_preds)

    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    results = {
        "mAP_50_95": float(coco_eval.stats[0]),
        "mAP_50": float(coco_eval.stats[1]),
        "mAP_75": float(coco_eval.stats[2]),
        "AR_max100": float(coco_eval.stats[8]),
    }

    model.train()
    return results


def _idx_to_cat_id(label_idx: int, dataset: CocoDetectionDataset) -> int:
    idx_to_cat = {v: k for k, v in dataset._cat_id_to_idx.items()}
    return idx_to_cat.get(label_idx, label_idx)
