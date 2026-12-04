from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.backbones.registry import BackboneWrapper
from src.evaluation.metrics import evaluate_segmentation

logger = logging.getLogger(__name__)


def train_instance_segmentation(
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
    image_size_override: int | None = None,
):
    from src.tasks.segmentation.dataset import (
        collate_fn_instance,
        load_instance_seg_datasets,
    )
    from src.tasks.segmentation.model import build_instance_seg_model

    torch.manual_seed(seed)
    np.random.seed(seed)

    if output_dir is None:
        bb_dir = backbone.info.name
        if image_size_override:
            bb_dir += f"_sz{image_size_override}"
        output_dir = (
            Path("runs/t2_inst_seg") / dataset_name /
            bb_dir / f"seed{seed}"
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

    image_size = image_size_override or backbone.info.image_size
    if image_size_override:
        logger.info(f"Using overridden image_size={image_size} (backbone default: {backbone.info.image_size})")
    train_ds, val_ds, test_ds = load_instance_seg_datasets(
        dataset_name, image_size=image_size,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=4, collate_fn=collate_fn_instance, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn_instance, pin_memory=True,
    )
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=4, collate_fn=collate_fn_instance, pin_memory=True,
        )

    num_classes = train_ds.num_classes
    model = build_instance_seg_model(
        backbone, num_classes, freeze_backbone=freeze_backbone,
        image_size=image_size,
    )
    model = model.to(device)

    logger.info(
        f"Instance seg model: {num_classes} classes, "
        f"freeze_backbone={freeze_backbone}"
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
            val_results = _evaluate_instance_coco(
                model, val_loader, device, val_ds
            )
            val_map = val_results.get("mask_mAP_50_95", 0.0)
            logger.info(f"  val mask_mAP@50:95={val_map:.4f}")

            if val_map > best_map:
                best_map = val_map
                if output_dir:
                    torch.save(model.state_dict(), Path(output_dir) / "best.pt")

    elapsed = time.time() - t_start
    logger.info(f"Training done: {elapsed:.1f}s")

    if output_dir:
        best_path = Path(output_dir) / "best.pt"
        if best_path.exists():
            model.load_state_dict(torch.load(best_path, weights_only=True))

    test_results = _evaluate_instance_coco(model, test_loader, device, test_ds)

    logger.info(f"\nTest results ({backbone.info.name} / {dataset_name}):")
    for k, v in test_results.items():
        logger.info(f"  {k}: {v:.4f}")

    metrics_dict = {
        "backbone": backbone.info.name,
        "dataset": dataset_name,
        "task": "t2_inst_seg",
        "seed": seed,
        "epochs": epochs,
        "freeze_backbone": freeze_backbone,
        "image_size": image_size,
        "train_time_sec": elapsed,
        "n_train": len(train_ds),
        "n_test": len(test_ds),
        "metrics": {k: {"value": float(v)} for k, v in test_results.items()},
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics_dict, f, indent=2)

    _img_size_arg = f" --image-size {image_size}" if image_size_override else ""
    _freeze_str = " --freeze-backbone" if freeze_backbone else ""
    config = {
        "command": (
            f"orgfm run t2-inst-seg {dataset_name} "
            f"--backbone {backbone.info.name} --epochs {epochs} "
            f"--batch-size {batch_size} --lr {lr} --seed {seed}"
            f"{_freeze_str}{_img_size_arg}"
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
            "image_size": image_size,
        },
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    logger.info(f"Results saved: {output_dir}")
    logging.getLogger().removeHandler(_fh)
    _fh.close()
    return test_results


@torch.no_grad()
def _evaluate_instance_coco(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str,
    dataset,
) -> dict[str, float]:
    import cv2
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from pycocotools import mask as mask_util

    model.eval()

    _orig_size = {img["id"]: (img["width"], img["height"]) for img in dataset.images}
    model_size = dataset.image_size

    all_preds = []
    for images, targets in tqdm(loader, desc="Evaluating", leave=False):
        images = [img.to(device) for img in images]
        outputs = model(images)

        for target, output in zip(targets, outputs):
            img_id = target["image_id"]
            if isinstance(img_id, torch.Tensor):
                img_id = img_id.item()

            orig_w, orig_h = _orig_size[img_id]
            scale_w = orig_w / model_size
            scale_h = orig_h / model_size

            boxes = output["boxes"].cpu().numpy()
            scores = output["scores"].cpu().numpy()
            labels = output["labels"].cpu().numpy()
            pred_masks = output["masks"].cpu().numpy()

            for box, score, label, pmask in zip(boxes, scores, labels, pred_masks):
                x1 = box[0] * scale_w
                y1 = box[1] * scale_h
                x2 = box[2] * scale_w
                y2 = box[3] * scale_h

                mask_518 = (pmask[0] > 0.5).astype(np.uint8)
                binary_mask = cv2.resize(
                    mask_518, (orig_w, orig_h),
                    interpolation=cv2.INTER_NEAREST,
                )
                rle = mask_util.encode(np.asfortranarray(binary_mask))
                rle["counts"] = rle["counts"].decode("utf-8")

                idx_to_cat = {v: k for k, v in dataset._cat_id_to_idx.items()}
                cat_id = idx_to_cat.get(int(label), int(label))

                all_preds.append({
                    "image_id": img_id,
                    "category_id": cat_id,
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score),
                    "segmentation": rle,
                })

    if not all_preds:
        logger.warning("No predictions generated.")
        return {
            "mask_mAP_50_95": 0.0, "mask_mAP_50": 0.0,
            "bbox_mAP_50_95": 0.0, "bbox_mAP_50": 0.0,
        }

    coco_gt = COCO()
    coco_gt.dataset = {
        "images": dataset.images,
        "annotations": [],
        "categories": dataset.categories,
    }
    for img_info in dataset.images:
        coco_gt.dataset["annotations"].extend(
            dataset._ann_map.get(img_info["id"], [])
        )
    coco_gt.createIndex()

    results = {}

    bbox_preds = [{k: v for k, v in p.items() if k != "segmentation"}
                  for p in all_preds]
    coco_dt_bbox = coco_gt.loadRes(bbox_preds)
    coco_eval_bbox = COCOeval(coco_gt, coco_dt_bbox, "bbox")
    coco_eval_bbox.evaluate()
    coco_eval_bbox.accumulate()
    coco_eval_bbox.summarize()
    results["bbox_mAP_50_95"] = float(coco_eval_bbox.stats[0])
    results["bbox_mAP_50"] = float(coco_eval_bbox.stats[1])

    coco_dt_segm = coco_gt.loadRes(all_preds)
    coco_eval_segm = COCOeval(coco_gt, coco_dt_segm, "segm")
    coco_eval_segm.evaluate()
    coco_eval_segm.accumulate()
    coco_eval_segm.summarize()
    results["mask_mAP_50_95"] = float(coco_eval_segm.stats[0])
    results["mask_mAP_50"] = float(coco_eval_segm.stats[1])

    model.train()
    return results


def train_semantic_segmentation(
    dataset_name: str,
    backbone: BackboneWrapper,
    *,
    epochs: int = 50,
    batch_size: int = 8,
    lr: float = 1e-4,
    weight_decay: float = 0.05,
    seed: int = 0,
    freeze_backbone: bool = True,
    device: str = "cuda",
    output_dir: str | Path | None = None,
):
    from src.tasks.segmentation.dataset import load_semantic_seg_datasets
    from src.tasks.segmentation.model import SemanticSegModel

    torch.manual_seed(seed)
    np.random.seed(seed)

    if output_dir is None:
        output_dir = (
            Path("runs/t2_sem_seg") / dataset_name /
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
    train_ds, val_ds, test_ds = load_semantic_seg_datasets(
        dataset_name, image_size=image_size,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=4, pin_memory=True,
        )

    model = SemanticSegModel(
        backbone, freeze_backbone=freeze_backbone,
    )
    model = model.to(device)

    logger.info(f"Semantic seg model: freeze_backbone={freeze_backbone}")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    use_amp = "cuda" in str(device)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None
    best_dice = -1.0
    t_start = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
        for images, masks in pbar:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad()

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(images)
                    loss = model.compute_loss(logits, masks)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = model.compute_loss(logits, masks)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        logger.info(f"Epoch {epoch+1}/{epochs} | loss={avg_loss:.4f}")

        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            eval_loader = val_loader if val_loader is not None else test_loader
            val_results = _evaluate_semantic(model, eval_loader, device)
            dice = val_results[0].value
            logger.info(f"  dice={dice:.4f}")

            if dice > best_dice:
                best_dice = dice
                if output_dir:
                    torch.save(model.state_dict(), Path(output_dir) / "best.pt")

    elapsed = time.time() - t_start
    logger.info(f"Training done: {elapsed:.1f}s")

    if output_dir:
        best_path = Path(output_dir) / "best.pt"
        if best_path.exists():
            model.load_state_dict(torch.load(best_path, weights_only=True))

    test_results = _evaluate_semantic(model, test_loader, device)

    logger.info(f"\nTest results ({backbone.info.name} / {dataset_name}):")
    for r in test_results:
        logger.info(f"  {r}")

    metrics_dict = {
        "backbone": backbone.info.name,
        "dataset": dataset_name,
        "task": "t2_sem_seg",
        "seed": seed,
        "epochs": epochs,
        "freeze_backbone": freeze_backbone,
        "train_time_sec": elapsed,
        "n_train": len(train_ds),
        "n_test": len(test_ds),
        "metrics": {
            r.name: {"value": float(r.value), "ci_low": float(r.ci_low), "ci_high": float(r.ci_high)}
            for r in test_results
        },
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics_dict, f, indent=2)

    _freeze_str = " --freeze-backbone" if freeze_backbone else ""
    config = {
        "command": (
            f"orgfm run t2-sem-seg {dataset_name} "
            f"--backbone {backbone.info.name} --epochs {epochs} "
            f"--batch-size {batch_size} --lr {lr} --seed {seed}"
            f"{_freeze_str}"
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
        },
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    logger.info(f"Results saved: {output_dir}")
    logging.getLogger().removeHandler(_fh)
    _fh.close()
    return test_results


@torch.no_grad()
def _evaluate_semantic(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str,
) -> list:
    model.eval()
    all_preds = []
    all_masks = []

    for images, masks in tqdm(loader, desc="Evaluating", leave=False):
        images = images.to(device)
        logits = model(images)
        preds = (torch.sigmoid(logits) > 0.5).float().cpu().numpy()
        all_preds.append(preds)
        all_masks.append(masks.numpy())

    pred_arr = np.concatenate(all_preds)
    gt_arr = np.concatenate(all_masks)

    results = evaluate_segmentation(pred_arr, gt_arr)

    model.train()
    return results
