from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2 as T

from src.foreground.foreground import (
    ForegroundProfile,
    auto_calibrate_profile,
    detect_foreground,
)
from src.foreground.pooling import prepare_fg_mask_for_modulation

logger = logging.getLogger(__name__)


class CocoDetectionDataset(Dataset):
    def __init__(
        self,
        coco_json: str | Path,
        img_dir: str | Path,
        split_files: set[str] | None = None,
        image_size: int = 518,
        use_fg_mod: bool = False,
        patch_size: int = 14,
        augment: bool = False,
    ):
        self.img_dir = Path(img_dir)
        self.image_size = image_size
        self.use_fg_mod = use_fg_mod

        with open(coco_json) as f:
            coco = json.load(f)

        if split_files is not None:
            self.images = [
                img for img in coco["images"]
                if img["file_name"] in split_files
            ]
        else:
            self.images = coco["images"]

        self._ann_map: dict[int, list[dict]] = {}
        for ann in coco["annotations"]:
            img_id = ann["image_id"]
            self._ann_map.setdefault(img_id, []).append(ann)

        self.categories = coco["categories"]
        self._cat_id_to_idx = {
            cat["id"]: i + 1 for i, cat in enumerate(self.categories)
        }

        base_transforms = [
            T.ToImage(),
            T.Resize((image_size, image_size)),
        ]
        if augment:
            base_transforms += [
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
            ]
        base_transforms.append(T.ToDtype(torch.float32, scale=True))
        self.transforms = T.Compose(base_transforms)

        self._fg_profile: ForegroundProfile | None = None
        self._feat_grid_h = image_size // patch_size
        self._feat_grid_w = self._feat_grid_h

        if use_fg_mod:
            image_paths = [self._resolve_img_path(img) for img in self.images]
            self._fg_profile = auto_calibrate_profile(image_paths, n_samples=50)
            logger.info(
                f"FG-mod enabled: grid={self._feat_grid_h}x{self._feat_grid_w}, "
                f"profile min_area={self._fg_profile.min_area}, "
                f"max_area={self._fg_profile.max_area}"
            )

        logger.info(
            f"CocoDetectionDataset: {len(self.images)} images, "
            f"{sum(len(v) for v in self._ann_map.values())} annotations, "
            f"{len(self.categories)} categories, augment={augment}"
        )

    def _resolve_img_path(self, img_info: dict) -> Path:
        p = self.img_dir / img_info["file_name"]
        if not p.exists():
            p = self.img_dir / "images" / img_info["file_name"]
        return p

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        img_info = self.images[idx]
        img_id = img_info["id"]
        orig_w, orig_h = img_info["width"], img_info["height"]

        img_path = self._resolve_img_path(img_info)
        image = Image.open(img_path).convert("RGB")

        anns = self._ann_map.get(img_id, [])

        if anns:
            boxes = []
            labels = []
            areas = []
            iscrowd = []
            for ann in anns:
                x, y, w, h = ann["bbox"]
                boxes.append([x, y, x + w, y + h])
                labels.append(self._cat_id_to_idx[ann["category_id"]])
                areas.append(ann.get("area", w * h))
                iscrowd.append(ann.get("iscrowd", 0))

            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            areas = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": tv_tensors.BoundingBoxes(
                boxes, format="XYXY", canvas_size=(orig_h, orig_w)
            ),
            "labels": labels,
            "image_id": img_id,
            "area": areas,
            "iscrowd": iscrowd,
        }

        image = tv_tensors.Image(image)

        if self.transforms:
            image, target = self.transforms(image, target)

        boxes = target["boxes"]
        if len(boxes) > 0:
            widths = boxes[:, 2] - boxes[:, 0]
            heights = boxes[:, 3] - boxes[:, 1]
            keep = (widths > 1) & (heights > 1)
            if keep.sum() < len(boxes):
                target["boxes"] = boxes[keep]
                target["labels"] = target["labels"][keep]
                target["area"] = target["area"][keep]
                target["iscrowd"] = target["iscrowd"][keep]

        if self.use_fg_mod and self._fg_profile is not None:
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is not None:
                fg_result = detect_foreground(img_bgr, self._fg_profile)
                fg_mask = prepare_fg_mask_for_modulation(
                    fg_result.mask, self._feat_grid_h, self._feat_grid_w,
                )
            else:
                fg_mask = torch.ones(1, self._feat_grid_h, self._feat_grid_w)
            if fg_mask.sum() < 1e-6:
                fg_mask = torch.ones(1, self._feat_grid_h, self._feat_grid_w)
            target["fg_mask_feat"] = fg_mask

        return image, target

    @property
    def num_classes(self) -> int:
        return len(self.categories) + 1


def collate_fn(batch):
    return tuple(zip(*batch))


def load_detection_datasets(
    dataset_name: str,
    data_root: str = "data",
    image_size: int = 518,
    use_fg_mod: bool = False,
    patch_size: int = 14,
    augment: bool = True,
) -> tuple[CocoDetectionDataset, CocoDetectionDataset | None, CocoDetectionDataset]:
    base = Path(data_root) / "processed" / dataset_name

    coco_json = base / "t1_detect" / "coco.json"
    img_dir = base / "t1_detect"

    split_path = base / "splits" / "t1_detect.json"
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split not found: {split_path}. "
            f"Run: orgfm split make {dataset_name} --task t1_detect"
        )

    with open(split_path) as f:
        split_data = json.load(f)

    train_files = set(split_data["splits"]["train"])
    val_files = set(split_data["splits"].get("val", []))
    test_files = set(split_data["splits"]["test"])

    ds_kwargs = dict(image_size=image_size, use_fg_mod=use_fg_mod, patch_size=patch_size)
    train_ds = CocoDetectionDataset(coco_json, img_dir, train_files, augment=augment, **ds_kwargs)
    val_ds = (
        CocoDetectionDataset(coco_json, img_dir, val_files, augment=False, **ds_kwargs)
        if val_files else None
    )
    test_ds = CocoDetectionDataset(coco_json, img_dir, test_files, augment=False, **ds_kwargs)

    return train_ds, val_ds, test_ds
