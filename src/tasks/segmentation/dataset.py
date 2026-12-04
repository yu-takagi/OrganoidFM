from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_util
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2 as T

logger = logging.getLogger(__name__)


class CocoInstanceSegDataset(Dataset):
    def __init__(
        self,
        coco_json: str | Path,
        img_dir: str | Path,
        split_files: set[str] | None = None,
        image_size: int = 518,
    ):
        self.img_dir = Path(img_dir)
        self.image_size = image_size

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
            self._ann_map.setdefault(ann["image_id"], []).append(ann)

        self.categories = coco["categories"]
        self._cat_id_to_idx = {
            cat["id"]: i + 1 for i, cat in enumerate(self.categories)
        }

        self.transforms = T.Compose([
            T.ToImage(),
            T.Resize((image_size, image_size)),
            T.ToDtype(torch.float32, scale=True),
        ])

        logger.info(
            f"CocoInstanceSegDataset: {len(self.images)} images, "
            f"{sum(len(v) for v in self._ann_map.values())} annotations"
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        img_info = self.images[idx]
        img_id = img_info["id"]
        orig_w, orig_h = img_info["width"], img_info["height"]

        img_path = self.img_dir / img_info["file_name"]
        if not img_path.exists():
            img_path = self.img_dir / "images" / img_info["file_name"]
        image = Image.open(img_path).convert("RGB")

        anns = self._ann_map.get(img_id, [])

        boxes = []
        labels = []
        masks = []
        areas = []
        iscrowd = []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(self._cat_id_to_idx[ann["category_id"]])
            areas.append(ann.get("area", w * h))
            iscrowd.append(ann.get("iscrowd", 0))

            seg = ann.get("segmentation", [])
            if isinstance(seg, dict):
                m = mask_util.decode(seg)
            elif isinstance(seg, list) and seg:
                rles = mask_util.frPyObjects(seg, orig_h, orig_w)
                m = mask_util.decode(mask_util.merge(rles))
            else:
                m = np.zeros((orig_h, orig_w), dtype=np.uint8)
            masks.append(m)

        if boxes:
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)
            masks_t = torch.as_tensor(np.array(masks), dtype=torch.uint8)
            areas_t = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd_t = torch.as_tensor(iscrowd, dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            masks_t = torch.zeros((0, orig_h, orig_w), dtype=torch.uint8)
            areas_t = torch.zeros((0,), dtype=torch.float32)
            iscrowd_t = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": tv_tensors.BoundingBoxes(
                boxes_t, format="XYXY", canvas_size=(orig_h, orig_w)
            ),
            "labels": labels_t,
            "masks": tv_tensors.Mask(masks_t),
            "image_id": img_id,
            "area": areas_t,
            "iscrowd": iscrowd_t,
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
                target["masks"] = target["masks"][keep]
                target["area"] = target["area"][keep]
                target["iscrowd"] = target["iscrowd"][keep]

        return image, target

    @property
    def num_classes(self) -> int:
        return len(self.categories) + 1


class SemanticSegDataset(Dataset):
    def __init__(
        self,
        manifest_csv: str | Path,
        data_dir: str | Path,
        split_files: set[str] | None = None,
        image_size: int = 518,
    ):
        self.data_dir = Path(data_dir)
        self.image_size = image_size

        with open(manifest_csv) as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        if split_files is not None:
            self.rows = [r for r in rows if r["image_path"] in split_files]
        else:
            self.rows = rows

        logger.info(f"SemanticSegDataset: {len(self.rows)} images")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[idx]

        img_path = self.data_dir / row["image_path"]
        image = Image.open(img_path).convert("RGB")

        mask_path = self.data_dir / row["mask_path"]
        mask = Image.open(mask_path).convert("L")

        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)

        image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(np.array(mask)).unsqueeze(0).float()
        mask = (mask > 127).float()

        return image, mask


def collate_fn_instance(batch):
    return tuple(zip(*batch))


def load_instance_seg_datasets(
    dataset_name: str,
    data_root: str = "data",
    image_size: int = 518,
) -> tuple[CocoInstanceSegDataset, CocoInstanceSegDataset | None, CocoInstanceSegDataset]:
    base = Path(data_root) / "processed" / dataset_name
    coco_json = base / "t2_inst_seg" / "coco.json"
    img_dir = base / "t2_inst_seg"

    split_path = base / "splits" / "t2_inst_seg.json"
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split not found: {split_path}. "
            f"Run: orgfm split make {dataset_name} --task t2_inst_seg"
        )

    with open(split_path) as f:
        split_data = json.load(f)

    train_files = set(split_data["splits"]["train"])
    val_files = set(split_data["splits"].get("val", []))
    test_files = set(split_data["splits"]["test"])

    train_ds = CocoInstanceSegDataset(coco_json, img_dir, train_files, image_size)
    val_ds = (
        CocoInstanceSegDataset(coco_json, img_dir, val_files, image_size)
        if val_files else None
    )
    test_ds = CocoInstanceSegDataset(coco_json, img_dir, test_files, image_size)

    return train_ds, val_ds, test_ds


def load_semantic_seg_datasets(
    dataset_name: str,
    data_root: str = "data",
    image_size: int = 518,
) -> tuple[SemanticSegDataset, SemanticSegDataset | None, SemanticSegDataset]:
    base = Path(data_root) / "processed" / dataset_name
    manifest_csv = base / "t2_sem_seg" / "manifest.csv"
    data_dir = base / "t2_sem_seg"

    split_path = base / "splits" / "t2_sem_seg.json"
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split not found: {split_path}. "
            f"Run: orgfm split make {dataset_name} --task t2_sem_seg"
        )

    with open(split_path) as f:
        split_data = json.load(f)

    train_files = set(split_data["splits"]["train"])
    val_files = set(split_data["splits"].get("val", []))
    test_files = set(split_data["splits"]["test"])

    train_ds = SemanticSegDataset(manifest_csv, data_dir, train_files, image_size)
    val_ds = (
        SemanticSegDataset(manifest_csv, data_dir, val_files, image_size)
        if val_files else None
    )
    test_ds = SemanticSegDataset(manifest_csv, data_dir, test_files, image_size)

    return train_ds, val_ds, test_ds
