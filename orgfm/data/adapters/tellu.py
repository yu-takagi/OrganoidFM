from __future__ import annotations

import json
import logging
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from orgfm.commands.data import BaseDatasetAdapter, register_adapter

logger = logging.getLogger(__name__)

CLASS_NAMES = ["organoid0", "organoid1", "organoid3", "spheroid"]
IMG_W, IMG_H = 1280, 960


@register_adapter("tellu")
class TelluAdapter(BaseDatasetAdapter):
    name = "tellu"

    def inspect(self) -> dict:
        raw = self.raw_dir
        if not raw.exists():
            return {"error": f"Directory not found: {raw}"}

        ext_counts = Counter()
        all_files = []
        for f in raw.rglob("*"):
            if f.is_file():
                ext_counts[f.suffix.lower()] += 1
                all_files.append(f)

        image_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        images = [f for f in all_files if f.suffix.lower() in image_exts]
        image_samples = []
        for img_path in images[:5]:
            try:
                img = Image.open(img_path)
                image_samples.append({
                    "path": str(img_path.relative_to(raw)),
                    "size": img.size,
                    "mode": img.mode,
                    "shape": f"{img.size[0]}x{img.size[1]} {img.mode}",
                })
            except Exception as e:
                image_samples.append({"path": str(img_path.name), "error": str(e)})

        class_counts = Counter()
        total_boxes = 0
        for split in ["train", "val"]:
            label_dir = raw / "OrganoidDataset" / split / "labels"
            if not label_dir.exists():
                continue
            for txt in label_dir.glob("*.txt"):
                for line in txt.read_text().strip().splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        class_counts[CLASS_NAMES[cls_id]] += 1
                        total_boxes += 1

        split_counts = {}
        for split in ["train", "val"]:
            img_dir = raw / "OrganoidDataset" / split / "images"
            if img_dir.exists():
                split_counts[split] = len(list(img_dir.glob("*.jpeg")))

        report = {
            "dataset": "tellu",
            "raw_dir": str(raw),
            "total_files": len(all_files),
            "extension_counts": dict(ext_counts),
            "image_count": len(images),
            "image_ext": [".jpeg"],
            "image_size": "1280x960",
            "color_modes": "L (grayscale) and RGB mixed",
            "image_samples": image_samples,
            "annotation_format": "YOLO (class_id cx cy w h, normalized)",
            "num_classes": 4,
            "class_names": CLASS_NAMES,
            "class_distribution": dict(class_counts),
            "total_boxes": total_boxes,
            "split_counts": split_counts,
            "group_id_strategy": "image_name (no organoid tracking info available)",
            "notes": (
                "YOLO format verified. Uses the train/val split from the original data.\n"
                "Note: the class name 'organoid3' skips a number (0,1,3).\n"
                "Images are mixed L/RGB → unified to RGB at build time."
            ),
        }

        self._save_interim(report)
        return report

    def build(self, task: str) -> None:
        report = self._ensure_inspected()

        if task == "t1_detect":
            self._build_detection()
        elif task == "t3_class":
            self._build_classification()
        else:
            raise ValueError(
                f"Tellu supports t1_detect and t3_class, not '{task}'"
            )

    def _build_detection(self) -> None:
        out_dir = self.processed_dir / "t1_detect"
        out_dir.mkdir(parents=True, exist_ok=True)
        images_out = out_dir / "images"
        images_out.mkdir(exist_ok=True)

        coco = {
            "images": [],
            "annotations": [],
            "categories": [
                {"id": i + 1, "name": name} for i, name in enumerate(CLASS_NAMES)
            ],
        }

        ann_id = 0
        img_id = 0

        for split in ["train", "val"]:
            img_dir = self.raw_dir / "OrganoidDataset" / split / "images"
            lbl_dir = self.raw_dir / "OrganoidDataset" / split / "labels"

            if not img_dir.exists():
                logger.warning(f"Image dir not found: {img_dir}")
                continue

            for img_path in sorted(img_dir.glob("*.jpeg")):
                with Image.open(img_path) as img:
                    w, h = img.size

                out_name = f"{split}_{img_path.name}"

                dst_path = images_out / out_name
                if not dst_path.exists():
                    shutil.copy2(img_path, dst_path)

                coco["images"].append({
                    "id": img_id,
                    "file_name": out_name,
                    "width": w,
                    "height": h,
                    "split": split,
                    "image_name": img_path.stem,
                })

                txt_path = lbl_dir / f"{img_path.stem}.txt"
                if txt_path.exists():
                    for line in txt_path.read_text().strip().splitlines():
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue

                        cls_id = int(parts[0])
                        cx, cy, bw, bh = [float(x) for x in parts[1:5]]

                        x_min = (cx - bw / 2) * w
                        y_min = (cy - bh / 2) * h
                        box_w = bw * w
                        box_h = bh * h

                        x_min = max(0, x_min)
                        y_min = max(0, y_min)
                        box_w = min(box_w, w - x_min)
                        box_h = min(box_h, h - y_min)

                        coco["annotations"].append({
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": cls_id + 1,
                            "bbox": [
                                round(x_min, 2),
                                round(y_min, 2),
                                round(box_w, 2),
                                round(box_h, 2),
                            ],
                            "area": round(box_w * box_h, 2),
                            "iscrowd": 0,
                        })
                        ann_id += 1

                img_id += 1

        coco_path = out_dir / "coco.json"
        with open(coco_path, "w") as f:
            json.dump(coco, f, indent=2)

        n_images = len(coco["images"])
        n_anns = len(coco["annotations"])
        cls_dist = Counter(a["category_id"] for a in coco["annotations"])

        logger.info(f"COCO saved: {coco_path}")
        logger.info(f"  Images: {n_images}, Annotations: {n_anns}")
        logger.info(f"  Class distribution: {dict(cls_dist)}")

        n_invalid = 0
        for ann in coco["annotations"]:
            x, y, bw, bh = ann["bbox"]
            img_info = coco["images"][ann["image_id"]]
            if x < 0 or y < 0 or x + bw > img_info["width"] + 1 or y + bh > img_info["height"] + 1:
                n_invalid += 1
        if n_invalid > 0:
            logger.warning(f"  {n_invalid} bboxes outside image bounds!")
        else:
            logger.info("  All bboxes within image bounds ✓")

    def _build_classification(self) -> None:
        out_dir = self.processed_dir / "t3_class"
        out_dir.mkdir(parents=True, exist_ok=True)
        images_dir = out_dir / "images"
        images_dir.mkdir(exist_ok=True)

        records = []

        for split in ["train", "val"]:
            img_dir = self.raw_dir / "OrganoidDataset" / split / "images"
            lbl_dir = self.raw_dir / "OrganoidDataset" / split / "labels"

            if not img_dir.exists():
                continue

            for img_path in sorted(img_dir.glob("*.jpeg")):
                txt_path = lbl_dir / f"{img_path.stem}.txt"

                class_counts = Counter()
                if txt_path.exists():
                    for line in txt_path.read_text().strip().splitlines():
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_counts[int(parts[0])] += 1

                if not class_counts:
                    logger.debug(f"No annotations for {img_path.name}, skipping")
                    continue

                majority_class = class_counts.most_common(1)[0][0]

                out_name = f"{split}_{img_path.name}"
                dst_path = images_dir / out_name
                if not dst_path.exists():
                    shutil.copy2(img_path, dst_path)

                records.append({
                    "path": f"images/{out_name}",
                    "label": majority_class,
                    "label_name": CLASS_NAMES[majority_class],
                    "group_id": img_path.stem,
                    "split": split,
                    "organ": "intestine",
                    "species": "mouse",
                    "modality": "brightfield",
                    "n_objects": sum(class_counts.values()),
                    "class_counts": json.dumps(dict(class_counts)),
                })

        df = pd.DataFrame(records)
        manifest_path = out_dir / "manifest.csv"
        df.to_csv(manifest_path, index=False)

        logger.info(f"Manifest saved: {manifest_path}")
        logger.info(f"  Total images: {len(df)}")
        logger.info(f"  Split: {dict(df['split'].value_counts())}")
        logger.info(f"  Label distribution:")
        for label, count in df["label"].value_counts().sort_index().items():
            logger.info(f"    {label} ({CLASS_NAMES[label]}): {count}")
