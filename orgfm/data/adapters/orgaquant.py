from __future__ import annotations

import json
import logging
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

from orgfm.commands.data import BaseDatasetAdapter, register_adapter
from orgfm.data.adapters._generic_inspect import generic_inspect

logger = logging.getLogger(__name__)

CLASS_NAMES = ["organoid"]


@register_adapter("orgaquant")
class OrgaQuantAdapter(BaseDatasetAdapter):
    name = "orgaquant"

    def inspect(self) -> dict:
        report = generic_inspect(self.raw_dir, self.name)
        self._save_interim(report)
        return report

    def build(self, task: str) -> None:
        self._ensure_inspected()
        if task == "t1_detect":
            self._build_detection()
        else:
            raise ValueError(f"OrgaQuant supports t1_detect, not '{task}'")

    def _read_labels_csv(self, csv_path: Path, has_header: bool) -> pd.DataFrame:
        columns = ["image_path", "x1", "y1", "x2", "y2", "class_name"]
        if has_header:
            df = pd.read_csv(csv_path)
            df.columns = columns
        else:
            df = pd.read_csv(csv_path, header=None, names=columns)
        return df

    def _build_detection(self) -> None:
        out_dir = self.processed_dir / "t1_detect"
        out_dir.mkdir(parents=True, exist_ok=True)
        images_out = out_dir / "images"
        images_out.mkdir(exist_ok=True)

        coco = {
            "images": [],
            "annotations": [],
            "categories": [
                {"id": 1, "name": "organoid"},
            ],
        }

        ann_id = 0
        img_id = 0
        image_id_map = {}

        for split, csv_name, has_header, img_dir_name in [
            ("train", "train_labels.csv", False, "train"),
            ("test", "test_labels.csv", True, "test"),
        ]:
            csv_path = self.raw_dir / csv_name
            img_dir = self.raw_dir / img_dir_name

            if not csv_path.exists():
                logger.warning(f"CSV not found: {csv_path}")
                continue

            df = self._read_labels_csv(csv_path, has_header)

            for _, row in df.iterrows():
                filename = Path(row["image_path"]).name
                out_name = f"{split}_{filename}"

                if out_name not in image_id_map:
                    img_path = img_dir / filename
                    if not img_path.exists():
                        logger.warning(f"Image not found: {img_path}")
                        continue

                    with Image.open(img_path) as img:
                        w, h = img.size

                    dst_path = images_out / out_name
                    if not dst_path.exists():
                        shutil.copy2(img_path, dst_path)

                    coco["images"].append({
                        "id": img_id,
                        "file_name": out_name,
                        "width": w,
                        "height": h,
                        "split": split,
                    })
                    image_id_map[out_name] = img_id
                    img_id += 1

                x1 = float(row["x1"])
                y1 = float(row["y1"])
                x2 = float(row["x2"])
                y2 = float(row["y2"])

                box_w = x2 - x1
                box_h = y2 - y1

                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": image_id_map[out_name],
                    "category_id": 1,
                    "bbox": [round(x1, 2), round(y1, 2), round(box_w, 2), round(box_h, 2)],
                    "area": round(box_w * box_h, 2),
                    "iscrowd": 0,
                })
                ann_id += 1

        coco_path = out_dir / "coco.json"
        with open(coco_path, "w") as f:
            json.dump(coco, f, indent=2)

        n_images = len(coco["images"])
        n_anns = len(coco["annotations"])
        split_counts = Counter(img["split"] for img in coco["images"])

        logger.info(f"COCO saved: {coco_path}")
        logger.info(f"  Images: {n_images} ({dict(split_counts)})")
        logger.info(f"  Annotations: {n_anns}")
