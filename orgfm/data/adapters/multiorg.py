from __future__ import annotations

import json
import logging
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

from orgfm.commands.data import BaseDatasetAdapter, register_adapter
from orgfm.data.adapters._generic_inspect import generic_inspect

logger = logging.getLogger(__name__)


def _polygon_to_bbox(points: list[list[int]]) -> tuple[float, float, float, float]:
    rows = [p[0] for p in points]
    cols = [p[1] for p in points]
    x_min = min(cols)
    y_min = min(rows)
    return (x_min, y_min, max(cols) - x_min, max(rows) - y_min)


@register_adapter("multiorg")
class MultiOrgAdapter(BaseDatasetAdapter):
    name = "multiorg"

    def inspect(self) -> dict:
        report = generic_inspect(self.raw_dir, self.name)
        self._save_interim(report)
        return report

    def build(self, task: str) -> None:
        self._ensure_inspected()
        if task == "t1_detect":
            self._build_detection()
        else:
            raise ValueError(f"MultiOrg supports t1_detect, not '{task}'")

    def _find_base_dir(self) -> Path:
        v2 = self.raw_dir / "MultiOrg_v2"
        if v2.exists():
            return v2
        return self.raw_dir

    def _build_detection(self) -> None:
        out_dir = self.processed_dir / "t1_detect"
        out_dir.mkdir(parents=True, exist_ok=True)
        images_out = out_dir / "images"
        images_out.mkdir(exist_ok=True)

        base = self._find_base_dir()

        coco = {
            "images": [],
            "annotations": [],
            "categories": [{"id": 1, "name": "organoid"}],
        }

        ann_id = 0
        img_id = 0

        for split in ["train", "test"]:
            split_dir = base / split
            if not split_dir.exists():
                continue

            for mag in ["Normal", "Macros"]:
                mag_dir = split_dir / mag
                if not mag_dir.exists():
                    continue

                for plate_dir in sorted(mag_dir.iterdir()):
                    if not plate_dir.is_dir():
                        continue

                    for img_folder in sorted(plate_dir.iterdir()):
                        if not img_folder.is_dir():
                            continue

                        tiff_files = list(img_folder.glob("*.tiff"))
                        if not tiff_files:
                            continue

                        tiff_path = tiff_files[0]

                        json_files = list(img_folder.glob("*.json"))
                        if not json_files:
                            logger.debug(f"No JSON in {img_folder}")
                            continue

                        if split == "test":
                            t1a = [f for f in json_files if "_t1_A" in f.name]
                            json_path = t1a[0] if t1a else sorted(json_files)[0]
                        else:
                            json_path = sorted(json_files)[0]

                        with Image.open(tiff_path) as img:
                            w, h = img.size

                        out_name = f"{split}_{mag}_{plate_dir.name}_{img_folder.name}.tiff"

                        dst_path = images_out / out_name
                        if not dst_path.exists():
                            shutil.copy2(tiff_path, dst_path)

                        coco["images"].append({
                            "id": img_id,
                            "file_name": out_name,
                            "width": w,
                            "height": h,
                            "split": split,
                            "magnification": mag,
                            "plate": plate_dir.name,
                            "image_name": img_folder.name,
                            "annotator_file": json_path.name,
                        })

                        with open(json_path) as f:
                            annots = json.load(f)

                        for obj_id, points in annots.items():
                            if not isinstance(points, list) or len(points) < 3:
                                continue

                            x_min, y_min, box_w, box_h = _polygon_to_bbox(points)

                            x_min = max(0, x_min)
                            y_min = max(0, y_min)
                            box_w = min(box_w, w - x_min)
                            box_h = min(box_h, h - y_min)

                            if box_w <= 0 or box_h <= 0:
                                continue

                            seg = []
                            for point in points:
                                seg.extend([point[1], point[0]])

                            coco["annotations"].append({
                                "id": ann_id,
                                "image_id": img_id,
                                "category_id": 1,
                                "bbox": [
                                    round(x_min, 2),
                                    round(y_min, 2),
                                    round(box_w, 2),
                                    round(box_h, 2),
                                ],
                                "area": round(box_w * box_h, 2),
                                "iscrowd": 0,
                                "segmentation": [seg],
                            })
                            ann_id += 1

                        img_id += 1

        coco_path = out_dir / "coco.json"
        with open(coco_path, "w") as f:
            json.dump(coco, f, indent=2)

        n_images = len(coco["images"])
        n_anns = len(coco["annotations"])
        split_counts = Counter(img["split"] for img in coco["images"])
        mag_counts = Counter(img["magnification"] for img in coco["images"])

        logger.info(f"COCO saved: {coco_path}")
        logger.info(f"  Images: {n_images} (splits: {dict(split_counts)}, mag: {dict(mag_counts)})")
        logger.info(f"  Annotations: {n_anns}")
        logger.info(f"  Avg objects/image: {n_anns / max(n_images, 1):.1f}")
