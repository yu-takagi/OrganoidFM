from __future__ import annotations

import json
import logging
import re
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

from orgfm.commands.data import BaseDatasetAdapter, register_adapter

logger = logging.getLogger(__name__)


@register_adapter("opara")
class OparaAdapter(BaseDatasetAdapter):
    name = "opara"

    @staticmethod
    def _parse_filename(stem: str) -> dict | None:
        is_mask = stem.endswith("_mask")
        clean = stem.replace("_mask", "")

        m = re.search(r"_(\d+)$", clean)
        if not m:
            return None

        number = int(m.group(1))
        class_id = number // 100

        return {
            "number": number,
            "class_id": class_id,
            "is_mask": is_mask,
        }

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

        images = [f for f in all_files if f.suffix.lower() == ".tif"]

        image_samples = []
        for img_path in images[:5]:
            try:
                img = Image.open(img_path)
                parsed = self._parse_filename(img_path.stem)
                image_samples.append({
                    "path": str(img_path.relative_to(raw)),
                    "size": img.size,
                    "mode": img.mode,
                    "parsed": parsed,
                })
            except Exception as e:
                image_samples.append({"path": str(img_path.name), "error": str(e)})

        class_counts = Counter()
        n_masks = 0
        n_images = 0
        for f in images:
            parsed = self._parse_filename(f.stem)
            if parsed is None:
                continue
            if parsed["is_mask"]:
                n_masks += 1
            else:
                n_images += 1
                class_counts[parsed["class_id"]] += 1

        split_counts = {}
        for split_dir in ["train-100", "test-100"]:
            d = raw / split_dir
            if d.exists():
                split_counts[split_dir] = len(list(d.glob("*.tif")))

        report = {
            "dataset": "opara",
            "raw_dir": str(raw),
            "total_files": len(all_files),
            "extension_counts": dict(ext_counts),
            "image_count": n_images,
            "mask_count": n_masks,
            "image_size": "variable",
            "image_samples": image_samples,
            "annotation_format": "filename-based (NNN // 100 = class, _mask suffix = segmentation)",
            "num_classes": len(class_counts),
            "class_distribution": dict(sorted(class_counts.items())),
            "split_counts": split_counts,
            "notes": (
                "Class is number//100 (1-10). Mask files (_mask.tif) are for segmentation.\n"
                "Image sizes vary, so resizing is needed at build time."
            ),
        }

        self._save_interim(report)
        return report

    def build(self, task: str) -> None:
        report = self._ensure_inspected()

        if task == "t3_class":
            self._build_classification()
        elif task == "t2_sem_seg":
            self._build_segmentation()
        else:
            raise ValueError(
                f"OPARA supports t3_class and t2_sem_seg, not '{task}'"
            )

    def _build_classification(self) -> None:
        out_dir = self.processed_dir / "t3_class"
        out_dir.mkdir(parents=True, exist_ok=True)
        images_dir = out_dir / "images"
        images_dir.mkdir(exist_ok=True)

        records = []
        split_map = {"train-100": "train", "test-100": "test"}

        for split_dir_name, split_label in split_map.items():
            split_dir = self.raw_dir / split_dir_name
            if not split_dir.exists():
                continue

            for img_path in sorted(split_dir.glob("*.tif")):
                parsed = self._parse_filename(img_path.stem)
                if parsed is None:
                    logger.warning(f"Could not parse: {img_path.name}")
                    continue
                if parsed["is_mask"]:
                    continue

                dst_path = images_dir / img_path.name
                if not dst_path.exists():
                    shutil.copy2(img_path, dst_path)

                records.append({
                    "path": f"images/{img_path.name}",
                    "label": parsed["class_id"],
                    "label_name": f"class_{parsed['class_id']}",
                    "group_id": f"org_{parsed['number']}",
                    "split": split_label,
                    "organ": "mixed",
                    "species": "mixed",
                    "modality": "brightfield",
                })

        df = pd.DataFrame(records)
        manifest_path = out_dir / "manifest.csv"
        df.to_csv(manifest_path, index=False)

        logger.info(f"Manifest saved: {manifest_path}")
        logger.info(f"  Total images: {len(df)}")
        logger.info(f"  Split: {dict(df['split'].value_counts())}")
        logger.info(f"  Label distribution:")
        for label, count in df["label"].value_counts().sort_index().items():
            logger.info(f"    class_{label}: {count}")

    def _build_segmentation(self) -> None:
        raise NotImplementedError(
            "OPARA t2_sem_seg is not implemented. Implement after verifying the image-mask pairing."
        )
