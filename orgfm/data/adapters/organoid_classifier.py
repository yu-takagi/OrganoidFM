from __future__ import annotations

import json
import logging
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

from orgfm.commands.data import BaseDatasetAdapter, register_adapter

logger = logging.getLogger(__name__)


@register_adapter("organoid_classifier")
class OrganoidClassifierAdapter(BaseDatasetAdapter):
    name = "organoid_classifier"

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
                })
            except Exception as e:
                image_samples.append({"path": str(img_path.name), "error": str(e)})

        class_counts = {}
        for split in ["train", "test"]:
            split_dir = raw / "data" / split
            if split_dir.exists():
                for class_dir in sorted(split_dir.iterdir()):
                    if class_dir.is_dir() and not class_dir.name.startswith("."):
                        n = len(list(class_dir.glob("*.tif")))
                        class_counts[f"{split}/{class_dir.name}"] = n

        report = {
            "dataset": "organoid_classifier",
            "raw_dir": str(raw),
            "total_files": len(all_files),
            "extension_counts": dict(ext_counts),
            "image_count": len(images),
            "image_size": "1920x1440",
            "color_mode": "RGB",
            "image_samples": image_samples,
            "annotation_format": "folder-based (folder name = class)",
            "class_structure": class_counts,
            "notes": "Folder names are the class labels (A, B, C). The train/test split comes with the original data.",
        }

        self._save_interim(report)
        return report

    def build(self, task: str) -> None:
        report = self._ensure_inspected()

        if task == "t3_class":
            self._build_classification()
        else:
            raise ValueError(
                f"OrganoidClassifier supports t3_class, not '{task}'"
            )

    def _build_classification(self) -> None:
        out_dir = self.processed_dir / "t3_class"
        out_dir.mkdir(parents=True, exist_ok=True)
        images_dir = out_dir / "images"
        images_dir.mkdir(exist_ok=True)

        records = []

        class_names = sorted([
            d.name for d in (self.raw_dir / "data" / "train").iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ])
        class_to_id = {name: i for i, name in enumerate(class_names)}

        logger.info(f"Classes: {class_to_id}")

        for split in ["train", "test"]:
            split_dir = self.raw_dir / "data" / split
            if not split_dir.exists():
                continue

            for class_dir in sorted(split_dir.iterdir()):
                if not class_dir.is_dir() or class_dir.name.startswith("."):
                    continue

                class_name = class_dir.name
                if class_name not in class_to_id:
                    logger.warning(f"Unknown class dir: {class_name}")
                    continue

                label = class_to_id[class_name]

                for img_path in sorted(class_dir.glob("*.tif")):
                    stem = img_path.stem
                    parts = stem.split(".")
                    group_id = parts[0] if parts else stem

                    out_name = f"{split}_{class_name}_{img_path.name}"
                    dst_path = images_dir / out_name
                    if not dst_path.exists():
                        shutil.copy2(img_path, dst_path)

                    records.append({
                        "path": f"images/{out_name}",
                        "label": label,
                        "label_name": class_name,
                        "group_id": group_id,
                        "split": split,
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
            name = class_names[label]
            logger.info(f"    {label} ({name}): {count}")
        logger.info(f"  Unique groups: {df['group_id'].nunique()}")
