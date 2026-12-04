from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from orgfm.commands.data import BaseDatasetAdapter, register_adapter
from orgfm.data.adapters._generic_inspect import generic_inspect

logger = logging.getLogger(__name__)


@register_adapter("cf_respiratory")
class CFRespiratoryAdapter(BaseDatasetAdapter):
    name = "cf_respiratory"

    def inspect(self) -> dict:
        report = generic_inspect(self.raw_dir, self.name)
        self._save_interim(report)
        return report

    def build(self, task: str) -> None:
        self._ensure_inspected()
        if task == "t2_sem_seg":
            self._build_sem_seg()
        else:
            raise ValueError(
                f"CF Respiratory supports t2_sem_seg, not '{task}'"
            )

    def _build_sem_seg(self) -> None:
        out_dir = self.processed_dir / "t2_sem_seg"
        img_dir = out_dir / "images"
        mask_dir = out_dir / "masks"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        raw_images = self.raw_dir / "RAW" / "Images"
        raw_labels = self.raw_dir / "RAW" / "Labels"

        train_stems = set()
        val_stems = set()
        training_dir = self.raw_dir / "Training"
        if training_dir.exists():
            for split_name, stem_set in [("train", train_stems), ("val", val_stems)]:
                split_dir = training_dir / split_name
                if split_dir.exists():
                    for f in split_dir.rglob("*"):
                        if f.is_file() and f.suffix.lower() in (".png", ".tif", ".jpg"):
                            stem_set.add(f.stem)
            logger.info(
                f"  Training split info: train={len(train_stems)}, val={len(val_stems)}"
            )

        rows = []
        img_id = 0

        if raw_images.exists():
            image_files = sorted(
                f for f in raw_images.iterdir()
                if f.is_file() and f.suffix.lower() in (".tif", ".png", ".jpg")
            )
        else:
            logger.warning(f"  {raw_images} not found")
            image_files = []

        logger.info(f"  RAW/Images: {len(image_files)} files")

        for img_path in image_files:
            stem = img_path.stem

            mask_path = None
            if raw_labels.exists():
                for ext in [".png", ".tif", ".jpg"]:
                    candidate = raw_labels / f"{stem}{ext}"
                    if candidate.exists():
                        mask_path = candidate
                        break

            if mask_path is None:
                continue

            img_id += 1
            out_name = f"{img_id:06d}.png"

            out_img = img_dir / out_name
            if not out_img.exists():
                pil_img = Image.open(img_path)
                if pil_img.mode == "I;16":
                    arr = np.array(pil_img, dtype=np.float32)
                    p1, p99 = np.percentile(arr, [1, 99])
                    denom = max(p99 - p1, 1.0)
                    arr8 = np.clip((arr - p1) / denom * 255, 0, 255).astype(np.uint8)
                    Image.fromarray(arr8).save(out_img)
                elif pil_img.mode in ("L", "RGB"):
                    pil_img.save(out_img)
                else:
                    pil_img.convert("RGB").save(out_img)

            out_mask = mask_dir / out_name
            if not out_mask.exists():
                mask_pil = Image.open(mask_path)
                if mask_pil.mode == "P":
                    mask_pil = mask_pil.convert("L")
                mask_arr = np.array(mask_pil)
                if mask_arr.ndim > 2:
                    mask_arr = mask_arr[:, :, 0]
                binary = (mask_arr > 0).astype(np.uint8) * 255
                Image.fromarray(binary).save(out_mask)

            if stem in train_stems:
                split = "train"
            elif stem in val_stems:
                split = "val"
            else:
                split = "unknown"

            w, h = Image.open(img_path).size
            rows.append({
                "image_path": f"images/{out_name}",
                "mask_path": f"masks/{out_name}",
                "width": w,
                "height": h,
                "group_id": stem,
                "split": split,
                "original_file": str(img_path.relative_to(self.raw_dir)),
            })

        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "manifest.csv", index=False)

        split_counts = df["split"].value_counts().to_dict() if len(df) > 0 else {}
        logger.info(
            f"CF Respiratory t2_sem_seg: {len(rows)} pairs, "
            f"splits={split_counts} -> {out_dir}"
        )
