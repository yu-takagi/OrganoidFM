from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from orgfm.commands.data import BaseDatasetAdapter, register_adapter
from orgfm.data.adapters._generic_inspect import generic_inspect

logger = logging.getLogger(__name__)


@register_adapter("brain1400")
class Brain1400Adapter(BaseDatasetAdapter):
    name = "brain1400"

    def inspect(self) -> dict:
        report = generic_inspect(self.raw_dir, self.name)
        self._save_interim(report)
        return report

    def build(self, task: str) -> None:
        self._ensure_inspected()
        if task == "t2_sem_seg":
            self._build_sem_seg()
        else:
            raise ValueError(f"Brain1400 supports t2_sem_seg, not '{task}'")

    def _build_sem_seg(self) -> None:
        out_dir = self.processed_dir / "t2_sem_seg"
        img_dir = out_dir / "images"
        mask_dir = out_dir / "masks"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        csv_path = self.raw_dir / "dataset_overview.csv"
        df_meta = pd.read_csv(csv_path)
        id_to_org = dict(zip(df_meta["img_id"], df_meta["org_id"]))

        imgs_root = self.raw_dir / "imgs"
        labels_root = self.raw_dir / "labels"

        rows = []
        n_processed = 0
        n_skipped = 0

        for npy_path in sorted(labels_root.glob("*.npy")):
            stem = npy_path.stem

            img_path = None
            for ext in [".jpg", ".tif"]:
                candidate = imgs_root / f"{stem}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break

            if img_path is None:
                n_skipped += 1
                continue

            out_name = f"{stem}.png"

            out_img = img_dir / out_name
            if not out_img.exists():
                pil_img = Image.open(img_path)
                if pil_img.mode == "I;16":
                    arr = np.array(pil_img, dtype=np.float32)
                    p1, p99 = np.percentile(arr, [1, 99])
                    denom = max(p99 - p1, 1.0)
                    arr8 = np.clip((arr - p1) / denom * 255, 0, 255).astype(np.uint8)
                    Image.fromarray(arr8).save(out_img)
                elif pil_img.mode == "L":
                    pil_img.save(out_img)
                else:
                    pil_img.save(out_img)

            out_mask = mask_dir / out_name
            if not out_mask.exists():
                mask_arr = np.load(npy_path)
                binary = (mask_arr > 0).astype(np.uint8) * 255
                if binary.ndim > 2:
                    binary = binary[:, :, 0]
                Image.fromarray(binary).save(out_mask)

            org_id = id_to_org.get(stem, stem.split("_")[0])

            w, h = Image.open(img_path).size
            rows.append({
                "image_path": f"images/{out_name}",
                "mask_path": f"masks/{out_name}",
                "width": w,
                "height": h,
                "group_id": str(org_id),
                "stem": stem,
            })
            n_processed += 1

        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "manifest.csv", index=False)

        logger.info(
            f"Brain1400 t2_sem_seg: {n_processed} pairs, "
            f"{n_skipped} skipped -> {out_dir}"
        )
