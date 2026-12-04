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

SUBSETS = {
    "BO": ("images", "masks"),
    "EBs": ("images", "mask"),
}


@register_adapter("organolabeler")
class OrganoLabelerAdapter(BaseDatasetAdapter):
    name = "organolabeler"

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
                f"OrganoLabeler supports t2_sem_seg, not '{task}'"
            )

    def _build_sem_seg(self) -> None:
        out_dir = self.processed_dir / "t2_sem_seg"
        img_dir = out_dir / "images"
        mask_dir = out_dir / "masks"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        img_id = 0

        for subset_name, (img_sub, mask_sub) in SUBSETS.items():
            raw_img_dir = self.raw_dir / subset_name / img_sub
            raw_mask_dir = self.raw_dir / subset_name / mask_sub

            if not raw_img_dir.exists():
                logger.warning(f"  {raw_img_dir} not found, skipping")
                continue

            if not raw_mask_dir.exists():
                logger.warning(f"  {raw_mask_dir} not found, skipping")
                continue

            n_pairs = 0
            for img_path in sorted(raw_img_dir.glob("*.jpg")):
                stem = img_path.stem

                mask_path = None
                for ext in [".png", ".jpg", ".tif"]:
                    candidate = raw_mask_dir / f"{stem}{ext}"
                    if candidate.exists():
                        mask_path = candidate
                        break

                if mask_path is None:
                    continue

                img_id += 1
                out_name = f"{img_id:06d}.png"

                out_img = img_dir / out_name
                if not out_img.exists():
                    shutil.copy2(img_path, out_img)

                out_mask = mask_dir / out_name
                if not out_mask.exists():
                    mask_pil = Image.open(mask_path)
                    mask_arr = np.array(mask_pil)
                    if mask_arr.ndim > 2:
                        mask_arr = mask_arr[:, :, 0]
                    binary = (mask_arr > 0).astype(np.uint8) * 255
                    Image.fromarray(binary).save(out_mask)

                w, h = Image.open(img_path).size
                rows.append({
                    "image_path": f"images/{out_name}",
                    "mask_path": f"masks/{out_name}",
                    "width": w,
                    "height": h,
                    "group_id": f"{subset_name}_{stem}",
                    "subset": subset_name,
                    "original_file": str(img_path.relative_to(self.raw_dir)),
                })
                n_pairs += 1

            logger.info(f"  {subset_name}: {n_pairs} image-mask pairs")

        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "manifest.csv", index=False)

        logger.info(
            f"OrganoLabeler t2_sem_seg: {len(rows)} total pairs -> {out_dir}"
        )
