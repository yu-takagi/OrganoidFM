from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from orgfm.commands.data import BaseDatasetAdapter, register_adapter
from orgfm.data.adapters._generic_inspect import generic_inspect
from orgfm.data.mask_utils import convert_16bit_to_8bit, mask_to_coco_anns, read_instance_mask

logger = logging.getLogger(__name__)

SPLITS_MAP = {
    "Training": "train",
    "Validation": "val",
    "Test": "test",
}


@register_adapter("organoidnetdata")
class OrganoIDNetDataAdapter(BaseDatasetAdapter):
    name = "organoidnetdata"

    def inspect(self) -> dict:
        report = generic_inspect(self.raw_dir, self.name)
        self._save_interim(report)
        return report

    def build(self, task: str) -> None:
        self._ensure_inspected()
        if task == "t2_inst_seg":
            self._build_inst_seg()
        else:
            raise ValueError(
                f"OrganoIDNetData supports t2_inst_seg, not '{task}'"
            )

    def _build_inst_seg(self) -> None:
        out_dir = self.processed_dir / "t2_inst_seg"
        img_dir = out_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        categories = [{"id": 1, "name": "organoid"}]
        coco: dict = {"images": [], "annotations": [], "categories": categories}

        img_id = 0
        ann_id = 1

        for raw_split, split_name in SPLITS_MAP.items():
            images_dir = self.raw_dir / raw_split / "Images"
            masks_dir = self.raw_dir / raw_split / "Masks"

            if not images_dir.exists():
                logger.warning(f"  {images_dir} not found, skipping")
                continue

            image_files = sorted(images_dir.glob("*.tif"))
            logger.info(f"  {raw_split}: {len(image_files)} images")

            for img_path in image_files:
                stem = img_path.stem
                mask_path = masks_dir / f"{stem}_mask.tif"

                if not mask_path.exists():
                    logger.warning(f"  No mask for {img_path.name}, skipping")
                    continue

                img_id += 1

                out_name = f"{img_id:06d}.png"
                out_path = img_dir / out_name
                if not out_path.exists():
                    pil_img = Image.open(img_path)
                    arr = np.array(pil_img, dtype=np.float32)
                    arr8 = convert_16bit_to_8bit(arr)
                    Image.fromarray(arr8).save(out_path)

                pil_img = Image.open(img_path)
                w, h = pil_img.size

                coco["images"].append({
                    "id": img_id,
                    "file_name": f"images/{out_name}",
                    "width": w,
                    "height": h,
                    "split": split_name,
                    "original_file": str(img_path.relative_to(self.raw_dir)),
                })

                mask = read_instance_mask(mask_path)
                anns, ann_id = mask_to_coco_anns(mask, img_id, ann_id, category_id=1)
                coco["annotations"].extend(anns)

        coco_path = out_dir / "coco.json"
        with open(coco_path, "w") as f:
            json.dump(coco, f)

        n_img = len(coco["images"])
        n_ann = len(coco["annotations"])
        logger.info(f"OrganoIDNetData t2_inst_seg: {n_img} images, {n_ann} instances -> {coco_path}")

        from orgfm.utils.split_coco import split_coco_by_field
        split_coco_by_field(coco_path)
