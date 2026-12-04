from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from orgfm.commands.data import BaseDatasetAdapter, register_adapter
from orgfm.data.adapters._generic_inspect import generic_inspect
from orgfm.data.mask_utils import mask_to_coco_anns, read_instance_mask

logger = logging.getLogger(__name__)

SUBSETS = {
    "pdac": "OriginalData",
    "mouse": "MouseOrganoids",
}

SPLITS_MAP = {
    "training": "train",
    "validation": "val",
    "testing": "test",
}


@register_adapter("organoid_ds")
class OrganoIDAdapter(BaseDatasetAdapter):
    name = "organoid_ds"

    def inspect(self) -> dict:
        report = generic_inspect(self.raw_dir, self.name)
        self._save_interim(report)
        return report

    def build(self, task: str) -> None:
        self._ensure_inspected()
        if task == "t2_inst_seg":
            for subset_name, raw_subdir in SUBSETS.items():
                subset_dir = self.raw_dir / raw_subdir
                if not subset_dir.exists():
                    logger.warning(f"  {subset_dir} not found, skipping {subset_name}")
                    continue
                self._build_subset(subset_name, subset_dir)
        else:
            raise ValueError(
                f"OrganoID supports t2_inst_seg, not '{task}'"
            )

    def _build_subset(self, subset_name: str, subset_dir: Path) -> None:
        out_dir = self.processed_dir / "t2_inst_seg" / subset_name
        img_dir = out_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        categories = [{"id": 1, "name": "organoid"}]
        coco: dict = {"images": [], "annotations": [], "categories": categories}

        img_id = 0
        ann_id = 1

        for raw_split, split_name in SPLITS_MAP.items():
            split_dir = subset_dir / raw_split
            if not split_dir.exists():
                logger.warning(f"  {split_dir} not found, skipping")
                continue

            pairs = self._discover_pairs(split_dir)
            logger.info(f"  {subset_name}/{raw_split}: {len(pairs)} image-mask pairs")

            for img_path, mask_path in pairs:
                img_id += 1

                out_name = f"{img_id:06d}.png"
                out_path = img_dir / out_name
                if not out_path.exists():
                    pil_img = Image.open(img_path)
                    if pil_img.mode in ("I;16", "I;16B"):
                        arr = np.array(pil_img, dtype=np.float32)
                        p1, p99 = np.percentile(arr, [1, 99])
                        denom = max(p99 - p1, 1.0)
                        arr8 = np.clip((arr - p1) / denom * 255, 0, 255).astype(np.uint8)
                        Image.fromarray(arr8).save(out_path)
                    elif pil_img.mode == "RGBA":
                        pil_img.convert("RGB").save(out_path)
                    else:
                        pil_img.convert("L").save(out_path)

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
        logger.info(f"OrganoID {subset_name}: {n_img} images, {n_ann} instances -> {coco_path}")

        from orgfm.utils.split_coco import split_coco_by_field
        split_coco_by_field(coco_path)

    def _discover_pairs(self, split_dir: Path) -> list[tuple[Path, Path]]:
        pre_aug = split_dir / "pre_augmented"
        if pre_aug.is_dir():
            img_d = pre_aug / "images"
            mask_d = pre_aug / "segmentations"
            if img_d.is_dir() and mask_d.is_dir():
                logger.info(f"  Using pre_augmented data from {pre_aug}")
                return self._pair_from_subdirs(img_d, mask_d)

        for img_sub in ["images", "Images", "raw", "Raw"]:
            for mask_sub in ["masks", "Masks", "labels", "Labels",
                             "segmentations", "Segmentations"]:
                img_d = split_dir / img_sub
                mask_d = split_dir / mask_sub
                if img_d.is_dir() and mask_d.is_dir():
                    return self._pair_from_subdirs(img_d, mask_d)

        all_files = sorted(
            f for f in split_dir.iterdir()
            if f.is_file() and f.suffix.lower() in (".png", ".tif", ".jpg")
        )

        if not all_files:
            subdirs = [d for d in split_dir.iterdir() if d.is_dir()]
            if subdirs:
                logger.info(
                    f"  {split_dir} has subdirs: {[d.name for d in subdirs]}. "
                    f"Checking for images/masks structure..."
                )
                for sd in subdirs:
                    for img_sub in ["images", "Images", "raw", "Raw"]:
                        for mask_sub in ["masks", "Masks", "labels", "Labels",
                                         "segmentations", "Segmentations"]:
                            img_d = sd / img_sub
                            mask_d = sd / mask_sub
                            if img_d.is_dir() and mask_d.is_dir():
                                return self._pair_from_subdirs(img_d, mask_d)
            return []

        img_files = {}
        mask_files = {}
        mask_suffixes = ("_mask", "_label", "_seg", "_gt", "_masks")

        for f in all_files:
            stem = f.stem.lower()
            is_mask = any(stem.endswith(s) or s in stem for s in mask_suffixes)
            if is_mask:
                for s in mask_suffixes:
                    if s in stem:
                        base = stem.split(s)[0]
                        mask_files[base] = f
                        break
            else:
                img_files[f.stem.lower()] = f

        pairs = []
        for base, img_path in img_files.items():
            if base in mask_files:
                pairs.append((img_path, mask_files[base]))

        if pairs:
            return pairs

        if len(all_files) % 2 == 0 and len(all_files) >= 2:
            test_pairs = list(zip(all_files[0::2], all_files[1::2]))
            img0 = Image.open(test_pairs[0][0])
            img1 = Image.open(test_pairs[0][1])
            if img0.size == img1.size:
                logger.info(
                    f"  Using alternating pair pattern: "
                    f"{test_pairs[0][0].name} + {test_pairs[0][1].name}"
                )
                return test_pairs

        logger.warning(
            f"  Could not auto-detect pairs in {split_dir}. "
            f"Found {len(all_files)} files. "
            f"Sample names: {[f.name for f in all_files[:6]]}"
        )
        return []

    def _pair_from_subdirs(
        self, img_dir: Path, mask_dir: Path
    ) -> list[tuple[Path, Path]]:
        pairs = []
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file():
                continue
            if img_path.suffix.lower() not in (".png", ".tif", ".jpg"):
                continue

            stem = img_path.stem
            candidates = [
                mask_dir / f"{stem}_mask{img_path.suffix}",
                mask_dir / f"{stem}_mask.png",
                mask_dir / f"{stem}_label{img_path.suffix}",
                mask_dir / f"{stem}_label.png",
                mask_dir / f"{stem}{img_path.suffix}",
                mask_dir / f"{stem}.png",
            ]
            for mask_path in candidates:
                if mask_path.exists():
                    pairs.append((img_path, mask_path))
                    break
            else:
                logger.warning(f"  No mask for {img_path.name}")

        return pairs
