from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def read_instance_mask(path: Path) -> np.ndarray:
    img = Image.open(path)

    if img.mode in ("I;16", "I", "L"):
        return np.array(img, dtype=np.int32)

    if img.mode in ("RGBA", "PA"):
        img = img.convert("RGB")

    if img.mode == "RGB":
        arr = np.array(img)
        flat = arr[:, :, 0].astype(np.int32) * 65536 + \
               arr[:, :, 1].astype(np.int32) * 256 + \
               arr[:, :, 2].astype(np.int32)
        unique_colors = np.unique(flat)
        unique_colors = unique_colors[unique_colors != 0]
        mask = np.zeros_like(flat)
        for i, color in enumerate(unique_colors, start=1):
            mask[flat == color] = i
        return mask

    return np.array(img.convert("L"), dtype=np.int32)


def convert_16bit_to_8bit(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    p1, p99 = np.percentile(arr, [1, 99])
    denom = max(p99 - p1, 1.0)
    return np.clip((arr - p1) / denom * 255, 0, 255).astype(np.uint8)


def mask_to_coco_anns(
    mask: np.ndarray,
    image_id: int,
    start_ann_id: int,
    category_id: int = 1,
    min_area: int = 10,
) -> tuple[list[dict], int]:
    anns = []
    inst_ids = np.unique(mask)
    inst_ids = inst_ids[inst_ids > 0]

    for iid in inst_ids:
        binary = (mask == iid).astype(np.uint8)
        if binary.ndim > 2:
            binary = binary[:, :, 0]
        binary = np.ascontiguousarray(binary, dtype=np.uint8)
        area = int(binary.sum())
        if area < min_area:
            continue

        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        segs = []
        for c in contours:
            if c.shape[0] >= 3:
                seg = c.flatten().tolist()
                if len(seg) >= 6:
                    segs.append(seg)

        if not segs:
            continue

        all_pts = np.concatenate(contours)
        x, y, w, h = cv2.boundingRect(all_pts)

        anns.append({
            "id": start_ann_id,
            "image_id": image_id,
            "category_id": category_id,
            "segmentation": segs,
            "bbox": [int(x), int(y), int(w), int(h)],
            "area": area,
            "iscrowd": 0,
        })
        start_ann_id += 1

    return anns, start_ann_id
