#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_util

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

TILE_SIZE = 800
STRIDE = 800
MIN_AREA_FRAC = 0.50
MIN_CLIP_SIZE = 4


def clip_annotation_to_tile(
    ann: dict,
    tile_x: int,
    tile_y: int,
    tile_w: int,
    tile_h: int,
    orig_w: int,
    orig_h: int,
    min_area_frac: float = MIN_AREA_FRAC,
    min_clip_size: int = MIN_CLIP_SIZE,
) -> dict | None:
    bx, by, bw, bh = ann["bbox"]
    orig_area = bw * bh
    if orig_area <= 0:
        return None

    x1 = max(bx, tile_x)
    y1 = max(by, tile_y)
    x2 = min(bx + bw, tile_x + tile_w)
    y2 = min(by + bh, tile_y + tile_h)

    cw = x2 - x1
    ch = y2 - y1

    if cw < min_clip_size or ch < min_clip_size:
        return None

    if (cw * ch) / orig_area < min_area_frac:
        return None

    local_x = x1 - tile_x
    local_y = y1 - tile_y

    seg = ann.get("segmentation", [])
    if isinstance(seg, list) and seg:
        rles = mask_util.frPyObjects(seg, orig_h, orig_w)
        full_mask = mask_util.decode(mask_util.merge(rles))
        tile_mask = full_mask[tile_y:tile_y + tile_h, tile_x:tile_x + tile_w]

        mask_area = int(tile_mask.sum())
        if mask_area < min_clip_size * min_clip_size:
            return None

        contours, _ = cv2.findContours(
            tile_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        new_seg = []
        for cnt in contours:
            if len(cnt) >= 3:
                poly = cnt.flatten().tolist()
                if len(poly) >= 6:
                    new_seg.append(poly)

        if not new_seg:
            return None

        new_area = mask_area
    else:
        new_seg = []
        new_area = float(cw * ch)

    return {
        "bbox": [float(local_x), float(local_y), float(cw), float(ch)],
        "area": float(new_area),
        "segmentation": new_seg,
        "category_id": ann["category_id"],
        "iscrowd": ann.get("iscrowd", 0),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Build tiled organoidnetdata for T2 instance segmentation",
    )
    parser.add_argument("--tile-size", type=int, default=TILE_SIZE)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--min-area-frac", type=float, default=MIN_AREA_FRAC)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out-name", type=str, default="organoidnetdata_tiled")
    args = parser.parse_args()

    src_base = Path("data/processed/organoidnetdata")
    src_task = src_base / "t2_inst_seg"
    src_split = src_base / "splits" / "t2_inst_seg.json"

    out_base = Path(f"data/processed/{args.out_name}")
    out_task = out_base / "t2_inst_seg"
    out_img_dir = out_task / "images"
    out_split_dir = out_base / "splits"

    with open(src_task / "coco.json") as f:
        coco = json.load(f)
    with open(src_split) as f:
        split_data = json.load(f)

    fname_to_split: dict[str, str] = {}
    for split_name, fnames in split_data["splits"].items():
        for fn in fnames:
            fname_to_split[fn] = split_name

    ann_map: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        ann_map[ann["image_id"]].append(ann)

    logger.info(
        f"Source: {len(coco['images'])} images, "
        f"{len(coco['annotations'])} annotations"
    )

    small_images = []
    large_images = []
    for img in coco["images"]:
        split = fname_to_split.get(img["file_name"], img.get("split", ""))
        if img["width"] > args.tile_size or img["height"] > args.tile_size:
            large_images.append((img, split))
        else:
            small_images.append((img, split))

    logger.info(
        f"Keep as-is: {len(small_images)} images, "
        f"Tile: {len(large_images)} images (tile_size={args.tile_size})"
    )

    if not args.dry_run:
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_split_dir.mkdir(parents=True, exist_ok=True)

    new_images = []
    new_annotations = []
    new_splits: dict[str, list[str]] = defaultdict(list)
    next_img_id = 0
    next_ann_id = 0

    for img_info, split in small_images:
        src_img = (src_task / img_info["file_name"]).resolve()

        new_img = {
            "id": next_img_id,
            "file_name": img_info["file_name"],
            "width": img_info["width"],
            "height": img_info["height"],
        }
        new_images.append(new_img)
        new_splits[split].append(img_info["file_name"])

        for ann in ann_map.get(img_info["id"], []):
            new_annotations.append({
                "id": next_ann_id,
                "image_id": next_img_id,
                "category_id": ann["category_id"],
                "bbox": ann["bbox"],
                "area": ann["area"],
                "segmentation": ann["segmentation"],
                "iscrowd": ann.get("iscrowd", 0),
            })
            next_ann_id += 1

        if not args.dry_run:
            dst = out_img_dir / Path(img_info["file_name"]).name
            if not dst.exists():
                dst.symlink_to(src_img)

        next_img_id += 1

    tile_stats = {"tiles": 0, "anns_in": 0, "anns_out": 0}

    for img_info, split in large_images:
        orig_w, orig_h = img_info["width"], img_info["height"]
        image_anns = ann_map.get(img_info["id"], [])
        stem = Path(img_info["file_name"]).stem

        tile_stats["anns_in"] += len(image_anns)

        for row_idx, y in enumerate(range(0, orig_h, args.stride)):
            for col_idx, x in enumerate(range(0, orig_w, args.stride)):
                tw = min(args.tile_size, orig_w - x)
                th = min(args.tile_size, orig_h - y)

                if tw < args.tile_size // 2 or th < args.tile_size // 2:
                    continue

                tile_fname = f"images/{stem}_r{row_idx:02d}_c{col_idx:02d}.png"

                clipped_anns = []
                for ann in image_anns:
                    clipped = clip_annotation_to_tile(
                        ann, x, y, tw, th, orig_w, orig_h,
                        args.min_area_frac,
                    )
                    if clipped is not None:
                        clipped_anns.append(clipped)

                new_img = {
                    "id": next_img_id,
                    "file_name": tile_fname,
                    "width": tw,
                    "height": th,
                }
                new_images.append(new_img)
                new_splits[split].append(tile_fname)

                for ca in clipped_anns:
                    new_annotations.append({
                        "id": next_ann_id,
                        "image_id": next_img_id,
                        **ca,
                    })
                    next_ann_id += 1

                tile_stats["anns_out"] += len(clipped_anns)
                tile_stats["tiles"] += 1

                if not args.dry_run:
                    src_path = src_task / img_info["file_name"]
                    img = Image.open(src_path)
                    tile_img = img.crop((x, y, x + tw, y + th))
                    out_path = out_img_dir / Path(tile_fname).name
                    tile_img.save(out_path)

                next_img_id += 1

    logger.info(f"Result: {len(new_images)} images, {len(new_annotations)} annotations")
    logger.info(
        f"Tiling: {tile_stats['tiles']} tiles from {len(large_images)} images, "
        f"{tile_stats['anns_in']} → {tile_stats['anns_out']} annotations"
    )
    for s in ("train", "val", "test"):
        logger.info(f"  {s}: {len(new_splits[s])} images")

    if args.dry_run:
        logger.info("Dry run — no files written.")
        return

    full_coco = {
        "images": new_images,
        "annotations": new_annotations,
        "categories": coco["categories"],
    }
    with open(out_task / "coco.json", "w") as f:
        json.dump(full_coco, f)
    logger.info(f"Wrote {out_task / 'coco.json'}")

    for split_name in ("train", "val", "test"):
        split_fnames = set(new_splits[split_name])
        split_img_ids = {
            img["id"] for img in new_images if img["file_name"] in split_fnames
        }
        split_coco = {
            "images": [img for img in new_images if img["id"] in split_img_ids],
            "annotations": [
                ann for ann in new_annotations if ann["image_id"] in split_img_ids
            ],
            "categories": coco["categories"],
        }
        out_path = out_task / f"coco_{split_name}.json"
        with open(out_path, "w") as f:
            json.dump(split_coco, f)
        logger.info(f"Wrote {out_path} ({len(split_coco['images'])} images)")

    new_split_data = {
        "dataset": args.out_name,
        "task": "t2_inst_seg",
        "group_key": "id",
        "split_level": "file_name",
        "seed": 0,
        "source": f"tiled_from_organoidnetdata (tile={args.tile_size})",
        "splits": dict(new_splits),
    }
    split_out = out_split_dir / "t2_inst_seg.json"
    with open(split_out, "w") as f:
        json.dump(new_split_data, f, indent=2)
    logger.info(f"Wrote {split_out}")


if __name__ == "__main__":
    main()
