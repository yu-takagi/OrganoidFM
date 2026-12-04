#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

TILE_SIZE = 512
STRIDE = 512
BG_THRESHOLD = 10.0
MIN_AREA_FRAC = 0.50
MIN_CLIP_SIZE = 4


def read_tiff_8bit(path: Path) -> np.ndarray:
    import tifffile

    img = tifffile.imread(str(path))
    img_f = img.astype(np.float32)
    p1, p99 = np.percentile(img_f, [1, 99])
    denom = max(p99 - p1, 1.0)
    return np.clip((img_f - p1) / denom * 255, 0, 255).astype(np.uint8)


def generate_tiles(
    img_8: np.ndarray,
    tile_dir: Path,
    stem: str,
    tile_size: int = TILE_SIZE,
    stride: int = STRIDE,
    bg_threshold: float = BG_THRESHOLD,
) -> list[dict]:
    h, w = img_8.shape[:2]
    tiles = []
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            th = min(tile_size, h - y)
            tw = min(tile_size, w - x)
            tile = img_8[y : y + th, x : x + tw]

            if tile.std() < bg_threshold:
                continue

            row, col = y // stride, x // stride
            fname = f"{stem}_r{row:02d}_c{col:02d}.png"
            out_path = tile_dir / fname
            Image.fromarray(tile).save(out_path)
            tiles.append({"fname": fname, "x": x, "y": y, "w": tw, "h": th})
    return tiles


def clip_annotations_to_tile(
    annotations: list[dict],
    tile_x: int,
    tile_y: int,
    tile_w: int,
    tile_h: int,
    min_area_frac: float = MIN_AREA_FRAC,
    min_clip_size: int = MIN_CLIP_SIZE,
) -> list[dict]:
    results = []
    for ann in annotations:
        bx, by, bw, bh = ann["bbox"]
        orig_area = bw * bh
        if orig_area <= 0:
            continue

        x1, y1 = bx, by
        x2, y2 = bx + bw, by + bh

        cx1 = max(x1, tile_x)
        cy1 = max(y1, tile_y)
        cx2 = min(x2, tile_x + tile_w)
        cy2 = min(y2, tile_y + tile_h)

        cw = cx2 - cx1
        ch = cy2 - cy1

        if cw < min_clip_size or ch < min_clip_size:
            continue

        clipped_area = cw * ch
        if clipped_area / orig_area < min_area_frac:
            continue

        local_x = cx1 - tile_x
        local_y = cy1 - tile_y

        results.append({
            "bbox": [float(local_x), float(local_y), float(cw), float(ch)],
            "area": float(clipped_area),
            "original_ann_id": ann["id"],
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="Build tiled multiorg COCO dataset")
    parser.add_argument("--tile-size", type=int, default=TILE_SIZE)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--bg-threshold", type=float, default=BG_THRESHOLD)
    parser.add_argument("--min-area-frac", type=float, default=MIN_AREA_FRAC)
    parser.add_argument("--min-clip-size", type=int, default=MIN_CLIP_SIZE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--out-name", type=str, default="multiorg_tiled",
        help="Output dataset name (default: multiorg_tiled)",
    )
    args = parser.parse_args()

    src_base = Path("data/processed/multiorg")
    coco_json_path = src_base / "t1_detect" / "coco.json"
    split_path = src_base / "splits" / "t1_detect.json"
    img_dir = src_base / "t1_detect" / "images"

    out_base = Path(f"data/processed/{args.out_name}")
    out_img_dir = out_base / "t1_detect" / "images"
    out_coco_path = out_base / "t1_detect" / "coco.json"
    out_split_path = out_base / "splits" / "t1_detect.json"

    with open(coco_json_path) as f:
        coco = json.load(f)
    with open(split_path) as f:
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
    logger.info(f"Tile size: {args.tile_size}, stride: {args.stride}, "
                f"output: {out_base}")

    if not args.dry_run:
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_split_path.parent.mkdir(parents=True, exist_ok=True)

    new_images = []
    new_annotations = []
    tile_splits: dict[str, list[str]] = defaultdict(list)
    tile_id = 0
    ann_id = 0
    stats = {"train_tiles": 0, "val_tiles": 0, "test_tiles": 0,
             "total_anns": 0, "clipped_anns": 0, "dropped_anns": 0}

    for img_info in coco["images"]:
        fname = img_info["file_name"]
        stem = Path(fname).stem
        orig_w, orig_h = img_info["width"], img_info["height"]
        split_name = fname_to_split.get(fname, "unknown")
        image_anns = ann_map.get(img_info["id"], [])

        if args.dry_run:
            tiles = []
            for y in range(0, orig_h, args.stride):
                for x in range(0, orig_w, args.stride):
                    th = min(args.tile_size, orig_h - y)
                    tw = min(args.tile_size, orig_w - x)
                    row, col = y // args.stride, x // args.stride
                    fname_tile = f"{stem}_r{row:02d}_c{col:02d}.png"
                    tiles.append({"fname": fname_tile, "x": x, "y": y,
                                  "w": tw, "h": th})
        else:
            tiff_path = img_dir / fname
            if not tiff_path.exists():
                logger.warning(f"TIFF not found: {tiff_path}, skipping")
                continue
            img_8 = read_tiff_8bit(tiff_path)
            tiles = generate_tiles(
                img_8, out_img_dir, stem,
                args.tile_size, args.stride, args.bg_threshold,
            )

        stats[f"{split_name}_tiles"] += len(tiles)

        for t in tiles:
            clipped = clip_annotations_to_tile(
                image_anns, t["x"], t["y"], t["w"], t["h"],
                args.min_area_frac, args.min_clip_size,
            )

            new_images.append({
                "id": tile_id,
                "file_name": t["fname"],
                "width": t["w"],
                "height": t["h"],
            })

            for ca in clipped:
                new_annotations.append({
                    "id": ann_id,
                    "image_id": tile_id,
                    "category_id": 1,
                    "bbox": ca["bbox"],
                    "area": ca["area"],
                    "iscrowd": 0,
                })
                ann_id += 1

            stats["total_anns"] += len(image_anns)
            stats["clipped_anns"] += len(clipped)

            tile_splits[split_name].append(t["fname"])
            tile_id += 1

    logger.info(f"Generated {tile_id} tiles total:")
    logger.info(f"  train: {stats['train_tiles']}, val: {stats['val_tiles']}, "
                f"test: {stats['test_tiles']}")
    logger.info(f"  Tile annotations: {ann_id}")
    logger.info(f"  Split: train={len(tile_splits['train'])}, "
                f"val={len(tile_splits['val'])}, test={len(tile_splits['test'])}")

    if args.dry_run:
        logger.info("Dry run — no files written.")
        return

    tiled_coco = {
        "images": new_images,
        "annotations": new_annotations,
        "categories": coco["categories"],
    }
    with open(out_coco_path, "w") as f:
        json.dump(tiled_coco, f)
    logger.info(f"Wrote {out_coco_path}")

    tiled_split = {
        "dataset": args.out_name,
        "task": "t1_detect",
        "group_key": "tile",
        "split_level": "file_name",
        "splits": dict(tile_splits),
    }
    with open(out_split_path, "w") as f:
        json.dump(tiled_split, f, indent=2)
    logger.info(f"Wrote {out_split_path}")


if __name__ == "__main__":
    main()
