from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def split_coco_by_field(coco_path: Path, field: str = "split") -> dict[str, Path]:
    with open(coco_path) as f:
        coco = json.load(f)

    split_map = {}
    images_by_split = defaultdict(list)
    for img in coco["images"]:
        s = img.get(field, "train")
        split_map[img["id"]] = s
        images_by_split[s].append(img)

    anns_by_split = defaultdict(list)
    for ann in coco["annotations"]:
        s = split_map.get(ann["image_id"], "train")
        anns_by_split[s].append(ann)

    out_dir = coco_path.parent
    output_paths = {}

    for split_name, images in images_by_split.items():
        split_coco = {
            "images": images,
            "annotations": anns_by_split[split_name],
            "categories": coco["categories"],
        }
        out_path = out_dir / f"coco_{split_name}.json"
        with open(out_path, "w") as f:
            json.dump(split_coco, f, indent=2)

        output_paths[split_name] = out_path
        print(f"  {split_name}: {len(images)} images, {len(anns_by_split[split_name])} annotations → {out_path}")

    return output_paths


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m orgfm.utils.split_coco <coco.json>")
        sys.exit(1)

    coco_path = Path(sys.argv[1])
    if not coco_path.exists():
        print(f"File not found: {coco_path}")
        sys.exit(1)

    print(f"Splitting {coco_path}...")
    split_coco_by_field(coco_path)
    print("Done.")


if __name__ == "__main__":
    main()
