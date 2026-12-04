from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)


def generic_inspect(raw_dir: Path, dataset_name: str) -> dict:
    if not raw_dir.exists():
        return {"error": f"Directory not found: {raw_dir}"}

    ext_counts = Counter()
    all_files = []
    for f in raw_dir.rglob("*"):
        if f.is_file():
            ext_counts[f.suffix.lower()] += 1
            all_files.append(f)

    image_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    images = [f for f in all_files if f.suffix.lower() in image_exts]

    image_samples = []
    for img_path in images[:5]:
        try:
            from PIL import Image
            img = Image.open(img_path)
            image_samples.append({
                "path": str(img_path.relative_to(raw_dir)),
                "size": img.size,
                "mode": img.mode,
            })
        except Exception as e:
            image_samples.append({"path": str(img_path.name), "error": str(e)})

    top_dirs = sorted(set(
        f.relative_to(raw_dir).parts[0]
        for f in all_files
        if len(f.relative_to(raw_dir).parts) > 0
    ))

    second_level = {}
    for d in top_dirs[:20]:
        sub = sorted(set(
            f.relative_to(raw_dir).parts[1]
            for f in all_files
            if len(f.relative_to(raw_dir).parts) > 1
            and f.relative_to(raw_dir).parts[0] == d
        ))
        if sub:
            second_level[d] = sub[:20]

    json_files = list(raw_dir.rglob("*.json"))
    csv_files = list(raw_dir.rglob("*.csv"))
    xml_files = list(raw_dir.rglob("*.xml"))
    txt_files = list(raw_dir.rglob("*.txt"))
    parquet_files = list(raw_dir.rglob("*.parquet"))

    annotation_info = {}

    for jf in json_files[:3]:
        try:
            with open(jf) as f:
                data = json.load(f)
            key = str(jf.relative_to(raw_dir))
            if isinstance(data, dict):
                annotation_info[key] = {
                    "type": "json_dict",
                    "keys": list(data.keys())[:20],
                    "sizes": {
                        k: len(v) if isinstance(v, (list, dict)) else type(v).__name__
                        for k, v in list(data.items())[:10]
                    },
                }
            elif isinstance(data, list):
                annotation_info[key] = {
                    "type": "json_list",
                    "length": len(data),
                    "sample_keys": list(data[0].keys()) if data and isinstance(data[0], dict) else None,
                }
        except Exception:
            pass

    for cf in csv_files[:3]:
        try:
            import pandas as pd
            df_head = pd.read_csv(cf, nrows=3)
            n_rows = sum(1 for _ in open(cf)) - 1
            annotation_info[str(cf.relative_to(raw_dir))] = {
                "type": "csv",
                "columns": list(df_head.columns),
                "n_rows": n_rows,
                "sample": df_head.head(2).to_dict(orient="records"),
            }
        except Exception:
            pass

    for pf in parquet_files[:3]:
        try:
            import pandas as pd
            df = pd.read_parquet(pf)
            annotation_info[str(pf.relative_to(raw_dir))] = {
                "type": "parquet",
                "columns": list(df.columns),
                "n_rows": len(df),
            }
        except Exception:
            pass

    return {
        "dataset": dataset_name,
        "raw_dir": str(raw_dir),
        "total_files": len(all_files),
        "extension_counts": dict(ext_counts),
        "image_count": len(images),
        "image_samples": image_samples,
        "top_level_dirs": top_dirs[:20],
        "second_level_dirs": second_level,
        "annotation_files": {
            "json": len(json_files),
            "csv": len(csv_files),
            "xml": len(xml_files),
            "txt": len(txt_files),
            "parquet": len(parquet_files),
        },
        "annotation_info": annotation_info,
        "notes": "Implement build() based on the inspect results.",
    }
