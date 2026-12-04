#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

log = logging.getLogger(__name__)


PROCESSED_DIR_DEFAULT = Path(__file__).resolve().parent.parent / "data" / "processed"
OUTPUT_DIR_DEFAULT = Path(__file__).resolve().parent.parent / "data" / "pretrain_pool" / "organoid_pretrain"

DATASET_CONFIGS: list[tuple[str, str, str, str]] = [
    ("brain1400",           "t2_sem_seg.json",         "brain1400/t2_sem_seg",          ""),
    ("cf_respiratory",      "t2_sem_seg.json",         "cf_respiratory/t2_sem_seg",     ""),
    ("opara",               "t3_class.json",           "opara/t3_class",                ""),
    ("organoid_classifier", "t3_class.json",           "organoid_classifier/t3_class",  ""),
    ("organoid_ds",         "t2_inst_seg__mouse.json", "organoid_ds/t2_inst_seg/mouse", "mouse"),
    ("organoid_ds",         "t2_inst_seg__pdac.json",  "organoid_ds/t2_inst_seg/pdac",  "pdac"),
    ("organoidnetdata",     "t2_inst_seg.json",        "organoidnetdata/t2_inst_seg",   ""),
    ("organolabeler",       "t2_sem_seg.json",         "organolabeler/t2_sem_seg",      ""),
    ("orgaquant",           "t1_detect.json",          "orgaquant/t1_detect",           ""),
    ("orgasegment",         "t2_inst_seg.json",        "orgasegment/t2_inst_seg",       ""),
    ("tellu",               "t3_class.json",           "tellu/t3_class",                ""),
    ("multiorg_tiled",       "t1_detect.json",          "multiorg_tiled/t1_detect",       ""),
    ("afting",              "t4_seq.json",             "afting",                        ""),
]

DATASET_META: dict[str, dict[str, str]] = {
    "brain1400":            {"organ": "brain",           "species": "human",       "modality": "brightfield"},
    "cf_respiratory":       {"organ": "lung",            "species": "human",       "modality": "brightfield"},
    "multiorg_tiled":        {"organ": "mixed",           "species": "human",       "modality": "brightfield"},
    "organoid_ds__mouse":   {"organ": "intestine",       "species": "mouse",       "modality": "brightfield"},
    "organoid_ds__pdac":    {"organ": "pancreas",        "species": "human",       "modality": "brightfield"},
    "organoidnetdata":      {"organ": "pancreas",        "species": "human+mouse", "modality": "phase_contrast"},
    "organolabeler":        {"organ": "brain+intestine", "species": "human",       "modality": "brightfield+confocal"},
    "orgaquant":            {"organ": "intestine",       "species": "human",       "modality": "brightfield"},
    "orgasegment":          {"organ": "intestine",       "species": "human",       "modality": "brightfield"},
    "afting":               {"organ": "retina",          "species": "human",       "modality": "brightfield"},
}

METADATA_COLUMNS = [
    "sample_id", "canonical_key", "dataset", "subset", "task", "split", "source_type",
    "resolved_path", "h5_path", "frame_idx", "organoid_id", "loop_idx",
    "source_path", "tile_x", "tile_y", "tile_w", "tile_h",
    "organ", "species", "modality", "is_valid", "invalid_reason",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Organoid-FM pretrain dataset")
    p.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR_DEFAULT)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    p.add_argument("--dry-run", action="store_true", help="Show summary without writing files")
    p.add_argument("--resume", action="store_true", help="Skip already-done tiles/extracts")
    p.add_argument("--extract-hdf5", action="store_true",
                   help="Extract afting HDF5 frames to PNG (default: reference in-place)")
    p.add_argument("--multiorg-tile-size", type=int, default=1024)
    p.add_argument("--multiorg-stride", type=int, default=1024)
    p.add_argument("--multiorg-bg-threshold", type=float, default=10.0)
    p.add_argument("--include-test", action="store_true",
                   help="Include test split in outputs (default: exclude)")
    p.add_argument("--multiorg-dataset", type=str, default="multiorg_tiled",
                   help="Which multiorg dataset to use (default: multiorg_tiled)")
    return p.parse_args()


def _resolve_path(task_dir: Path, entry: str) -> Path:
    if "/" in entry:
        return (task_dir / entry).resolve()
    return (task_dir / "images" / entry).resolve()


def collect_all_splits(processed_dir: Path) -> list[dict]:
    records: list[dict] = []

    for dataset_key, split_filename, task_rel, subset in DATASET_CONFIGS:
        dataset_base = task_rel.split("/")[0]
        split_path = processed_dir / dataset_base / "splits" / split_filename

        if not split_path.exists():
            log.warning("Split file not found: %s", split_path)
            continue

        split_data = json.loads(split_path.read_text())
        task_dir = processed_dir / task_rel
        task_name = split_filename.replace(".json", "")

        if dataset_key == "afting":
            records.append({"_marker": "afting", "_afting_split_data": split_data})
            continue

        for split_name in ("train", "val", "test"):
            entries = split_data.get("splits", {}).get(split_name, [])
            for entry in entries:
                resolved = _resolve_path(task_dir, entry)
                source_type = "_multiorg_raw" if dataset_key == "multiorg" else "disk_image"
                records.append({
                    "dataset": dataset_key,
                    "subset": subset,
                    "task": task_name,
                    "split": split_name,
                    "source_type": source_type,
                    "resolved_path": str(resolved),
                    "h5_path": "", "frame_idx": "", "organoid_id": "", "loop_idx": "",
                    "source_path": "", "tile_x": "", "tile_y": "", "tile_w": "", "tile_h": "",
                })

    return records


def _estimate_tiles(src_path: Path, tile_size: int, stride: int) -> list[dict]:
    import tifffile
    with tifffile.TiffFile(str(src_path)) as tif:
        page = tif.pages[0]
        h, w = page.shape[:2]
    tiles = []
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            tw = min(tile_size, w - x)
            th = min(tile_size, h - y)
            row, col = y // stride, x // stride
            tiles.append({"path": f"(dry-run)", "x": x, "y": y, "w": tw, "h": th,
                          "row": row, "col": col})
    return tiles


def _generate_tiles(src_path: Path, tile_dir: Path, stem: str,
                    tile_size: int, stride: int, bg_threshold: float) -> list[dict]:
    import tifffile
    img = tifffile.imread(str(src_path))

    img_f = img.astype(np.float32)
    p1, p99 = np.percentile(img_f, [1, 99])
    denom = max(p99 - p1, 1.0)
    img_8 = np.clip((img_f - p1) / denom * 255, 0, 255).astype(np.uint8)

    h, w = img_8.shape[:2]
    tiles = []
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            th = min(tile_size, h - y)
            tw = min(tile_size, w - x)
            tile = img_8[y:y + th, x:x + tw]

            if tile.std() < bg_threshold:
                continue

            row, col = y // stride, x // stride
            fname = f"{stem}_r{row:02d}_c{col:02d}.png"
            out_path = tile_dir / fname
            Image.fromarray(tile).save(out_path)
            tiles.append({"path": str(out_path), "x": x, "y": y, "w": tw, "h": th})
    return tiles


def _scan_existing_tiles(tile_dir: Path, stem: str) -> list[dict]:
    tiles = []
    for p in sorted(tile_dir.glob(f"{stem}_r*_c*.png")):
        parts = p.stem.replace(stem + "_", "").split("_")
        row = int(parts[0][1:])
        col = int(parts[1][1:])
        img = Image.open(p)
        tw, th = img.size
        tiles.append({
            "path": str(p), "x": col * 1024, "y": row * 1024, "w": tw, "h": th,
        })
    return tiles


def process_multiorg_tiles(records: list[dict], args: argparse.Namespace) -> list[dict]:
    multiorg_recs = [r for r in records if r.get("source_type") == "_multiorg_raw"]
    other_recs = [r for r in records if r.get("source_type") != "_multiorg_raw"]

    if not multiorg_recs:
        return other_recs

    tile_dir = args.output_dir / "tiles" / "multiorg"
    done_dir = tile_dir / ".done"

    if not args.dry_run:
        tile_dir.mkdir(parents=True, exist_ok=True)
        done_dir.mkdir(exist_ok=True)

    tile_recs: list[dict] = []
    skipped_bg = 0
    total_tiles = 0

    for rec in multiorg_recs:
        src_path = Path(rec["resolved_path"])
        stem = src_path.stem

        if rec["split"] == "test" and not args.include_test:
            tile_recs.append({
                **rec,
                "source_type": "tiled",
                "resolved_path": "",
                "source_path": str(src_path),
            })
            continue

        done_marker = done_dir / f"{stem}.done"
        if args.resume and done_marker.exists():
            tiles = _scan_existing_tiles(tile_dir, stem)
        elif args.dry_run:
            tiles = _estimate_tiles(src_path, args.multiorg_tile_size, args.multiorg_stride)
        else:
            tiles = _generate_tiles(
                src_path, tile_dir, stem,
                args.multiorg_tile_size, args.multiorg_stride, args.multiorg_bg_threshold,
            )
            done_marker.touch()

        total_tiles += len(tiles)
        for t in tiles:
            tile_recs.append({
                "dataset": "multiorg", "subset": "", "task": "t1_detect",
                "split": rec["split"], "source_type": "tiled",
                "resolved_path": str(t["path"]),
                "h5_path": "", "frame_idx": "", "organoid_id": "", "loop_idx": "",
                "source_path": str(src_path),
                "tile_x": t["x"], "tile_y": t["y"], "tile_w": t["w"], "tile_h": t["h"],
            })

    log.info("MultiOrg: %d source images → %d tiles", len(multiorg_recs), total_tiles)
    return other_recs + tile_recs


def process_afting_frames(records: list[dict], args: argparse.Namespace) -> list[dict]:
    afting_markers = [r for r in records if r.get("_marker") == "afting"]
    other_recs = [r for r in records if r.get("_marker") != "afting"]

    if not afting_markers:
        return other_recs

    split_data = afting_markers[0]["_afting_split_data"]

    org_split: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for org_id in split_data.get("splits", {}).get(split_name, []):
            org_split[org_id] = split_name

    processed_dir = args.processed_dir
    seq_df = pd.read_parquet(processed_dir / "afting" / "t4_seq" / "sequences.parquet")
    h5_path = str((processed_dir / "afting" / "t4_seq" / "frames.h5").resolve())

    extract_dir = args.output_dir / "afting_frames" if args.extract_hdf5 else None
    if args.extract_hdf5 and not args.dry_run and extract_dir is not None:
        extract_dir.mkdir(parents=True, exist_ok=True)

    h5_handle = None
    if args.extract_hdf5 and not args.dry_run:
        import h5py
        h5_handle = h5py.File(h5_path, "r")

    frame_recs: list[dict] = []
    skipped = 0

    for _, row in seq_df.iterrows():
        org_id = row["organoid_id"]
        split_name = org_split.get(org_id)
        if split_name is None:
            skipped += 1
            continue

        frame_idx = int(row["global_array_index"])
        loop_idx_val = int(row["loop_idx"])

        if args.extract_hdf5:
            source_type = "hdf5_extracted"
            if split_name == "test" and not args.include_test:
                resolved = ""
            else:
                assert extract_dir is not None
                png_name = f"{org_id}_{loop_idx_val:04d}.png"
                png_path = extract_dir / png_name
                if not args.dry_run and not (args.resume and png_path.exists()):
                    assert h5_handle is not None
                    arr = h5_handle["images"][frame_idx].squeeze(0)
                    Image.fromarray(arr, mode="L").save(png_path)
                resolved = str(png_path)
        else:
            source_type = "hdf5"
            resolved = ""

        frame_recs.append({
            "dataset": "afting", "subset": "", "task": "t4_seq",
            "split": split_name, "source_type": source_type,
            "resolved_path": resolved,
            "h5_path": h5_path if source_type == "hdf5" else "",
            "frame_idx": frame_idx if source_type == "hdf5" else "",
            "organoid_id": org_id, "loop_idx": loop_idx_val,
            "source_path": "", "tile_x": "", "tile_y": "", "tile_w": "", "tile_h": "",
        })

    if h5_handle is not None:
        h5_handle.close()

    if skipped:
        log.warning("Afting: %d rows skipped (organoid_id not in split JSON)", skipped)
    log.info("Afting: %d frames registered", len(frame_recs))
    return other_recs + frame_recs


def _make_canonical_key(rec: dict) -> str:
    st = rec["source_type"]
    if st == "hdf5":
        return f"h5::{rec['h5_path']}::{rec['frame_idx']}"
    elif st == "tiled":
        return f"tile::{rec['source_path']}::x{rec['tile_x']}y{rec['tile_y']}"
    else:
        return f"file::{rec['resolved_path']}"


def resolve_split_conflicts(records: list[dict]) -> tuple[list[dict], pd.DataFrame]:
    for rec in records:
        rec["canonical_key"] = _make_canonical_key(rec)

    key_splits: dict[str, set[str]] = defaultdict(set)
    key_indices: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        ck = rec["canonical_key"]
        key_splits[ck].add(rec["split"])
        key_indices[ck].append(i)

    conflict_rows: list[dict] = []
    for ck, splits in key_splits.items():
        if len(splits) <= 1:
            continue
        final_split = "test" if "test" in splits else sorted(splits)[0]
        for idx in key_indices[ck]:
            original = records[idx]["split"]
            if original != final_split:
                conflict_rows.append({
                    "canonical_key": ck,
                    "sample_dataset": records[idx]["dataset"],
                    "sample_task": records[idx]["task"],
                    "original_split": original,
                    "resolved_split": final_split,
                })
                records[idx]["split"] = final_split

    conflict_df = pd.DataFrame(
        conflict_rows,
        columns=["canonical_key", "sample_dataset", "sample_task", "original_split", "resolved_split"],
    )
    return records, conflict_df


def assign_sample_ids(records: list[dict]) -> list[dict]:
    counter: Counter[str] = Counter()
    for rec in records:
        dk = rec["dataset"]
        if rec["subset"]:
            dk = f"{dk}__{rec['subset']}"
        counter[dk] += 1
        rec["sample_id"] = f"{dk}__{counter[dk]:06d}"
    return records


def attach_metadata(records: list[dict], processed_dir: Path) -> list[dict]:
    manifest_datasets = {
        "opara": ("t3_class/manifest.csv", "opara/t3_class"),
        "organoid_classifier": ("t3_class/manifest.csv", "organoid_classifier/t3_class"),
        "tellu": ("t3_class/manifest.csv", "tellu/t3_class"),
    }
    path_meta: dict[str, dict[str, str]] = {}
    for ds, (mrel, task_rel) in manifest_datasets.items():
        mpath = processed_dir / ds / mrel
        if not mpath.exists():
            log.warning("Manifest not found: %s", mpath)
            continue
        mdf = pd.read_csv(mpath)
        task_dir = processed_dir / task_rel
        for _, row in mdf.iterrows():
            rp = str(_resolve_path(task_dir, row["path"]))
            path_meta[rp] = {
                "organ": str(row.get("organ", "")),
                "species": str(row.get("species", "")),
                "modality": str(row.get("modality", "")),
            }

    for rec in records:
        ds = rec["dataset"]
        dk = f"{ds}__{rec['subset']}" if rec["subset"] else ds

        if rec["resolved_path"] and rec["resolved_path"] in path_meta:
            meta = path_meta[rec["resolved_path"]]
        else:
            meta = DATASET_META.get(dk, {"organ": "", "species": "", "modality": ""})

        rec["organ"] = meta.get("organ", "")
        rec["species"] = meta.get("species", "")
        rec["modality"] = meta.get("modality", "")

    return records


def detect_duplicates(records: list[dict]) -> pd.DataFrame:
    ck_counts = Counter(r["canonical_key"] for r in records)
    dupes = []
    for ck, c in ck_counts.items():
        if c > 1:
            datasets = ",".join(sorted(set(r["dataset"] for r in records if r["canonical_key"] == ck)))
            dupes.append({"canonical_key": ck, "count": c, "datasets": datasets})
    return pd.DataFrame(dupes, columns=["canonical_key", "count", "datasets"])


def write_outputs(records: list[dict], conflict_df: pd.DataFrame,
                  dedup_df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records)
    for c in METADATA_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    df = df[METADATA_COLUMNS]
    df.to_csv(output_dir / "metadata.csv", index=False)

    pretrain_ids = df[df["split"].isin(["train", "val"])]["sample_id"]
    (output_dir / "pretrain.txt").write_text("\n".join(pretrain_ids) + "\n")

    excluded_ids = df[df["split"] == "test"]["sample_id"]
    (output_dir / "excluded.txt").write_text("\n".join(excluded_ids) + "\n")

    conflict_df.to_csv(output_dir / "split_conflict_report.csv", index=False)
    dedup_df.to_csv(output_dir / "dedup_report.csv", index=False)

    _write_build_summary(df, conflict_df, dedup_df, output_dir)
    log.info("Outputs written to %s", output_dir)


def _write_build_summary(df: pd.DataFrame, conflict_df: pd.DataFrame,
                         dedup_df: pd.DataFrame, output_dir: Path) -> None:
    lines = ["# Build Summary\n"]
    lines.append(f"Total samples: {len(df)}")
    lines.append(f"Pretrain (train+val): {len(df[df['split'].isin(['train', 'val'])])}")
    lines.append(f"Excluded (test): {len(df[df['split'] == 'test'])}")
    lines.append(f"\nSplit conflicts resolved: {len(conflict_df)}")
    lines.append(f"Duplicate canonical_keys: {len(dedup_df)}")

    lines.append("\n## Per-dataset breakdown\n")
    lines.append("| dataset | train | val | test | total | source_type |")
    lines.append("|---|---|---|---|---|---|")
    for ds in sorted(df["dataset"].unique()):
        sub = df[df["dataset"] == ds]
        tr = len(sub[sub["split"] == "train"])
        va = len(sub[sub["split"] == "val"])
        te = len(sub[sub["split"] == "test"])
        st = ",".join(sorted(sub["source_type"].unique()))
        lines.append(f"| {ds} | {tr} | {va} | {te} | {tr+va+te} | {st} |")

    lines.append("\n## Per-dataset metadata\n")
    lines.append("| dataset | organ | species | modality |")
    lines.append("|---|---|---|---|")
    for ds in sorted(df["dataset"].unique()):
        sub = df[df["dataset"] == ds]
        organs = ",".join(sorted(sub["organ"].dropna().unique()))
        species = ",".join(sorted(sub["species"].dropna().unique()))
        modals = ",".join(sorted(sub["modality"].dropna().unique()))
        lines.append(f"| {ds} | {organs} | {species} | {modals} |")

    (output_dir / "build_summary.md").write_text("\n".join(lines) + "\n")


def print_dry_run_summary(records: list[dict], conflict_df: pd.DataFrame,
                          dedup_df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("[DRY RUN] Dataset Summary")
    print("=" * 60)

    ds_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for rec in records:
        ds = rec["dataset"]
        if rec["subset"]:
            ds = f"{ds}__{rec['subset']}"
        ds_counts[ds][rec["split"]] += 1

    for ds in sorted(ds_counts):
        c = ds_counts[ds]
        print(f"  {ds:30s}  train={c.get('train',0):>6d}  val={c.get('val',0):>5d}  test={c.get('test',0):>5d}")

    st_counts: Counter[str] = Counter()
    for rec in records:
        st_counts[rec["source_type"]] += 1
    print(f"\nSource types: {dict(st_counts)}")

    pretrain = sum(1 for r in records if r["split"] in ("train", "val"))
    excluded = sum(1 for r in records if r["split"] == "test")
    print(f"\nPretrain (train+val): {pretrain:>8d}")
    print(f"Excluded (test):      {excluded:>8d}")
    print(f"Total:                {len(records):>8d}")

    print(f"\nSplit conflicts resolved: {len(conflict_df)}")
    print(f"Duplicate canonical_keys: {len(dedup_df)}")
    print("=" * 60)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    log.info("Processed dir: %s", args.processed_dir.resolve())
    log.info("Output dir:    %s", args.output_dir.resolve())
    if args.dry_run:
        log.info("Mode: DRY RUN")

    multiorg_ds = args.multiorg_dataset
    if multiorg_ds != "multiorg_tiled":
        global DATASET_CONFIGS
        DATASET_CONFIGS = [
            (multiorg_ds, split_fn, f"{multiorg_ds}/{task_rel.split('/', 1)[1]}", subset)
            if ds_key == "multiorg_tiled"
            else (ds_key, split_fn, task_rel, subset)
            for ds_key, split_fn, task_rel, subset in DATASET_CONFIGS
        ]
        DATASET_META[multiorg_ds] = DATASET_META["multiorg_tiled"]
        log.info("Using multiorg dataset: %s", multiorg_ds)

    log.info("Step 1: Collecting splits...")
    raw_records = collect_all_splits(args.processed_dir)
    n_normal = sum(1 for r in raw_records if r.get("source_type") == "disk_image")
    n_multiorg = sum(1 for r in raw_records if r.get("source_type") == "_multiorg_raw")
    n_afting = sum(1 for r in raw_records if r.get("_marker") == "afting")
    log.info("  Collected: %d disk_image, %d multiorg_raw, %d afting placeholder",
             n_normal, n_multiorg, n_afting)

    log.info("Step 2: Processing multiorg tiles...")
    raw_records = process_multiorg_tiles(raw_records, args)

    log.info("Step 3: Expanding afting HDF5 frames...")
    raw_records = process_afting_frames(raw_records, args)

    log.info("Step 4: Resolving split conflicts...")
    records, conflict_df = resolve_split_conflicts(raw_records)
    log.info("  Conflicts resolved: %d", len(conflict_df))

    log.info("Step 5: Assigning IDs and metadata...")
    records = assign_sample_ids(records)
    records = attach_metadata(records, args.processed_dir)

    log.info("Step 6: Detecting duplicates...")
    dedup_df = detect_duplicates(records)
    log.info("  Duplicate groups: %d", len(dedup_df))

    if args.dry_run:
        print_dry_run_summary(records, conflict_df, dedup_df)
        return

    log.info("Step 7: Writing outputs...")
    write_outputs(records, conflict_df, dedup_df, args.output_dir)
    log.info("Done!")


if __name__ == "__main__":
    main()
