from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from rich.console import Console

logger = logging.getLogger(__name__)
console = Console()


def dispatch_split(args):
    if args.split_command == "make":
        _make_split(args)
    else:
        console.print("[yellow]Usage: orgfm split make <dataset> --task <task>[/]")


def _make_split(args):
    dataset = args.dataset
    task = args.task
    seed = args.seed

    processed_dir = Path("data/processed") / dataset / task
    splits_dir = Path("data/processed") / dataset / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    if dataset == "afting":
        _make_experiment_split(processed_dir, task, dataset, splits_dir / f"{task}.json")
        return

    manifest_path = processed_dir / "manifest.csv"
    coco_path = processed_dir / "coco.json"

    parquet_path = processed_dir / "sequences.parquet"

    if parquet_path.exists():
        _make_split_from_parquet(
            parquet_path, task, dataset, seed, args,
            splits_dir / f"{task}.json",
        )
    elif manifest_path.exists() or coco_path.exists():
        _make_split_single(
            processed_dir, task, dataset, seed, args, splits_dir,
            split_name=f"{task}.json",
        )
    else:
        subdirs = sorted(
            d for d in processed_dir.iterdir()
            if d.is_dir() and ((d / "coco.json").exists() or (d / "manifest.csv").exists())
        )
        if not subdirs:
            console.print(f"[red]No manifest.csv or coco.json in {processed_dir}[/]")
            console.print(f"Run `orgfm data build {dataset} --task {task}` first.")
            return

        console.print(f"Found {len(subdirs)} sub-datasets: "
                      f"{[d.name for d in subdirs]}")
        for sub_dir in subdirs:
            sub_name = sub_dir.name
            console.print(f"\n[bold]--- {sub_name} ---[/]")
            _make_split_single(
                sub_dir, task, dataset, seed, args, splits_dir,
                split_name=f"{task}__{sub_name}.json",
            )


EXPERIMENT_SPLIT = {"E001": "val", "E006": "test"}


def _make_experiment_split(processed_dir, task, dataset, split_file):
    import pandas as pd

    if split_file.exists():
        console.print(f"[yellow]Split already exists: {split_file}[/]")
        console.print("Delete it first if you want to regenerate.")
        return

    df = pd.read_csv(processed_dir / "manifest.csv", dtype=str)
    part = df["experiment"].map(EXPERIMENT_SPLIT).fillna("train")
    if task == "t4_seq":
        group_key, split_level, item = "organoid_id", "organoid_id", "organoid_id"
    else:
        group_key, split_level, item = "group_id", "file_name", "path"
    names = ("train", "val", "test")
    splits = {name: sorted(df.loc[part == name, item]) for name in names}
    counts = {f"{name}_groups": len(splits[name]) for name in names}
    if task == "t4_seq":
        frames = df["n_frames"].astype(int).groupby(part).sum()
        counts.update({f"{name}_frames": int(frames.get(name, 0)) for name in names})
    split_data = {
        "dataset": dataset,
        "task": task,
        "group_key": group_key,
        "split_level": split_level,
        "seed": None,
        "source": "experiment_split (val=E001, test=E006, train=rest)",
        "splits": splits,
        "counts": counts,
    }
    with open(split_file, "w") as f:
        json.dump(split_data, f, indent=2)
    console.print(f"[green]Saved: {split_file}[/] {counts}")


def _make_split_single(processed_dir, task, dataset, seed, args, splits_dir, split_name):
    split_file = splits_dir / split_name

    if split_file.exists():
        console.print(f"[yellow]Split already exists: {split_file}[/]")
        console.print("Delete it first if you want to regenerate.")
        return

    manifest_path = processed_dir / "manifest.csv"
    coco_path = processed_dir / "coco.json"

    if manifest_path.exists():
        import pandas as pd
        df = pd.read_csv(manifest_path)
        _make_split_from_manifest(df, task, dataset, seed, args, split_file)
    elif coco_path.exists():
        _make_split_from_coco(coco_path, task, dataset, seed, args, split_file)
    else:
        console.print(f"[red]No manifest.csv or coco.json in {processed_dir}[/]")
        return

    console.print(f"[green]✓ Split saved: {split_file}[/]")


def _find_group_key(df) -> str:
    for candidate in ["organoid_id", "well_id", "experiment_id", "group_id", "image_id"]:
        if candidate in df.columns:
            return candidate
    return "group_id"


def _make_split_from_manifest(df, task, dataset, seed, args, split_file):
    group_key = _find_group_key(df)
    console.print(f"Group key: {group_key} ({df[group_key].nunique()} unique groups)")

    if "split" in df.columns:
        original_splits = set(df["split"].unique())
        console.print(f"Original splits found: {original_splits}")
        _make_split_respecting_original(df, group_key, task, dataset, seed, args, split_file)
    else:
        console.print("No split column. Creating random group-based split.")
        _make_split_random(df, group_key, task, dataset, seed, args, split_file)


def _find_path_col(df) -> str:
    for candidate in ["image_path", "path", "file_name", "filename"]:
        if candidate in df.columns:
            return candidate
    return "image_path"


def _make_split_respecting_original(df, group_key, task, dataset, seed, args, split_file):
    original_splits = set(df["split"].unique())
    path_col = _find_path_col(df)

    if "test" in original_splits:
        test_mask = df["split"] == "test"
        train_pool_mask = df["split"] == "train"
    elif "val" in original_splits:
        test_mask = df["split"] == "val"
        train_pool_mask = df["split"] == "train"
        console.print("  Using original 'val' as test set.")
    else:
        console.print(f"[yellow]Unexpected split values: {original_splits}. Falling back to random.[/]")
        _make_split_random(df, group_key, task, dataset, seed, args, split_file)
        return

    test_group_vals = set(df[test_mask][group_key].astype(str).unique())
    train_only_groups = sorted(
        set(df[train_pool_mask][group_key].astype(str).unique()) - test_group_vals
    )

    rng = np.random.RandomState(seed)
    rng.shuffle(train_only_groups)
    n_val = max(1, int(len(train_only_groups) * args.val_size))
    val_groups = set(train_only_groups[:n_val])

    test_fnames = sorted(df.loc[test_mask, path_col].tolist())
    val_fnames = sorted(df.loc[
        train_pool_mask & df[group_key].astype(str).isin(val_groups), path_col
    ].tolist())
    train_fnames = sorted(df.loc[
        train_pool_mask & ~df[group_key].astype(str).isin(val_groups), path_col
    ].tolist())

    split_data = {
        "dataset": dataset,
        "task": task,
        "group_key": group_key,
        "split_level": "file_name",
        "seed": seed,
        "source": "original_split_respected",
        "original_splits": sorted(original_splits),
        "val_groups": sorted(val_groups),
        "splits": {
            "train": train_fnames,
            "val": val_fnames,
            "test": test_fnames,
        },
        "counts": {
            "train_images": len(train_fnames),
            "val_images": len(val_fnames),
            "test_images": len(test_fnames),
        },
    }

    with open(split_file, "w") as f:
        json.dump(split_data, f, indent=2)

    console.print(f"  Train: {len(train_fnames)} images")
    console.print(f"  Val:   {len(val_fnames)} images "
                  f"(from train-only groups: {sorted(val_groups)})")
    console.print(f"  Test:  {len(test_fnames)} images "
                  f"(original {'test' if 'test' in original_splits else 'val'})")


def _make_split_random(df, group_key, task, dataset, seed, args, split_file):
    path_col = _find_path_col(df)
    groups = list(df[group_key].astype(str).unique())
    rng = np.random.RandomState(seed)
    rng.shuffle(groups)

    n = len(groups)
    n_test = int(n * args.test_size)
    n_val = int(n * args.val_size)

    test_groups = set(groups[:n_test])
    val_groups = set(groups[n_test:n_test + n_val])
    train_groups = set(groups[n_test + n_val:])

    gkey_str = df[group_key].astype(str)
    train_fnames = sorted(df.loc[gkey_str.isin(train_groups), path_col].tolist())
    val_fnames = sorted(df.loc[gkey_str.isin(val_groups), path_col].tolist())
    test_fnames = sorted(df.loc[gkey_str.isin(test_groups), path_col].tolist())

    split_data = {
        "dataset": dataset,
        "task": task,
        "group_key": group_key,
        "split_level": "file_name",
        "seed": seed,
        "source": "random_group_split",
        "splits": {
            "train": train_fnames,
            "val": val_fnames,
            "test": test_fnames,
        },
        "counts": {
            "train_groups": len(train_groups),
            "val_groups": len(val_groups),
            "test_groups": len(test_groups),
            "train_images": len(train_fnames),
            "val_images": len(val_fnames),
            "test_images": len(test_fnames),
        },
    }

    with open(split_file, "w") as f:
        json.dump(split_data, f, indent=2)

    console.print(f"  Train: {len(train_groups)} groups, {len(train_fnames)} images")
    console.print(f"  Val:   {len(val_groups)} groups, {len(val_fnames)} images")
    console.print(f"  Test:  {len(test_groups)} groups, {len(test_fnames)} images")


def _make_split_from_coco(coco_path, task, dataset, seed, args, split_file):
    with open(coco_path) as f:
        coco = json.load(f)

    images = coco["images"]

    group_key = None
    if images:
        sample = images[0]
        for candidate in ["organoid_id", "well_id", "experiment_id", "group_id", "image_name"]:
            if candidate in sample:
                group_key = candidate
                break

    if group_key is None:
        group_key = "id"

    has_split = images and "split" in images[0]

    if has_split:
        original_splits = set(img.get("split", "") for img in images)
        console.print(f"Original splits in COCO: {original_splits}")

        if "test" in original_splits:
            test_imgs = [img for img in images if img["split"] == "test"]
            train_pool = [img for img in images if img["split"] == "train"]
        elif "val" in original_splits:
            test_imgs = [img for img in images if img["split"] == "val"]
            train_pool = [img for img in images if img["split"] == "train"]
            console.print("  Using original 'val' as test set.")
        else:
            has_split = False

    if has_split:
        test_group_vals = set(
            str(img.get(group_key, img["id"])) for img in test_imgs
        )
        train_only_groups = sorted(set(
            str(img.get(group_key, img["id"])) for img in train_pool
        ) - test_group_vals)

        rng = np.random.RandomState(seed)
        rng.shuffle(train_only_groups)
        n_val = max(1, int(len(train_only_groups) * args.val_size))
        val_groups = set(train_only_groups[:n_val])

        val_fnames = sorted(img["file_name"] for img in train_pool
                            if str(img.get(group_key, img["id"])) in val_groups)
        train_fnames = sorted(img["file_name"] for img in train_pool
                              if str(img.get(group_key, img["id"])) not in val_groups)
        test_fnames = sorted(img["file_name"] for img in test_imgs)

        split_data = {
            "dataset": dataset,
            "task": task,
            "group_key": group_key,
            "split_level": "file_name",
            "seed": seed,
            "source": "original_split_respected",
            "original_splits": sorted(original_splits),
            "val_groups": sorted(val_groups),
            "splits": {
                "train": train_fnames,
                "val": val_fnames,
                "test": test_fnames,
            },
            "counts": {
                "train_images": len(train_fnames),
                "val_images": len(val_fnames),
                "test_images": len(test_fnames),
            },
        }

        console.print(f"  group_key: {group_key}")
        console.print(f"  Train: {len(train_fnames)} images")
        console.print(f"  Val:   {len(val_fnames)} images "
                      f"(from train-only groups: {sorted(val_groups)})")
        console.print(f"  Test:  {len(test_fnames)} images "
                      f"(original {'test' if 'test' in original_splits else 'val'})")
    else:
        all_fnames = [img["file_name"] for img in images]
        rng = np.random.RandomState(seed)
        rng.shuffle(all_fnames)

        n = len(all_fnames)
        n_test = int(n * args.test_size)
        n_val = int(n * args.val_size)

        split_data = {
            "dataset": dataset,
            "task": task,
            "group_key": group_key,
            "split_level": "file_name",
            "seed": seed,
            "source": "random_split",
            "splits": {
                "train": sorted(all_fnames[n_test + n_val:]),
                "val": sorted(all_fnames[n_test:n_test + n_val]),
                "test": sorted(all_fnames[:n_test]),
            },
            "counts": {
                "train_images": n - n_test - n_val,
                "val_images": n_val,
                "test_images": n_test,
            },
        }

        console.print(f"  Train: {split_data['counts']['train_images']} images")
        console.print(f"  Val:   {split_data['counts']['val_images']} images")
        console.print(f"  Test:  {split_data['counts']['test_images']} images")

    with open(split_file, "w") as f:
        json.dump(split_data, f, indent=2)


def _make_split_from_parquet(parquet_path, task, dataset, seed, args, split_file):
    import pandas as pd

    if split_file.exists():
        console.print(f"[yellow]Split already exists: {split_file}[/]")
        console.print("Delete it first if you want to regenerate.")
        return

    df = pd.read_parquet(parquet_path)
    group_key = _find_group_key(df)
    groups = sorted(df[group_key].astype(str).unique())
    console.print(f"Group key: {group_key} ({len(groups)} unique groups)")

    if "split" in df.columns:
        original_splits = set(df["split"].unique())
        console.print(f"Original splits found: {original_splits}")

        if "test" in original_splits:
            test_mask = df["split"] == "test"
            train_pool_mask = df["split"] == "train"
        elif "val" in original_splits:
            test_mask = df["split"] == "val"
            train_pool_mask = df["split"] == "train"
            console.print("  Using original 'val' as test set.")
        else:
            console.print(f"[yellow]Unexpected split values: {original_splits}. "
                          f"Falling back to random.[/]")
            test_mask = None

        if test_mask is not None:
            test_group_vals = set(df.loc[test_mask, group_key].astype(str).unique())
            train_only_groups = sorted(
                set(df.loc[train_pool_mask, group_key].astype(str).unique())
                - test_group_vals
            )
            rng = np.random.RandomState(seed)
            rng.shuffle(train_only_groups)
            n_val = max(1, int(len(train_only_groups) * args.val_size))
            val_groups = set(train_only_groups[:n_val])

            test_ids = sorted(test_group_vals)
            val_ids = sorted(val_groups)
            train_ids = sorted(set(train_only_groups) - val_groups)

            split_data = {
                "dataset": dataset,
                "task": task,
                "group_key": group_key,
                "split_level": "organoid_id",
                "seed": seed,
                "source": "original_split_respected",
                "original_splits": sorted(original_splits),
                "splits": {"train": train_ids, "val": val_ids, "test": test_ids},
                "counts": {
                    "train_groups": len(train_ids),
                    "val_groups": len(val_ids),
                    "test_groups": len(test_ids),
                    "train_frames": int(df[df[group_key].astype(str).isin(train_ids)].shape[0]),
                    "val_frames": int(df[df[group_key].astype(str).isin(val_ids)].shape[0]),
                    "test_frames": int(df[test_mask].shape[0]),
                },
            }

            with open(split_file, "w") as f:
                json.dump(split_data, f, indent=2)

            console.print(f"  Train: {split_data['counts']['train_groups']} groups, "
                          f"{split_data['counts']['train_frames']} frames")
            console.print(f"  Val:   {split_data['counts']['val_groups']} groups, "
                          f"{split_data['counts']['val_frames']} frames")
            console.print(f"  Test:  {split_data['counts']['test_groups']} groups, "
                          f"{split_data['counts']['test_frames']} frames")
            console.print(f"[green]✓ Split saved: {split_file}[/]")
            return

    console.print("No split column. Creating random group-based split.")
    rng = np.random.RandomState(seed)
    rng.shuffle(groups)

    n = len(groups)
    n_test = int(n * args.test_size)
    n_val = int(n * args.val_size)

    test_ids = sorted(groups[:n_test])
    val_ids = sorted(groups[n_test:n_test + n_val])
    train_ids = sorted(groups[n_test + n_val:])

    gkey_str = df[group_key].astype(str)
    split_data = {
        "dataset": dataset,
        "task": task,
        "group_key": group_key,
        "split_level": "organoid_id",
        "seed": seed,
        "source": "random_group_split",
        "splits": {"train": train_ids, "val": val_ids, "test": test_ids},
        "counts": {
            "train_groups": len(train_ids),
            "val_groups": len(val_ids),
            "test_groups": len(test_ids),
            "train_frames": int(gkey_str.isin(train_ids).sum()),
            "val_frames": int(gkey_str.isin(val_ids).sum()),
            "test_frames": int(gkey_str.isin(test_ids).sum()),
        },
    }

    with open(split_file, "w") as f:
        json.dump(split_data, f, indent=2)

    console.print(f"  Train: {len(train_ids)} groups, "
                  f"{split_data['counts']['train_frames']} frames")
    console.print(f"  Val:   {len(val_ids)} groups, "
                  f"{split_data['counts']['val_frames']} frames")
    console.print(f"  Test:  {len(test_ids)} groups, "
                  f"{split_data['counts']['test_frames']} frames")
    console.print(f"[green]✓ Split saved: {split_file}[/]")


