from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console

logger = logging.getLogger(__name__)
console = Console()


def load_t3_split(
    dataset: str,
    seed: int = 0,
    label_pct: int = 100,
    split_file: str | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if split_file is not None:
        split_path = Path("data/processed") / dataset / "splits" / split_file
    else:
        split_path = Path("data/processed") / dataset / "splits" / "t3_class.json"
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split not found: {split_path}\n"
            f"Run: orgfm split make {dataset} --task t3_class"
        )

    with open(split_path) as f:
        split_data = json.load(f)

    manifest_path = Path("data/processed") / dataset / "t3_class" / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    group_key = split_data["group_key"]
    split_level = split_data.get("split_level", "group")

    if split_level == "image":
        train_mask = df.index.isin(split_data["splits"]["train"])
        val_mask = df.index.isin(split_data["splits"]["val"])
        test_mask = df.index.isin(split_data["splits"]["test"])
    elif split_level == "file_name":
        train_files = set(split_data["splits"]["train"])
        val_files = set(split_data["splits"]["val"])
        test_files = set(split_data["splits"]["test"])
        train_mask = df["path"].isin(train_files)
        val_mask = df["path"].isin(val_files)
        test_mask = df["path"].isin(test_files)
    else:
        train_groups = set(split_data["splits"]["train"])
        val_groups = set(split_data["splits"]["val"])
        test_groups = set(split_data["splits"]["test"])

        df["_split"] = df[group_key].astype(str).map(
            lambda g: "train" if g in train_groups
            else ("val" if g in val_groups
                  else ("test" if g in test_groups else None))
        )

        train_mask = df["_split"] == "train"
        val_mask = df["_split"] == "val"
        test_mask = df["_split"] == "test"

    if label_pct < 100:
        subset_path = (Path("data/processed") / dataset / "splits" /
                       f"subset__t3_class__train__p{label_pct:02d}__seed{seed}.json")
        if subset_path.exists():
            with open(subset_path) as f:
                subset_data = json.load(f)
            selected_idx = set(subset_data["selected_indices"])
            full_train_count = train_mask.sum()
            train_mask = train_mask & df.index.isin(selected_idx)
            console.print(f"Label subset: {train_mask.sum()} / {full_train_count} "
                          f"({label_pct}%)")
        else:
            console.print(f"[yellow]Subset file not found: {subset_path}. Using full train set.[/]")

    labels = df["label"].values

    return df, labels, train_mask.values, val_mask.values, test_mask.values
