from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from augmentation import OrgAugmentationLight


class OrganoidLightDataset(Dataset):
    def __init__(
        self,
        root: str,
        crop_size: int = 224,
        crop_scale: tuple[float, float] = (0.32, 1.0),
        include_datasets: list[str] | None = None,
        exclude_datasets: list[str] | None = None,
        equal_dataset_sampling: bool = False,
    ):
        self._root = Path(root)
        self.augment = OrgAugmentationLight(
            crop_size=crop_size, crop_scale=crop_scale
        )

        meta = pd.read_csv(self._root / "metadata.csv", dtype=str).fillna("")
        pretrain_ids = set(
            (self._root / "pretrain.txt").read_text().strip().split("\n")
        )
        meta = meta[meta["sample_id"].isin(pretrain_ids)].reset_index(drop=True)

        if include_datasets is not None:
            meta = meta[meta["dataset"].isin(include_datasets)].reset_index(drop=True)
        if exclude_datasets is not None:
            meta = meta[~meta["dataset"].isin(exclude_datasets)].reset_index(drop=True)
        if len(meta) == 0:
            raise ValueError(
                f"No samples after filtering: "
                f"include={include_datasets}, exclude={exclude_datasets}"
            )

        self._source_types = meta["source_type"].tolist()
        self._resolved_paths = meta["resolved_path"].tolist()
        self._h5_paths = meta["h5_path"].tolist()
        self._frame_indices = meta["frame_idx"].tolist()
        self._length = len(meta)

        dataset_col = meta["dataset"].tolist()
        dataset_counts = meta["dataset"].value_counts().to_dict()
        num_datasets = len(dataset_counts)

        if equal_dataset_sampling:
            weights = np.array(
                [1.0 / (num_datasets * dataset_counts[d]) for d in dataset_col],
                dtype=np.float64,
            )
        else:
            sqrt_total = sum(math.sqrt(n) for n in dataset_counts.values())
            weights = np.array(
                [
                    math.sqrt(dataset_counts[d]) / (sqrt_total * dataset_counts[d])
                    for d in dataset_col
                ],
                dtype=np.float64,
            )
        weights /= weights.sum()
        self._sample_weights = torch.from_numpy(weights).float()

        self._h5_handles: dict[str, Any] = {}

        print(f"OrganoidLightDataset: {self._length} samples from {self._root}")

    def __len__(self) -> int:
        return self._length

    @property
    def sample_weights(self) -> torch.Tensor:
        return self._sample_weights

    def _load_image(self, index: int) -> Image.Image:
        st = self._source_types[index]

        if st in ("disk_image", "tiled", "hdf5_extracted"):
            path = self._resolved_paths[index]
            img = Image.open(path)
            return img.convert("RGB")

        elif st == "hdf5":
            h5_path = self._h5_paths[index]
            if h5_path not in self._h5_handles:
                self._h5_handles[h5_path] = h5py.File(h5_path, "r")
            frame_idx = int(self._frame_indices[index])
            arr = self._h5_handles[h5_path]["images"][frame_idx].squeeze(0)
            img = Image.fromarray(arr, mode="L").convert("RGB")
            return img

        raise ValueError(f"Unknown source_type: {st}")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self._load_image(index)
        view1, view2 = self.augment(image)
        return view1, view2
