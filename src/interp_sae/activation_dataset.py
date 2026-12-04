from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class PairedActivationDataset(Dataset):
    def __init__(self, base_h5: str | Path, orgfm_h5: str | Path):
        self.base_h5 = Path(base_h5)
        self.orgfm_h5 = Path(orgfm_h5)

        print(f"Loading base activations: {self.base_h5}")
        with h5py.File(self.base_h5, "r") as f:
            self.n_images = f["activations"].shape[0]
            self.n_patches = f["activations"].shape[1]
            self.d_model = f["activations"].shape[2]
            base_data = f["activations"][:].astype(np.float32)

        print(f"Loading orgfm activations: {self.orgfm_h5}")
        with h5py.File(self.orgfm_h5, "r") as f:
            orgfm_data = f["activations"][:].astype(np.float32)

        self.base_data = torch.from_numpy(base_data.reshape(-1, self.d_model))
        self.orgfm_data = torch.from_numpy(orgfm_data.reshape(-1, self.d_model))
        self.total = self.base_data.shape[0]
        print(f"Loaded pairs: {self.total:,} patches ({self.base_data.nbytes * 2 / 1e9:.2f} GB)")

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.base_data[idx], self.orgfm_data[idx]


