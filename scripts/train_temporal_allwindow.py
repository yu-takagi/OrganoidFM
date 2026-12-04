from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_temporal import (
    BACKBONE_CONFIGS,
    DATA_ROOT,
    MAX_LOOP_IDX,
    NUM_CLASSES,
    SPLIT_FILE,
    SPLITS_DIR,
    TemporalTransformer,
    resplit_train_val,
    temporal_collate,
)

WIN_LEN = 5


class SlidingWindowDataset(Dataset):
    def __init__(
        self,
        feature_h5_path: str,
        sequences_parquet: str,
        split_json: str,
        split: str = "train",
        target: str = "morph_classes",
        preload: bool = True,
    ):
        self.feature_h5_path = feature_h5_path
        self.all_h5_paths = [feature_h5_path]
        self.target = target

        seq_df = pd.read_parquet(sequences_parquet)

        with open(split_json) as f:
            split_data = json.load(f)

        split_groups = set(str(g) for g in split_data["splits"].get(split, []))
        if split_groups:
            seq_df = seq_df[seq_df["organoid_id"].astype(str).isin(split_groups)]

        base_windows = []
        n_organoids = 0
        for oid, grp in seq_df.groupby("organoid_id"):
            grp = grp.sort_values("loop_idx")
            all_indices = grp["global_array_index"].values
            all_loops = grp["loop_idx"].values
            label = int(grp[target].iloc[0])
            n_frames = len(grp)

            if n_frames < 1:
                continue
            n_organoids += 1

            for start in range(n_frames - WIN_LEN + 1):
                w_indices = all_indices[start:start + WIN_LEN]
                w_loops = all_loops[start:start + WIN_LEN]
                base_windows.append({
                    "indices": w_indices,
                    "loop_indices": w_loops,
                    "n_frames": WIN_LEN,
                    "label": label,
                    "organoid_id": oid,
                    "win_end_loop": int(w_loops[-1]),
                })

            if n_frames < WIN_LEN:
                base_windows.append({
                    "indices": all_indices,
                    "loop_indices": all_loops,
                    "n_frames": n_frames,
                    "label": label,
                    "organoid_id": oid,
                    "win_end_loop": int(all_loops[-1]),
                })

        self.windows = []
        for w in base_windows:
            w["h5_idx"] = 0
            self.windows.append(w)

        logger.info(
            f"  SlidingWindowDataset({split}): {n_organoids} organoids, "
            f"{len(self.windows)} windows, target={target}"
        )

        self._h5_cache = {}
        self.preload = preload
        self._feat_arrays: dict[int, np.ndarray] = {}

        if self.all_h5_paths:
            dims = {}
            for i, p in enumerate(self.all_h5_paths):
                try:
                    with h5py.File(p, "r") as hf:
                        dims[i] = hf["embeddings"].shape[1]
                        if self.preload:
                            self._feat_arrays[i] = hf["embeddings"][:].astype(np.float32)
                except Exception as e:
                    raise RuntimeError(
                        f"Cannot open h5 file (idx={i}): {p}\n  Error: {e}"
                    ) from e
            if self.preload and self._feat_arrays:
                mb = sum(a.nbytes for a in self._feat_arrays.values()) / 1e6
                logger.info(f"  Preloaded {len(self._feat_arrays)} feature array(s) "
                            f"into RAM ({mb:.0f} MB)")
            unique_dims = set(dims.values())
            if len(unique_dims) > 1:
                detail = ", ".join(f"idx={i}:{d}D ({self.all_h5_paths[i]})"
                                  for i, d in sorted(dims.items()) if d != max(unique_dims))
                raise RuntimeError(
                    f"Embedding dim mismatch across h5 files: {unique_dims}\n"
                    f"  Expected {max(unique_dims)}D but got: {detail}"
                )

    def _get_h5(self, h5_idx: int = 0):
        if h5_idx not in self._h5_cache:
            self._h5_cache[h5_idx] = h5py.File(self.all_h5_paths[h5_idx], "r")
        return self._h5_cache[h5_idx]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        w = self.windows[idx]
        h5_idx = w.get("h5_idx", 0)

        indices = w["indices"]
        loop_indices = w["loop_indices"]
        T = w["n_frames"]

        if self.preload:
            features = self._feat_arrays[h5_idx][np.asarray(indices)]
        else:
            h5 = self._get_h5(h5_idx)
            sorted_order = np.argsort(indices)
            features_sorted = h5["embeddings"][indices[sorted_order].tolist()]
            features = features_sorted[np.argsort(sorted_order)]
        features = torch.from_numpy(features.astype(np.float32))

        D = features.shape[1]

        if T < WIN_LEN:
            pad = torch.zeros(WIN_LEN - T, D)
            features = torch.cat([features, pad], dim=0)

        mask = torch.zeros(WIN_LEN, dtype=torch.bool)
        mask[:T] = True

        positions = torch.zeros(WIN_LEN, dtype=torch.long)
        positions[:T] = torch.from_numpy(loop_indices.astype(np.int64))

        label = torch.tensor(w["label"], dtype=torch.long)

        return features, mask, positions, label

    def __del__(self):
        for h5 in self._h5_cache.values():
            h5.close()


@torch.no_grad()
def evaluate_per_timepoint(model, dataset, device, batch_size=64, collate_fn=None):
    from sklearn.metrics import accuracy_score, f1_score

    if collate_fn is None:
        collate_fn = temporal_collate
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_fn, num_workers=0)

    def _unpack_and_forward(batch):
        feat, mask, pos, labels = [b.to(device) for b in batch]
        logits = model(feat, mask, pos)
        return logits, labels

    all_preds = []
    all_labels = []
    for batch in loader:
        logits, labels = _unpack_and_forward(batch)
        all_preds.append(logits.argmax(dim=-1).cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    win_end_loops = np.array([w["win_end_loop"] for w in dataset.windows])

    overall_acc = float(accuracy_score(all_labels, all_preds))
    overall_mf1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    overall_wf1 = float(f1_score(all_labels, all_preds, average="weighted", zero_division=0))

    per_class_acc = {}
    for c in range(NUM_CLASSES):
        m = all_labels == c
        if m.sum() > 0:
            per_class_acc[str(c)] = float(accuracy_score(all_labels[m], all_preds[m]))

    per_tp = {}
    for li in sorted(set(win_end_loops)):
        m = win_end_loops == li
        if m.sum() == 0:
            continue
        per_tp[int(li)] = {
            "accuracy": float(accuracy_score(all_labels[m], all_preds[m])),
            "macro_f1": float(f1_score(all_labels[m], all_preds[m], average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(all_labels[m], all_preds[m], average="weighted", zero_division=0)),
            "n_samples": int(m.sum()),
        }

    total_loss = 0.0
    n = 0
    for batch in loader:
        logits, labels = _unpack_and_forward(batch)
        total_loss += F.cross_entropy(logits, labels).item()
        n += 1

    return {
        "accuracy": overall_acc,
        "macro_f1": overall_mf1,
        "weighted_f1": overall_wf1,
        "per_class_acc": per_class_acc,
        "per_timepoint": per_tp,
        "loss": total_loss / max(n, 1),
    }


@torch.no_grad()
def evaluate_simple(model, loader, device):
    model.eval()
    all_logits, all_labels = [], []
    total_loss = 0.0
    n = 0
    for batch in loader:
        feat, mask, pos, labels = [b.to(device) for b in batch]
        logits = model(feat, mask, pos)
        total_loss += F.cross_entropy(logits, labels).item()
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
        n += 1

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)
    preds = all_logits.argmax(dim=-1)

    from sklearn.metrics import accuracy_score, f1_score
    acc = float(accuracy_score(all_labels.numpy(), preds.numpy()))
    mf1 = float(f1_score(all_labels.numpy(), preds.numpy(), average="macro", zero_division=0))
    wf1 = float(f1_score(all_labels.numpy(), preds.numpy(), average="weighted", zero_division=0))

    return {
        "accuracy": acc,
        "macro_f1": mf1,
        "weighted_f1": wf1,
        "loss": total_loss / max(n, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="T4: temporal transformer trained on all sliding windows")
    parser.add_argument("--backbone", type=str, required=True, choices=list(BACKBONE_CONFIGS.keys()))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--target", type=str, default="morph_classes", choices=["morph_classes"])
    parser.add_argument("--val-split", type=str, default="balanced", choices=["balanced"])
    parser.add_argument("--n-layers", type=int, default=1)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--ablation", type=str, default="b2_patchstats", choices=["b2_patchstats"],
                        help="Frame features: mean, std and max of the foreground patch tokens (3 x embed_dim)")
    parser.add_argument("--extract-only", action="store_true",
                        help="Only extract features, skip training")
    parser.add_argument("--feature-name", type=str, default=None)
    parser.add_argument("--split-file", type=str, default=None)
    parser.add_argument("--work-dir", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb_cfg = BACKBONE_CONFIGS[args.backbone]

    sequences_parquet = str(Path(DATA_ROOT) / "sequences.parquet")
    split_json = str(Path(SPLITS_DIR) / (args.split_file or SPLIT_FILE))

    feat_name = args.feature_name or f"{args.backbone}__b2"
    feature_h5 = str(Path(DATA_ROOT) / "features" / f"{feat_name}.h5")

    if not Path(feature_h5).exists():
        from train_temporal import extract_features_patchtokens
        logger.info(f"Extracting patch features: {feat_name} (mode=patchstats)")
        extract_features_patchtokens(
            backbone_name=args.backbone,
            data_root=DATA_ROOT,
            feature_name=feat_name,
            pool_mode="patchstats",
        )

    if args.extract_only:
        logger.info("Feature extraction complete. Exiting (--extract-only).")
        return

    if args.work_dir:
        work_dir = args.work_dir
    else:
        work_dir = f"runs/t4/b2_patchstats_transformer/{args.backbone}/seed{args.seed}"
    Path(work_dir).mkdir(parents=True, exist_ok=True)

    _train_log = Path(work_dir) / "train.log"
    if _train_log.exists():
        import datetime, os as _os
        _mtime = datetime.datetime.fromtimestamp(_os.path.getmtime(_train_log))
        _train_log.rename(Path(work_dir) / f"train_{_mtime.strftime('%Y%m%d_%H%M')}.log")
    _fh = logging.FileHandler(_train_log, mode="w")
    _fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S"
    ))
    logging.getLogger().addHandler(_fh)

    config = {
        "command": " ".join(
            ["python scripts/train_temporal_allwindow.py"]
            + [f"--backbone {args.backbone}"]
            + [f"--seed {args.seed}"]
            + [f"--epochs {args.epochs}"]
            + [f"--batch-size {args.batch_size}"]
            + [f"--lr {args.lr}"]
            + [f"--target {args.target}"]
            + [f"--val-split {args.val_split}"]
            + [f"--n-layers {args.n_layers}"]
            + [f"--d-model {args.d_model}"]
            + [f"--n-heads {args.n_heads}"]
            + [f"--dropout {args.dropout}"]
            + [f"--ablation {args.ablation}"]
        ),
        "params": {
            "dataset": "afting",
            "backbone": args.backbone,
            "ablation": args.ablation,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "target": args.target,
            "val_split": args.val_split,
            "n_layers": args.n_layers,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "dropout": args.dropout,
            "feature_name": feat_name,
            "win_len": WIN_LEN,
            "split_file": args.split_file or SPLIT_FILE,
        },
    }
    with open(Path(work_dir) / "config.json", "w") as _f:
        json.dump(config, _f, indent=2)

    with open(split_json) as _f:
        orig_split_data = json.load(_f)
    new_split_data = resplit_train_val(
        orig_split_data, target=args.target,
        mode=args.val_split, seed=args.seed,
    )
    split_json = str(Path(work_dir) / "split_override.json")
    with open(split_json, "w") as _f:
        json.dump(new_split_data, _f, indent=2)
    logger.info(f"  val-split override saved: {split_json}")

    ds_kwargs = dict(
        feature_h5_path=feature_h5,
        sequences_parquet=sequences_parquet,
        split_json=split_json,
        target=args.target,
    )
    train_ds = SlidingWindowDataset(split="train", **ds_kwargs)
    val_ds = SlidingWindowDataset(split="val", **ds_kwargs)
    test_ds = SlidingWindowDataset(split="test", **ds_kwargs)
    nw = 2

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=temporal_collate, num_workers=nw, pin_memory=True,
        persistent_workers=nw > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=temporal_collate, num_workers=nw, pin_memory=True,
        persistent_workers=nw > 0,
    )

    embed_dim = bb_cfg["embed_dim"]
    if Path(feature_h5).exists():
        with h5py.File(feature_h5, "r") as _hf:
            embed_dim = _hf["embeddings"].shape[1]
    logger.info(f"  embed_dim={embed_dim}")

    temporal = TemporalTransformer(
        embed_dim=embed_dim,
        num_classes=NUM_CLASSES,
        max_pos=MAX_LOOP_IDX,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_model=args.d_model,
        dropout=args.dropout,
    )

    model = temporal.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Temporal Transformer: {trainable:,} parameters (win_len={WIN_LEN})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6,
    )

    _train_labels = [w["label"] for w in train_ds.windows]
    _counts = Counter(_train_labels)
    _n_total = len(_train_labels)
    class_weights = torch.tensor([
        _n_total / (NUM_CLASSES * _counts.get(c, 1))
        for c in range(NUM_CLASSES)
    ], dtype=torch.float32).to(device)
    logger.info(f"Class weights: {class_weights.tolist()}")

    logger.info("=== Training (all windows) ===")
    logger.info(f"  backbone={args.backbone}, target={args.target}, seed={args.seed}")
    logger.info(f"  train={len(train_ds)} windows, val={len(val_ds)}, test={len(test_ds)}")

    best_wf1 = 0.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        model.train()
        total_loss = 0.0
        n_batch = 0
        for i, batch in enumerate(train_loader):
            feat, mask, pos, labels = [b.to(device) for b in batch]
            optimizer.zero_grad()
            logits = model(feat, mask, pos)
            loss = F.cross_entropy(logits, labels, weight=class_weights)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batch += 1

            if (i + 1) % 100 == 0:
                logger.info(f"  Epoch {epoch} [{i+1}/{len(train_loader)}] loss={loss.item():.4f}")

        scheduler.step()
        train_loss = total_loss / max(n_batch, 1)

        val_m = evaluate_simple(model, val_loader, device)
        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch}/{args.epochs} ({elapsed:.0f}s) | "
            f"train_loss={train_loss:.4f} | "
            f"val_acc={val_m['accuracy']:.4f} "
            f"val_wf1={val_m['weighted_f1']:.4f} val_mf1={val_m['macro_f1']:.4f}"
        )

        if val_m["weighted_f1"] > best_wf1:
            best_wf1 = val_m["weighted_f1"]
            best_epoch = epoch
            torch.save(model.state_dict(), Path(work_dir) / "best_model.pth")
            logger.info(f"  -> New best: weighted_f1={best_wf1:.4f} @ epoch {epoch}")

    logger.info(f"\nBest val weighted_f1: {best_wf1:.4f} @ epoch {best_epoch}")

    model.load_state_dict(torch.load(Path(work_dir) / "best_model.pth", weights_only=True))
    test_results = evaluate_per_timepoint(model, test_ds, device,
                                          batch_size=args.batch_size,
                                          collate_fn=temporal_collate)

    logger.info(f"Test results: acc={test_results['accuracy']:.4f} "
                f"wf1={test_results['weighted_f1']:.4f} mf1={test_results['macro_f1']:.4f}")
    logger.info(f"  per_class_acc: {test_results['per_class_acc']}")

    metrics_out = {
        "dataset": "afting",
        "backbone": args.backbone,
        "method": "temporal_transformer",
        "seed": args.seed,
        "split_file": args.split_file or SPLIT_FILE,
        "target": args.target,
        "win_len": WIN_LEN,
        "best_epoch": best_epoch,
        "metrics": {
            "accuracy": test_results["accuracy"],
            "macro_f1": test_results["macro_f1"],
            "weighted_f1": test_results["weighted_f1"],
        },
        "per_class_acc": test_results["per_class_acc"],
        "per_timepoint": test_results["per_timepoint"],
    }
    metrics_path = Path(work_dir) / "metrics.json"
    with open(metrics_path, "w") as _f:
        json.dump(metrics_out, _f, indent=2)
    logger.info(f"Results saved: {metrics_path}")


if __name__ == "__main__":
    main()
