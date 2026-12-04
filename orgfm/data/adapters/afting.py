from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from orgfm.commands.data import BaseDatasetAdapter, register_adapter

logger = logging.getLogger(__name__)

READOUTS = [
    "RPE_Final", "Lens_Final",
    "RPE_classes", "Lens_classes",
    "morph_classes",
    "Total_RPE_amount", "Lens_area",
]


def _load_cds(path: str):
    from orgAInoid.classification._dataset import OrganoidDataset
    return OrganoidDataset.read_classification_dataset(path)


@register_adapter("afting")
class AftingAdapter(BaseDatasetAdapter):
    name = "afting"

    def _list_cds_files(self) -> list[Path]:
        return sorted(self.raw_dir.glob("*.cds"))

    def inspect(self) -> dict:
        raw = self.raw_dir
        if not raw.exists():
            return {"error": f"Directory not found: {raw}"}

        cds_files = self._list_cds_files()

        experiments = []
        total_images = 0
        total_wells = 0

        for cds_path in cds_files:
            try:
                data = _load_cds(str(cds_path))
                meta = data.metadata
                n_images = data.X.shape[0]
                n_wells = meta["well"].nunique()
                n_loops = meta["loop"].nunique()

                exp_info = {
                    "file": cds_path.name,
                    "experiment": meta["experiment"].iloc[0],
                    "n_images": n_images,
                    "n_wells": n_wells,
                    "n_loops": n_loops,
                    "image_shape": list(data.X.shape[1:]),
                    "readouts": list(data.y.keys()),
                }

                if "morph_classes" in data.y:
                    exp_info["morph_classes_dist"] = dict(
                        Counter(int(v) for v in data.y["morph_classes"])
                    )

                experiments.append(exp_info)
                total_images += n_images
                total_wells += n_wells

            except Exception as e:
                experiments.append({"file": cds_path.name, "error": str(e)})

        report = {
            "dataset": "afting",
            "raw_dir": str(raw),
            "total_cds_files": len(cds_files),
            "total_images": total_images,
            "total_wells": total_wells,
            "image_format": "numpy array (1, 224, 224), grayscale, segmented",
            "annotation_format": "orgAInoid OrganoidDataset (.cds)",
            "structure": "experiment × well(organoid) × loop(timepoint)",
            "readouts": READOUTS,
            "experiments": experiments,
            "notes": (
                "Labels are per organoid (well) and constant over time.\n"
                "group_id = experiment_well (e.g. E001_A001) prevents leakage.\n"
                "T3: classification at the last timepoint. T4: time-series prediction over all timepoints."
            ),
        }

        self._save_interim(report)
        return report

    def build(self, task: str) -> None:
        report = self._ensure_inspected()

        if task == "t3_class":
            self._build_classification()
        elif task == "t4_seq":
            self._build_timeseries()
        else:
            raise ValueError(
                f"Afting supports t3_class and t4_seq, not '{task}'"
            )

    def _build_classification(self) -> None:
        out_dir = self.processed_dir / "t3_class"
        out_dir.mkdir(parents=True, exist_ok=True)
        images_dir = out_dir / "images"
        images_dir.mkdir(exist_ok=True)

        records = []
        cds_files = self._list_cds_files()

        for cds_path in cds_files:
            logger.info(f"Processing {cds_path.name}...")
            data = _load_cds(str(cds_path))
            meta = data.metadata
            X = data.X

            experiment = meta["experiment"].iloc[0]

            for well, well_df in meta.groupby("well"):
                last_row = well_df.sort_values("loop").iloc[-1]
                arr_idx = int(last_row["IMAGE_ARRAY_INDEX"])

                img_array = X[arr_idx, 0]
                img_name = f"{experiment}_{well}.png"
                img_path = images_dir / img_name
                if not img_path.exists():
                    img_uint8 = (img_array * 255).clip(0, 255).astype(np.uint8)
                    Image.fromarray(img_uint8).save(img_path)

                record = {
                    "path": str(img_path.resolve()),
                    "label": int(last_row["morph_classes"]),
                    "label_name": f"morph_{int(last_row['morph_classes'])}",
                    "group_id": f"{experiment}_{well}",
                    "experiment": experiment,
                    "well": well,
                    "organ": "retina",
                    "species": "medaka",
                    "modality": "brightfield",
                    "RPE_Final": last_row["RPE_Final"],
                    "Lens_Final": last_row["Lens_Final"],
                    "RPE_classes": int(last_row["RPE_classes"]),
                    "Lens_classes": int(last_row["Lens_classes"]),
                    "morph_classes": int(last_row["morph_classes"]),
                }
                records.append(record)

        df = pd.DataFrame(records)
        manifest_path = out_dir / "manifest.csv"
        df.to_csv(manifest_path, index=False)

        logger.info(f"Manifest saved: {manifest_path}")
        logger.info(f"  Total organoids: {len(df)}")
        logger.info(f"  Experiments: {df['experiment'].nunique()}")
        logger.info(f"  morph_classes distribution:")
        for label, count in df["label"].value_counts().sort_index().items():
            logger.info(f"    {label}: {count}")

    def _build_timeseries(self) -> None:
        import h5py

        out_dir = self.processed_dir / "t4_seq"
        out_dir.mkdir(parents=True, exist_ok=True)

        h5_path = out_dir / "frames.h5"
        parquet_path = out_dir / "sequences.parquet"

        manifest_path = out_dir / "manifest.csv"

        if h5_path.exists() and parquet_path.exists():
            if manifest_path.exists():
                logger.info(f"T4 data already exists: {out_dir}")
                return
            else:
                logger.info("Generating manifest.csv from existing sequences.parquet...")
                df = pd.read_parquet(parquet_path)
                organoid_records = []
                for oid, grp in df.groupby("organoid_id"):
                    last = grp.sort_values("loop_idx").iloc[-1]
                    organoid_records.append({
                        "organoid_id": oid,
                        "group_id": oid,
                        "experiment": last["experiment"],
                        "well": last["well"],
                        "n_frames": len(grp),
                        "max_loop_idx": int(grp["loop_idx"].max()),
                        "morph_classes": int(last["morph_classes"]),
                        "RPE_Final": last["RPE_Final"],
                        "Lens_Final": last["Lens_Final"],
                        "RPE_classes": int(last["RPE_classes"]),
                        "Lens_classes": int(last["Lens_classes"]),
                    })
                manifest_df = pd.DataFrame(organoid_records)
                manifest_df.to_csv(manifest_path, index=False)
                logger.info(f"Manifest saved: {manifest_path} ({len(manifest_df)} organoids)")
                return

        cds_files = self._list_cds_files()
        all_records = []
        all_images = []
        global_idx = 0

        for cds_path in cds_files:
            logger.info(f"Processing {cds_path.name}...")
            data = _load_cds(str(cds_path))
            meta = data.metadata
            X = data.X
            experiment = meta["experiment"].iloc[0]

            for _, row in meta.iterrows():
                arr_idx = int(row["IMAGE_ARRAY_INDEX"])
                well = row["well"]
                loop = row["loop"]

                loop_idx = int(loop.replace("LO", "")) - 1

                record = {
                    "organoid_id": f"{experiment}_{well}",
                    "experiment": experiment,
                    "well": well,
                    "loop": loop,
                    "loop_idx": loop_idx,
                    "global_array_index": global_idx,
                    "RPE_Final": row["RPE_Final"],
                    "Lens_Final": row["Lens_Final"],
                    "RPE_classes": int(row["RPE_classes"]),
                    "Lens_classes": int(row["Lens_classes"]),
                    "morph_classes": int(row["morph_classes"]),
                }
                all_records.append(record)
                all_images.append(X[arr_idx])
                global_idx += 1

        logger.info(f"Saving {len(all_images)} frames to HDF5...")
        all_images = np.stack(all_images, axis=0)
        all_images = (all_images * 255).clip(0, 255).astype(np.uint8)

        with h5py.File(h5_path, "w") as f:
            f.create_dataset(
                "images", data=all_images,
                dtype=np.uint8, compression="gzip", compression_opts=4,
                chunks=(min(256, len(all_images)), 1, 224, 224),
            )
            f.attrs["n_frames"] = len(all_images)
            f.attrs["image_shape"] = [1, 224, 224]

        df = pd.DataFrame(all_records)
        df.to_parquet(parquet_path, index=False)

        organoid_records = []
        for oid, grp in df.groupby("organoid_id"):
            last = grp.sort_values("loop_idx").iloc[-1]
            organoid_records.append({
                "organoid_id": oid,
                "group_id": oid,
                "experiment": last["experiment"],
                "well": last["well"],
                "n_frames": len(grp),
                "max_loop_idx": int(grp["loop_idx"].max()),
                "morph_classes": int(last["morph_classes"]),
                "RPE_Final": last["RPE_Final"],
                "Lens_Final": last["Lens_Final"],
                "RPE_classes": int(last["RPE_classes"]),
                "Lens_classes": int(last["Lens_classes"]),
            })
        manifest_df = pd.DataFrame(organoid_records)
        manifest_path = out_dir / "manifest.csv"
        manifest_df.to_csv(manifest_path, index=False)

        logger.info(f"T4 data saved:")
        logger.info(f"  HDF5: {h5_path} ({h5_path.stat().st_size / 1e9:.2f} GB)")
        logger.info(f"  Parquet: {parquet_path}")
        logger.info(f"  Manifest: {manifest_path} ({len(manifest_df)} organoids)")
        logger.info(f"  Total frames: {len(df)}")
        logger.info(f"  Organoids: {df['organoid_id'].nunique()}")
        logger.info(f"  Experiments: {df['experiment'].nunique()}")
        logger.info(f"  morph_classes distribution:")
        for label, count in manifest_df["morph_classes"].value_counts().sort_index().items():
            logger.info(f"    {label}: {count}")
