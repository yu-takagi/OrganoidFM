#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("orgfm")


def main():
    parser = argparse.ArgumentParser(prog="orgfm", description="Organoid FM Benchmark CLI")
    subparsers = parser.add_subparsers(dest="command")

    data_parser = subparsers.add_parser("data", help="Build processed datasets")
    data_sub = data_parser.add_subparsers(dest="data_command")

    p = data_sub.add_parser("build", help="Convert raw → processed (standardized)")
    p.add_argument("dataset", type=str)
    p.add_argument("--task", type=str, required=True,
                   choices=["t1_detect", "t2_inst_seg", "t2_sem_seg", "t3_class", "t4_seq"])
    p.add_argument("--data-root", type=str, default="data")

    split_parser = subparsers.add_parser("split", help="Create train/val/test splits")
    split_sub = split_parser.add_subparsers(dest="split_command")

    p = split_sub.add_parser("make", help="Create group-based train/val/test split")
    p.add_argument("dataset", type=str)
    p.add_argument("--task", type=str, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--val-size", type=float, default=0.1)

    embed_parser = subparsers.add_parser("embed", help="Extract & cache backbone embeddings")
    embed_sub = embed_parser.add_subparsers(dest="embed_command")

    p = embed_sub.add_parser("extract", help="Extract CLS embeddings for T3")
    p.add_argument("dataset", type=str)
    p.add_argument("--backbone", type=str, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--flatfield", action="store_true",
                   help="Apply flat-field illumination correction; "
                        "writes <backbone>_flatfield.h5")

    run_parser = subparsers.add_parser("run", help="Run experiments")
    run_sub = run_parser.add_subparsers(dest="run_command")

    p = run_sub.add_parser("t3-linear", help="T3 linear probe (from cached embeddings)")
    p.add_argument("dataset", type=str)
    p.add_argument("--backbone", type=str, required=True)
    p.add_argument("--label-pct", type=int, default=100, choices=[1, 5, 10, 25, 50, 100])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--head", type=str, default="linear", choices=["linear", "mlp"])
    p.add_argument("--flatfield", action="store_true",
                   help="Read <backbone>_flatfield.h5 (illumination correction)")
    p.add_argument("--split-file", type=str, default=None,
                   help="Override split file name (e.g. t3_class.json)")
    p.add_argument("--work-dir", type=str, default=None,
                   help="Override output directory")

    p = run_sub.add_parser("t1-detect", help="T1 object detection")
    p.add_argument("dataset", type=str)
    p.add_argument("--backbone", type=str, required=True)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--use-fg-mod", action="store_true",
                   help="Apply Otsu foreground modulation to backbone features")
    p.add_argument("--no-augment", action="store_true",
                   help="Disable train-time augmentation (default: augment enabled)")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--work-dir", type=str, default=None,
                   help="Override output directory")

    p = run_sub.add_parser("t2-inst-seg", help="T2 instance segmentation")
    p.add_argument("dataset", type=str)
    p.add_argument("--backbone", type=str, required=True)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--image-size", type=int, default=None,
                   help="Override input resolution (default: use backbone's image_size)")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--work-dir", type=str, default=None,
                   help="Override output directory")

    p = run_sub.add_parser("t2-sem-seg", help="T2 semantic segmentation")
    p.add_argument("dataset", type=str)
    p.add_argument("--backbone", type=str, required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--freeze-backbone", action="store_true", default=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--work-dir", type=str, default=None,
                   help="Override output directory")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    if args.command == "data":
        from orgfm.commands.data import dispatch_data
        dispatch_data(args)
    elif args.command == "split":
        from orgfm.commands.split_cmd import dispatch_split
        dispatch_split(args)
    elif args.command == "embed":
        from orgfm.commands.embed import dispatch_embed
        dispatch_embed(args)
    elif args.command == "run":
        from orgfm.commands.run import dispatch_run
        dispatch_run(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
