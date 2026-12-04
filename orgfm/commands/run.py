from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import h5py
from rich.console import Console
from sklearn.neural_network import MLPClassifier

logger = logging.getLogger(__name__)
console = Console()

_DEFAULT_EPOCHS = 50
_DATASET_EPOCH_DEFAULTS = {
    "t1-detect": {"multiorg_tiled": 100},
    "t2-inst-seg": {"organoidnetdata_tiled": 100},
}


def _resolve_epochs(task: str, dataset: str, args_epochs) -> int:
    if args_epochs is not None:
        return args_epochs
    return _DATASET_EPOCH_DEFAULTS.get(task, {}).get(dataset, _DEFAULT_EPOCHS)


def dispatch_run(args):
    if args.run_command == "t1-detect":
        _run_t1_detect(args)
    elif args.run_command == "t2-inst-seg":
        _run_t2_inst_seg(args)
    elif args.run_command == "t2-sem-seg":
        _run_t2_sem_seg(args)
    elif args.run_command == "t3-linear":
        _run_t3_linear(args)
    else:
        console.print("[yellow]Usage: orgfm run {t1-detect|t2-inst-seg|t2-sem-seg|t3-linear} ...[/]")


def _run_t3_linear(args):
    from sklearn.preprocessing import StandardScaler

    from orgfm.commands._t3_utils import load_t3_split

    dataset = args.dataset
    backbone = args.backbone
    label_pct = args.label_pct
    seed = args.seed
    head_type = args.head

    ff_suffix = "_flatfield" if getattr(args, "flatfield", False) else ""
    embed_path = Path("data/processed") / dataset / "embeddings" / f"{backbone}{ff_suffix}.h5"
    if not embed_path.exists():
        console.print(f"[red]Embeddings not found: {embed_path}[/]")
        console.print(f"Run: orgfm embed extract {dataset} --backbone {backbone}"
                      f"{' --flatfield' if ff_suffix else ''}")
        return

    with h5py.File(embed_path, "r") as f:
        X_all = f["embeddings"][:]

    console.print(f"Loaded embeddings: {X_all.shape} from {embed_path}")

    split_file = getattr(args, "split_file", None)
    try:
        df, labels, train_mask, val_mask, test_mask = load_t3_split(
            dataset, seed=seed, label_pct=label_pct, split_file=split_file,
        )
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/]")
        return

    X_train, y_train = X_all[train_mask], labels[train_mask]
    X_val, y_val = X_all[val_mask], labels[val_mask]
    X_test, y_test = X_all[test_mask], labels[test_mask]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    console.print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    t0 = time.time()

    if head_type == "linear":
        from sklearn.linear_model import LogisticRegressionCV
        clf = LogisticRegressionCV(
            Cs=10, cv=3, max_iter=1000, random_state=seed, n_jobs=-1
        )
        clf.fit(X_train, y_train)
    elif head_type == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(512,), max_iter=500,
            random_state=seed, early_stopping=True,
            validation_fraction=0.1,
        )
        clf.fit(X_train, y_train)

    elapsed = time.time() - t0
    console.print(f"Training done: {elapsed:.2f}s")

    from src.evaluation.metrics import evaluate_classification

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test) if hasattr(clf, "predict_proba") else None

    results = evaluate_classification(y_test, y_pred, y_prob, n_bootstrap=1000)

    console.print(f"\n[bold]Results ({backbone} / {dataset} / p{label_pct} / seed{seed}):[/]")
    for r in results:
        console.print(f"  {r}")

    work_dir = getattr(args, "work_dir", None)
    if work_dir:
        run_dir = Path(work_dir)
    else:
        run_dir = (Path("runs/t3_class") / dataset / backbone /
                   f"p{label_pct:02d}" / f"seed{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)

    metrics_dict = {
        "backbone": backbone,
        "dataset": dataset,
        "head_type": head_type,
        "label_pct": label_pct,
        "seed": seed,
        "train_time_sec": elapsed,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "metrics": {r.name: {"value": r.value, "ci_low": r.ci_low, "ci_high": r.ci_high}
                    for r in results},
    }

    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics_dict, f, indent=2)

    pred_data = {
        "y_true": y_test.tolist(),
        "y_pred": y_pred.tolist(),
    }
    if y_prob is not None:
        pred_data["y_prob"] = y_prob.tolist()

    with open(run_dir / "predictions.json", "w") as f:
        json.dump(pred_data, f)

    split_name = split_file or "t3_class.json"
    actual_split_path = Path("data/processed") / dataset / "splits" / split_name
    config = {
        "command": f"orgfm run t3-linear {dataset} --backbone {backbone} "
                   f"--label-pct {label_pct} --seed {seed} --head {head_type}"
                   + (f" --split-file {split_file}" if split_file else ""),
        "embed_path": str(embed_path),
        "split_path": str(actual_split_path),
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    console.print(f"[green]✓ Run saved: {run_dir}[/]")


def _run_t1_detect(args):
    from omegaconf import OmegaConf

    from src.backbones.registry import load_backbone
    from src.tasks.detection.train import train_detection

    dataset = args.dataset
    backbone_name = args.backbone

    epochs = _resolve_epochs("t1-detect", dataset, args.epochs)
    console.print(f"[bold]T1 Detection: {dataset} / {backbone_name} / {epochs}ep[/]")

    cfg_path = Path("configs/backbone") / f"{backbone_name}.yaml"
    if not cfg_path.exists():
        console.print(f"[red]Backbone config not found: {cfg_path}[/]")
        return

    backbone_cfg = OmegaConf.load(cfg_path)
    backbone = load_backbone(backbone_cfg)

    use_fg_mod = getattr(args, "use_fg_mod", False)

    work_dir = getattr(args, "work_dir", None)
    if work_dir:
        output_dir = Path(work_dir)
    elif args.freeze_backbone:
        bb_dir_name = backbone_name + ("_fgmod" if use_fg_mod else "")
        output_dir = (Path("runs/t1_detect") / dataset /
                      bb_dir_name / f"seed{args.seed}")
    else:
        output_dir = None

    train_detection(
        dataset_name=dataset,
        backbone=backbone,
        epochs=epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        freeze_backbone=args.freeze_backbone,
        device=args.device,
        output_dir=output_dir,
        use_fg_mod=use_fg_mod,
        augment=not getattr(args, "no_augment", False),
    )

    console.print("[green]✓ T1 Detection complete[/]")






def _run_t2_inst_seg(args):
    from omegaconf import OmegaConf

    from src.backbones.registry import load_backbone
    from src.tasks.segmentation.train import train_instance_segmentation

    dataset = args.dataset
    backbone_name = args.backbone

    epochs = _resolve_epochs("t2-inst-seg", dataset, args.epochs)
    console.print(f"[bold]T2 Instance Segmentation: {dataset} / {backbone_name} / {epochs}ep[/]")

    cfg_path = Path("configs/backbone") / f"{backbone_name}.yaml"
    if not cfg_path.exists():
        console.print(f"[red]Backbone config not found: {cfg_path}[/]")
        return

    backbone_cfg = OmegaConf.load(cfg_path)
    backbone = load_backbone(backbone_cfg)

    image_size = getattr(args, "image_size", None)

    work_dir = getattr(args, "work_dir", None)

    train_instance_segmentation(
        dataset_name=dataset,
        backbone=backbone,
        epochs=epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        freeze_backbone=args.freeze_backbone,
        device=args.device,
        image_size_override=image_size,
        output_dir=work_dir,
    )

    console.print("[green]✓ T2 Instance Segmentation complete[/]")


def _run_t2_sem_seg(args):
    from omegaconf import OmegaConf

    from src.backbones.registry import load_backbone
    from src.tasks.segmentation.train import train_semantic_segmentation

    dataset = args.dataset
    backbone_name = args.backbone

    console.print(f"[bold]T2 Semantic Segmentation: {dataset} / {backbone_name}[/]")

    cfg_path = Path("configs/backbone") / f"{backbone_name}.yaml"
    if not cfg_path.exists():
        console.print(f"[red]Backbone config not found: {cfg_path}[/]")
        return

    backbone_cfg = OmegaConf.load(cfg_path)
    backbone = load_backbone(backbone_cfg)

    work_dir = getattr(args, "work_dir", None)

    train_semantic_segmentation(
        dataset_name=dataset,
        backbone=backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        freeze_backbone=args.freeze_backbone,
        device=args.device,
        output_dir=work_dir,
    )

    console.print("[green]✓ T2 Semantic Segmentation complete[/]")


