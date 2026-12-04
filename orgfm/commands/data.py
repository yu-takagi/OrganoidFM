from __future__ import annotations

import json
import logging
from pathlib import Path

from rich.console import Console

logger = logging.getLogger(__name__)
console = Console()

_ADAPTERS: dict[str, type] = {}


def register_adapter(name: str):
    def deco(cls):
        _ADAPTERS[name] = cls
        return cls
    return deco


def get_adapter(name: str):
    if name not in _ADAPTERS:
        available = list(_ADAPTERS.keys())
        raise KeyError(f"No adapter for '{name}'. Available: {available}")
    return _ADAPTERS[name]


class BaseDatasetAdapter:
    name: str = ""

    def __init__(self, data_root: str = "data"):
        self.data_root = Path(data_root)
        self.raw_dir = self.data_root / "raw" / self.name
        self.interim_dir = self.data_root / "interim" / self.name
        self.processed_dir = self.data_root / "processed" / self.name

    def inspect(self) -> dict:
        raise NotImplementedError

    def build(self, task: str) -> None:
        raise NotImplementedError

    def card(self) -> str:
        interim_report = self.interim_dir / "inspect_report.json"
        if not interim_report.exists():
            return f"# {self.name}\n\nNo inspect report found. Run `orgfm data inspect {self.name}` first."

        with open(interim_report) as f:
            report = json.load(f)

        lines = [
            f"# {self.name}",
            "",
            f"**Raw directory**: `{self.raw_dir}`",
            f"**Status**: {'✅ Inspected' if report else '❌ Not inspected'}",
            "",
            "## File Statistics",
            f"- Total files: {report.get('total_files', '?')}",
            f"- Image files: {report.get('image_count', '?')}",
            f"- Image format: {report.get('image_ext', '?')}",
            f"- Annotation format: {report.get('annotation_format', '?')}",
            "",
            "## Samples",
        ]

        for sample in report.get("image_samples", [])[:3]:
            lines.append(f"- `{sample.get('path', '?')}`: {sample.get('shape', '?')}")

        lines.extend([
            "",
            "## Notes",
            report.get("notes", ""),
        ])

        return "\n".join(lines)

    def _save_interim(self, report: dict) -> None:
        self.interim_dir.mkdir(parents=True, exist_ok=True)
        path = self.interim_dir / "inspect_report.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"Inspect report saved: {path}")

    def _ensure_inspected(self) -> dict:
        report_path = self.interim_dir / "inspect_report.json"
        if not report_path.exists():
            console.print(
                f"[yellow]No inspect report for {self.name}. Running inspect first...[/]"
            )
            report = self.inspect()
        else:
            with open(report_path) as f:
                report = json.load(f)
        return report


def _import_all_adapters():
    from pathlib import Path
    import importlib
    adapters_dir = Path(__file__).parent.parent / "data" / "adapters"
    if adapters_dir.exists():
        for f in adapters_dir.glob("*.py"):
            if f.name.startswith("_"):
                continue
            try:
                importlib.import_module(f"orgfm.data.adapters.{f.stem}")
            except Exception as e:
                logger.debug(f"Could not import adapter {f.stem}: {e}")


def dispatch_data(args):
    _import_all_adapters()

    if args.data_command == "build":
        adapter_cls = get_adapter(args.dataset)
        adapter = adapter_cls(data_root=args.data_root if hasattr(args, "data_root") else "data")
        console.print(f"\n[bold green]Building: {args.dataset} → {args.task}[/]\n")
        adapter.build(task=args.task)
        console.print(f"\n[green]✓ Processed data: {adapter.processed_dir}/{args.task}/[/]")
    else:
        console.print("[yellow]Usage: orgfm data build <dataset> --task <task>[/]")
