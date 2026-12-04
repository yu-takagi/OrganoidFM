#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from rich.console import Console
from torch.utils.data import DataLoader

from src.interp_sae.activation_dataset import PairedActivationDataset
from src.interp_sae.crosscoder import Crosscoder

console = Console()

ACT_DIR = Path("runs/interp_sae/activations")
OUT_DIR = Path("runs/interp_sae/crosscoder")


def train(
    base_h5: Path,
    orgfm_h5: Path,
    d_dict_mult: int,
    k: int,
    lr: float,
    batch_size: int,
    n_steps: int,
    device: str,
    run_dir: Path,
):
    console.print(f"Base:  {base_h5}")
    console.print(f"OrgFM: {orgfm_h5}")

    ds = PairedActivationDataset(base_h5, orgfm_h5)
    d_model = ds.d_model
    d_dict = d_model * d_dict_mult

    console.print(f"d_model={d_model}, d_dict={d_dict} ({d_dict_mult}x), k={k}")
    console.print(f"Total patches: {len(ds):,}")

    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=True, num_workers=0,
        pin_memory=True, drop_last=True,
    )

    model = Crosscoder(d_model=d_model, d_dict=d_dict, k=k).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    step = 0
    log = []
    t0 = time.time()

    while step < n_steps:
        for batch_base, batch_orgfm in loader:
            if step >= n_steps:
                break

            batch_base = batch_base.to(device)
            batch_orgfm = batch_orgfm.to(device)

            x_hat_base, x_hat_orgfm, z, info = model(batch_base, batch_orgfm)

            loss = info["loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step > 0 and step % 5000 == 0:
                dead_mask = model.get_dead_mask()
                n_dead = dead_mask.sum().item()
                if n_dead > 0:
                    alive_mask = ~dead_mask
                    with torch.no_grad():
                        if alive_mask.any():
                            alive_enc = model.encoder.weight[alive_mask]
                            alive_mean = alive_enc.mean(dim=0)
                            alive_std = alive_enc.std(dim=0).clamp(min=1e-6)
                            model.encoder.weight.data[dead_mask] = alive_mean + torch.randn_like(
                                model.encoder.weight.data[dead_mask]) * alive_std * 0.1
                            model.encoder.bias.data[dead_mask] = model.encoder.bias.data[alive_mask].mean()
                        for dec in [model.decoder_base, model.decoder_orgfm]:
                            dec.weight.data[:, dead_mask] = F.normalize(
                                torch.randn_like(dec.weight.data[:, dead_mask]), dim=0)
                        model.feature_freq[dead_mask] = 0.0
                    console.print(f"  [yellow]Reset {n_dead} dead features at step {step}[/]")

            if step % 500 == 0:
                elapsed = time.time() - t0
                entry = {
                    "step": step,
                    "loss": info["recon_loss"].item(),
                    "aux_loss": info["aux_loss"].item(),
                    "recon_base": info["recon_base"].item(),
                    "recon_orgfm": info["recon_orgfm"].item(),
                    "l0": info["l0"].item(),
                    "dead_frac": info["dead_frac"].item(),
                    "ev_base": info["explained_var_base"].item(),
                    "ev_orgfm": info["explained_var_orgfm"].item(),
                    "elapsed_sec": elapsed,
                }
                log.append(entry)
                console.print(
                    f"  step {step:6d} | loss={entry['loss']:.5f} | "
                    f"EV_base={entry['ev_base']:.4f} | EV_orgfm={entry['ev_orgfm']:.4f} | "
                    f"L0={entry['l0']:.1f} | dead={entry['dead_frac']:.3f} | "
                    f"{elapsed:.0f}s"
                )

            step += 1

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "model.pt")

    config = {
        "base_h5": str(base_h5),
        "orgfm_h5": str(orgfm_h5),
        "d_model": d_model,
        "d_dict": d_dict,
        "d_dict_mult": d_dict_mult,
        "k": k,
        "lr": lr,
        "batch_size": batch_size,
        "n_steps": n_steps,
        "total_patches": len(ds),
        "training_time_sec": time.time() - t0,
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    with open(run_dir / "training_log.json", "w") as f:
        json.dump(log, f, indent=2)

    model.eval()
    clf = model.classify_features()
    n_shared = clf["shared"].sum().item()
    n_orgfm = clf["orgfm_specific"].sum().item()
    n_base = clf["base_specific"].sum().item()

    console.print(f"\n[green]Saved: {run_dir}[/]")
    console.print(f"  Shared: {n_shared} ({n_shared/d_dict:.1%})")
    console.print(f"  OrgFM-specific: {n_orgfm} ({n_orgfm/d_dict:.1%})")
    console.print(f"  Base-specific: {n_base} ({n_base/d_dict:.1%})")
    console.print(f"  EV_base: {log[-1]['ev_base']:.4f}, EV_orgfm: {log[-1]['ev_orgfm']:.4f}")

    return model


def main():
    parser = argparse.ArgumentParser(description="Train Crosscoder")
    parser.add_argument("--layer", type=int, default=11)
    parser.add_argument("--d-dict-mult", type=int, default=8)
    parser.add_argument("--k", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--n-steps", type=int, default=50000)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--base-name", type=str, default="dinov2", help="Base activation short name")
    parser.add_argument("--orgfm-name", type=str, default="orgfm_p128sqrt", help="OrgFM activation short name")
    parser.add_argument("--run-name", type=str, default=None, help="Override run directory name")
    args = parser.parse_args()

    base_h5 = ACT_DIR / f"{args.base_name}_layer{args.layer:02d}.h5"
    orgfm_h5 = ACT_DIR / f"{args.orgfm_name}_layer{args.layer:02d}.h5"

    for p in [base_h5, orgfm_h5]:
        if not p.exists():
            console.print(f"[red]Not found: {p}[/]")
            console.print("Run extract_patch_activations.py first.")
            return

    if args.run_name:
        run_name = args.run_name
    else:
        run_name = f"layer{args.layer:02d}_d{args.d_dict_mult}x_k{args.k}"
    run_dir = OUT_DIR / run_name

    if (run_dir / "model.pt").exists():
        console.print(f"[yellow]Already trained: {run_dir}[/]")
        return

    train(
        base_h5=base_h5,
        orgfm_h5=orgfm_h5,
        d_dict_mult=args.d_dict_mult,
        k=args.k,
        lr=args.lr,
        batch_size=args.batch_size,
        n_steps=args.n_steps,
        device=args.device,
        run_dir=run_dir,
    )


if __name__ == "__main__":
    main()
