# OrganoidFM

Code and data splits for **Adapting Vision Transformers to Organoid Imaging** (NeurIPS 2026).

- **OrgBench**: an evaluation suite for organoid-image representations. Four task families
  (T1 detection/counting, T2 instance and semantic segmentation, T3 phenotype classification,
  T4 early temporal outcome prediction) on 12 public datasets, giving 14 (task, dataset) cells.
  All backbones are evaluated frozen, with lightweight task heads.
- **OrgFM**: continual pre-training of a small bottleneck adapter (92K parameters) inside a frozen
  ViT-B with SimCLR on a pool of 144,339 organoid images. OrgFM-d2 adapts DINOv2 and OrgFM-d3
  adapts DINOv3.

Weights: [takagi-lab/OrganoidFM](https://huggingface.co/takagi-lab/OrganoidFM).
Split files, pre-training pool list and results: [takagi-lab/orgbench](https://huggingface.co/datasets/takagi-lab/orgbench).

## Repository layout

| Path | Contents |
|---|---|
| `orgfm/` | Command-line interface (`python -m orgfm.cli`): dataset building, splits, embedding extraction, evaluation runs |
| `orgfm/data/adapters/` | One preprocessing adapter per dataset (raw download -> `data/processed/`) |
| `src/` | Backbone registry, task heads and training loops (T1, T2), metrics, sparse crosscoders |
| `scripts/` | T4 training (`train_temporal_allwindow.py`), tiling of multiorg and organoidnetdata, and the crosscoder analysis (`interp_sae/`) |
| `configs/backbone/` | One YAML per backbone configuration used in the paper |
| `pretrain/` | Continual pre-training (adapter, LoRA, full fine-tuning), weight export, and the pre-training pool builder |
| `results/` | The command of every run, and the weights with their SHA-256 and pre-training commands (see below) |
| `data/processed/<dataset>/splits/` | Train/val/test split files used in the paper |

## Installation

Python 3.12.3 was used; `requirements.txt` pins the package versions.

```bash
pip install -r requirements.txt
```

The afting adapter imports the `orgAInoid` package, which is not pip-installable. Put it in the
repository root at the commit we used:

```bash
git clone https://github.com/TarikExner/orgAInoid.git ../orgAInoid
git -C ../orgAInoid checkout 1ea312720812a0d951d2dfb0fc22e9a564a24147
ln -s ../orgAInoid/orgAInoid orgAInoid
```

Base backbones are loaded from their public sources at run time (`torch.hub`, `timm`, `open_clip`).
Four need manual steps:

- **DINOv3**: download `dinov3_vitb16_pretrain_lvd1689m.pth` from Meta and place it in `pretrained/`.
- **CellPose-SAM**: the encoder reads the `cpsam` checkpoint from `~/.cellpose/models/cpsam`; the
  `cellpose` package downloads it there on first use.
- **Virchow2** (`paige-ai/Virchow2`) and **CONCH** (`MahmoodLab/conch`) are gated on Hugging Face:
  accept their terms and log in with `huggingface-cli login`.

Unless stated otherwise, run every command from the repository root with `PYTHONPATH=.`.

## Data

The source images are not redistributed. Download them from the original publishers and build the
processed layout locally.

| Dataset | Task(s) in OrgBench | Source |
|---|---|---|
| tellu | T1, T3 | Zenodo 6768583 |
| orgaquant | T1 | OSF etz8r |
| multiorg | T1 (512x512 tiles) | Kaggle `christinabukas/mutliorg` |
| orgasegment | T2-inst | Zenodo 10278229 |
| organoidnetdata | T2-inst (tiled test images) | Zenodo 10643410 |
| organoid_ds (pdac, mouse) | T2-inst (pdac); mouse is used only for pre-training | OSF xmes4 |
| brain1400 | T2-sem | Zenodo 10301912 |
| cf_respiratory | T2-sem | OSF 4savy |
| organolabeler | T2-sem | Kaggle `burakkahveci/...organolabeling` |
| opara | T3 | TU Dresden OPARA |
| organoid_classifier | T3 | Figshare 24616506 |
| afting | T3, T4 | Zenodo 17202714 (the 11 `E0xx_full_SL3_fixed.cds` files) |

Check each publisher's license before use.

1. **Download** into `data/raw/<dataset>/` (some hosts need a manual download; the script prints instructions):
   ```bash
   bash scripts/download/download_all.sh data/raw
   ```
   For afting, the `.cds` files must sit directly in `data/raw/afting/`.

2. **Build** the processed datasets:
   ```bash
   python -m orgfm.cli data build tellu --task t1_detect
   python -m orgfm.cli data build tellu --task t3_class
   python -m orgfm.cli data build orgaquant --task t1_detect
   python -m orgfm.cli data build multiorg --task t1_detect
   python -m orgfm.cli data build orgasegment --task t2_inst_seg
   python -m orgfm.cli data build organoidnetdata --task t2_inst_seg
   python -m orgfm.cli data build organoid_ds --task t2_inst_seg
   python -m orgfm.cli data build brain1400 --task t2_sem_seg
   python -m orgfm.cli data build cf_respiratory --task t2_sem_seg
   python -m orgfm.cli data build organolabeler --task t2_sem_seg
   python -m orgfm.cli data build opara --task t3_class
   python -m orgfm.cli data build organoid_classifier --task t3_class
   python -m orgfm.cli data build afting --task t3_class
   python -m orgfm.cli data build afting --task t4_seq
   ```

3. **Tile** multiorg and the organoidnetdata test images:
   ```bash
   python scripts/build_multiorg_tiled.py
   python scripts/build_organoidnetdata_tiled.py
   ```

4. **Link** the organoid_ds pdac subset under its own name (its split file is already in place):
   ```bash
   ln -s ../organoid_ds/t2_inst_seg/pdac  data/processed/organoid_ds_pdac/t2_inst_seg
   ```

The split files in `data/processed/<dataset>/splits/` are the ones used in the paper; the image
identifiers in them refer to the files written by the steps above. For the datasets built in step 2,
`python -m orgfm.cli split make <dataset> --task <task> --seed 0` writes the same files (it does not
overwrite existing ones); the tiling scripts write those of the tiled datasets.

**Pre-training pool.** OrgFM is trained on the train and val images of all datasets
(144,339 images; test images are excluded). After the steps above, build the pool list:

```bash
python pretrain/build_pretrain_dataset.py --output-dir data/pretrain_pool/organoid_pretrain
```

This writes `metadata.csv` (one row per image, with its path on your machine) and `pretrain.txt`
(the sample IDs used for training) to `data/pretrain_pool/organoid_pretrain/`.

A copy with repository-relative paths is in `pretrain_pool/` of
[takagi-lab/orgbench](https://huggingface.co/datasets/takagi-lab/orgbench).

## Backbone configurations

Each configuration is a YAML file in `configs/backbone/`. Adapted backbones read their weights from
the path in `weights_url` (under `pretrain/out/`, where `pretrain/` writes them). To use the
released weights instead of training them, download them to the same place:

```bash
hf download takagi-lab/OrganoidFM --local-dir pretrain/out
```

| Paper name | Config | Adaptation |
|---|---|---|
| DINOv2 | `dinov2` | none |
| OrgFM-d2 | `orgfm_d2_lr1e-4_t10_p128_bs128_sqrt_ep25` | adapter |
| DINOv2-LoRA | `dinov2_lora_lr0.0005_s0` | LoRA (rank 2, qkv) |
| DINOv2-Full-FT | `dinov2_fullft_lr1e-05_s0` | all weights |
| DINOv3 | `dinov3` | none |
| OrgFM-d3 | `orgfm_d3_lr2e-4_t10_p128_bs512_sqrt_ep25` | adapter |
| MAE / + adapter | `mae` / `mae_adapter_lr1e-4_t10_p128_bs512_sqrt` | none / adapter |
| CLIP / + adapter | `clip` / `clip_adapter_lr2e-4_t05_p128_bs128_sqrt` | none / adapter |
| CellPose-SAM / + adapter | `cellpose` / `cellpose_adapter_lr2e-4_t10_p256_bs16_sqrt` | none / adapter |
| CONCH | `conch` | none |
| Virchow2 | `virchow` | none |
| BiomedCLIP | `biomedclip` | none |
| ResNet-50 | `resnet50` | none |
| ConvNeXt V2 | `convnextv2_base` | none |
| scratch-DINOv2 / scratch-DINOv3 | `scratch_dinov2` / `scratch_dinov3` | random initialization |

## Running OrgBench

The commands below are the ones recorded for the paper's runs (`results/manifest_runs.csv`), shown
for one backbone `BB` and seed `S` (seeds 0, 1, 2). Outputs are written under `runs/`.

```bash
BB=orgfm_d2_lr1e-4_t10_p128_bs128_sqrt_ep25; S=0

# T1 detection (100 epochs for multiorg_tiled)
python -m orgfm.cli run t1-detect tellu --backbone $BB --epochs 50 --batch-size 4 --lr 0.0001 --seed $S --freeze-backbone

# T2 instance segmentation (100 epochs for organoidnetdata_tiled)
python -m orgfm.cli run t2-inst-seg orgasegment --backbone $BB --epochs 50 --batch-size 4 --lr 0.0001 --seed $S --freeze-backbone

# T2 semantic segmentation
python -m orgfm.cli run t2-sem-seg brain1400 --backbone $BB --epochs 50 --batch-size 8 --lr 0.0001 --seed $S --freeze-backbone

# T3 classification: cache embeddings, then a linear probe (deterministic)
python -m orgfm.cli embed extract tellu --backbone $BB
python -m orgfm.cli run t3-linear tellu --backbone $BB --label-pct 100 --seed 0 --head linear

# T4 temporal outcome prediction (afting)
python scripts/train_temporal_allwindow.py --backbone $BB --seed $S --epochs 10 --batch-size 64 --lr 0.0005 \
    --target morph_classes --val-split balanced --n-layers 1 --d-model 64 --n-heads 2 --dropout 0.3 --ablation b2_patchstats
```

For DINOv2-LoRA, DINOv2-Full-FT and the three `+ adapter` configurations, run T4 through
`scripts/t4_adapted.py` with the same arguments; it registers these backbones for the T4 script and
builds them with the same loader as T1-T3. (Their commands in `results/manifest_runs.csv` still read
`python scripts/train_temporal_allwindow.py ...`, the name the T4 script records.)

## Continual pre-training

Run from `pretrain/`. Training writes checkpoints to `pretrain/out/`; the export step writes the
weights that the backbone configs point to.

```bash
cd pretrain

# OrgFM-d2 (OrgFM-d3: configs/orgfm_d3.yaml, --backbone_type dinov3)
python train.py --config configs/orgfm_d2.yaml
python export_backbone.py \
    --checkpoint out/orgfm/d2_lr1e-4_t10_p128_bs128_sqrt/checkpoint_ep025.pth \
    --output out/orgfm/d2_lr1e-4_t10_p128_bs128_sqrt/adapter_d2_lr1e-4_t10_p128_bs128_sqrt_ep25.pth \
    --adapter_bottleneck 2 --backbone_type dinov2 --adapter-only
```

`results/backbones.csv` lists the `train.py` and export commands of every adapted configuration.
The configs are `configs/orgfm_d2.yaml` (OrgFM-d2; DINOv2-LoRA and DINOv2-Full-FT override it on the
command line), `configs/orgfm_d3.yaml`, `configs/mae_adapter.yaml`, `configs/clip_adapter.yaml` and
`configs/cellpose_adapter.yaml`.

## Results

The seed-level scores (`results_long.csv`) and the normalized ranking of the 19 configurations
(`normalized_aggregate.csv`) are in [takagi-lab/orgbench](https://huggingface.co/datasets/takagi-lab/orgbench).
`results/` here holds:

- `manifest_runs.csv`: the command of every run
- `backbones.csv`: the weights, their SHA-256, and the pre-training and export commands of every adapted configuration

## Crosscoder

`scripts/interp_sae/` trains the crosscoders between DINOv2 and OrgFM-d2 on the patch tokens of
5,000 images sampled from the pre-training pool.

```bash
for BB in dinov2 orgfm_d2_lr1e-4_t10_p128_bs128_sqrt_ep25; do
  python scripts/interp_sae/extract_patch_activations.py --backbone $BB --layers 3 7 11
done
for L in 03 07 11; do
  python scripts/interp_sae/train_crosscoder.py --layer $L --run-name p128sqrt_layer${L}_d8x_k128
done
```

The scripts write numbers only; the code that draws the paper's figures is not included.

## Citation

```bibtex
@inproceedings{takagi2026adapting,
  title     = {Adapting Vision Transformers to Organoid Imaging},
  author    = {Takagi, Yu},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

The code is released under the MIT License (`LICENSE`). The datasets and base backbones keep their
original licenses.
