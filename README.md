# HistoMorph

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

Diagnosing Primary Aldosteronism (PA) in adrenal pathology depends on locating small aldosterone-producing nodules. In clinical practice this requires CYP11B2 immunohistochemistry (IHC), where brown DAB staining marks functional areas. HistoMorph explores whether generative models can synthesize CYP11B2 IHC directly from routine H&E Whole Slide Images (WSIs), and whether those virtual stains are reliable enough to measure primary/secondary nodule diameters and the B2Ratio at the whole-slide scale.

We evaluated four different architectures in 4-fold cross-validation on a private cohort of 22 patients:

- **MCCL**: adversarial GAN with Prov-GigaPath teacher supervision and HED color deconvolution.
- **UNIStainNet**: SPADE-UNet conditioned on spatial tokens extracted from the frozen UNI encoder.
- **SwinStainNet (SwinNet)**: deterministic dual-branch network combining CTransPath features with a full-resolution U-Net.
- **HistDiST**: Latent Diffusion (Stable Diffusion v1.5) conditioned on Phikon embeddings.

The main finding is a clear gap between patch-level metrics and whole-slide clinical usability. SwinStainNet achieves the strongest tile-level reconstruction scores (PSNR, SSIM, SCM, MAE, RMSE), yet at the WSI level it hallucinates diffuse DAB signal across non-functional tissue. UNIStainNet is the only model showing a statistically significant correlation on primary nodule diameter across all evaluated patients, though absolute error remains too high for clinical use. Secondary sub-centimeter nodules and the resulting B2Ratio break down across all four models.

![Qualitative WSI comparison across all four models and folds](assets/examples/wsi_qualitative_comparison.png)

All quantitative results, 4-fold tables, statistical tests, and ablations are reported in [`docs/histomorph.pdf`](docs/histomorph.pdf).

## Pipeline

![HistoMorph End-to-End Pipeline](assets/examples/pipeline_overview.svg)

The workflow goes from raw gigapixel slides to macroscopic biomarker measurements in four steps:

1. **WSI alignment and patching** (`src/research/preprocessing/`): consecutive H&E and IHC slides are registered with VALIS (rigid followed by non-rigid alignment), masked for tissue, tiled into 512x512 patches, and split at the patient level across 4 folds.
2. **Model training** (`src/models/`, `scripts/train/`): each architecture is trained to map H&E tiles to CYP11B2 IHC.
3. **Whole-slide inference** (`infer.py`, `src/research/estimate/`): trained models process full gigapixel slides using overlapping tiles with Gaussian blending, then write pyramidal `.ome.tiff` virtual IHC slides via `pyvips`.
4. **Nodule extraction and clinical evaluation** (`scripts/eval/`): HED deconvolution isolates DAB-positive regions, extracts maximum Feret diameters for primary and secondary nodules, and compares the estimated B2Ratio against clinical ground truth.

<details>
<summary><b>Slide registration example (before vs. after VALIS)</b></summary>

![H&E and IHC registration before and after VALIS](assets/examples/wsi_alignment_comparison.png)

</details>

<details>
<summary><b>Architecture diagrams</b></summary>

|                  MCCL                  |                     UNIStainNet                     |
| :------------------------------------: | :--------------------------------------------------: |
| ![MCCL](assets/architectures/mccl.svg) | ![UNIStainNet](assets/architectures/unistainnet.svg) |

|                      SwinStainNet                      |                    HistDiST                    |
| :----------------------------------------------------: | :--------------------------------------------: |
| ![SwinStainNet](assets/architectures/swinstainnet.svg) | ![HistDiST](assets/architectures/histdist.svg) |

</details>

## Tech Stack and HPC Infrastructure

- **Deep Learning & Training**: PyTorch, Hugging Face Accelerate (multi-GPU DDP, `bf16` mixed precision), PyTorch Lightning, Diffusers, `timm`, LPIPS, Weights & Biases.
- **Pathology Foundation Models**: UNI (ViT-L/16), Prov-GigaPath, CTransPath, Phikon, Stable Diffusion v1.5.
- **Whole-Slide Imaging**: VALIS (rigid and non-rigid WSI registration), OpenSlide, `pyvips`, `tifffile`, Zarr, OME-TIFF pyramidal streaming, scikit-image (HED color deconvolution).
- **Compute & Orchestration**: Trained and evaluated across 4-fold cross-validation on Politecnico di Torino's **Legion HPC cluster** using **SLURM** batch pipelines (`scripts/train/*/slurm/`, `scripts/eval/slurm/`) on multi-GPU **NVIDIA A40** nodes, with local single-GPU inference verified on a 12 GB RTX 5070 Ti.

## Setup and Reproducibility

### Installation

Python 3.10+ required. Using [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/DavideCarletto/Histomorph.git
cd Histomorph

uv venv .venv --python 3.12
source .venv/bin/activate

# Install PyTorch matching your CUDA version (example: CUDA 12.8)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install HistoMorph with WSI extras (requires system libopenslide0 and libvips42)
uv pip install -e ".[wsi]"
```

Create `.env` from the template and add your Hugging Face token if you plan to run models with gated backbones (UNI, Prov-GigaPath):

```bash
cp .env.template .env
```

### Dataset Structure

Because clinical slides cannot be distributed with this repository, you need to organize your own paired H&E and IHC slides under `data/` using the layout expected by the preprocessing scripts and dataloaders.

1. **Raw consecutive WSIs** (input to `align_wsi.py`): paired `.ndpi` (or `.svs`/`.ome.tiff`) files named `<CASEID>__<SECTION>A.ADR.H&E.ndpi` (`A` = H&E) and `<CASEID>__<SECTION>B.ADR.CYP11B2.ndpi` (`B` = IHC). Avoid underscores inside `<CASEID>` (use e.g. `CASE001`) so patient-level grouping splits cleanly on `__`.
2. **Registered WSIs** (output of `align_wsi.py`): one subfolder per slide pair under `registered/<PAIR_ID>/` containing the aligned `.ome.tiff` files.
3. **Patched dataset** (output of `extract_patches.py`, referenced by `DATASET_PATH` in `.env`):

```text
data/
├── raw_wsi/
│   ├── CASE001__1A.ADR.H&E.ndpi
│   ├── CASE001__1B.ADR.CYP11B2.ndpi
│   └── ...
├── aligned/
│   └── registered/
│       └── CASE001__1/
│           ├── CASE001__1A.ADR.H&E.ome.tiff
│           └── CASE001__1B.ADR.CYP11B2.ome.tiff
└── patched/
    ├── HE/
    │   └── CASE001__1/
    │       ├── CASE001__1_y0_x0.png
    │       └── ...
    ├── IHC/
    │   └── CASE001__1/
    │       ├── CASE001__1_y0_x0.png
    │       └── ...
    └── CASE001__1_stats.csv    # per-patch tissue and DAB positivity ratios
```

Patient-level cross-validation splits (`yaml_configs/splits/fold_<i>.yaml`, generated by `make_splits.py`) simply list `pair_id` entries under `train:`, `val:`, and `test:` (for example, `CASE001__1`, `CASE002__1`).

### Running Inference

Because the 4-fold checkpoints were trained on private clinical slides, model weights are not hosted publicly; they can be shared for non-commercial academic research upon request. Once placed under `weights/` (`weights/{mccl,unistainnet,swinstainnet,histdist}/`), `infer.py` handles single images, tile folders, or full WSIs (`.ndpi`, `.svs`, `.ome.tiff`):

```bash
# Single tile
python infer.py \
  --model unistainnet \
  --checkpoint weights/unistainnet/last.ckpt \
  --input data/patched/HE/CASE001__1/CASE001__1_y0_x0.png \
  --output outputs/tiles/unistainnet/

# Folder of tiles
python infer.py \
  --model mccl \
  --checkpoint weights/mccl/ \
  --input data/patched/HE/CASE001__1/ \
  --output outputs/tiles/mccl/ \
  --batch_size 4

# Full WSI (.ndpi / .svs / .ome.tiff to pyramidal .ome.tiff)
python infer.py \
  --model swinstainnet \
  --checkpoint weights/swinstainnet/best_model.pt \
  --input data/raw_wsi/CASE001__1A.ADR.H&E.ndpi \
  --output outputs/wsi/CASE001__1_pred_IHC.ome.tiff \
  --level 1 \
  --batch_size 4
```

### Preprocessing, Training, and Evaluation

1. **Registration, patching, and splits** (`src/research/preprocessing/`):

   ```bash
   python src/research/preprocessing/align_wsi.py --help
   python src/research/preprocessing/align_wsi_non_rigid.py --help
   python src/research/preprocessing/extract_patches.py --help
   python src/research/preprocessing/make_splits.py --help
   ```

   When running VALIS on GPU, apply the upstream compatibility patch first with `python scripts/setup/fix_valis_bug.py`.
2. **Training** (`scripts/train/`):

   ```bash
   # UNIStainNet (PyTorch Lightning)
   python scripts/train/UNIStainNet/train.py \
     --config yaml_configs/unistainnet/run_report.yaml \
     --fold 0

   # MCCL, SwinStainNet, HistDiST (Accelerate)
   accelerate launch --config_file yaml_configs/accelerate_a40_1gpu.yaml \
     scripts/train/MCCL/train_mccl_complete.py \
     --config yaml_configs/mccl/mccl_experiment.yaml \
     dataset_root=data/patched checkpoint_dir=weights/mccl fold=0
   ```
3. **4-fold evaluation** (`scripts/eval/`):

   - Patch metrics: `01_run_inference.py` followed by `02_full_eval.py`.
   - WSI clinical metrics: `03_run_wsi_inference.py`, `04_run_nodule_extraction.py`, `07_optimize_thresholds.py`, `08_pool_fold_predictions.py`, and `05_wsi_eval.py`.

## Documentation

- [Paper (`docs/histomorph.pdf`)](docs/histomorph.pdf): Full study with 4-fold benchmark tables, statistical tests, qualitative WSI figures, and architecture appendices.
- [Clinical Context and End-to-End Pipeline](docs/pipeline.md): Medical background on Primary Aldosteronism, cohort splitting, slide registration, streaming WSI synthesis, and nodule extraction.
- [Benchmarked Architectures](docs/models.md): Conceptual comparison of MCCL, UNIStainNet, SwinStainNet, and HistDiST, along with their slide-level failure modes.
- [Evaluation Metrics](docs/metrics.md): Plain-language guide to the patch-level and whole-slide clinical metrics reported in the paper.

## Repository Layout

```text
HistoMorph/
├── infer.py            # CLI for tile and WSI inference across all four models
├── pyproject.toml      # Package metadata and dependencies
├── src/                # Models, trainers, dataloaders, WSI preprocessing, and metrics
├── scripts/
│   ├── train/          # 4-fold training entrypoints and SLURM scripts
│   ├── eval/           # Batch patch/WSI inference, nodule extraction, and B2Ratio evaluation
│   └── setup/          # Environment and VALIS setup helpers
├── yaml_configs/       # Model and Accelerate YAML configs
├── weights/            # Local model checkpoints (gitignored)
├── data/               # Input slides and tiles (gitignored)
├── outputs/            # Generated predictions (gitignored)
├── docs/               # Paper (histomorph.pdf) and companion guides
└── assets/             # Architecture diagrams and qualitative examples
```

## Authors and License

Davide Carletto, Federico Carollo, Luigi Gonnella, and Dorotea Monaco (Politecnico di Torino, DAUIN).

Released under the MIT License (see [`LICENSE`](LICENSE)). Upstream foundation models (UNI, Prov-GigaPath, Phikon, CTransPath, Stable Diffusion v1.5) remain subject to their respective licenses.
