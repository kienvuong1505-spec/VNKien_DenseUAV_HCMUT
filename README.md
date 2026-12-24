# VNKien_DenseUAV_HCMUT — UAV Self-Positioning & Lebesgue Building-Mask Hybrid

Unified codebase for **DenseUAV** cross-view UAV geo-localization, integrating:
- **Standard DenseUAV models & baselines**: `ViT` / `DeiT` / `Swin` / CNN backbones with `SingleBranch`, `GeM`, `LPN`, `FSRA`, and `NetVLAD` heads.
- **RadialDecayRingHead + ContinuousLoss + GeoNeighborBatchSampler**: soft learnable radial ring pooling (`models/Head/RadialDecayRingHead.py`) with geographic continuity regularization (`losses/ContinuousLoss.py`) and neighborhood-aware batch sampling without replacement (`datasets/geo_sampler.py`).
- **Building-Mask Lebesgue Hybrid**: parameter-free ring-sector Lebesgue integral shape descriptors (`models/geometry/`) extracted from building-only segmentation masks (SegFormer-B2 LoveDA), combined with ViT similarity via consistent multi-anchor voting (`consistent_multi`, 5 corners) and margin-gated re-ranking (`models/hybrid/`, `scripts/evaluate_hybrid.py`).

## Repository Structure

```text
VNKien_DenseUAV_HCMUT/
├── configs/                 # Unified YAML configs (denseuav_legacy, vit_b_global, vit_radial, vit_radial_hcmut, vit_lebesgue, vit_lebesgue_hybrid, vit_lebesgue_segformer)
├── datasets/                # DenseUAV dataloaders, transforms, GPS metadata, geo samplers
├── losses/                  # Cross-entropy, Focal, Triplet, KL, ContinuousLoss, LossManager & registry
├── models/
│   ├── Backbone/            # ViT, CvT, RKNet, and timm backbones
│   ├── Head/                # SingleBranch, GeM, LPN, FSRA, NetVLAD, RadialDecayRingHead & registry
│   ├── geometry/            # BuildingSegmenter, polygon extraction, anchor x* selection, Lebesgue integral, matching
│   ├── hybrid/              # Similarity calibration, margin gating, and late fusion
│   └── taskflow.py          # Unified Siamese Model wrapper
├── optimizers/              # Optimizer & LR scheduler factory
├── scripts/                 # Baseline, hybrid, mask extraction, geometry feature extraction, and visualization scripts
├── tool/                    # Config loader, checkpoint tools, retrieval metrics, campus cross-validation (spatial_cv.py), preprocessing & visualization utilities
├── tests/                   # Unit & integration tests
├── report/scripts/          # Scripts that compute the metrics, latency and figures of the thesis report
├── train.py                 # Training entry point (CLI args or --config YAML)
├── test.py / test_hard.py   # Feature extraction for DenseUAV test sets
├── evaluate_gpu.py          # Recall@K & AP evaluation
├── evaluateDistance.py      # SDM@K evaluation
├── evaluateMA.py            # MA@Km meter-level localization accuracy
└── run_colab.sh             # End-to-end Google Colab runner
```

This repository contains source code only. The DenseUAV dataset, trained weights (`.pth`), extracted features (`.mat`), mask caches
and result files are not included. The scripts create `cache/` and `results/` when they run.

## Installation

```bash
pip install -r requirements.txt
```

Key dependencies: PyTorch, torchvision, timm (`>=0.9`), PyYAML, OpenCV, NumPy, SciPy, Matplotlib, `huggingface-hub`, `transformers`.

## Quick Start

### 1. Train & Evaluate ViT Models

Unified DenseUAV training defaults (`train.py`, `tool/config.py`, `configs/*.yaml`, `run_colab.sh`):
- Backbone/head: `ViTB-224` + `FSRA` (`block=2`, `h=w=224`, `num_bottleneck=512`, `droprate=0.5`) by default; `configs/denseuav_legacy.yaml` keeps `ViTS-224` + `FSRA` as the original paper baseline.
- Optimizer & schedule: `SGD(momentum=0.9, weight_decay=5e-4, nesterov=True)` with `lr=0.003` (`0.3 * lr` on backbone), `batchsize=16`, `num_epochs=120`, `lr_milestones=orig` (`[70, 110]`), `autocast=True`, `seed=666`.
- Augmentation & losses: `rr=uav`, `ra=satellite`, `re=satellite`, `erasing_p=0.3`, `cj=no`, `CELoss + WeightedSoftTripletLoss + KLLoss (legacy_implementation)`.
- Sampler: `sampler=auto` (`random` when `ContinuousLoss` is disabled, `geo` = `GeoNeighborBatchSampler` without replacement with `geo_batch_ratio=1.0`, `geo_radius=60m` when enabled).

```bash
# Baseline ViT-S + FSRA (block=2)
python train.py --config configs/denseuav_legacy.yaml --data_dir /path/to/DenseUAV/train --name vit_s_fsra_b2

# ViT-B + RadialDecayRingHead + ContinuousLoss + GeoNeighborBatchSampler
python train.py --config configs/vit_radial_hcmut.yaml --data_dir /path/to/DenseUAV/train --gps_file /path/to/DenseUAV/Dense_GPS_train.txt --name vit_b_rdr

# Extract features and evaluate Recall@K, SDM@K, MA@Km
python test.py --config checkpoints/vit_b_rdr/opts.yaml --checkpoint checkpoints/vit_b_rdr/last.pth --test_dir /path/to/DenseUAV/test --out_dir checkpoints/vit_b_rdr
python evaluate_gpu.py
python evaluateDistance.py --root_dir /path/to/DenseUAV
python evaluateMA.py --root_dir /path/to/DenseUAV
```

### 2. Building-Mask Lebesgue Hybrid Pipeline

```bash
# Stage 1: Extract building-only masks (SegFormer-B2 LoveDA)
python scripts/extract_building_masks.py --data_root /path/to/DenseUAV --split test --config configs/vit_lebesgue_segformer.yaml --out cache/masks/segformer_loveda

# Stage 2: Extract ring-sector Lebesgue geometry features (5 corners + consistent_multi)
python scripts/extract_geometry_features.py --mask_cache cache/masks/segformer_loveda --config configs/vit_lebesgue_segformer.yaml --out cache/geometry/segformer_loveda_a5

# Stage 3: Run hybrid retrieval & consistent multi-anchor comparison across ViT models
python scripts/evaluate_consistent_multi_across_vits.py --data_root /path/to/DenseUAV --m0_features /path/to/M0/pytorch_result_1.mat --part all
python scripts/evaluate_hybrid.py --features results/M4/pytorch_result_1.mat --geometry cache/geometry/segformer_loveda_a5 --gps /path/to/DenseUAV/Dense_GPS_ALL.txt --config configs/vit_lebesgue_segformer.yaml --ablation all --out results/hybrid_eval
```

**Evaluation protocol.** `alpha` and `tau` are tuned by campus-level cross-validation (`tool/spatial_cv.py`): the 777 test
locations form four campuses (GPS clusters linked at 100 m); parameters are chosen on two campuses and scored on the other
two, then the roles are swapped. The reported number is the mean of the three possible 2+2 cuts. A random split by location
ID leaves 87.4% of the test locations with a neighbour within 21 m on the tuning side, so it is kept only as a reference.

Optional mask scale inspection:
- `scripts/check_mask_scale.py`: estimate ground sampling distance (m/px) and inspect mask quality across `input_size`.

### 3. Google Colab Runner

```bash
bash run_colab.sh --data-root /content/drive/MyDrive/DenseUAV_data --backbone ViTB-224 --exp RDR --epochs 120 --batch-size 16 --run-hybrid
```

### 4. Tests & Report Figures

```bash
python -m unittest discover -s tests -p "test_*.py" -v
python tests/test_modified_denseuav.py --fast
```

Numbers and figures of the report (every table is read from the JSON files these scripts write to `results/`):

```bash
python report/scripts/compute_report_metrics.py --data_root /path/to/DenseUAV --m0_features /path/to/M0/pytorch_result_1.mat
python report/scripts/measure_online_latency.py --data_root /path/to/DenseUAV --part online     # run alone, needs a GPU
python report/scripts/measure_online_latency.py --data_root /path/to/DenseUAV --part variants
python report/scripts/measure_feature_geometry.py --data_root /path/to/DenseUAV --m0_dir /path/to/M0
python report/scripts/verify_unified_metrics.py --data_root /path/to/DenseUAV --m0_features /path/to/M0/pytorch_result_1.mat
python scripts/visualize_loveda_failures.py --data_root /path/to/DenseUAV --report_figures
python report/scripts/make_report_diagrams.py
```

## Citation

```bibtex
@ARTICLE{DenseUAV,
  author={Dai, Ming and Zheng, Enhui and Feng, Zhenhua and Qi, Lei and Zhuang, Jiedong and Yang, Wankou},
  journal={IEEE Transactions on Image Processing},
  title={Vision-Based UAV Self-Positioning in Low-Altitude Urban Environments},
  year={2024},
  volume={33},
  pages={493-508},
  doi={10.1109/TIP.2023.3346279}
}
```
