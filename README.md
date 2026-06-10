# Deep-Learning-Based Phase and Amplitude Optimization for Ultrasound Haptic Feedback

This repository contains the official implementation of our deep-learning approach for optimizing transducer phase and amplitude patterns in an ultrasound haptic feedback system. The method generates focused acoustic fields ("foci") at arbitrary 3D positions using an 8×8 transducer array.

## Overview

- **Input**: Target focus mask `(batch, 1, 128, 128)` indicating desired focal regions.
- **Output**: Phase matrix `[-π, π]` and amplitude matrix `[0, 1]`, both shaped `(batch, 1, 8, 8)`.
- **Core idea**: End-to-end unsupervised learning with a physics-based acoustic field simulator and an energy-driven composite loss function.
- **Application**: Mid-air haptics / ultrasound tactile feedback.

## Installation

```bash
pip install -r requirements.txt
```

**Dependencies**: PyTorch ≥ 2.0, NumPy.

> CUDA is recommended for mixed-precision training.

## Quick Start

### 1. Train

```bash
python train.py --num_epochs 50 --batch_size 64
```

Optional arguments:
- `--hyperparameters <json_file>` — load custom loss weights and learning rate.
- `--num_epochs <int>` — default 50.
- `--batch_size <int>` — default 64.

Checkpoints are saved under `checkpoints/`.

## Core Modules

| Module | Description |
|---|---|
| `model/proposed_unet.py` | **ProposedUNet** — shared decoder + dual 1×1 heads (phase via tanh×π, amplitude via sigmoid). |
| `model/loss_function.py` | **MaskBasedLoss** — physics-driven composite loss (focus coverage, efficiency, peak intensity). |
| `data/field_builder_torch.py` | PyTorch-based acoustic field simulator (fully differentiable). |
| `data/target_generator.py` | On-the-fly mask generation from focus positions (multithreading supported). |
| `data/weight_matrix.py` | Rayleigh-integral weight matrix computation. |

## Physical Parameters

| Parameter | Symbol | Unit | Default |
|---|---|---|---|
| Frequency | `f` | Hz | 40,000 |
| Array size | `array_width` × `array_height` | elements | 8 × 8 |
| Element pitch | `d` | mm | 10.0 |
| Field plane distance | `z` | mm | 50.0 |
| Image physical size | `image_size` | mm | 128.0 |
| Image resolution | `image_resolution` | pixels | 128 |
| Sound speed | `c` | mm/s | 343,000 |
| Focus radius | `focus_radius` | mm | 4.68 |
| Min. focus distance | `min_foci_distance` | mm | 8.5 |

All distances are in **millimeters (mm)**.

## Citation

If you use this code in your research, please cite our paper:

```bibtex
% BibTeX will be added upon publication.
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
