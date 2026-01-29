# 10-623 Project: Semantic Segmentation with Boundary-Aware Loss and Attention

Course project for **CMU 10-623** (Introduction to Deep Learning). This repository implements semantic segmentation using **DeepLabV3+** with a **boundary-aware loss** and optional **attention mechanisms** to improve segmentation quality, especially along object boundaries.

## Overview

- **Task:** Semantic image segmentation on PASCAL VOC and Cityscapes.
- **Architecture:** DeepLabV3+ with configurable backbones (MobileNetV2, ResNet, HRNet, Xception).
- **Contributions:**
  1. **Boundary-Aware Loss** — Combines standard cross-entropy with a boundary-focused term that encourages higher confidence on boundary pixels, improving edge sharpness.
  2. **Attention-enhanced decoder** — Optional `DeepLabHeadV3PlusWithAttention` using spatial and channel attention to refine skip-connection features before final prediction.

## Project Structure

```
10623_Project/
├── main.py          # Training script, BoundaryAwareLoss, dataset setup, training loop
├── modeling.py      # Model factory (DeepLabV3/V3+ with various backbones)
├── _deeplab.py      # DeepLab heads, ASPP, AttentionGate, ChannelAttention
├── README.md
├── Train_Loss_Attention_Boundary.png
└── Validation_mean_IoU_Attention_Boundary.png
```

## Key Components

### Boundary-Aware Loss (`main.py`)

- **Cross-Entropy** for standard per-pixel classification.
- **Boundary term:** A boundary map is derived from the ground truth via dilation; the loss penalizes low predicted probability on boundary pixels of the correct class.
- Hyperparameters: `lambda_weight` (weight of boundary term), `dilation_radius` (boundary thickness).

### Attention Mechanism (`_deeplab.py`)

- **Spatial Attention (AttentionGate):** Uses decoder (high-level) features to weight encoder (low-level) skip features, focusing on salient regions.
- **Channel Attention:** Squeeze-and-excitation style reweighting of the concatenated decoder + skip features before the final classifier.

The codebase includes both the standard `DeepLabHeadV3Plus` and the attention variant `DeepLabHeadV3PlusWithAttention`; the active head is selected in `modeling.py`.

## Datasets

- **PASCAL VOC** (default): 21 classes, `--dataset voc`, `--year 2012` or `2012_aug`.
- **Cityscapes:** 19 classes, `--dataset cityscapes`.

Data path is set via `--data_root` (default: `./datasets/data`).

## Usage

**Note:** Training relies on external modules `network`, `utils`, `datasets`, and `metrics` (e.g., from a full [DeepLabV3Plus-Pytorch](https://github.com/VainF/DeepLabV3Plus-Pytorch)–style repo). Run from the root of that repository with this project’s `main.py` and `modeling`/`_deeplab` integrated, or adjust imports to match your layout.

### Training

```bash
python main.py --data_root /path/to/data --dataset voc --model deeplabv3plus_mobilenet --total_itrs 30000 --batch_size 16 --val_interval 100
```

### Evaluation only

```bash
python main.py --ckpt checkpoints/best_deeplabv3plus_mobilenet_voc_os16.pth --test_only --dataset voc
```

### Main options

| Option | Default | Description |
|--------|---------|-------------|
| `--data_root` | `./datasets/data` | Dataset root directory |
| `--dataset` | `voc` | `voc` or `cityscapes` |
| `--model` | `deeplabv3plus_mobilenet` | Model name (see `modeling.py`) |
| `--total_itrs` | 30000 | Total training iterations |
| `--lr` | 0.01 | Learning rate |
| `--batch_size` | 16 | Training batch size |
| `--output_stride` | 16 | 8 or 16 |
| `--save_val_results` | False | Save validation images to `./results` |

Logging is done with **Weights & Biases** (wandb); configure `wandb.login()` and `wandb.init()` in `main.py` as needed (e.g., project name, run name, API key from environment).

## Results

Example training and validation curves with the boundary-aware loss (and optional attention) are provided:

- `Train_Loss_Attention_Boundary.png` — Training loss over iterations.
- `Validation_mean_IoU_Attention_Boundary.png` — Validation mean IoU over iterations.

Checkpoints are saved under `checkpoints/` (e.g. `best_*.pth`, `latest_*.pth`).

## Dependencies

- Python 3
- PyTorch
- torchvision
- numpy, tqdm, matplotlib, PIL
- wandb
- Dataset/loader and metric utilities from the parent DeepLab codebase (`datasets`, `metrics`, `utils`, `network`)

## References

- DeepLabV3: [Rethinking Atrous Convolution for Semantic Image Segmentation](https://arxiv.org/abs/1706.05587)
- DeepLabV3+: [Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation](https://arxiv.org/abs/1802.02611)
