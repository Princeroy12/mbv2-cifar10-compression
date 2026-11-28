# MobileNet-v2 on CIFAR-10 + Custom Quantization Compression

CS6886W – Systems Engineering for Deep Learning, Assignment 2.

Trains a CIFAR-adapted MobileNet-v2 and compresses it with a **hand-written** quantization
pipeline. No `torch.quantization` or other compression library is used. The pipeline does
BN folding, per-channel symmetric weight quantization with MSE clipping, calibrated asymmetric
activation quantization, optional QAT, and **bit-packed in-memory storage**. Sizes are measured
from the bytes the packed model actually holds in RAM/VRAM, not from file size on disk.

## Repository layout
```
src/model.py        MobileNet-v2 (CIFAR variant: stem stride 1, stage-2 stride 1)
src/data.py         CIFAR-10 loaders, normalization, augmentation (crop, flip, cutout)
src/quant.py        Compression: BN folding, quantizers, QAT, bit-packing, memory accounting
src/utils.py        Seeding, evaluation
train.py            Q1 – baseline training
test.py             Q2-Q4 – compress + evaluate + measure (one configuration per call)
sweep.yaml          W&B grid sweep (12 runs)
scripts/run_sweep.sh   Same sweep as a plain bash loop (+3 extra runs)
scripts/smoke_test.py  1-minute correctness check (no dataset needed)
scripts/plot_curves.py Loss/accuracy curves
scripts/summarize.py   Results table + local parallel-coordinates plot
```

## Environment
Tested target: Google Colab (T4 GPU), Python 3.10+, PyTorch ≥ 2.1, torchvision ≥ 0.16, wandb ≥ 0.16.
```bash
pip install -r requirements.txt
python -c "import torch, torchvision, wandb; print(torch.__version__, torchvision.__version__, wandb.__version__)"
```
Exact environment used for the reported results:

| package | version |
|---|---|
| python | 3.13.16 |
| torch | 2.14.1+cu130 |
| torchvision | 0.29.1+cu130 |
| wandb | 0.31.2 |
| CUDA (driver) | 13.0 (580.82.07) |
| GPU | NVIDIA Tesla T4, 15 GB (Google Colab) |

## Seeds
All scripts take `--seed` (default **42**). It seeds `random`, `numpy`, `torch`, CUDA, and the
DataLoader shuffling generator. The activation-calibration loader uses the same seed. cuDNN
benchmark mode is on for speed, so the last digit of the accuracy can vary slightly between GPUs.

## Results (Tesla T4, seed 42)

**Baseline (fp32):** 94.79 % test top-1 after 100 epochs (best epoch 94.81 %), 8.66 MB in memory.
![curves](results/curves.png)

**Final compressed model:** 3-bit weights (inner convs), 8-bit activations, 8-bit depthwise/stem/classifier,
2 QAT epochs, giving **94.56 %** accuracy at **0.965 MB** in memory (**8.98×**).

| metric | value |
|---|---|
| Weight CR | 10.07× (9.34× incl. per-channel scales) |
| Activation CR | 4.00× at 8 bit; best 7.98× at 4 bit (93.45 %) |
| Model CR | 8.98× (8.66 MB → 0.965 MB) |
| Metadata | 67.08 KB (weight scales 66.66 KB + act. qparams 0.41 KB), plus fp32 biases 66.66 KB |

### Sweep (16 runs)
| W bits | A bits | DW bits | QAT epochs | PTQ acc | final acc | Δacc | size MB | model CR | weight CR | act CR |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 8 | 8 | 0 | 94.73 | 94.73 | 0.06 | 2.23 | 3.88 | 4.0 | 4.0 |
| 8 | 8 | 8 | 2 | 94.73 | 94.81 | -0.02 | 2.23 | 3.88 | 4.0 | 4.0 |
| 8 | 6 | 8 | 2 | 94.78 | 94.6 | 0.19 | 2.23 | 3.88 | 4.0 | 5.33 |
| 8 | 4 | 8 | 2 | 90.99 | 93.34 | 1.45 | 2.23 | 3.88 | 4.0 | 7.98 |
| 6 | 8 | 8 | 2 | 94.76 | 94.78 | 0.01 | 1.72 | 5.02 | 5.27 | 4.0 |
| 6 | 6 | 8 | 2 | 94.65 | 94.56 | 0.23 | 1.72 | 5.02 | 5.27 | 5.33 |
| 6 | 4 | 8 | 2 | 90.96 | 93.45 | 1.34 | 1.72 | 5.02 | 5.27 | 7.98 |
| 4 | 8 | 8 | 2 | 94.41 | 94.74 | 0.05 | 1.22 | 7.11 | 7.73 | 4.0 |
| 4 | 8 | 4 | 2 | 94.11 | 94.74 | 0.05 | 1.19 | 7.3 | 7.95 | 4.0 |
| 4 | 6 | 8 | 2 | 94.17 | 94.88 | -0.09 | 1.22 | 7.11 | 7.73 | 5.33 |
| 4 | 4 | 8 | 2 | 90.64 | 93.31 | 1.48 | 1.22 | 7.11 | 7.73 | 7.98 |
| 4 | 4 | 4 | 2 | 89.0 | 93.35 | 1.44 | 1.19 | 7.3 | 7.95 | 7.98 |
| 3 | 8 | 8 | 2 | 89.69 | 94.56 | 0.23 | 0.96 | 8.98 | 10.07 | 4.0 |
| 3 | 6 | 8 | 2 | 89.51 | 94.32 | 0.47 | 0.96 | 8.98 | 10.07 | 5.33 |
| 3 | 4 | 8 | 2 | 82.1 | 92.79 | 2.0 | 0.96 | 8.98 | 10.07 | 7.98 |
| 2 | 8 | 8 | 2 | 20.19 | 18.59 | 76.2 | 0.71 | 12.18 | 14.47 | 4.0 |

![W&B parallel coordinates](results/wandb_parallel_coords.png)

## Reproduce
```bash
# 0. sanity check (~1 min)
python scripts/smoke_test.py

# 1. baseline fp32 training (Q1)
python train.py --epochs 100 --batch_size 128 --lr 0.1 --weight_decay 5e-4 --seed 42 --wandb
python scripts/plot_curves.py            # -> results/curves.png

# 2. a single compression run (same flags as the template repo)
python test.py --weight_quant_bits 8 --activation_quant_bits 8
python test.py --weight_quant_bits 3 --activation_quant_bits 8 --dw_bits 8 --qat_epochs 2 --save_model   # final model

# 3. sweep (Q3) – either W&B agent ...
wandb sweep sweep.yaml
wandb agent <entity>/mbv2-cifar10-compression/<SWEEP_ID>
#    ... or the plain loop (also logs to W&B)
bash scripts/run_sweep.sh

# 4. tables
python scripts/summarize.py               # -> results/summary.md, summary.csv, parallel_coords.png
```

### `test.py` options
| flag | meaning | default |
|---|---|---|
| `--weight_quant_bits` | weight bits of all inner conv layers | 8 |
| `--activation_quant_bits` | bits of every activation fed into a conv / linear | 8 |
| `--first_last_bits` | weight + activation bits of the stem conv and the classifier | 8 |
| `--dw_bits` | weight bits of depthwise convs (0 = same as weights) | 0 |
| `--per_channel` | 1 = per-output-channel weight scales, 0 = per-tensor | 1 |
| `--w_clip` | `mse` (searched clipping) or `max` | mse |
| `--act_percentile` | activation range percentile for calibration | 99.99 |
| `--calib_batches` | calibration batches (×128 images) | 20 |
| `--qat_epochs` | quantization-aware fine-tuning epochs (0 = post-training quantization only) | 0 |
| `--ckpt` | baseline checkpoint | checkpoints/last.pt |

## How sizes are measured
* **Baseline model** = every fp32 parameter plus the BN running mean and variance, at 4 bytes each.
* **Compressed model** = the exact `numel × element_size` of every tensor the packed model holds:
  the bit-packed `uint8` weights, the fp32 per-channel weight scales, the fp32 biases, and the
  fp32 activation scale and zero-point of each quantized tensor. All metadata is included.
* **Weight CR** = fp32 conv/linear weight bytes ÷ packed weight bytes. A second figure,
  `weight_cr_with_scales`, also counts the scales.
* **Activation CR**: forward hooks on every activation quantizer capture each tensor that is
  stored and fed into a conv or linear layer, for one 32×32 image (batch 1). The fp32 cost is
  4 B per element; the quantized cost is `bits/8` B per element (bit-packed). The ratio is
  computed over the sum of all these tensors, and the largest single tensor (the peak) is also
  reported. This is an analytical count: on the GPU the simulation still computes in fp32.
