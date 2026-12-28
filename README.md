# MiniResNet

Compact Residual Network (ResNet) architectures under **5M parameters** (less than half of [ResNet-18](https://arxiv.org/pdf/1512.03385.pdf)'s 11.2M parameters) trained on CIFAR-10. Through controlled ablations across data augmentation, normalization, cosine warmup schedules, pooling layers, and channel width reduction, test accuracy improves from **75.1%** to **83.2%** on a custom held-out test set while staying under the 5M parameter budget.

## Results

| Experiment | Custom Test Acc | Code | Checkpoint |
| --- | ---: | --- | --- |
| Baseline MiniResNet `[1, 1, 1, 1]` | 75.1% | [`miniresnet-baseline.ipynb`](notebooks/miniresnet-baseline.ipynb) | — |
| AutoAugment | 77.1% | [`run.py`](miniresnet/run.py) | [`ckpt_auto_augment_cifar_10_40_epochs.pth`](miniresnet/checkpoint/ckpt_auto_augment_cifar_10_40_epochs.pth) |
| AutoAugment + Normalization | 77.2% | [`run.py`](miniresnet/run.py) | [`ckpt_auto_augment_cifar_10_40_epochs_normalize.pth`](miniresnet/checkpoint/ckpt_auto_augment_cifar_10_40_epochs_normalize.pth) |
| AutoAugment + Cosine Warmup | 78.2% | [`run.py`](miniresnet/run.py) | [`ckpt_auto_augment_cifar_10_40_epochs_cosine_warmup.pth`](miniresnet/checkpoint/ckpt_auto_augment_cifar_10_40_epochs_cosine_warmup.pth) |
| AutoAugment + Cosine Warmup (Resumed) | 78.7% | [`run.py`](miniresnet/run.py) | [`ckpt_auto_augment_cifar_10_40_epochs_cosine_warmup_resume.pth`](miniresnet/checkpoint/ckpt_auto_augment_cifar_10_40_epochs_cosine_warmup_resume.pth) |
| Sharpness Factor 4.5 | 78.2% | [`miniresnet-sharpness.ipynb`](notebooks/miniresnet-sharpness.ipynb) | — |
| Max Pooling | 82.2% | [`miniresnet-max-pooling.ipynb`](notebooks/miniresnet-max-pooling.ipynb) | — |
| **Channel Reduction** | **83.2%** | [`miniresnet-channels.ipynb`](notebooks/miniresnet-channels.ipynb) | — |

## Quickstart

### Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Script-Based Training & Evaluation

Run from the `miniresnet/` directory:

```bash
cd miniresnet
python run.py
```

Experiments are configured in the `__main__` block of [`miniresnet/run.py`](miniresnet/run.py):

```python
if __name__ == "__main__":
    EXPERIMENT = "auto_augment_cifar_10_40_epochs"
    augment_config = augment_data_auto_config
    optimizer_config = get_optimizers

    main(EXPERIMENT, augment_config, optimizer_config)
```

- **Resuming from a checkpoint:** pass `resume=True` to `main(...)`.
- **Evaluating a saved checkpoint:** call `main_test(EXPERIMENT, augment_config, optimizer_config, resume=True)`.

### Notebook-Based Ablations

Open any notebook under `notebooks/` and execute cells top-down to reproduce the architecture search, pooling, sharpness, channel-reduction, and error-analysis experiments.

## Repository Structure

```text
.
├── miniresnet/
│   ├── model.py           # ResidualBlock and MiniResNet architecture definitions
│   ├── process.py         # CIFAR-10 preprocessing and AutoAugment pipelines
│   ├── config.py          # Training and data configuration helpers
│   ├── param_search.py    # Hyperparameter search utilities
│   ├── run.py             # Training, checkpointing, resuming, and evaluation entrypoint
│   └── checkpoint/        # Saved PyTorch model checkpoints (.pth)
├── notebooks/
│   ├── miniresnet-baseline.ipynb      # Baseline [1,1,1,1] architecture
│   ├── miniresnet-block-search.ipynb  # Residual blocks-per-layer sweep
│   ├── miniresnet-sharpness.ipynb     # Image sharpness augmentation ablation
│   ├── miniresnet-max-pooling.ipynb   # Pooling layer ablation
│   ├── miniresnet-channels.ipynb      # Channel-width reduction ablation (83.2%)
│   ├── error_analysis.ipynb           # Per-class confusion and failure analysis
│   └── plotting.ipynb                 # Training/validation curve visualizations
├── data/                  # Custom test set, inference CSVs, and training/validation curves
└── requirements.txt
```

## License

[MIT](LICENSE)
