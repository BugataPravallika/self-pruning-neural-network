"""
SMOKE TEST ONLY -- not a substitute for the real CIFAR-10 run.

This sandbox's network egress is restricted and cannot reach the CIFAR-10
host, so this script uses synthetic, CIFAR-10-shaped data (3x32x32 images,
10 classes) with a learnable linear structure, purely to verify that:
  1. The model trains and loss decreases
  2. Higher lambda produces higher sparsity
  3. Accuracy degrades as lambda increases (expected trade-off)

Run train.py (unmodified) in an environment with normal internet access
(local machine / Google Colab) to get real CIFAR-10 numbers for the report.
"""
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from model import SelfPruningNet
from losses import total_loss
from train import compute_sparsity_level, evaluate_accuracy, train_one_run
import train as train_module


def make_synthetic_cifar_like(n_samples, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n_samples, 3, 32, 32, generator=g)
    # deterministic linear projection -> class label, so there IS learnable
    # structure (otherwise accuracy would be meaningless noise regardless of lambda)
    w_true = torch.randn(3 * 32 * 32, 10, generator=g)
    logits = x.flatten(1) @ w_true
    y = logits.argmax(dim=1)
    return TensorDataset(x, y)


def main():
    train_ds = make_synthetic_cifar_like(800, seed=1)
    test_ds = make_synthetic_cifar_like(200, seed=2)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    # monkey-patch small model/epoch settings for a fast smoke test
    train_module.HIDDEN_DIMS = (64, 32)
    train_module.EPOCHS = 120

    print(f"{'Lambda':<12}{'Test Accuracy':<16}{'Sparsity Level'}")
    for lam in [1e-4, 1e-3, 1e-2]:
        model, acc, sparsity = train_one_run(lam, train_loader, test_loader)
        print(f"{lam:<12.0e}{acc:<16.2f}{sparsity:.2f}%")


if __name__ == "__main__":
    main()
