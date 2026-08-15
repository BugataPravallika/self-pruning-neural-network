# Self-Pruning Neural Network — Run Instructions

## Why you need to run this yourself
This code was built and debugged in a sandboxed environment whose network
access is restricted to a small allowlist (PyPI, npm, GitHub, etc.) and does
**not** include the CIFAR-10 dataset host. So `train.py` was verified for
correctness using synthetic CIFAR-10-shaped data (see `smoke_test.py` and
the "What was verified here" section below) but has **not** been run on the
real CIFAR-10 dataset. You need to run it yourself somewhere with normal
internet access — your laptop, or a free Google Colab notebook, both work
fine since `torchvision.datasets.CIFAR10(download=True)` downloads
automatically the first time it's called.

## How to run
1. Install dependencies: `pip install torch torchvision matplotlib`
2. Run training: `python train.py`
   - This downloads CIFAR-10 automatically (~170MB, one-time).
   - Trains 3 models (one per lambda in `LAMBDAS`), prints per-epoch progress,
     and writes `results.json`, `best_gate_values.pt`, `best_lambda.txt`.
   - On CPU this will take a while (many minutes) because of the epoch count
     needed for gates to cross the pruning threshold — see note below. If you
     have a GPU, move tensors to `.to('cuda')` in `train.py` for a big speedup.
3. Generate the report plot: `python plot_gate_distribution.py`
   - Produces `gate_distribution.png`.
4. Fill in the real numbers from `results.json` into `REPORT.md`, and embed
   `gate_distribution.png`. 

## What was verified in this sandbox (not real CIFAR-10 results)
`smoke_test.py` runs the exact same model/loss/training code on synthetic,
CIFAR-10-shaped random data with a known linear decision boundary, purely to
confirm the pipeline itself is correct:
- Classification loss decreases (the network learns).
- Gradients flow into both `weight` and `gate_scores` (verified directly).
- Increasing lambda increases the fraction of pruned gates (verified:
  1e-4 -> 83.8%, 1e-3 -> 94.5%, 1e-2 -> 99.0% sparsity on the synthetic set).

**Do not use these numbers in your report or case study submission** — they
are from random synthetic data, not CIFAR-10, and exist only to prove the
code works. Replace them with your own `train.py` run on real CIFAR-10.

## Important tuning note (worth understanding for your interview)
`gate_scores` is initialized at 4.0, so gates start at sigmoid(4) ≈ 0.98 —
deep in the saturated region of the sigmoid, where its derivative
(`sigmoid'(x) = sigmoid(x)(1-sigmoid(x))`) is small (~0.018 there). This
means the sparsity loss's gradient into `gate_scores` is tiny at the start
of training, so:
- `gate_scores` needs a **higher learning rate** than the rest of the
  network (see `GATE_LR` in `train.py`) to move at a reasonable pace.
- Even then, gates move slowly at first and then **collapse together in a
  fast "phase transition"** once enough of them cross the sigmoid's
  midpoint — you'll likely see sparsity jump from near-0% to >90% within
  just a few epochs, rather than increasing smoothly. This is real,
  reproducible behavior (confirmed in the synthetic smoke test), not a
  quirk of one run — and it's worth a sentence in your report's analysis
  section since it's a genuine characteristic of sigmoid-gated pruning.
- If you don't see any pruning at all in your real run, increase `EPOCHS`
  or `GATE_LR` before assuming something is broken.

## Files
- `prunable_linear.py` — the PrunableLinear layer (Part 1)
- `losses.py` — sparsity loss + total loss (Part 2)
- `model.py` — SelfPruningNet built from PrunableLinear layers
- `train.py` — **the real script to run** for actual CIFAR-10 results (Part 3)
- `smoke_test.py` — synthetic-data correctness check only, not for submission
- `plot_gate_distribution.py` — generates the required histogram
- `REPORT.md` — report template; fill in your real results
