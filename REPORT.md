# The Self-Pruning Neural Network — Report

## Why an L1 penalty on the sigmoid gates encourages sparsity

Each gate is `g = sigmoid(s)`, where `s` is a learnable score, so `g` is
always in `(0, 1)`. The sparsity loss is `Σ g` (the L1 norm, since all gates
are non-negative).

The key is how the *gradient* of the penalty behaves near zero, compared to
an L2 penalty (`Σ g²`):

- **L2**'s gradient with respect to `g` is `2g`. As `g` approaches 0, this
  gradient also approaches 0 — the "pull" toward zero weakens the closer you
  get, so L2 shrinks values but rarely drives them to *exactly* zero.
- **L1**'s gradient with respect to `g` is a constant (`1`, since `g ≥ 0`
  here) — the penalty pushes every gate down by the same fixed amount per
  step, regardless of how small it already is. This constant pressure is
  what lets gates actually reach zero rather than just approaching it
  asymptotically.

Geometrically, L1's constraint region has corners on the coordinate axes
(where some gates are exactly 0), and loss-function contours are much more
likely to intersect the constraint region exactly at those corners than
they are for L2's smooth, spherical constraint region.

In this implementation, because `g = sigmoid(s)`, the gradient reaching the
underlying parameter `s` is `λ · g(1-g)` — which is small while `g` is near
1 (gate_scores start at 4.0, so g≈0.98 initially) and grows as `g` moves
toward 0.5, before shrinking again near 0. This produces a distinctive
training dynamic: gates move slowly at first, then collapse together in a
fast transition once enough of them cross the sigmoid's midpoint (see
Analysis section).

## Results

<!-- Fill in from your real train.py run's results.json -->

| Lambda | Test Accuracy | Sparsity Level (%) |
|--------|---------------|---------------------|
| [low]  |               |                     |
| [med]  |               |                     |
| [high] |               |                     |

## Gate value distribution

<!-- Embed gate_distribution.png here after running plot_gate_distribution.py -->
![Gate distribution](gate_distribution.png)

A successful run should show a large spike near 0 (pruned connections) and
a separate cluster of gates away from 0 (retained connections).

## Analysis

<!-- Discuss the lambda vs. sparsity vs. accuracy trade-off using your real
numbers. Points to consider, based on the mechanism above:
- Does accuracy degrade smoothly or hold steady until a critical sparsity
  level, then drop sharply?
- Did you observe the slow-start/fast-collapse pattern in gate movement
  described above? At what epoch did sparsity jump?
- What lambda would you pick as the best trade-off, and why? -->
