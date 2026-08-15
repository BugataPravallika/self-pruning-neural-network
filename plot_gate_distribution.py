"""
Generates the gate-value distribution plot required in the report.
Run this AFTER train.py has finished (it reads results.json and
best_gate_values.pt, both written by train.py).
"""
import json
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    with open("best_lambda.txt") as f:
        best_lam = f.read().strip()

    gate_values = torch.load("best_gate_values.pt").numpy()

    plt.figure(figsize=(8, 5))
    plt.hist(gate_values, bins=60, color="#3b6fa0", edgecolor="black", linewidth=0.3)
    plt.axvline(0.01, color="red", linestyle="--", linewidth=1,
                label="pruning threshold (0.01)")
    plt.xlabel("Gate value (sigmoid(gate_scores))")
    plt.ylabel("Count")
    plt.title(f"Distribution of final gate values (lambda={best_lam})")
    plt.legend()
    plt.tight_layout()
    plt.savefig("gate_distribution.png", dpi=150)
    print("Saved gate_distribution.png")


if __name__ == "__main__":
    main()
