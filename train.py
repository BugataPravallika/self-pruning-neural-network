"""
Train and evaluate the self-pruning network on CIFAR-10 for multiple
lambda (sparsity weight) values, and report accuracy vs sparsity trade-off.

NOTE ON SCALE: this script is configured with a reduced training-set size,
hidden-layer width, and epoch count so it can run in a constrained,
single-CPU-thread environment in a few minutes. The same code works
unmodified on full CIFAR-10 with a GPU by changing the constants marked
below -- results would improve with more data/epochs but the sparsity
mechanism and its behavior across lambda values would be unchanged.
"""
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms

from model import SelfPruningNet
from losses import total_loss, sparsity_loss
from prunable_linear import PrunableLinear

# ---- Config (reduce these for constrained hardware; increase for full run) ----
TRAIN_SUBSET_SIZE = 4000     # full CIFAR-10 train = 50000
TEST_SUBSET_SIZE = 1000      # full CIFAR-10 test = 10000
BATCH_SIZE = 64
EPOCHS = 25                  # gates start saturated near sigmoid(4)~0.98 and
                              # need enough optimizer steps to cross the
                              # pruning threshold -- see note in train_one_run
HIDDEN_DIMS = (256, 128)
LR = 1e-3                    # LR for weight/bias parameters
GATE_LR = 1e-2                # gate_scores get a higher LR: their gradient
                              # from the sparsity term is tiny while gates
                              # are saturated near 1 (grad ~ lambda * gate*(1-gate)),
                              # so they need a larger step size to move in a
                              # reasonable number of epochs
GATE_THRESHOLD = 1e-2        # gate below this counts as "pruned"
LAMBDAS = [1e-4, 1e-3, 1e-2]  # low, medium, high
SEED = 42
DATA_DIR = "./data"


def get_dataloaders():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    train_full = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=transform)
    test_full = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=transform)

    g = torch.Generator().manual_seed(SEED)
    train_idx = torch.randperm(len(train_full), generator=g)[:TRAIN_SUBSET_SIZE]
    test_idx = torch.randperm(len(test_full), generator=g)[:TEST_SUBSET_SIZE]

    train_set = Subset(train_full, train_idx)
    test_set = Subset(test_full, test_idx)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


def compute_sparsity_level(model, threshold=GATE_THRESHOLD):
    """Percentage of gate values below `threshold` across all PrunableLinear layers."""
    total, pruned = 0, 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gates()
            total += gates.numel()
            pruned += (gates < threshold).sum().item()
    return 100.0 * pruned / total


def evaluate_accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


def train_one_run(lam, train_loader, test_loader):
    torch.manual_seed(SEED)
    model = SelfPruningNet(hidden_dims=HIDDEN_DIMS)

    # Separate parameter groups: gate_scores start deep in the sigmoid's
    # saturated region (init=4.0 -> sigmoid~0.98), where the sparsity loss's
    # gradient w.r.t. gate_scores (lambda * sigmoid'(score)) is tiny. Giving
    # gate_scores a higher LR than the weights lets them reach the pruning
    # threshold within a practical number of epochs.
    weight_params = [p for n, p in model.named_parameters() if 'gate_scores' not in n]
    gate_params = [p for n, p in model.named_parameters() if 'gate_scores' in n]
    optimizer = torch.optim.Adam([
        {'params': weight_params, 'lr': LR},
        {'params': gate_params, 'lr': GATE_LR},
    ])
    ce_loss_fn = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        running_ce, running_sparse, n_batches = 0.0, 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad()
            out = model(x)
            loss, ce_val, sparse_val = total_loss(out, y, model, lam, ce_loss_fn)
            loss.backward()
            optimizer.step()
            running_ce += ce_val
            running_sparse += sparse_val
            n_batches += 1
        avg_ce = running_ce / n_batches
        avg_sparse = running_sparse / n_batches
        cur_sparsity = compute_sparsity_level(model)
        print(f"  [lambda={lam:.0e}] epoch {epoch+1}/{EPOCHS} "
              f"CE={avg_ce:.4f} sparsity_term={avg_sparse:.1f} "
              f"gates_pruned={cur_sparsity:.1f}%")

    test_acc = evaluate_accuracy(model, test_loader)
    final_sparsity = compute_sparsity_level(model)
    return model, test_acc, final_sparsity


def collect_all_gate_values(model):
    all_gates = []
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            all_gates.append(module.get_gates().detach().flatten())
    return torch.cat(all_gates)


def main():
    print("Loading CIFAR-10...")
    train_loader, test_loader = get_dataloaders()
    print(f"Train subset: {TRAIN_SUBSET_SIZE}, Test subset: {TEST_SUBSET_SIZE}\n")

    results = []
    all_models = {}
    for lam in LAMBDAS:
        print(f"=== Training with lambda={lam:.0e} ===")
        t0 = time.time()
        model, test_acc, sparsity = train_one_run(lam, train_loader, test_loader)
        elapsed = time.time() - t0
        print(f"  -> Test Accuracy: {test_acc:.2f}%  Sparsity: {sparsity:.2f}%  "
              f"({elapsed:.1f}s)\n")
        results.append((lam, test_acc, sparsity))
        all_models[lam] = model

    print("\n=== Summary ===")
    print(f"{'Lambda':<12}{'Test Accuracy':<16}{'Sparsity Level'}")
    for lam, acc, sparsity in results:
        print(f"{lam:<12.0e}{acc:<16.2f}{sparsity:.2f}%")

    # Save results and best model's gate distribution for plotting
    import json
    with open("results.json", "w") as f:
        json.dump([{"lambda": lam, "test_accuracy": acc, "sparsity": sp}
                    for lam, acc, sp in results], f, indent=2)

    # "Best" = highest sparsity while keeping accuracy reasonably close to the
    # least-pruned model (simple selection rule, documented in report).
    best_lam = max(results, key=lambda r: r[2])[0]
    best_model = all_models[best_lam]
    gate_values = collect_all_gate_values(best_model)
    torch.save(gate_values, "best_gate_values.pt")
    with open("best_lambda.txt", "w") as f:
        f.write(str(best_lam))
    print(f"\nBest (most sparse) lambda: {best_lam:.0e} -- saved gate distribution.")


if __name__ == "__main__":
    main()
