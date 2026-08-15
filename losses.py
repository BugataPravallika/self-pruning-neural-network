import torch
from prunable_linear import PrunableLinear


def sparsity_loss(model):
    """
    Sum of all gate values (L1 norm) across every PrunableLinear layer
    in the model. Since gates are in (0,1) (post-sigmoid), they are always
    non-negative, so summing them directly IS the L1 norm -- no need for
    torch.abs().

    Minimizing this term pushes gate_scores toward large negative values,
    which pushes sigmoid(gate_scores) -> 0, i.e. "prunes" that weight.
    """
    total = 0.0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            total = total + module.get_gates().sum()
    return total


def total_loss(outputs, targets, model, lam, ce_loss_fn=None):
    """
    Total Loss = ClassificationLoss + lambda * SparsityLoss
    """
    if ce_loss_fn is None:
        ce_loss_fn = torch.nn.CrossEntropyLoss()

    ce = ce_loss_fn(outputs, targets)
    sparse = sparsity_loss(model)
    return ce + lam * sparse, ce.item(), sparse.item()
