import torch
import torch.nn as nn
import math


class PrunableLinear(nn.Module):
    """
    A Linear layer where each weight has a learnable "gate" that controls
    whether that connection is active. Gates are sigmoid(gate_scores), so
    they're always in (0, 1). During training, an L1 penalty on the gates
    (applied outside this class, in the loss function) pushes many gates to 0,
    effectively pruning those connections.
    """

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight parameter, same as nn.Linear
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

        # Gate scores: same shape as weight. Initialized so that
        # sigmoid(gate_scores) starts near 1 (i.e. "all connections active"
        # at the start of training -- the network prunes down from there).
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        # Same init as nn.Linear for weight
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

        # Initialize gate_scores to a positive constant so sigmoid(gate_scores)
        # starts close to 1 (e.g. sigmoid(4) ~ 0.982). This means training
        # starts with an almost-fully-connected network and prunes down,
        # rather than starting mostly pruned.
        nn.init.constant_(self.gate_scores, 4.0)

    def get_gates(self):
        """Return the current gate values (0,1), used for the sparsity loss
        and for evaluating sparsity level."""
        return torch.sigmoid(self.gate_scores)

    def forward(self, x):
        gates = self.get_gates()                  # (out_features, in_features)
        pruned_weight = self.weight * gates        # element-wise gating
        return nn.functional.linear(x, pruned_weight, self.bias)
