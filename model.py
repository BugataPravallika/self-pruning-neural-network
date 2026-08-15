import torch
import torch.nn as nn
from prunable_linear import PrunableLinear


class SelfPruningNet(nn.Module):
    """
    Feed-forward network for CIFAR-10 classification, built entirely from
    PrunableLinear layers so every weight has an associated gate.

    Input: flattened CIFAR-10 image (3*32*32 = 3072)
    Output: 10 class logits
    """

    def __init__(self, input_dim=3 * 32 * 32, hidden_dims=(256, 128), num_classes=10):
        super().__init__()
        dims = [input_dim] + list(hidden_dims)
        layers = []
        for i in range(len(dims) - 1):
            layers.append(PrunableLinear(dims[i], dims[i + 1]))
        self.hidden_layers = nn.ModuleList(layers)
        self.output_layer = PrunableLinear(dims[-1], num_classes)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.flatten(x)
        for layer in self.hidden_layers:
            x = self.relu(layer(x))
        return self.output_layer(x)
