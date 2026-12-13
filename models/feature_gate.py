import torch
from torch import nn

class FeatureGate(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.gate = nn.Linear(input_dim, input_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, h):

        # Calcul des valeurs de filtrage
        g = self.sigmoid(self.gate(h))

        # Application du filtrage
        h_filtered = h * g

        return h_filtered
