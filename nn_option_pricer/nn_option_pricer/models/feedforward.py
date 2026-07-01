# Feedforward neural network that prices options from (spot, strike, time_to_expiry, rate, implied_vol)

from __future__ import annotations

import torch
import torch.nn as nn


class OptionPricingNet(nn.Module):
    # in_features=5 corresponds to (spot, strike, time_to_expiry, rate, implied_vol)
    def __init__(self, in_features: int = 5, hidden_sizes: tuple[int, ...] = (64, 64, 32),
                 dropout: float = 0.1):
        super().__init__()

        layers: list[nn.Module] = []
        prev_size = in_features
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, 1))
        # Softplus keeps predicted prices non-negative, matching real option prices
        layers.append(nn.Softplus())

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
