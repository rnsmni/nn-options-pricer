# Training loop for the neural SDE asset price model

from __future__ import annotations

import numpy as np
import torch

from nn_option_pricer.models.neural_sde import NeuralSDE

TRADING_DAYS_PER_YEAR = 252.0


# Convert a daily close price series into log-returns and matching log-price levels
def build_training_data(close_prices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    log_prices = np.log(close_prices)
    log_returns = np.diff(log_prices)
    return log_prices[:-1], log_returns


# Fit drift/diffusion nets by Euler-Maruyama maximum likelihood: under discretization,
# r_t ~ Normal(f(y_t) * dt, g(y_t)^2 * dt), so we minimize the Gaussian NLL of observed
# daily log-returns against the model's predicted per-step mean/variance.
def train_neural_sde(close_prices: np.ndarray, epochs: int = 500, lr: float = 1e-3,
                      hidden_size: int = 32, device: str = "cpu") -> tuple[NeuralSDE, dict]:
    log_prices, log_returns = build_training_data(close_prices)
    dt = 1.0 / TRADING_DAYS_PER_YEAR

    y = torch.tensor(log_prices, dtype=torch.float32, device=device).unsqueeze(-1)
    r = torch.tensor(log_returns, dtype=torch.float32, device=device).unsqueeze(-1)

    model = NeuralSDE(hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"nll": []}

    for _ in range(epochs):
        optimizer.zero_grad()

        mean = model.f(None, y) * dt
        std = model.g(None, y) * (dt ** 0.5)
        var = std ** 2

        nll = 0.5 * torch.log(2 * torch.pi * var) + (r - mean) ** 2 / (2 * var)
        loss = nll.mean()

        loss.backward()
        optimizer.step()

        history["nll"].append(float(loss.item()))

    return model, history
