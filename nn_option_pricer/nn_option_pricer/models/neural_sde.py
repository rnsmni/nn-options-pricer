# Neural SDE (torchsde) model learning the stochastic process underlying asset prices

from __future__ import annotations

import torch
import torch.nn as nn
import torchsde


# Learns drift/diffusion functions of log-price via small MLPs; sdeint integrates the
# resulting Ito SDE. State y is log(price) so simulated paths stay positive after exp().
class NeuralSDE(nn.Module):
    noise_type = "diagonal"
    sde_type = "ito"

    def __init__(self, hidden_size: int = 32):
        super().__init__()
        self.drift_net = nn.Sequential(
            nn.Linear(1, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self.diffusion_net = nn.Sequential(
            nn.Linear(1, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Softplus(),
        )

    # Drift term f(t, y), shape (batch, 1)
    def f(self, t, y):
        return self.drift_net(y)

    # Diffusion term g(t, y), shape (batch, 1) since noise_type="diagonal"
    def g(self, t, y):
        return self.diffusion_net(y) + 1e-4


# Simulate log-price paths from y0 (log spot) over the time grid ts, returning price paths
def simulate_price_paths(model: NeuralSDE, spot: float, ts: torch.Tensor, n_paths: int,
                          device: str = "cpu") -> torch.Tensor:
    y0 = torch.full((n_paths, 1), float(torch.log(torch.tensor(spot))), device=device)
    with torch.no_grad():
        ys = torchsde.sdeint(model, y0, ts, method="euler")
    return torch.exp(ys.squeeze(-1))


# Monte Carlo price a European option from simulated terminal prices under the neural SDE
def price_option_monte_carlo(model: NeuralSDE, spot: float, strike: float, time_to_expiry: float,
                              rate: float, option_type: str = "call", n_paths: int = 4096,
                              n_steps: int = 50, device: str = "cpu") -> float:
    ts = torch.linspace(0.0, time_to_expiry, n_steps, device=device)
    paths = simulate_price_paths(model, spot, ts, n_paths, device=device)
    terminal = paths[-1]

    if option_type == "call":
        payoff = torch.clamp(terminal - strike, min=0.0)
    elif option_type == "put":
        payoff = torch.clamp(strike - terminal, min=0.0)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    discounted = torch.exp(torch.tensor(-rate * time_to_expiry)) * payoff.mean()
    return float(discounted)
