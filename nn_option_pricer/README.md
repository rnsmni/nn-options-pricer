# nn-option-pricer

Neural network and neural SDE option pricing, benchmarked against a Black-Scholes
baseline on live AAPL options data.

## What's in here

- **Black-Scholes baseline** — closed-form European call/put pricer plus an
  implied-volatility solver (`nn_option_pricer/black_scholes.py`)
- **Feedforward neural network** — prices options from
  `(spot, strike, time_to_expiry, rate, implied_vol)`
  (`nn_option_pricer/models/feedforward.py`,
  `nn_option_pricer/training/train_feedforward.py`)
- **Neural SDE** — a `torchsde`-based model that learns the drift/diffusion of the
  underlying asset's log-price directly from historical returns, then Monte Carlo
  prices options from simulated paths
  (`nn_option_pricer/models/neural_sde.py`,
  `nn_option_pricer/training/train_neural_sde.py`)
- **Live data** — pulls AAPL's spot price, options chain, risk-free rate proxy, and
  price history from `yfinance` (`nn_option_pricer/data/`)
- **Evaluation** — MAE, RMSE, and mean percentage error vs actual market prices
  (`nn_option_pricer/evaluation/metrics.py`)
- **Plots** — Black-Scholes vs neural network vs market price comparison, training
  loss curve, and error distribution (`nn_option_pricer/visualization/plots.py`)

## Project layout

```
nn_option_pricer/
├── nn_option_pricer/        # the package
│   ├── black_scholes.py
│   ├── data/                # yfinance fetching + dataset building
│   ├── models/              # feedforward NN + neural SDE
│   ├── training/            # training loops for both models
│   ├── evaluation/          # MAE / RMSE / % error
│   └── visualization/       # comparison plots
├── scripts/
│   └── run_pipeline.py      # end-to-end entry point
├── tests/
│   └── test_black_scholes.py
├── outputs/                 # generated plots + checkpoints (gitignored)
└── data_cache/              # local data cache (gitignored)
```

## Setup

```bash
cd nn_option_pricer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the demo

```bash
python scripts/run_pipeline.py
```

This pulls live AAPL data, trains the feedforward network and the neural SDE,
prints MAE/RMSE/% error for Black-Scholes vs the neural network, and writes
comparison plots to `outputs/plots/`:

- `price_comparison.png` — market vs Black-Scholes vs neural network price, by strike
- `training_history.png` — feedforward network train/val loss curve
- `error_distribution.png` — pricing error distribution, Black-Scholes vs neural network

Since it hits live market data, prices, metrics, and plots will differ run to run.

## Running the tests

```bash
python -m pytest tests/
```

## Notes on the data

- Only European-style pricing is modeled, but AAPL equity options are American —
  expect some residual gap between Black-Scholes/NN prices and market prices from
  the early-exercise premium.
- The dataset is restricted to calls only. The five model input features (spot,
  strike, time to expiry, rate, implied vol) don't include a call/put flag, so
  mixing both types would map identical inputs to two different target prices.
- Implied volatility is recomputed in-house from the market price rather than
  trusting yfinance's own `impliedVolatility` field, which is frequently a stale or
  placeholder value on wide-spread/low-volume contracts.
