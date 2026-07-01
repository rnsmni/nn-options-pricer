# Entry point: fetch data, train models, evaluate, and generate comparison plots

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nn_option_pricer.black_scholes import bs_price
from nn_option_pricer.data.dataset import (
    build_feature_target_arrays,
    clean_option_chain,
    train_test_split_arrays,
)
from nn_option_pricer.data.fetch_yfinance import (
    get_option_chain,
    get_price_history,
    get_risk_free_rate,
    get_spot_price,
)
from nn_option_pricer.evaluation.metrics import evaluate_predictions
from nn_option_pricer.models.neural_sde import price_option_monte_carlo
from nn_option_pricer.training.train_feedforward import predict, train_feedforward_model
from nn_option_pricer.training.train_neural_sde import train_neural_sde
from nn_option_pricer.visualization.plots import (
    plot_error_distribution,
    plot_price_comparison,
    plot_simulated_paths,
    plot_training_history,
)

TICKER = "AAPL"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")


def main() -> None:
    # 1. Pull real AAPL market data
    spot = get_spot_price(TICKER)
    rate = get_risk_free_rate()
    raw_chain = get_option_chain(TICKER, max_expiries=6)
    price_history = get_price_history(TICKER, period="2y")

    # 2. Build a clean supervised dataset from the option chain
    chain = clean_option_chain(raw_chain, spot=spot, rate=rate)
    X, y = build_feature_target_arrays(chain)
    X_train, X_test, y_train, y_test = train_test_split_arrays(X, y)

    # 3. Train the feedforward network
    model, scaler, history = train_feedforward_model(X_train, y_train, X_test, y_test)
    plot_training_history(history, os.path.join(PLOTS_DIR, "training_history.png"))

    # 4. Price the test set with both Black-Scholes and the trained network
    nn_prices = predict(model, scaler, X_test)
    bs_prices = bs_price(
        X_test[:, 0], X_test[:, 1], X_test[:, 2], X_test[:, 3], X_test[:, 4],
    )

    # 5. Evaluate both pricers against actual market mid-prices
    nn_metrics = evaluate_predictions(nn_prices, y_test)
    bs_metrics = evaluate_predictions(bs_prices, y_test)
    print("Black-Scholes metrics:", bs_metrics)
    print("Neural Network metrics:", nn_metrics)

    # 6. Comparison plots against strike for the nearest expiry in the test set
    plot_price_comparison(
        X_test[:, 1], bs_prices, nn_prices, y_test,
        title=f"{TICKER} Option Prices: BS vs NN vs Market",
        save_path=os.path.join(PLOTS_DIR, "price_comparison.png"),
    )
    plot_error_distribution(
        bs_prices - y_test, nn_prices - y_test,
        save_path=os.path.join(PLOTS_DIR, "error_distribution.png"),
    )

    # 7. Fit the neural SDE to historical AAPL prices and simulate forward paths
    sde_model, sde_history = train_neural_sde(price_history["close"].to_numpy())
    print("Neural SDE final NLL:", sde_history["nll"][-1])

    sample_option = chain.iloc[0]
    sde_price = price_option_monte_carlo(
        sde_model, spot=spot, strike=float(sample_option["strike"]),
        time_to_expiry=float(sample_option["time_to_expiry"]), rate=rate,
        option_type=sample_option["option_type"],
    )
    print(f"Neural SDE Monte Carlo price for sample option: {sde_price:.4f} "
          f"(market mid: {sample_option['mid_price']:.4f})")


if __name__ == "__main__":
    main()
