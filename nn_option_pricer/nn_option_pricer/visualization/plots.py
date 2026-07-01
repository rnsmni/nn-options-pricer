# Plots comparing Black-Scholes, neural network, and actual market option prices

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

# Price vs strike: BS, NN, and actual market mid-prices side by side for one expiry
def plot_price_comparison(strikes: np.ndarray, bs_prices: np.ndarray, nn_prices: np.ndarray,
                           market_prices: np.ndarray, title: str, save_path: str) -> None:
    order = np.argsort(strikes)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(strikes[order], market_prices[order], "o-", label="Market", color="black")
    ax.plot(strikes[order], bs_prices[order], "s--", label="Black-Scholes", color="tab:blue")
    ax.plot(strikes[order], nn_prices[order], "^--", label="Neural Network", color="tab:orange")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Option Price")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# Train/val loss curves for the feedforward network
def plot_training_history(history: dict, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["train_loss"], label="Train Loss")
    ax.plot(history["val_loss"], label="Val Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Feedforward NN Training History")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# Histogram of pricing errors vs market price, comparing BS and NN side by side
def plot_error_distribution(bs_errors: np.ndarray, nn_errors: np.ndarray, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(bs_errors, bins=30, alpha=0.6, label="Black-Scholes Error")
    ax.hist(nn_errors, bins=30, alpha=0.6, label="Neural Network Error")
    ax.set_xlabel("Pricing Error (Predicted - Market)")
    ax.set_ylabel("Count")
    ax.set_title("Pricing Error Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# Sample simulated price paths from the fitted neural SDE
def plot_simulated_paths(ts: np.ndarray, paths: np.ndarray, save_path: str, n_show: int = 20) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for i in range(min(n_show, paths.shape[1])):
        ax.plot(ts, paths[:, i], alpha=0.6, linewidth=1)
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Simulated Price")
    ax.set_title("Neural SDE Simulated Price Paths")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
