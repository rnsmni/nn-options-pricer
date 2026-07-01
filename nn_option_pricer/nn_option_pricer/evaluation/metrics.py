# Evaluation metrics: MAE, RMSE, and percentage pricing error vs actual market prices

from __future__ import annotations

import numpy as np


# Mean absolute error between predicted and actual prices
def mae(predicted: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean(np.abs(predicted - actual)))


# Root mean squared error between predicted and actual prices
def rmse(predicted: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sqrt(np.mean((predicted - actual) ** 2)))


# Mean absolute percentage error vs actual market prices, in percent
def mean_pct_error(predicted: np.ndarray, actual: np.ndarray, eps: float = 1e-6) -> float:
    return float(np.mean(np.abs(predicted - actual) / (np.abs(actual) + eps)) * 100.0)


# Bundle all headline metrics for a set of predictions against actual market prices
def evaluate_predictions(predicted: np.ndarray, actual: np.ndarray) -> dict:
    return {
        "mae": mae(predicted, actual),
        "rmse": rmse(predicted, actual),
        "mean_pct_error": mean_pct_error(predicted, actual),
    }
