# Build (spot, strike, time_to_expiry, rate, implied_vol) -> price datasets for training/eval

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from nn_option_pricer.black_scholes import implied_volatility

FEATURE_COLUMNS = ["spot", "strike", "time_to_expiry", "rate", "implied_vol"]


# Filter a raw option chain down to rows usable for training: valid quotes, positive
# time to expiry, and a self-consistent implied vol.
#
# Restricted to a single option_type: the 5 model features (spot, strike, time_to_expiry,
# rate, implied_vol) carry no call/put flag, so mixing both types would give identical
# inputs for a call and a put with two different target prices.
def clean_option_chain(chain: pd.DataFrame, spot: float, rate: float, option_type: str = "call",
                        min_volume: int = 1, min_price: float = 0.05) -> pd.DataFrame:
    df = chain.copy()
    df["spot"] = spot
    df["rate"] = rate

    # yfinance frequently reports stale/zero bid-ask (delayed or closed-market quotes);
    # use the bid-ask mid when both are live, otherwise fall back to last traded price
    has_live_quote = (df["bid"] > 0) & (df["ask"] > 0)
    df["mid_price"] = np.where(has_live_quote, (df["bid"] + df["ask"]) / 2.0, df["last_price"])

    pre_mask = (
        (df["option_type"] == option_type)
        & (df["time_to_expiry"] > 1e-4)
        & (df["mid_price"] > min_price)
        & (df["volume"].fillna(0) >= min_volume)
    )
    df = df.loc[pre_mask].reset_index(drop=True)

    # yfinance's own impliedVolatility field is often a stale/placeholder value on
    # wide-spread or low-volume contracts (quantized near-zero numbers); recompute a
    # self-consistent implied vol from the market price instead of trusting that field
    df["implied_vol"] = implied_volatility(
        df["mid_price"].to_numpy(), df["spot"].to_numpy(), df["strike"].to_numpy(),
        df["time_to_expiry"].to_numpy(), df["rate"].to_numpy(), option_type=option_type,
    )

    vol_mask = (df["implied_vol"] > 1e-3) & (df["implied_vol"] < 3.0)
    return df.loc[vol_mask].reset_index(drop=True)


# Split a cleaned chain into feature matrix X and price targets y
def build_feature_target_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df["mid_price"].to_numpy(dtype=np.float32)
    return X, y


# Random train/test split over the raw arrays
def train_test_split_arrays(X: np.ndarray, y: np.ndarray, test_size: float = 0.2,
                             seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    n_test = int(n * test_size)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


# Per-feature mean/std for standardizing inputs before feeding the network
class FeatureScaler:
    def __init__(self, X: np.ndarray):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        return X * self.std + self.mean


# torch Dataset wrapping feature/target arrays for use with DataLoader
class OptionPriceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32)).unsqueeze(-1)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]
