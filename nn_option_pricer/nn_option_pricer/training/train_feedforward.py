# Training loop for the feedforward option pricing network

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nn_option_pricer.data.dataset import FeatureScaler, OptionPriceDataset
from nn_option_pricer.models.feedforward import OptionPricingNet


# Train OptionPricingNet on standardized features, tracking train/val MSE per epoch
def train_feedforward_model(X_train: np.ndarray, y_train: np.ndarray,
                             X_val: np.ndarray, y_val: np.ndarray,
                             epochs: int = 200, batch_size: int = 64, lr: float = 1e-3,
                             device: str = "cpu") -> tuple[OptionPricingNet, FeatureScaler, dict]:
    scaler = FeatureScaler(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    train_loader = DataLoader(OptionPriceDataset(X_train_scaled, y_train),
                               batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(OptionPriceDataset(X_val_scaled, y_val),
                             batch_size=batch_size, shuffle=False)

    model = OptionPricingNet(in_features=X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                val_losses.append(loss_fn(preds, yb).item())

        history["train_loss"].append(float(np.mean(train_losses)))
        history["val_loss"].append(float(np.mean(val_losses)))

    return model, scaler, history


# Run the trained model on raw (unscaled) features, returning predictions as a numpy array
def predict(model: OptionPricingNet, scaler: FeatureScaler, X: np.ndarray,
            device: str = "cpu") -> np.ndarray:
    model.eval()
    X_scaled = scaler.transform(X).astype(np.float32)
    with torch.no_grad():
        preds = model(torch.from_numpy(X_scaled).to(device))
    return preds.cpu().numpy().squeeze(-1)
