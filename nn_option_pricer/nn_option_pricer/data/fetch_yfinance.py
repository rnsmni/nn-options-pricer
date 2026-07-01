# Pull AAPL options chain, spot price, risk-free rate proxy, and price history from yfinance

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import yfinance as yf


# Current spot price for the underlying ticker
def get_spot_price(ticker: str = "AAPL") -> float:
    tk = yf.Ticker(ticker)
    hist = tk.history(period="1d")
    return float(hist["Close"].iloc[-1])


# Risk-free rate proxy from the 13-week Treasury bill yield (^IRX quotes in percent)
def get_risk_free_rate() -> float:
    tk = yf.Ticker("^IRX")
    hist = tk.history(period="5d")
    return float(hist["Close"].iloc[-1]) / 100.0


# Full options chain (calls + puts) across all listed expiries, flattened into one DataFrame
def get_option_chain(ticker: str = "AAPL", max_expiries: int | None = None) -> pd.DataFrame:
    tk = yf.Ticker(ticker)
    expiries = tk.options
    if max_expiries is not None:
        expiries = expiries[:max_expiries]

    today = dt.date.today()
    rows = []
    for expiry in expiries:
        chain = tk.option_chain(expiry)
        expiry_date = dt.datetime.strptime(expiry, "%Y-%m-%d").date()
        time_to_expiry = (expiry_date - today).days / 365.0

        calls = chain.calls.copy()
        calls["option_type"] = "call"
        puts = chain.puts.copy()
        puts["option_type"] = "put"

        for df in (calls, puts):
            df["expiry"] = expiry
            df["time_to_expiry"] = time_to_expiry
            rows.append(df)

    combined = pd.concat(rows, ignore_index=True)
    combined = combined.rename(columns={"impliedVolatility": "implied_vol", "lastPrice": "last_price"})
    return combined[[
        "contractSymbol", "expiry", "time_to_expiry", "strike", "option_type",
        "last_price", "bid", "ask", "implied_vol", "volume", "openInterest",
    ]]


# Historical daily close prices for the underlying, used to fit the neural SDE
def get_price_history(ticker: str = "AAPL", period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    tk = yf.Ticker(ticker)
    hist = tk.history(period=period, interval=interval)
    return hist[["Close"]].rename(columns={"Close": "close"})
