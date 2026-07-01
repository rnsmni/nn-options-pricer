# Black-Scholes baseline pricer for European call and put options

from __future__ import annotations

import numpy as np
from scipy.stats import norm


# Shared d1/d2 terms used by both call and put pricing formulas
def _d1_d2(spot, strike, time_to_expiry, rate, sigma):
    sqrt_t = np.sqrt(time_to_expiry)
    d1 = (np.log(spot / strike) + (rate + 0.5 * sigma ** 2) * time_to_expiry) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return d1, d2


# European call price under Black-Scholes
def bs_call_price(spot, strike, time_to_expiry, rate, sigma):
    spot, strike, time_to_expiry, rate, sigma = (
        np.asarray(spot, dtype=float), np.asarray(strike, dtype=float),
        np.asarray(time_to_expiry, dtype=float), np.asarray(rate, dtype=float),
        np.asarray(sigma, dtype=float),
    )
    d1, d2 = _d1_d2(spot, strike, time_to_expiry, rate, sigma)
    return spot * norm.cdf(d1) - strike * np.exp(-rate * time_to_expiry) * norm.cdf(d2)


# European put price under Black-Scholes
def bs_put_price(spot, strike, time_to_expiry, rate, sigma):
    spot, strike, time_to_expiry, rate, sigma = (
        np.asarray(spot, dtype=float), np.asarray(strike, dtype=float),
        np.asarray(time_to_expiry, dtype=float), np.asarray(rate, dtype=float),
        np.asarray(sigma, dtype=float),
    )
    d1, d2 = _d1_d2(spot, strike, time_to_expiry, rate, sigma)
    return strike * np.exp(-rate * time_to_expiry) * norm.cdf(-d2) - spot * norm.cdf(-d1)


# Dispatch to call or put pricing based on option_type
def bs_price(spot, strike, time_to_expiry, rate, sigma, option_type: str = "call"):
    if option_type == "call":
        return bs_call_price(spot, strike, time_to_expiry, rate, sigma)
    if option_type == "put":
        return bs_put_price(spot, strike, time_to_expiry, rate, sigma)
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


# Solve for implied volatility via bisection given an observed market price
def implied_volatility(market_price, spot, strike, time_to_expiry, rate,
                        option_type: str = "call", tol: float = 1e-6, max_iter: int = 100):
    market_price = np.asarray(market_price, dtype=float)
    spot = np.asarray(spot, dtype=float)
    strike = np.asarray(strike, dtype=float)
    time_to_expiry = np.asarray(time_to_expiry, dtype=float)
    rate = np.asarray(rate, dtype=float)

    # Bracket the vol search between near-zero and 500% annualized vol
    lo = np.full_like(market_price, 1e-4)
    hi = np.full_like(market_price, 5.0)

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        price = bs_price(spot, strike, time_to_expiry, rate, mid, option_type)
        too_high = price > market_price
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)
        if np.all(hi - lo < tol):
            break

    return 0.5 * (lo + hi)
