# Tests for the Black-Scholes baseline pricer

import numpy as np

from nn_option_pricer.black_scholes import bs_call_price, bs_put_price, implied_volatility


# Textbook example: S=100, K=100, T=1, r=0.05, sigma=0.2 -> call ~10.45
def test_bs_call_known_value():
    price = bs_call_price(100.0, 100.0, 1.0, 0.05, 0.2)
    assert np.isclose(price, 10.4506, atol=1e-3)


# Put-call parity: C - P = S - K * exp(-rT)
def test_put_call_parity():
    spot, strike, t, r, sigma = 100.0, 95.0, 0.5, 0.03, 0.25
    call = bs_call_price(spot, strike, t, r, sigma)
    put = bs_put_price(spot, strike, t, r, sigma)
    assert np.isclose(call - put, spot - strike * np.exp(-r * t), atol=1e-6)


# Implied vol solver should recover the sigma used to generate the price
def test_implied_volatility_roundtrip():
    spot, strike, t, r, true_sigma = 100.0, 105.0, 0.75, 0.04, 0.3
    price = bs_call_price(spot, strike, t, r, true_sigma)
    recovered = implied_volatility(price, spot, strike, t, r, option_type="call")
    assert np.isclose(recovered, true_sigma, atol=1e-4)


# Works on vectorized (array) inputs, not just scalars
def test_vectorized_inputs():
    spots = np.array([90.0, 100.0, 110.0])
    strikes = np.array([100.0, 100.0, 100.0])
    prices = bs_call_price(spots, strikes, 1.0, 0.05, 0.2)
    assert prices.shape == (3,)
    assert np.all(np.diff(prices) > 0)
