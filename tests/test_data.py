import numpy as np
import pandas as pd
import pytest

from riskkit.data import get_portfolio_returns, get_returns, normalize_weights

# ------------------------------------------------------------- returns
def test_get_returns_matches_hand_calculation():
    prices = pd.DataFrame({"A": [100, 110, 99]})
    returns = get_returns(prices)
    assert list(returns["A"]) == pytest.approx([0.10, -0.10])


# ------------------------------------------------------------- weights
def test_normalize_weights_accepts_percentages():
    assert list(normalize_weights([60, 40])) == pytest.approx([0.6, 0.4])


def test_normalize_weights_rejects_negatives():
    with pytest.raises(ValueError):
        normalize_weights([60, -10])


def test_normalize_weights_rejects_all_zeros():
    with pytest.raises(ValueError):
        normalize_weights([0, 0])


# ------------------------------------------------------------- portfolio returns
def test_portfolio_return_is_weighted_sum():
    # uneven weights, so swapping them by mistake would fail the test
    returns = pd.DataFrame({"A": [0.02, 0.04], "B": [0.00, 0.02]})
    port = get_portfolio_returns(returns, [0.75, 0.25])
    assert list(port) == pytest.approx([0.015, 0.035])


def test_weights_must_add_up_to_one():
    returns = pd.DataFrame({"A": [0.01], "B": [0.02]})
    with pytest.raises(ValueError):
        get_portfolio_returns(returns, [0.5, 0.2])
