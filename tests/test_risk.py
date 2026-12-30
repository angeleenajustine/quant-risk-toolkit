import numpy as np
import pandas as pd
import pytest

from riskkit.risk import historical_var


def evenly_spaced_returns():
    """200 daily returns from -10.0% to +9.9%, one every 0.1%."""
    return pd.Series(np.arange(-100, 100) / 1000)


def test_historical_var_matches_hand_calculation():
    # The 5th percentile of this data is -0.09005, so VaR is 0.09005
    assert historical_var(evenly_spaced_returns(), 0.95) == pytest.approx(0.09005)


def test_higher_confidence_gives_higher_var():
    r = evenly_spaced_returns()
    assert historical_var(r, 0.99) > historical_var(r, 0.95)