import numpy as np
import pandas as pd
import pytest

from riskkit.risk import historical_es, historical_var


def evenly_spaced_returns():
    """200 daily returns from -10.0% to +9.9%, one every 0.1%."""
    return pd.Series(np.arange(-100, 100) / 1000)


def test_historical_var_matches_hand_calculation():
    # The 5th percentile of this data is -0.09005, so VaR is 0.09005
    assert historical_var(evenly_spaced_returns(), 0.95) == pytest.approx(0.09005)


def test_higher_confidence_gives_higher_var():
    r = evenly_spaced_returns()
    assert historical_var(r, 0.99) > historical_var(r, 0.95)
    
def test_historical_es_matches_hand_calculation():
    # The VaR cutoff is -0.09005. The days at or below it are -10.0% ... -9.1%,
    # which is 10 days averaging -9.55%, so ES is 0.0955.
    assert historical_es(evenly_spaced_returns(), 0.95) == pytest.approx(0.0955)


def test_es_is_at_least_var():
    r = evenly_spaced_returns()
    for c in (0.90, 0.95, 0.99):
        assert historical_es(r, c) >= historical_var(r, c)