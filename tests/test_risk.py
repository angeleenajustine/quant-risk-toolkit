import numpy as np
import pandas as pd
import pytest

from riskkit.risk import historical_es, historical_var, rolling_var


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

def random_returns():
    """300 made-up daily returns. The seed (0) makes them the same every run."""
    return pd.Series(np.random.default_rng(0).normal(0, 0.01, 300))


def test_rolling_var_waits_for_a_full_window():
    out = rolling_var(random_returns(), 0.99, 250)
    assert out.iloc[:250].isna().all()
    assert not np.isnan(out.iloc[250])


def test_rolling_var_does_not_peek_at_today():
    base = random_returns()
    shocked = base.copy()
    shocked.iloc[-1] = -0.50          # huge loss on the final day
    var_base = rolling_var(base, 0.99, 250).iloc[-1]
    var_shocked = rolling_var(shocked, 0.99, 250).iloc[-1]
    assert var_base == pytest.approx(var_shocked)