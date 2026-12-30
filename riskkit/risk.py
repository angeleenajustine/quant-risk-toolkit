"""Value at Risk (VaR) from historical returns."""
import numpy as np


def historical_var(portfolio_returns, confidence):
    """VaR: the loss that is only exceeded on (1 - confidence) of days."""
    cutoff = np.quantile(portfolio_returns, 1 - confidence)   # e.g. the 1st percentile
    return -cutoff                                            # flip sign: report loss as positive