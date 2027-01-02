"""Value at Risk (VaR) and Expected Shortfall (ES) from historical returns."""
import numpy as np


def historical_var(portfolio_returns, confidence):
    """VaR: the loss that is only exceeded on (1 - confidence) of days."""
    cutoff = np.quantile(portfolio_returns, 1 - confidence)   # e.g. the 1st percentile
    return -cutoff       

def historical_es(portfolio_returns, confidence):
    """ES: the average loss on the days that are worse than the VaR cutoff."""
    cutoff = np.quantile(portfolio_returns, 1 - confidence)
    worst_days = portfolio_returns[portfolio_returns <= cutoff]
    return -worst_days.mean()# flip sign: report loss as positive

def rolling_var(portfolio_returns, confidence, window):
    """VaR recalculated every day from the previous `window` days only."""
    cutoff = portfolio_returns.rolling(window).quantile(1 - confidence)
    return -cutoff.shift(1)       # use data up to yesterday, no peeking at today