import numpy as np
import pandas as pd

def normalize_weights(weights):
    """Rescale weights so they add up to 1 (so 60, 40 and 0.6, 0.4 both work)."""
    weights = np.array(weights, dtype=float)
    if (weights < 0).any() or weights.sum() == 0:
        raise ValueError("Weights must be non-negative and not all zero.")
    return weights / weights.sum()

def get_prices(tickers, start_date):
    """Download daily prices. Returns a table: one row per day, one column per ticker."""
    import yfinance as yf  # imported here so the tests do not need yfinance or internet

    data = yf.download(tickers, start=start_date, auto_adjust=True, progress=False)
    prices = data["Close"]
    if isinstance(prices, pd.Series):            # happens with a single ticker
        prices = prices.to_frame(tickers[0])

    bad = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
    if bad:
        raise ValueError(f"No data found for: {bad}. Check the symbols on finance.yahoo.com.")

    prices = prices[tickers]
    return prices.dropna() 

def get_returns(prices):
    """Daily percentage change of each asset (simple returns)."""
    return prices.pct_change().dropna()

def get_portfolio_returns(returns, weights):
    """Combine the assets into one daily return, using the weights."""
    weights = np.asarray(weights, dtype=float)
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Weights must add up to 1.")
    return returns @ weights                     # weighted sum for each day
