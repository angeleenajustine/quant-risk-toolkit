# Quant Risk Toolkit (WIP)

Python toolkit for measuring portfolio market risk, for any mix of stocks, ETFs, or indexes.

Built with AI assistance (Claude) as a learning project.

## What works now
- Download daily adjusted prices (Yahoo Finance via `yfinance`)
- Calculate daily returns for each asset
- Rescale portfolio weights to add up to 1, so 60/40 and 0.6/0.4 both work
- Combine assets into one daily portfolio return
- Calculate 1-day historical Value at Risk (VaR): the loss exceeded on only 1% of days at 99% confidence
- Calculate Expected Shortfall (ES): the average loss on the days at or beyond the VaR cutoff
- Rolling VaR

## Planned for v0.1
- Charts and an interactive script

## Run the tests
```bash
py -m pip install -r requirements-dev.txt
py -m pytest
```