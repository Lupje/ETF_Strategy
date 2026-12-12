# ETF_Strategy

Backtests of monthly ETF rotation strategies ("every month, the model says which ETF gets the money") against simply holding SPY or QQQ, on EODHD end of day data with dividends and splits.

**Report:** open `report/index.html` in a browser. It is self-contained (data inlined).

## Headline findings (data through 11 December 2026)

1. **Rotation's edge is drawdown control, not return.** Of 2,860 pre-registered rotation variants, 92% beat SPY from 2000 to 2012, but 0.5% beat SPY from 2013 to 2026. Ranking variants on 2000 to 2012 did not predict 2013 to 2026 (rank correlation −0.34 for return). Only drawdown rank persisted (+0.42).
2. **Nothing beat holding QQQ on return since 2013.** Over August 2001 to 2026, the most robust rules (QQQ with a 10 month trend filter, or 50% QQQ held plus 50% HAA) returned about 11.5% a year against 9.1% for SPY and 12.0% for QQQ, with worst drawdowns near −36% to −40% instead of −55% (SPY) and −54% (QQQ).
3. **A trend filter is insurance.** On 17 ETFs from 2000 it cut the worst drawdown for 16 of them but raised the return for only 5.
4. **Leverage plus a trend filter** looks unbeatable since 2010 but fell 64% to 87% through the dot-com crash (synthetic 2x and 3x QQQ, validated against QLD and TQQQ).
5. **The "new money into the pick" plan:** sending monthly deposits into the strongest of 8 ETFs beat buying SPY monthly in only 29% of 17 start years. Sending them to QQQ while it is above its 10 month average, else IEF, beat buying SPY in all 17, but buying QQQ every month beat everything.
6. **Calendar luck is large.** The same rule rebalanced on a different day of the month moves Accelerating Dual Momentum between 10.3% and 15.3% a year, and HAA's worst drawdown between −15% and −36%.

Not investment advice. See the limits section of the report.

## Setup

```bash
pip install -r requirements.txt
export EODHD_API_KEY=your_key      # locally: sent as the api_token query parameter
python research/00_download.py     # downloads and caches ~110 series into data/
```

In the Claude cloud environment the key is stored as a network secret for `eodhd.com` and injected by the proxy as an `Authorization: Bearer` header, so no variable is needed there.

`data/` is git ignored on purpose: this repository is public and EODHD data is licensed to the subscriber. Never commit the key.

## Layout

| Path | What it does |
|---|---|
| `etf/data.py` | EODHD client with a parquet cache (EOD, dividends, splits) |
| `etf/market.py` | Total return price panels; extends ETFs backwards with index funds (VFINX for SPY, VUSTX for TLT, NDX for QQQ, GSCI for DBC, ...); synthetic leveraged series |
| `etf/backtest.py` | Reference engine: month end signal, next day execution, drifting weights, costs, savings plan mode with IRR |
| `etf/fast.py` | Vectorised engine for sweeps, verified against the reference to 1e-13 |
| `etf/strategies.py` | Rules: buy and hold, trend filter, dual momentum (GEM, ADM), rotation top N, VAA, DAA, HAA, GTAA, blends |
| `etf/daily.py` | Daily checked moving average switch with a hysteresis band |
| `etf/metrics.py` | CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, ulcer index, time under water, win rates |
| `research/01_validate.py` | Data checks: adjusted close vs own total return, outliers, proxy tracking |
| `research/02_classics.py` | Published strategies with their published rules |
| `research/04_sweep.py`, `05_sweep_analysis.py` | 2,860 variant grid, in sample 2000 to 2012 vs out of sample 2013 to 2026 |
| `research/06_leverage.py`, `07_leverage_grid.py` | Leverage with trend filters, parameter plateau |
| `research/08_contributions.py` | Monthly savings plans, 17 rolling start years |
| `research/09_robustness.py` | Trend filter on 17 ETFs, rebalance day timing luck, costs, blends |
| `research/10_finalists.py` | Shortlist vs controls: timing luck, rolling 5 years, calendar years |
| `research/11_current_signals.py` | What each rule holds now, and the EUR view |
| `research/12_build_report.py` | Builds `report/index.html` from `report/template.html` and the results |

Rerun everything: run the scripts in `research/` in order, then `12_build_report.py`. Outputs land in `results/`.

## Method notes

* Signals use closes up to and including the signal day; trades happen at the next day's close (no look ahead).
* Costs: 0.10% of the traded amount per trade by default, tested up to 0.50%.
* Before an ETF existed its returns come from a fund or index tracking the same market (correlation 0.96 to 1.00 in the overlap). A few mutual fund days with unadjusted capital gains distributions are zeroed.
* Synthetic leverage: L times the daily return minus (L minus 1) times cash plus 0.8% financing spread, minus 0.95% fee; it comes out slightly below the real QLD, TQQQ, SSO and UPRO.
