# ETF_Strategy

Backtests of monthly ETF rotation strategies ("every month, the model says which ETF gets the money") against simply holding SPY or QQQ, on EODHD end of day data with dividends and splits.

**Reports:** open `report/index.html` (part one, rotation) and `report/efficiency.html` (part two, risk efficiency and leverage) in a browser. Both are self-contained (data inlined).

## Headline findings (data through 11 December 2026)

1. **Rotation's edge is drawdown control, not return.** Of 2,860 pre-registered rotation variants, 92% beat SPY from 2000 to 2012, but 0.5% beat SPY from 2013 to 2026. Ranking variants on 2000 to 2012 did not predict 2013 to 2026 (rank correlation −0.34 for return). Only drawdown rank persisted (+0.42).
2. **Nothing beat holding QQQ on return since 2013.** Over August 2001 to 2026, the most robust rules (QQQ with a 10 month trend filter, or 50% QQQ held plus 50% HAA) returned about 11.5% a year against 9.1% for SPY and 12.0% for QQQ, with worst drawdowns near −36% to −40% instead of −55% (SPY) and −54% (QQQ).
3. **A trend filter is insurance.** On 17 ETFs from 2000 it cut the worst drawdown for 16 of them but raised the return for only 5.
4. **Leverage plus a trend filter** looks unbeatable since 2010 but fell 64% to 87% through the dot-com crash (synthetic 2x and 3x QQQ, validated against QLD and TQQQ).
5. **The "new money into the pick" plan:** sending monthly deposits into the strongest of 8 ETFs beat buying SPY monthly in only 29% of 17 start years. Sending them to QQQ while it is above its 10 month average, else IEF, beat buying SPY in all 17, but buying QQQ every month beat everything.
6. **Calendar luck is large.** The same rule rebalanced on a different day of the month moves Accelerating Dual Momentum between 10.3% and 15.3% a year, and HAA's worst drawdown between −15% and −36%.

## Part two: same return with less risk, then leverage? (1993 to 2026)

Idea: a mix with the market's return and smaller swings compounds faster (compounded return ≈ average return − ½ × volatility²), and modest borrowing can lift it above the market at the same risk. Pre-registered families, in sample 1993 to 2009, out of sample 2010 to 2026, plus an unseen 1980 to 1992 check.

1. **Volatility drag is large.** QQQ averaged 16.7% a year but compounded at 14.1%; a daily 3x QQQ averaged 42.7% and compounded at 11.3%.
2. **Mixes beat stocks per unit of risk, but the best backtests did not survive.** 96% of 891 fixed stock, bond, gold and commodity mixes beat SPY's Sharpe ratio in 1993 to 2009, 27% in 2010 to 2026. The in sample winner was 70% bonds; levered 3x it made 7.4% a year after 2010 with a −47% drawdown (SPY 13.4%, −34%).
3. **Risk parity of QQQ, TLT and gold** (inverse 63 day volatility weights, monthly) returned 9.3% a year at 8.9% volatility (SPY 10.5% at 18.5%), worst drawdown −25%. At 2x (loan at cash + 1.5%) it returned 13.9% at 17.9% volatility, close to QQQ's 14.1% at 26.6%, worst drawdown −46% vs −83%. It lost 38.5% in 2022, when stocks and bonds fell together.
4. **The unseen era breaks it.** With SPY, long bonds and gold in 1980 to 1992 the same rules lost to SPY at every leverage level (1x 9.7%, 2x 8.9%, SPY 13.5%): gold fell about 60% and borrowing cost around 10% a year.
5. **Stacking a trend following sleeve** (long/short 12 month time series momentum on six asset classes, 10% target volatility) on top of 100% equity added return in all three eras: QQQ 14.1% to 16.9% (1993 to 2026), SPY 13.5% to 15.2% (1980 to 1992). It keeps the equity crash risk.
6. **Volatility targeting** cut drawdowns but mostly lowered the Sharpe ratio after 2010. A simple 20% volatility cap on QQQ (no leverage) gave 13.6% a year with a −49% worst drawdown.

Not investment advice. See the limits sections of the reports.

## Part three: world tech plus emerging markets tech (EUR, 2002 to 2026)

Question: UCITS "world tech" funds follow MSCI World IT, which leaves out Taiwan and Korea (about 14% of the full MSCI ACWI IT index on 30 Oct 2026). Does holding 85% World IT plus 15% Asian or emerging markets tech pay? The one UCITS fund that tracked MSCI EM IT (Xtrackers, LU0592217102) appears to be liquidated, so the 15% is filled with what can be bought: Taiwan plus Korea country funds (64/36), broad emerging markets, or global semiconductors, plus TSMC alone as a hindsight edge. Rebalanced each January, in EUR.

1. **Real World IT fund, Oct 2010 to Dec 2026:** World IT alone 19.2% a year, 85/15 Taiwan plus Korea 18.3% (18.4% with the Xtrackers UCITS country funds), 85/15 broad EM 17.2%, 85/15 semiconductors 20.2%, 85/15 TSMC 20.7%. Worst falls all between −30% and −32%.
2. **Long test from Jul 2002:** World IT 12.7%, 85/15 Taiwan plus Korea 12.4%, worst fall −51% against −49%. The fill helped from 2002 to 2010 (3.3% against 2.6%; broad EM 7.4% against 5.2%) and lost after 2011.
3. **No crash cushion:** 2008, covid and 2022 losses were within about one point of World IT alone.
4. **The fill is insurance for an Asia led decade, not extra return:** Taiwan plus Korea was ahead in 30% of rolling 5 year windows, median gap −1.0 point a year.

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
| `etf/overlay.py` | Loans (`BORROW` at cash + spread), inverse volatility and equal risk contribution weights, volatility targeting, constant leverage, stacking, trend following sleeve |
| `etf/study.py` | Shared panel, windows (IS 1993 to 2009, OOS 2010 to 2026) and crash episodes for part two |
| `research/13_efficiency.py` | Volatility drag, rebalancing bonus, families A to D (fixed mixes, risk parity, volatility targeting, levered winners) |
| `research/14_stacking.py` | Return stacking on SPY and QQQ, levered risk parity, leveraged ETF versions |
| `research/15_efficiency_shortlist.py` | Shortlist stress tests: timing luck, financing costs, rolling windows, calendar years, 1980 to 1992, EUR, savings plans, current weights |
| `research/16_build_efficiency_report.py` | Builds `report/efficiency.html` from `report/efficiency_template.html` |
| `research/23_lump_vs_spread.py` | Lump sum versus spreading over 12 months, also when starting 10% to 30% below the high (EUR) |
| `research/22_drawdowns.py` | How often and how deep World IT, Nasdaq 100 and S&P 500 fall (EUR), returns after buying in a fall, monthly buying through the 2000 crash |
| `research/21_world_core.py` | All world core plus a Nasdaq 100 or World IT tilt in EUR, with India for reference |
| `research/20_wit_plus_ndx.py` | World IT, Nasdaq 100, or mixes of both, EUR: real UCITS funds from 2010 and a long test from 2002 |
| `research/19_future_tech.py` | Theme funds (robotics, AI, quantum, innovation) against World IT and Nasdaq 100 from each theme fund's launch, EUR |
| `research/18_quality_funds.py` | Funds that hold the dominant companies in EUR: Nasdaq 100, top 50, mega caps, World IT, quality factor, wide moat, Magnificent 7 |
| `research/17_global_tech.py` | World IT plus emerging markets tech in EUR: real fund period, long test, regimes, rolling windows, calendar years, weights, UCITS cross check |

Rerun everything: run the scripts in `research/` in order (`12_build_report.py` and `16_build_efficiency_report.py` build the reports). Outputs land in `results/`.

## Method notes

* Signals use closes up to and including the signal day; trades happen at the next day's close (no look ahead).
* Costs: 0.10% of the traded amount per trade by default, tested up to 0.50%.
* Before an ETF existed its returns come from a fund or index tracking the same market (correlation 0.96 to 1.00 in the overlap). A few mutual fund days with unadjusted capital gains distributions are zeroed.
* Synthetic leverage: L times the daily return minus (L minus 1) times cash plus 0.8% financing spread, minus 0.95% fee; it comes out slightly below the real QLD, TQQQ, SSO and UPRO.
* Loans in part two cost the 3 month T bill rate plus 1.5% a year (tested at 0.5% and 3.0%); short positions in the trend sleeve are credited the cash rate on proceeds, with no borrow fee.
