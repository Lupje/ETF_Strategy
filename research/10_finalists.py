"""Stress test the shortlist against controls: timing luck, rolling 5 year windows,
calendar years. Shortlist was chosen after looking at earlier results, so this is
a check for fragility, not an independent out of sample test."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf.lab import Lab  # noqa: E402
from etf import strategies as S, daily, fast, backtest, metrics  # noqa: E402

pd.set_option("display.width", 250)
lab = Lab(["SPY", "QQQ", "IEF", "TLT", "SCZ", "IWM", "VEA", "VWO", "VNQ", "DBC", "TIP", "GLD"], extended=True)
P = lab.P
cash = P["CASH"].pct_change()
HAA_OFF = ("SPY", "IWM", "VEA", "VWO", "VNQ", "DBC", "IEF", "TLT")


def build(M):
    haa = S.haa(M, HAA_OFF, "TIP", ("CASH", "IEF"), 4)
    q10 = S.trend_filter(M, "QQQ", "IEF", "sma10")
    adm = S.dual_momentum(M, ["SPY", "SCZ"], "TLT", "136", "zero")
    return {
        "SPY buy and hold": S.buy_hold(M, {"SPY": 1}),
        "QQQ buy and hold": S.buy_hold(M, {"QQQ": 1}),
        "60/40 SPY/IEF": S.buy_hold(M, {"SPY": .6, "IEF": .4}),
        "Control: 50 QQQ + 50 IEF": S.buy_hold(M, {"QQQ": .5, "IEF": .5}),
        "Control: 70 QQQ + 30 IEF": S.buy_hold(M, {"QQQ": .7, "IEF": .3}),
        "QQQ 10m trend, else IEF": q10,
        "HAA balanced": haa,
        "Core/satellite: 50 QQQ + 50 HAA": S.blend(S.buy_hold(M, {"QQQ": 1}), haa),
        "Three way: QQQ trend + ADM + HAA": S.blend(q10, adm, haa),
    }


# timing luck for every candidate
rows = []
for off in range(0, 16):
    Mo = P.loc[backtest.signal_dates(P.index, off)]
    for n, W in build(Mo).items():
        r = backtest.run(P, W, n, start="2001-01-02")
        for per, (s, e) in {"2001-2026": ("2001-01-01", None), "2001-2012": ("2001-01-01", "2012-12-31"),
                            "2013-2026": ("2013-01-01", None)}.items():
            eq = r.equity.loc[s:e] if e else r.equity.loc[s:]
            rows.append({"rule": n, "offset": off, "period": per, **fast.quick_stats(eq, cash)})
tl = pd.DataFrame(rows)
tl.to_csv("results/10_finalists_timing.csv", index=False)
g = tl.groupby(["rule", "period"]).agg(CAGR_lo=("CAGR", "min"), CAGR_med=("CAGR", "median"), CAGR_hi=("CAGR", "max"),
                                         sharpe_med=("sharpe", "median"), DD_worst=("maxDD", "min"), DD_med=("maxDD", "median"))
print("Across 16 rebalance days (offset 0..15 trading days before month end):")
print(g.unstack("period").swaplevel(axis=1).sort_index(axis=1).round(3).to_string())

# rolling 5 year windows at offset 0
M = P.loc[backtest.signal_dates(P.index, 0)]
res = {n: backtest.run(P, W, n, start="2001-01-02") for n, W in build(M).items()}
eqm = pd.DataFrame({n: r.equity for n, r in res.items()}).resample("ME").last()
r5 = (eqm / eqm.shift(60)) ** (1 / 5) - 1
r5 = r5.dropna()
roll = pd.DataFrame({"worst 5y CAGR": r5.min(), "median 5y CAGR": r5.median(),
                     "beat SPY (5y windows)": (r5.sub(r5["SPY buy and hold"], axis=0) > 1e-9).mean(),
                     "beat QQQ (5y windows)": (r5.sub(r5["QQQ buy and hold"], axis=0) > 1e-9).mean()})
print(f"\nRolling 5 year windows ({len(r5)} windows, {r5.index[0].date()} .. {r5.index[-1].date()}):")
print((roll * 100).round(1).to_string())
roll.to_csv("results/10_finalists_rolling5y.csv")

# calendar years
yr = pd.DataFrame({n: r.equity for n, r in res.items()}).resample("YE").last()
first = pd.DataFrame({n: [r.equity.iloc[0]] for n, r in res.items()}, index=[pd.Timestamp("2000-12-31")])
yr = pd.concat([first, yr]).pct_change().dropna()
yr.index = yr.index.year
print("\nCalendar year returns (%):")
print((yr * 100).round(1).to_string())
yr.to_csv("results/10_finalists_years.csv")
eqm.to_csv("results/10_finalists_equity_monthly.csv")
