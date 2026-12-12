"""Robustness: (a) trend filter on many assets, (b) rebalance day timing luck,
(c) cost sensitivity, (d) ensembles."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf.lab import Lab  # noqa: E402
from etf import strategies as S, daily, fast, metrics  # noqa: E402

pd.set_option("display.width", 250)
B8 = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "VNQ"]
SECT = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
EXTRA = ["IEF", "SCZ", "AGG", "LQD", "SHY", "VEA", "VWO", "DBC", "TIP", "MDY"]
lab = Lab(B8 + SECT + EXTRA, extended=True)
P, M = lab.P, lab.M
cash = P["CASH"].pct_change()

print("(a) Trend filter (200 day SMA, 3% band, daily check, else IEF) vs buy and hold, 2000-2026")
rows = []
for a in ["SPY", "QQQ", "IWM", "MDY", "EFA", "EEM", "VNQ", "GLD"] + SECT:
    bh = lab.run(S.buy_hold(M, {a: 1}), a, start="2000-01-01")
    tr = lab.run(daily.sma_switch(P, a, a, "IEF", 200, 0.03), a, start="2000-01-01")
    sb, st = fast.quick_stats(bh.equity, cash), fast.quick_stats(tr.equity, cash)
    rows.append({"asset": a, "B&H CAGR": sb["CAGR"], "trend CAGR": st["CAGR"], "B&H maxDD": sb["maxDD"],
                 "trend maxDD": st["maxDD"], "B&H Sharpe": sb["sharpe"], "trend Sharpe": st["sharpe"]})
a = pd.DataFrame(rows).set_index("asset")
a["CAGR gain"] = a["trend CAGR"] - a["B&H CAGR"]
a["DD gain"] = a["trend maxDD"] - a["B&H maxDD"]
print(a.round(3).to_string())
print(f"trend beat B&H on CAGR for {np.mean(a['CAGR gain'] > 0):.0%}, on Sharpe {np.mean(a['trend Sharpe'] > a['B&H Sharpe']):.0%}, on maxDD {np.mean(a['DD gain'] > 0):.0%}")
a.to_csv("results/09a_trend_filter_assets.csv")

print("\n(b) Timing luck: same monthly rule, rebalanced N trading days before month end (2000-2026)")
rules = {
    "QQQ 10m SMA else IEF": lambda M: S.trend_filter(M, "QQQ", "IEF", "sma10"),
    "Accelerating dual mom": lambda M: S.dual_momentum(M, ["SPY", "SCZ"], "TLT", "136", "zero"),
    "HAA balanced": lambda M: S.haa(M, ("SPY", "IWM", "VEA", "VWO", "VNQ", "DBC", "IEF", "TLT"), "TIP", ("CASH", "IEF"), 4),
    "GEM dual momentum": lambda M: S.dual_momentum(M, ["SPY", "EFA"], "AGG", "12", "CASH"),
    "Basket8 top1 12m": lambda M: S.rotation(M, B8, 1, "12", "zero", ["IEF", "CASH"]),
    "Basket8 top3 12m": lambda M: S.rotation(M, B8, 3, "12", "zero", ["IEF", "CASH"]),
}
from etf import backtest  # noqa: E402
tl = []
for off in range(0, 16):
    dates = backtest.signal_dates(P.index, off)
    Mo = P.loc[dates]
    for n, f in rules.items():
        r = backtest.run(P, f(Mo), n, lag=1, start="2001-08-01")
        st = fast.quick_stats(r.equity, cash)
        tl.append({"rule": n, "offset": off, **st})
tl = pd.DataFrame(tl)
tl.to_csv("results/09b_timing_luck.csv", index=False)
g = tl.groupby("rule").agg(CAGR_min=("CAGR", "min"), CAGR_median=("CAGR", "median"), CAGR_max=("CAGR", "max"),
                           maxDD_worst=("maxDD", "min"), maxDD_best=("maxDD", "max"))
print(g.round(3).to_string())

print("\n(c) Cost sensitivity (one way cost per trade), CAGR 2000-2026")
cs = []
for c in [0, 10, 25, 50]:
    row = {"cost_bps": c}
    for n, f in rules.items():
        r = backtest.run(P, f(M), n, cost_bps=c, start="2001-08-01")
        row[n] = fast.quick_stats(r.equity, cash)["CAGR"]
    r = backtest.run(P, daily.sma_switch(P, "QQQ", "QQQ", "IEF", 200, 0.03), "x", cost_bps=c, start="2001-08-01")
    row["QQQ 200d band daily"] = fast.quick_stats(r.equity, cash)["CAGR"]
    cs.append(row)
cs = pd.DataFrame(cs).set_index("cost_bps")
print((cs * 100).round(2).to_string())
cs.to_csv("results/09c_costs.csv")

print("\n(d) Ensembles vs parts: 2000-2012, 2013-2026, 2001-2026")
qtrend = daily.sma_switch(P, "QQQ", "QQQ", "IEF", 200, 0.03)
# convert sparse daily state to month end weights for blending with monthly rules
qtrend_m = qtrend.reindex(P.index).ffill().reindex(M.index).dropna()
parts = {
    "QQQ 200d band": qtrend_m,
    "ADM": rules["Accelerating dual mom"](M),
    "HAA": rules["HAA balanced"](M),
    "QQQ 10m SMA": rules["QQQ 10m SMA else IEF"](M),
}
items = [("SPY buy and hold", S.buy_hold(M, {"SPY": 1})), ("QQQ buy and hold", S.buy_hold(M, {"QQQ": 1})),
         ("60/40 SPY/IEF", S.buy_hold(M, {"SPY": .6, "IEF": .4}))] + list(parts.items()) + [
    ("Blend: QQQ trend + ADM + HAA", S.blend(parts["QQQ 10m SMA"], parts["ADM"], parts["HAA"])),
    ("Blend: QQQ trend + HAA", S.blend(parts["QQQ 10m SMA"], parts["HAA"])),
    ("Blend: 50 QQQ hold + 50 HAA", S.blend(S.buy_hold(M, {"QQQ": 1}), parts["HAA"])),
    ("Blend: 50 SPY hold + 50 QQQ trend", S.blend(S.buy_hold(M, {"SPY": 1}), parts["QQQ 10m SMA"])),
]
COLS = ["CAGR", "vol", "sharpe", "maxDD", "calmar", "ulcer", "worst_year", "underwater_mo", "win_36m"]
ens = {}
for label, s, e in [("Aug 2001-2026", "2001-08-01", None), ("Aug 2001-2012", "2001-08-01", "2012-12-31"), ("2013-2026", "2013-01-01", None)]:
    res = {n: lab.run(W, n, start="2001-08-01") for n, W in items}
    tab = pd.DataFrame([lab.stats(r, start=s, end=e) for r in res.values()]).set_index("name")
    print(f"\n-- {label}")
    print(metrics.fmt(tab[COLS]).to_string())
    ens[label] = tab
pd.concat(ens).to_csv("results/09d_ensembles.csv")
