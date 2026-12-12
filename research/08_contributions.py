"""The 'every month, put new money into what the model says' setup.

Each month 500 is invested. Variants:
* new money only: buy the signal with the deposit, never sell (low cost, no tax events)
* full rotation: deposit, then move the whole pot to the signal
Compared with plain monthly buying of SPY or QQQ. Start years rolled from 2000 to
2016, with 10 year horizons, to see the spread of outcomes, not one lucky path.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf.lab import Lab  # noqa: E402
from etf import strategies as S, backtest  # noqa: E402

pd.set_option("display.width", 250)
B8 = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "VNQ"]
EQ5 = ["SPY", "QQQ", "IWM", "EFA", "EEM"]
lab = Lab(B8 + ["IEF", "SCZ", "AGG", "LQD", "SHY", "VEA", "VWO", "DBC", "TIP"], extended=True)
M, P = lab.M, lab.P


def contrarian(M, universe, kind="12"):
    """Buy the weakest asset of the basket (dip buying with new money)."""
    s = S.score(M[universe], kind)
    W = S.empty(M, universe)
    for d in M.index:
        x = s.loc[d].dropna()
        if len(x) == len(universe):
            W.loc[d, x.idxmin()] = 1.0
    return W


def below_target(M, target: dict):
    """New money goes to whichever holding is most under its target weight:
    simulated inside run_contributions via the 'rebalance by deposit' flag."""
    return S.buy_hold(M, target)


rules = {
    "DCA SPY": S.buy_hold(M, {"SPY": 1}),
    "DCA QQQ": S.buy_hold(M, {"QQQ": 1}),
    "Basket8 top1 12m momentum": S.rotation(M, B8, 1, "12", "zero", ["IEF", "CASH"]),
    "Basket8 top1 13612w": S.rotation(M, B8, 1, "13612w", "zero", ["IEF", "CASH"]),
    "Equity5 top1 12m, no filter": S.rotation(M, EQ5, 1, "12", "none", ["CASH"]),
    "Accelerating dual momentum": S.dual_momentum(M, ["SPY", "SCZ"], "TLT", "136", "zero"),
    "QQQ if above 10m SMA, else IEF": S.trend_filter(M, "QQQ", "IEF", "sma10"),
    "HAA balanced": S.haa(M, ("SPY", "IWM", "VEA", "VWO", "VNQ", "DBC", "IEF", "TLT"), "TIP", ("CASH", "IEF"), 4),
    "Basket8 weakest 12m (buy the dip)": contrarian(M, B8, "12"),
    "Equity5 weakest 12m (buy the dip)": contrarian(M, EQ5, "12"),
}

rows = []
starts = [f"{y}-01-01" for y in range(2000, 2017)]
for name, W in rules.items():
    for mode in ["new money only", "full rotation"]:
        if name.startswith("DCA") and mode == "full rotation":
            continue
        for s in starts:
            e = pd.Timestamp(s) + pd.DateOffset(years=10)
            Wp = W.loc[:e]
            out = backtest.run_contributions(P.loc[:e], Wp, 500, name, start=s, rebalance=(mode == "full rotation"))
            v = out["value"]
            rows.append({"rule": name, "mode": mode, "start": s[:4], "irr": out["irr"],
                         "multiple": out["final"] / out["invested"],
                         "worst_drop": (v / v.cummax() - 1).min()})
        # one long run 2000 -> now
        out = backtest.run_contributions(P, W, 500, name, start="2000-01-01", rebalance=(mode == "full rotation"))
        v = out["value"]
        rows.append({"rule": name, "mode": mode, "start": "2000-2026", "irr": out["irr"],
                     "multiple": out["final"] / out["invested"], "worst_drop": (v / v.cummax() - 1).min(),
                     "final": out["final"], "invested": out["invested"]})
df = pd.DataFrame(rows)
df.to_csv("results/08_contributions.csv", index=False)

roll = df[df.start != "2000-2026"]
base = roll[roll.rule == "DCA SPY"].set_index("start")["irr"]
baseq = roll[roll.rule == "DCA QQQ"].set_index("start")["irr"]
summ = []
for (r, m), g in roll.groupby(["rule", "mode"]):
    g = g.set_index("start")
    summ.append({"rule": r, "mode": m, "median IRR": g.irr.median(), "worst IRR": g.irr.min(), "best IRR": g.irr.max(),
                 "beat DCA SPY": (g.irr > base.reindex(g.index) + 1e-9).mean(),
                 "beat DCA QQQ": (g.irr > baseq.reindex(g.index) + 1e-9).mean(),
                 "median worst drop": g.worst_drop.median()})
summ = pd.DataFrame(summ).set_index(["rule", "mode"]).sort_values("median IRR", ascending=False)
print("10 year savings plans, 17 start years (2000..2016):")
print((summ * 100).round(1).to_string())
full = df[df.start == "2000-2026"].set_index(["rule", "mode"])
print("\nOne plan from Jan 2000 to Dec 2026, 500 a month:")
print(full[["irr", "multiple", "worst_drop", "final", "invested"]].round(3).sort_values("irr", ascending=False).to_string())
