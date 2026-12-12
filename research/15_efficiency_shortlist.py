"""Stress test the risk efficiency shortlist.

The shortlist was picked AFTER looking at 13 and 14, so this is a fragility
check, not an independent test. The one genuinely unseen check is section 6:
the same construction rules run on 1980 to 1992, a period no choice was based on.
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf import backtest, overlay as O, study as U, fast, data, market  # noqa: E402

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
OUT = Path("results")
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


TREND6 = ["SPY", "EFA", "TLT", "IEF", "GLD", "DBC"]
RP3 = ["QQQ", "TLT", "GLD"]


def build(P, dates):
    """Shortlist weight tables for one set of rebalance dates."""
    M = P.loc[dates]
    rp = O.finish(O.inverse_vol(P, dates, RP3, 63))
    rp2x = O.inverse_vol(P, dates, RP3, 63).rename(columns={"QQQ": "QQQx2", "TLT": "TLTx2", "GLD": "GLDx2"})
    q = U.static({"QQQ": 1}, dates)
    return {
        "SPY": U.static({"SPY": 1}, dates),
        "QQQ": q,
        "60/40 SPY/IEF": U.static({"SPY": .6, "IEF": .4}, dates),
        "RP QQQ/TLT/GLD 1x": rp,
        "RP QQQ/TLT/GLD 1.5x (loan)": O.constant_leverage(rp, 1.5),
        "RP QQQ/TLT/GLD 2x (loan)": O.constant_leverage(rp, 2.0),
        "RP QQQ/TLT/GLD 2x (2x ETFs)": rp2x,
        "QQQ + 50% TLT/GLD (2x ETF)": U.static({"QQQx2": .5, "TLT": .25, "GLD": .25}, dates),
        "QQQ + 50% trend L/S (loan)": O.stack(q, O.trend_sleeve(P, M, TREND6, long_short=True), 0.5),
    }


VT_NAME = "QQQ, volatility capped at 20%"


def vt(P, dates):
    base = backtest.run(P, U.static({"QQQ": 1}, dates), "q", start="1992-01-01").equity
    P2 = P.copy()
    P2["BASE"] = base.reindex(P.index)
    return P2, O.vol_target(base, dates[dates >= base.index[0]], 0.20, 63, 1.0)


def all_equities(P, offset=0, start=U.START, cost=10.0):
    dates = backtest.signal_dates(P.index, offset)
    eqs = {n: U.run(P, W, n, start=start, cost_bps=cost) for n, W in build(P, dates).items()}
    P2, Wv = vt(P, dates)
    eqs[VT_NAME] = U.run(P2, Wv, VT_NAME, start=start, cost_bps=cost)
    return eqs


P = U.panel()
CASH = P["CASH"].pct_change()
base = all_equities(P)
names = list(base)

# ------------------------------------------------------------------ 1. headline table
say("1. Shortlist, rebalanced on the first trading day of each month (signal at month end)")
rows = []
for n, eq in base.items():
    e = U.ev(eq, CASH, crashes=True)
    x = U.window(eq, "FULL")
    r = x.pct_change().dropna()
    e["arith_FULL"] = r.mean() * 252
    under = x < x.cummax()
    g = (~under).cumsum()
    e["longest_underwater_yrs"] = under.groupby(g).sum().max() / 252
    e["now_from_peak"] = x.iloc[-1] / x.cummax().iloc[-1] - 1
    rows.append({"name": n, **e})
H = pd.DataFrame(rows).set_index("name")
H.to_csv(OUT / "15_headline.csv")
cols = [f"{k}_{w}" for w in ("FULL", "IS", "OOS") for k in ("CAGR", "vol", "sharpe", "maxDD")]
say(H[cols].round(3).to_string())
say(H[["arith_FULL", "CAGR_FULL", "vol_FULL", "worst12_FULL", "longest_underwater_yrs", "now_from_peak"]].round(3).to_string())
say(H[list(U.CRASHES) + ["2022"]].round(3).to_string())

# ------------------------------------------------------------------ 2. timing luck
say("\n2. Timing luck: rebalance 0 to 15 trading days before month end")
rows = []
for off in range(16):
    eqs = base if off == 0 else all_equities(P, off)
    for n, eq in eqs.items():
        for w in ("FULL", "IS", "OOS"):
            rows.append({"name": n, "offset": off, "window": w, **fast.quick_stats(U.window(eq, w), CASH)})
TL = pd.DataFrame(rows)
TL.to_csv(OUT / "15_timing.csv", index=False)
g = TL[TL.window == "FULL"].groupby("name").agg(CAGR_lo=("CAGR", "min"), CAGR_med=("CAGR", "median"), CAGR_hi=("CAGR", "max"),
                                                 DD_worst=("maxDD", "min"), DD_med=("maxDD", "median"), DD_best=("maxDD", "max"),
                                                 sharpe_med=("sharpe", "median"))
say(g.loc[names].round(3).to_string())

# ------------------------------------------------------------------ 3. financing and trading costs
say("\n3. Sensitivity: loan spread over cash 0.5% / 1.5% / 3.0%, leveraged ETF financing cash + 0.8% vs + 2.0%, trading cost 25 bps")
rows = []
for label, kw, cost in [("loan cash+0.5%", dict(spread=0.005), 10), ("base case", dict(), 10),
                        ("loan cash+3.0%", dict(spread=0.03), 10), ("LETF cash+2.0%", dict(letf_spread=0.02), 10),
                        ("costs 25 bps", dict(), 25)]:
    Px = U.panel(**kw)
    eqs = all_equities(Px, cost=cost)
    for n, eq in eqs.items():
        rows.append({"case": label, "name": n, "CAGR": fast.quick_stats(U.window(eq, "FULL"))["CAGR"]})
SE = pd.DataFrame(rows).pivot(index="name", columns="case", values="CAGR").loc[names]
SE.to_csv(OUT / "15_sensitivity.csv")
say(SE[["loan cash+0.5%", "base case", "loan cash+3.0%", "LETF cash+2.0%", "costs 25 bps"]].round(3).to_string())

# ------------------------------------------------------------------ 4. rolling windows
say("\n4. Rolling windows (monthly steps)")
eqm = pd.DataFrame({n: U.window(e, "FULL") for n, e in base.items()}).resample("ME").last()
rows = {}
for yrs in (5, 10):
    rr = ((eqm / eqm.shift(12 * yrs)) ** (1 / yrs) - 1).dropna()
    rows[f"worst {yrs}y"] = rr.min()
    rows[f"median {yrs}y"] = rr.median()
    rows[f"beat SPY {yrs}y"] = (rr.sub(rr["SPY"], axis=0) > 1e-9).mean()
    rows[f"beat QQQ {yrs}y"] = (rr.sub(rr["QQQ"], axis=0) > 1e-9).mean()
RW = pd.DataFrame(rows)
RW.to_csv(OUT / "15_rolling.csv")
say(RW.round(3).to_string())

# ------------------------------------------------------------------ 5. calendar years
yr = eqm.resample("YE").last()
first = eqm.iloc[[0]].copy()
first.index = [pd.Timestamp("1992-12-31")]
yr = pd.concat([first, yr]).pct_change().dropna()
yr.index = yr.index.year
yr.to_csv(OUT / "15_years.csv")
say("\n5. Calendar years (%)")
say((yr * 100).round(1).to_string())

# ------------------------------------------------------------------ 6. unseen period 1980 to 1992
say("\n6. Unseen period, 1980-04 to 1992-12: same rules, SPY for stocks, long corporate bonds (VWESX) for long bonds, spot gold")
Pa = market.load(["SPY", "LQD", "GLD"], extended=True).loc[:"1992-12-31"]
Pa["BORROW"] = O.borrow_series(Pa, 0.015)
for a in ("SPY", "LQD", "GLD"):
    Pa[f"{a}x2"] = market.synthetic_leveraged(Pa, a, 2)
da = backtest.signal_dates(Pa.index, 0)
rpa = O.finish(O.inverse_vol(Pa, da, ["SPY", "LQD", "GLD"], 63))
cash_a = Pa["CASH"].pct_change()
old = {"SPY": U.static({"SPY": 1}, da), "60/40 SPY/bonds": U.static({"SPY": .6, "LQD": .4}, da),
       "RP SPY/bonds/gold 1x": rpa, "RP SPY/bonds/gold 1.5x (loan)": O.constant_leverage(rpa, 1.5),
       "RP SPY/bonds/gold 2x (loan)": O.constant_leverage(rpa, 2.0),
       "SPY + 50% bonds/gold (2x ETF)": U.static({"SPYx2": .5, "LQD": .25, "GLD": .25}, da)}
Pa = Pa.join(market.load(["DBC"], extended=True)[["DBC"]], how="left")
old["SPY + 50% trend L/S (SPY, bonds, gold, commodities)"] = O.stack(
    U.static({"SPY": 1}, da), O.trend_sleeve(Pa, Pa.loc[da], ["SPY", "LQD", "GLD", "DBC"], long_short=True), 0.5)
spy_eq = backtest.run(Pa, U.static({"SPY": 1}, da), "spy", start="1979-12-31").equity
Pa["BASE"] = spy_eq.reindex(Pa.index)
old["SPY, volatility capped at 15%"] = O.vol_target(spy_eq, da[da >= spy_eq.index[0]], 0.15, 63, 1.0)
rows = []
for n, W in old.items():
    eq = backtest.run(Pa, O.finish(W.copy()), n, start="1980-04-01").equity
    q = fast.quick_stats(eq, cash_a)
    rows.append({"name": n, **q})
OLD = pd.DataFrame(rows).set_index("name")
OLD.to_csv(OUT / "15_unseen_1980_1992.csv")
say(OLD[["CAGR", "vol", "sharpe", "maxDD"]].round(3).to_string())
say("   asset context 1980-1992: gold fell about 60% from its 1980 peak, bond yields peaked in 1981")

# ------------------------------------------------------------------ 7. EUR view
say("\n7. In euros (unhedged), 2000-01 to 2026-12")
fx = data.eod("EURUSD.FOREX")["close"].astype(float)
fx = fx.reindex(P.index.union(fx.index)).ffill().reindex(P.index)
rows = []
for n, eq in base.items():
    x = eq.loc["2000-01-01":]
    for cur, s in (("USD", x), ("EUR", (x / fx.reindex(x.index)).dropna())):
        q = fast.quick_stats(s / s.iloc[0])
        rows.append({"name": n, "currency": cur, "CAGR": q["CAGR"], "vol": q["vol"], "maxDD": q["maxDD"]})
EU = pd.DataFrame(rows).pivot(index="name", columns="currency").loc[names]
EU.to_csv(OUT / "15_eur.csv")
say(EU.round(3).to_string())

# ------------------------------------------------------------------ 8. savings plan
say("\n8. Savings plan: 500 a month, whole pot rebalanced to the rule each month")
rows = []
dates = backtest.signal_dates(P.index, 0)
B = build(P, dates)
P2, Wv = vt(P, dates)
for start in ("2000-01-01", "2010-01-01"):
    for n in names:
        W = Wv if n == VT_NAME else O.finish(B[n].copy())
        PP = P2 if n == VT_NAME else P
        r = backtest.run_contributions(PP, W, 500, rebalance=True, start=start)
        rows.append({"name": n, "start": start[:4], "invested": r["invested"], "final": r["final"], "irr": r["irr"]})
SV = pd.DataFrame(rows).pivot(index="name", columns="start").loc[names]
SV.to_csv(OUT / "15_savings.csv")
say(SV.round(3).to_string())

# ------------------------------------------------------------------ 9. current weights
say("\n9. Current risk parity weights (inverse 63 day volatility)")
last_sig = backtest.signal_dates(P.index, 0)
d_off = last_sig[last_sig <= "2026-11-30"][-1]
cur = {}
for lab, d in (("official, close of " + str(d_off.date()), d_off), ("if the month ended " + str(P.index[-1].date()), P.index[-1])):
    w = O.inverse_vol(P, pd.DatetimeIndex([d]), RP3, 63).iloc[0]
    cur[lab] = w.round(3).to_dict()
    vols = P[RP3].pct_change().loc[:d].iloc[-63:].std() * np.sqrt(252)
    say(f"  {lab}: weights {w.round(3).to_dict()}  trailing vol {vols.round(3).to_dict()}")
(OUT / "15_current_weights.json").write_text(json.dumps(cur, indent=1))
(OUT / "15_efficiency_shortlist.txt").write_text("\n".join(lines) + "\n")
eqm.to_csv(OUT / "15_equity_monthly.csv")
