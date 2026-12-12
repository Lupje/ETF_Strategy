"""Collect the risk efficiency results (13, 14, 15) into report/efficiency_data.json
and inline them into report/efficiency.html."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from etf import study as U, overlay as O, backtest  # noqa: E402

R = ROOT / "results"
r3 = lambda x: None if pd.isna(x) else round(float(x), 4)  # noqa: E731

P = U.panel()
asof = P.index[-1]
cash = {}
for w, (s, e) in U.WINDOWS.items():
    c = P["CASH"].loc[s:e] if e else P["CASH"].loc[s:]
    yrs = (c.index[-1] - c.index[0]).days / 365.25
    cash[w] = (c.iloc[-1] / c.iloc[0]) ** (1 / yrs) - 1

# ---------- 1. volatility drag and rebalancing bonus
drag = pd.read_csv(R / "13_vol_drag.csv", index_col=0)
NAMES = {"SPYx2": "2x SPY", "SPYx3": "3x SPY", "QQQx2": "2x QQQ", "QQQx3": "3x QQQ"}
drag_rows = [[NAMES.get(a, a), r3(r["average yearly return"]), r3(r["CAGR"]), r3(r["vol"]), r3(r["maxDD"])]
             for a, r in drag.iterrows()]
rb = pd.read_csv(R / "13_rebalancing_bonus.csv", index_col=0)
mixname = lambda m: ", ".join(f"{w}% {x.replace('GLD', 'gold').replace('CASH', 'cash')}" for w, x in (q.split(" ") for q in m.split(" / ")))  # noqa: E731
rb_rows = [[mixname(m), r3(r["CAGR rebalanced"]), r3(r["weighted CAGR of parts"]), r3(r["bonus"]), r3(r["CAGR never rebalanced"]),
            r3(r["vol"]), r3(r["maxDD"])] for m, r in rb.iterrows()]

# ---------- 2. frontier scatter and family summary
A = pd.read_csv(R / "13_familyA_static.csv", index_col=0)
FB = pd.read_csv(R / "13_familyB_riskparity.csv", index_col=0)
FC = pd.read_csv(R / "13_familyC_voltarget.csv", index_col=0)
BM = pd.read_csv(R / "13_benchmarks.csv", index_col=0)
FD = pd.read_csv(R / "13_familyD_levered.csv", index_col=0)
scatter = {}
for w in U.WINDOWS:
    scatter[w] = {
        "mix": [[r3(v), r3(c)] for v, c in zip(A[f"vol_{w}"], A[f"CAGR_{w}"])],
        "rp": [[r3(v), r3(c)] for v, c in zip(FB[f"vol_{w}"], FB[f"CAGR_{w}"])],
        "bench": {n: [r3(BM.loc[n, f"vol_{w}"]), r3(BM.loc[n, f"CAGR_{w}"])] for n in BM.index},
        "hl": [r3(FB.loc["RP iv63 QQQ TLT GLD", f"vol_{w}"]), r3(FB.loc["RP iv63 QQQ TLT GLD", f"CAGR_{w}"])],
        "cash": r3(cash[w]),
    }
fam = []
for label, F in (("Static mixes of stocks, bonds, gold, commodities", A), ("Risk parity, with and without trend filter", FB),
                 ("Volatility targeting on five base portfolios", FC)):
    sp = BM.loc["SPY"]
    fam.append([label, int(len(F)), r3((F.sharpe_IS > sp.sharpe_IS).mean()), r3((F.sharpe_OOS > sp.sharpe_OOS).mean()),
                r3((F.CAGR_OOS > sp.CAGR_OOS).mean()), r3((F.maxDD_OOS > sp.maxDD_OOS).mean()),
                r3(spearmanr(F.sharpe_IS, F.sharpe_OOS)[0]), r3(spearmanr(F.maxDD_IS, F.maxDD_OOS)[0])])
topA = A.sort_values("sharpe_IS", ascending=False).iloc[0]
d_spy = FD[(FD.matched == "SPY") & FD.candidate.str.startswith("A:")].iloc[0]
famD = {"name": topA.name, "sharpe_is": r3(topA.sharpe_IS), "sharpe_oos": r3(topA.sharpe_OOS), "L": r3(d_spy.L),
        "cagr_is": r3(d_spy.CAGR_IS), "cagr_oos": r3(d_spy.CAGR_OOS), "dd_oos": r3(d_spy.maxDD_OOS),
        "spy_oos": r3(BM.loc["SPY", "CAGR_OOS"]), "spy_dd_oos": r3(BM.loc["SPY", "maxDD_OOS"])}

# ---------- 3. explorer series (monthly, anchored at the first trading day)
eqm = pd.read_csv(R / "15_equity_monthly.csv", index_col=0, parse_dates=True)
first = P.loc[U.START:].index[0]
eqm.index = eqm.index.where(eqm.index <= asof, asof)
eqm = pd.concat([pd.DataFrame(1.0, index=[first], columns=eqm.columns), eqm])
H = pd.read_csv(R / "15_headline.csv", index_col=0)
DESC = {
    "SPY": ("SPY", "Hold the S&P 500 ETF, dividends reinvested. The benchmark."),
    "QQQ": ("QQQ", "Hold the Nasdaq 100 ETF. The tougher benchmark."),
    "60/40 SPY/IEF": ("60/40 SPY and IEF", "60% SPY and 40% IEF (7 to 10 year Treasuries), rebalanced every month. The classic balanced portfolio."),
    "RP QQQ/TLT/GLD 1x": ("Risk parity QQQ, TLT, gold", "Each month, split the money over QQQ, TLT (20+ year Treasuries) and gold in proportion to one over each asset's volatility of the last 63 trading days, so each carries roughly the same risk. No leverage. On average 24% QQQ, 42% TLT, 34% gold."),
    "RP QQQ/TLT/GLD 1.5x (loan)": ("Risk parity at 1.5x", "The same risk parity mix, held at 1.5 times your money. The extra half is a loan at the cash rate plus 1.5% a year, reset every month."),
    "RP QQQ/TLT/GLD 2x (loan)": ("Risk parity at 2x", "The same risk parity mix at 2 times your money, financed at the cash rate plus 1.5% a year. Its volatility lands close to SPY's."),
    "RP QQQ/TLT/GLD 2x (2x ETFs)": ("Risk parity at 2x, with 2x ETFs", "No loan: the risk parity weights are put in daily reset 2x funds on QQQ, TLT and gold, modelled with a 0.95% fee and financing at cash plus 0.8%."),
    "QQQ + 50% TLT/GLD (2x ETF)": ("QQQ plus 50% bonds and gold", "Half the money in a 2x QQQ fund (so 100% QQQ exposure), the other half in TLT and gold. Same stock risk as QQQ, with a diversifier stacked on top."),
    "QQQ + 50% trend L/S (loan)": ("QQQ plus 50% trend sleeve", "100% QQQ plus a 50% sleeve of trend following across SPY, EFA, TLT, IEF, gold and commodities: long an asset when its 12 month return beats cash, short otherwise, sized to 10% volatility. Financed at cash plus 1.5%. This is what managed futures funds do."),
    "QQQ, volatility capped at 20%": ("QQQ with a 20% volatility cap", "Hold QQQ, but whenever its volatility over the last 63 trading days is above 20% a year, hold only 20% divided by that volatility in QQQ and the rest in cash. Never borrows."),
}
KEYS = {n: k for n, k in zip(eqm.columns, ["spy", "qqq", "6040", "rp1", "rp15", "rp2", "rp2e", "qstack", "qtrend", "qvt"])}
series = {"dates": [d.strftime("%Y-%m-%d") for d in eqm.index],
          "rules": [{"key": KEYS[n], "name": DESC[n][0], "desc": DESC[n][1],
                     "v": [round(float(x), 5) for x in eqm[n].values],
                     "vol": {w: r3(H.loc[n, f"vol_{w}"]) for w in U.WINDOWS},
                     "sharpe": {w: r3(H.loc[n, f"sharpe_{w}"]) for w in U.WINDOWS}} for n in eqm.columns]}
nm = {n: DESC[n][0] for n in DESC}

# ---------- 4. where it breaks
crash_cols = list(U.CRASHES) + ["2022"]
crash = {"cols": crash_cols, "rows": [[nm[n]] + [r3(H.loc[n, c]) for c in crash_cols] for n in H.index]}
OLD = pd.read_csv(R / "15_unseen_1980_1992.csv", index_col=0)
unseen = [[n, r3(r.CAGR), r3(r.vol), r3(r.sharpe), r3(r.maxDD)] for n, r in OLD.iterrows()]

# ---------- 5. stress tests
TL = pd.read_csv(R / "15_timing.csv")
g = TL[TL.window == "FULL"].groupby("name").agg(lo=("CAGR", "min"), med=("CAGR", "median"), hi=("CAGR", "max"),
                                                 ddw=("maxDD", "min"), ddm=("maxDD", "median"))
headline = [[nm[n], r3(H.loc[n, "CAGR_FULL"]), r3(H.loc[n, "vol_FULL"]), r3(H.loc[n, "sharpe_FULL"]), r3(H.loc[n, "maxDD_FULL"]),
             r3(H.loc[n, "CAGR_IS"]), r3(H.loc[n, "CAGR_OOS"]), r3(H.loc[n, "longest_underwater_yrs"]),
             r3(g.loc[n, "lo"]), r3(g.loc[n, "hi"]), r3(g.loc[n, "ddw"])] for n in H.index]
SE = pd.read_csv(R / "15_sensitivity.csv", index_col=0)
sens = [[nm[n], r3(r["loan cash+0.5%"]), r3(r["base case"]), r3(r["loan cash+3.0%"]), r3(r["LETF cash+2.0%"]), r3(r["costs 25 bps"])]
        for n, r in SE.iterrows()]
RW = pd.read_csv(R / "15_rolling.csv", index_col=0)
roll = [[nm[n], r3(r["worst 5y"]), r3(r["median 5y"]), r3(r["beat SPY 5y"]), r3(r["beat QQQ 5y"]), r3(r["worst 10y"]),
         r3(r["beat SPY 10y"]), r3(r["beat QQQ 10y"])] for n, r in RW.iterrows()]
SV = pd.read_csv(R / "15_savings.csv", index_col=0, header=[0, 1])
sav = [[nm[n], r3(SV.loc[n, ("final", "2000")]), r3(SV.loc[n, ("irr", "2000")]), r3(SV.loc[n, ("final", "2010")]),
        r3(SV.loc[n, ("irr", "2010")])] for n in SV.index]
sav_inv = [r3(SV.iloc[0][("invested", "2000")]), r3(SV.iloc[0][("invested", "2010")])]
YR = pd.read_csv(R / "15_years.csv", index_col=0)
years = {"cols": [nm[c] for c in YR.columns], "rows": [[int(y)] + [r3(x) for x in r.values] for y, r in YR.iterrows()]}

# ---------- 6. EUR view and current positions
EU = pd.read_csv(R / "15_eur.csv", index_col=0, header=[0, 1])
eur = [[nm[n], r3(EU.loc[n, ("CAGR", "USD")]), r3(EU.loc[n, ("CAGR", "EUR")]), r3(EU.loc[n, ("maxDD", "USD")]),
        r3(EU.loc[n, ("maxDD", "EUR")])] for n in EU.index]
cw = json.loads((R / "15_current_weights.json").read_text())
md = backtest.signal_dates(P.index, 0)
off = md[md <= "2026-11-30"][-1]
M = P.loc[md]
tr = O.trend_sleeve(P, M, ["SPY", "EFA", "TLT", "IEF", "GLD", "DBC"], long_short=True)
tw = tr.loc[off].drop("CASH")
vt = P["QQQ"].pct_change().loc[:off].iloc[-63:].std() * np.sqrt(252)
now = {"official": str(off.date()), "rp": list(cw.values())[0], "trend": {k: r3(v) for k, v in tw.items()},
       "qqq_vol": r3(vt), "qqq_share": r3(min(1.0, 0.20 / vt))}

out = {"asof": str(asof.date()), "drag": drag_rows, "rb": rb_rows, "scatter": scatter, "fam": fam, "famD": famD,
       "series": series, "crash": crash, "unseen": unseen, "headline": headline, "sens": sens, "roll": roll,
       "sav": sav, "sav_inv": sav_inv, "years": years, "eur": eur, "now": now,
       "bench": {w: {n: [r3(BM.loc[n, f"CAGR_{w}"]), r3(BM.loc[n, f"maxDD_{w}"]), r3(BM.loc[n, f"sharpe_{w}"])] for n in BM.index}
                 for w in U.WINDOWS}}
js = json.dumps(out, separators=(",", ":"))
(ROOT / "report" / "efficiency_data.json").write_text(js)
tpl = (ROOT / "report" / "efficiency_template.html").read_text()
assert "/*DATA*/null" in tpl
(ROOT / "report" / "efficiency.html").write_text(tpl.replace("/*DATA*/null", js))
print("wrote report/efficiency.html", len(js) // 1024, "KB of data")
