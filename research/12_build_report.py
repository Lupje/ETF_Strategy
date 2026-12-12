"""Collect results into report/data.json and inline them into report/index.html."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from etf.lab import Lab, add_series  # noqa: E402
from etf import strategies as S, daily, market, backtest, fast  # noqa: E402

R = ROOT / "results"
B8 = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "VNQ"]
HAA_OFF = ("SPY", "IWM", "VEA", "VWO", "VNQ", "DBC", "IEF", "TLT")
START = "2001-08-01"

# ---------- 1. monthly growth curves for the picker ----------
lab = Lab(B8 + ["IEF", "SCZ", "VEA", "VWO", "DBC", "TIP"], extended=True)
add_series(lab, "QQQx2", market.synthetic_leveraged(lab.P, "QQQ", 2))
M, P = lab.M, lab.P
haa = S.haa(M, HAA_OFF, "TIP", ("CASH", "IEF"), 4)
q10 = S.trend_filter(M, "QQQ", "IEF", "sma10")
adm = S.dual_momentum(M, ["SPY", "SCZ"], "TLT", "136", "zero")
rules = [
    ("spy", "SPY buy and hold", S.buy_hold(M, {"SPY": 1}), "Hold the S&P 500 ETF and reinvest dividends. The benchmark."),
    ("qqq", "QQQ buy and hold", S.buy_hold(M, {"QQQ": 1}), "Hold the Nasdaq 100 ETF. The tougher benchmark."),
    ("q10", "QQQ with 10 month trend filter", q10,
     "Month end: if QQQ closes above its average month end price of the last 10 months, hold QQQ; otherwise hold IEF (7 to 10 year Treasuries)."),
    ("haa", "HAA (Keller 2023)", haa,
     "Canary: if TIP has negative momentum, everything goes to the better of cash or IEF. Otherwise hold the top 4 of 8 ETFs by momentum, each slot switching to cash or IEF if its own momentum is negative."),
    ("core", "50% QQQ held + 50% HAA", S.blend(S.buy_hold(M, {"QQQ": 1}), haa),
     "Half the money stays in QQQ all the time. The other half follows HAA. Rebalanced to 50/50 every month."),
    ("three", "QQQ trend + ADM + HAA, one third each", S.blend(q10, adm, haa),
     "Three independent rules, one third of the money each, rebalanced monthly."),
    ("adm", "Accelerating dual momentum", adm,
     "Compare SPY and SCZ (international small caps) on the sum of their 1, 3 and 6 month returns. Hold the stronger if its score is positive, otherwise TLT (long Treasuries)."),
    ("b8", "Basket of 8, top 1 by 12 month return", S.rotation(M, B8, 1, "12", "zero", ["IEF", "CASH"]),
     "SPY, QQQ, IWM, EFA, EEM, TLT, GLD, VNQ: hold the one with the best 12 month return, or the better of IEF and cash if even the best is negative. The idea in the story you read."),
    ("lev", "2x QQQ with 200 day filter (synthetic)", daily.sma_switch(P, "QQQ", "QQQx2", "IEF", 200, 0.03),
     "Daily check: hold a 2x daily leveraged Nasdaq 100 fund while QQQ is above its 200 day average (3% band to cut whipsaw), otherwise IEF. Synthetic history, costs included."),
]
curves = {}
for key, name, W, desc in rules:
    e = backtest.run(P, W, name, start=START).equity
    m = e.resample("ME").last()
    m.index = m.index.where(m.index <= e.index[-1], e.index[-1])  # partial last month: real date
    curves[key] = pd.concat([e.iloc[:1], m])  # anchor at the first trading day of the window
eqm = pd.DataFrame(curves).dropna()
eqm = eqm / eqm.iloc[0]
series = {"dates": [d.strftime("%Y-%m-%d") for d in eqm.index],
          "rules": [{"key": k, "name": n, "desc": d, "v": [round(float(x), 5) for x in eqm[k].values]}
                    for k, n, _, d in rules]}

# ---------- 2. sweep scatter ----------
sw = pd.read_csv(R / "04_sweep.csv", dtype={"score": str}).fillna({"filter": "-", "safe": "-"})
key = ["universe", "score", "top", "filter", "safe"]
wide = sw.pivot_table(index=key, columns="period", values=["CAGR", "sharpe", "maxDD"])
bench = wide.loc["benchmark"]
strat = wide.drop("benchmark", level=0)
b = sw[sw.universe == "benchmark"].set_index(["score", "period"])
best = strat[("sharpe", "IS")].idxmax()
scatter = {
    "pts": [[round(float(a), 3), round(float(c), 3)] for a, c in zip(strat[("sharpe", "IS")], strat[("sharpe", "OOS")])],
    "spy_is": float(b.loc[("SPY", "IS"), "sharpe"]), "spy_oos": float(b.loc[("SPY", "OOS"), "sharpe"]),
    "qqq_is": float(b.loc[("QQQ", "IS"), "sharpe"]), "qqq_oos": float(b.loc[("QQQ", "OOS"), "sharpe"]),
    "best": [float(strat.loc[best, ("sharpe", "IS")]), float(strat.loc[best, ("sharpe", "OOS")])],
    "best_name": f"{best[0]}, score {best[1]}, top {best[2]}, safe {best[4]}",
    "n": int(len(strat)),
}
wins = []
for per, lab_ in [("IS", "2000 to 2012"), ("OOS", "2013 to 2026"), ("full", "2000 to 2026")]:
    c = strat[("CAGR", per)]; s = strat[("sharpe", per)]; m = strat[("maxDD", per)]
    wins.append([lab_, float((c > b.loc[("SPY", per), "CAGR"]).mean()), float((c > b.loc[("QQQ", per), "CAGR"]).mean()),
                 float((s > b.loc[("SPY", per), "sharpe"]).mean()), float((m > b.loc[("SPY", per), "maxDD"]).mean()),
                 float(c.median()), float(b.loc[("SPY", per), "CAGR"]), float(b.loc[("QQQ", per), "CAGR"])])
from scipy.stats import spearmanr  # noqa: E402
rho = {m: float(spearmanr(strat[(m, "IS")], strat[(m, "OOS")])[0]) for m in ["CAGR", "sharpe", "maxDD"]}
dec = pd.qcut(strat[("sharpe", "IS")], 10, labels=False) + 1
deciles = [float(x) for x in strat[("sharpe", "OOS")].groupby(dec).median().values]

# ---------- 3. trend filter on many assets ----------
ta = pd.read_csv(R / "09a_trend_filter_assets.csv")
trend_assets = ta[["asset", "B&H CAGR", "trend CAGR", "B&H maxDD", "trend maxDD"]].values.tolist()

# ---------- 4. leverage ----------
lv = pd.read_csv(R / "06_leverage.csv").rename(columns={"Unnamed: 0": "period"})
keep = ["QQQ buy and hold", "2x QQQ buy and hold", "3x QQQ buy and hold", "QQQ 200d daily, else IEF",
        "2x QQQ 200d 3% band, else IEF", "3x QQQ 200d 3% band, else IEF", "2x QQQ, 10m SMA, else IEF", "SPY buy and hold"]
lev = []
for n in keep:
    row = [n]
    for per in ["1993-2026", "2000-2012", "2013-2026"]:
        x = lv[(lv.period == per) & (lv.name == n)].iloc[0]
        row += [float(x.CAGR), float(x.maxDD)]
    lev.append(row)

# ---------- 5. savings plans ----------
ct = pd.read_csv(R / "08_contributions.csv")
roll = ct[ct.start != "2000-2026"]
base = roll[roll.rule == "DCA SPY"].set_index("start")["irr"]
plans = []
pick = [("DCA QQQ", "new money only", "Buy QQQ every month"),
        ("DCA SPY", "new money only", "Buy SPY every month"),
        ("QQQ if above 10m SMA, else IEF", "new money only", "New money to QQQ if above its 10 month average, else IEF"),
        ("QQQ if above 10m SMA, else IEF", "full rotation", "Same rule, whole pot switches"),
        ("Accelerating dual momentum", "full rotation", "Accelerating dual momentum, whole pot"),
        ("Equity5 top1 12m, no filter", "new money only", "New money to strongest of 5 equity ETFs"),
        ("Basket8 top1 12m momentum", "new money only", "New money to strongest of the basket of 8"),
        ("Basket8 top1 12m momentum", "full rotation", "Basket of 8, whole pot switches"),
        ("HAA balanced", "full rotation", "HAA, whole pot"),
        ("Basket8 weakest 12m (buy the dip)", "new money only", "New money to the weakest of the basket of 8")]
full = ct[ct.start == "2000-2026"].set_index(["rule", "mode"])
for r_, m_, label in pick:
    g = roll[(roll.rule == r_) & (roll["mode"] == m_)].set_index("start")
    f = full.loc[(r_, m_)]
    plans.append([label, float(g.irr.median()), float(g.irr.min()), float((g.irr > base.reindex(g.index) + 1e-9).mean()),
                  float(g.worst_drop.median()), float(f.final), float(f.irr)])

# ---------- 6. timing luck, costs, shortlist ----------
tl = pd.read_csv(R / "10_finalists_timing.csv")
order = ["SPY buy and hold", "QQQ buy and hold", "60/40 SPY/IEF", "Control: 70 QQQ + 30 IEF", "Control: 50 QQQ + 50 IEF",
         "QQQ 10m trend, else IEF", "HAA balanced", "Core/satellite: 50 QQQ + 50 HAA", "Three way: QQQ trend + ADM + HAA"]
short = []
for n in order:
    row = [n]
    for per in ["2001-2026", "2001-2012", "2013-2026"]:
        g = tl[(tl.rule == n) & (tl.period == per)]
        row += [float(g.CAGR.median()), float(g.CAGR.min()), float(g.CAGR.max()), float(g.maxDD.min()), float(g.sharpe.median())]
    short.append(row)
tb = pd.read_csv(R / "09b_timing_luck.csv")
timing = []
for n, g in tb.groupby("rule"):
    timing.append([n, float(g.CAGR.min()), float(g.CAGR.median()), float(g.CAGR.max()), float(g.maxDD.min()), float(g.maxDD.max())])
cs = pd.read_csv(R / "09c_costs.csv")
costs = {"bps": cs.cost_bps.tolist(), "cols": [c for c in cs.columns if c != "cost_bps"],
         "rows": cs.drop(columns="cost_bps").values.tolist()}
r5 = pd.read_csv(R / "10_finalists_rolling5y.csv", index_col=0)
rolling = [[n] + [float(x) for x in r5.loc[n].values] for n in order]
yrs = pd.read_csv(R / "10_finalists_years.csv", index_col=0)
ycols = ["SPY buy and hold", "QQQ buy and hold", "QQQ 10m trend, else IEF", "HAA balanced", "Core/satellite: 50 QQQ + 50 HAA"]
years = {"cols": ycols, "rows": [[int(y)] + [float(yrs.loc[y, c]) for c in ycols] for y in yrs.index]}

# ---------- 7. classics, current signals, EUR ----------
cl = pd.read_csv(R / "02_classics.csv").rename(columns={"Unnamed: 0": "era"})
classics = {}
for era, g in cl.groupby("era"):
    classics[era] = {"window": f"{g['start'].iloc[0]} to {g['end'].iloc[0]}",
                     "rows": g[["name", "CAGR", "maxDD", "sharpe", "worst_year"]].values.tolist()}
sig = json.loads((R / "11_current_signals.json").read_text())
eur = pd.read_csv(R / "11_eur_view.csv", header=[0, 1], index_col=0)
eurt = [[n, float(eur.loc[n, ("CAGR", "USD")]), float(eur.loc[n, ("CAGR", "EUR")]),
         float(eur.loc[n, ("maxDD", "USD")]), float(eur.loc[n, ("maxDD", "EUR")])] for n in eur.index]

data = {"asof": str(P.index[-1].date()), "start": START, "series": series, "scatter": scatter, "wins": wins,
        "rho": rho, "deciles": deciles, "trend_assets": trend_assets, "lev": lev, "plans": plans,
        "short": short, "timing": timing, "costs": costs, "rolling": rolling, "years": years,
        "classics": classics, "signals": sig, "eur": eurt}
out = json.dumps(data, separators=(",", ":"), allow_nan=False)
(ROOT / "report" / "data.json").write_text(out)
tpl = (ROOT / "report" / "template.html").read_text()
(ROOT / "report" / "index.html").write_text(tpl.replace("/*DATA*/null", out))
print(f"data.json {len(out)/1024:.0f} KB; best IS variant: {scatter['best_name']} {scatter['best']}")
