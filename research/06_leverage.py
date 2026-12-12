"""Leverage plus trend filters on the Nasdaq 100 and S&P 500, extended back to 1993."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf.lab import Lab, add_series  # noqa: E402
from etf import strategies as S, market, metrics, daily  # noqa: E402

pd.set_option("display.width", 250)
lab = Lab(["SPY", "QQQ", "IEF", "TLT", "GLD", "SHY"], extended=True)
for b in ["QQQ", "SPY"]:
    for L in [2, 3]:
        add_series(lab, f"{b}x{L}", market.synthetic_leveraged(lab.P, b, L))
M, P = lab.M, lab.P


def lev_trend(asset_signal, hold, safe, kind="sma10"):
    s = S.score(M[[asset_signal]], kind)[asset_signal]
    W = S.empty(M, [hold, safe])
    W.loc[s > 0, hold] = 1.0
    W.loc[s <= 0, safe] = 1.0
    return W[s.notna()]


rules = [
    ("SPY buy and hold", S.buy_hold(M, {"SPY": 1})),
    ("QQQ buy and hold", S.buy_hold(M, {"QQQ": 1})),
    ("2x QQQ buy and hold", S.buy_hold(M, {"QQQx2": 1})),
    ("3x QQQ buy and hold", S.buy_hold(M, {"QQQx3": 1})),
    ("QQQ, 10m SMA, else IEF", lev_trend("QQQ", "QQQ", "IEF")),
    ("2x QQQ, 10m SMA, else IEF", lev_trend("QQQ", "QQQx2", "IEF")),
    ("3x QQQ, 10m SMA, else IEF", lev_trend("QQQ", "QQQx3", "IEF")),
    ("2x QQQ, 10m SMA, else cash", lev_trend("QQQ", "QQQx2", "CASH")),
    ("2x SPY, 10m SMA, else IEF", lev_trend("SPY", "SPYx2", "IEF")),
    ("QQQ 200d daily, else IEF", daily.sma_switch(P, "QQQ", "QQQ", "IEF", 200)),
    ("2x QQQ 200d daily, else IEF", daily.sma_switch(P, "QQQ", "QQQx2", "IEF", 200)),
    ("3x QQQ 200d daily, else IEF", daily.sma_switch(P, "QQQ", "QQQx3", "IEF", 200)),
    ("2x QQQ 200d 3% band, else IEF", daily.sma_switch(P, "QQQ", "QQQx2", "IEF", 200, band=0.03)),
    ("3x QQQ 200d 3% band, else IEF", daily.sma_switch(P, "QQQ", "QQQx3", "IEF", 200, band=0.03)),
]
COLS = ["CAGR", "vol", "sharpe", "maxDD", "calmar", "ulcer", "worst_year", "underwater_mo", "win_36m", "switches_yr", "final_x"]
allres = {}
for label, s, e in [("1993-2026", "1993-01-01", None), ("2000-2012", "2000-01-01", "2012-12-31"),
                    ("2013-2026", "2013-01-01", None), ("2000-2026", "2000-01-01", None)]:
    res = {n: lab.run(W, n, start=s) for n, W in rules}
    rows = [lab.stats(r, start=s, end=e) for r in res.values()]
    tab = pd.DataFrame(rows).set_index("name")
    print(f"\n=== {label}")
    print(metrics.fmt(tab[COLS]).to_string())
    allres[label] = tab
pd.concat(allres).to_csv("results/06_leverage.csv")
