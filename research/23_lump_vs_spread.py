"""Invest all at once, or spread over 12 months? Also when the fund is already
10% to 30% below its high (as World IT is in Dec 2026).

Same EUR series as research/22 (World IT spliced from XLK, IXN and the Amundi
UCITS fund; Nasdaq 100 from 1986; S&P 500 from 1986). For each start month:
lump sum invests everything at that month end; spreading invests 1/12 at each
of the next 12 month ends, money waiting earns nothing. Both are valued
5 years after the start.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf import data, market  # noqa: E402

OUT = Path("results")
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


fx = data.eod("EURUSD.FOREX")["close"].astype(float)
U = market.load(["QQQ", "SPY", "XLK"], extended=True)


def to_eur(s):
    s = s.dropna()
    return (s / fx.reindex(s.index).ffill()).dropna()


def raw_eur(t):
    s = data.eod(t)["adjusted_close"].astype(float).dropna()
    return to_eur(s) if t.endswith(".US") else s


def splice(*parts):
    out = parts[0].dropna()
    for p in parts[1:]:
        p = p.dropna().loc[:out.index[0]]
        out = pd.concat([p.iloc[:-1] / p.iloc[-1] * out.iloc[0], out])
    return out


S = {"World IT": splice(raw_eur("LYPG.XETRA"), raw_eur("IXN.US"), to_eur(U["XLK"].loc["1998-12-22":])),
     "Nasdaq 100": to_eur(U["QQQ"].loc["1986-01-01":]),
     "S&P 500": to_eur(U["SPY"].loc["1986-01-01":])}
H = 60
say("Lump sum versus spreading over 12 months, value after 5 years, EUR")
rows = []
for n, s in S.items():
    m = s.resample("ME").last()
    dd = (m / s.cummax().resample("ME").last() - 1).values
    v = m.values
    for i in range(len(v) - H):
        lump = v[i + H] / v[i]
        spread = np.mean([v[i + H] / v[i + k] for k in range(12)])
        rows.append({"index": n, "start": m.index[i], "dd": dd[i], "lump": lump, "spread": spread})
D = pd.DataFrame(rows)
out = []
for n in S:
    d = D[D["index"] == n]
    for lab, lo, hi in [("any month", -1.01, 0.01), ("10% to 30% below the high", -0.30, -0.10)]:
        x = d[(d["dd"] > lo) & (d["dd"] <= hi)]
        diff = x["lump"] / x["spread"] - 1
        out.append({"index": n, "start when": lab, "start months": len(x),
                    "lump sum ahead": (diff > 0).mean(), "median gap": diff.median(),
                    "lump better by up to": diff.max(), "lump worse by up to": diff.min(),
                    "lump lost money": (x["lump"] < 1).mean(), "spread lost money": (x["spread"] < 1).mean()})
R = pd.DataFrame(out)
f = R.copy()
for c in R.columns[3:]:
    f[c] = R[c].map(lambda v: f"{v:+.0%}" if "gap" in c or "by up" in c else f"{v:.0%}")
say(f.to_string(index=False))
R.to_csv(OUT / "23_lump_vs_spread.csv", index=False)
(OUT / "23_lump_vs_spread.txt").write_text("\n".join(lines) + "\n")
