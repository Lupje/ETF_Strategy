"""All world core plus a tech tilt: what does covering every country cost?

A cap weighted all world fund holds every country's companies at market
weight, so a new giant in India (or anywhere) enters automatically. The
Nasdaq 100 and MSCI World IT both leave out India and other emerging markets.
Real UCITS funds in EUR from Jun 2013: Vanguard FTSE All-World (VWRL.AS) and
Invesco EQQQ Nasdaq 100 (EQQQ.XETRA). Long test from Apr 2008 with US listed
stand ins converted to EUR: ACWI (MSCI All Country World) and QQQ. India fund
(INDA) shown for reference. Reset to target each January, 10 bps per unit traded.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf import data, metrics  # noqa: E402

pd.set_option("display.width", 250)
OUT = Path("results")
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


fx = data.eod("EURUSD.FOREX")["close"].astype(float)


def eur(t):
    s = data.eod(t)["adjusted_close"].astype(float).dropna()
    return (s / fx.reindex(s.index).ffill()).dropna() if t.endswith(".US") else s


def run(P, w, start, cost=10.0):
    P = P.loc[start:].dropna()
    cols = list(w)
    w = np.array([w[c] for c in cols])
    v = P[cols].values
    first = P.groupby(P.index.year).head(1).index
    reb = sorted(set([0] + list(P.index.get_indexer(first))))
    eq, val, h = np.empty(len(P)), 1.0, np.zeros(len(cols))
    for k, s in enumerate(reb):
        e = reb[k + 1] if k + 1 < len(reb) else len(P) - 1
        val *= 1 - cost / 1e4 * np.abs(w - (h if k else 0)).sum()
        rel = v[s:e + 1] / v[s]
        path = rel @ w
        eq[s:e + 1] = val * path
        val *= path[-1]
        h = w * rel[-1] / path[-1]
    return pd.Series(eq, index=P.index)


def block(P, start, title, extra=()):
    s0 = P.loc[start:].index[0]
    say(f"\n{title} ({s0.date()} to {P.index[-1].date()})")
    rows = []
    mixes = [("All world only", {"AW": 1}), ("70 all world / 30 Nasdaq 100", {"AW": .7, "NDX": .3}),
             ("50 / 50", {"AW": .5, "NDX": .5}), ("30 all world / 70 Nasdaq 100", {"AW": .3, "NDX": .7}),
             ("Nasdaq 100 only", {"NDX": 1})] + list(extra)
    for name, w in mixes:
        eq = run(P, w, s0)
        st = metrics.stats(eq)
        y = eq.resample("YE").last()
        m = eq.resample("ME").last()
        r5 = ((m / m.shift(60)) ** (1 / 5) - 1).dropna()
        rows.append({"portfolio": name, "per year": st["CAGR"], "vol": st["vol"], "worst fall": st["maxDD"],
                     "2022": y.loc["2022"].iloc[0] / y.loc["2021"].iloc[0] - 1,
                     "worst 5y (per year)": r5.min(), "months under water": st["underwater_mo"],
                     "EUR 10k became": 10000 * st["final_x"]})
    df = pd.DataFrame(rows).set_index("portfolio")
    f = df.copy()
    for c in f:
        f[c] = df[c].map((lambda v: f"{v:.0f}") if c == "months under water" else
                         (lambda v: f"{v:,.0f}") if c.startswith("EUR") else (lambda v: f"{v:.1%}"))
    say(f.to_string())
    return df


say("All world core plus Nasdaq 100, EUR, dividends included")
R = pd.concat([eur("VWRL.AS"), eur("EQQQ.XETRA")], axis=1, keys=["AW", "NDX"]).ffill().dropna()
A = block(R, "2013-06-10", "1. Real UCITS funds")
L = pd.concat([eur("ACWI.US"), eur("QQQ.US"), eur("INDA.US")], axis=1, keys=["AW", "NDX", "IN"]).ffill()
B = block(L[["AW", "NDX"]].dropna(), "2008-04-01", "2. Long test with US listed stand ins (ACWI, QQQ)")
C = block(L.dropna(), "2012-02-10", "3. From the India fund's launch, with India alone for reference",
          extra=[("India only (INDA)", {"IN": 1})])
y = L.dropna().resample("YE").last().pct_change().dropna()
y.index = y.index.year
say("\nYears India beat the Nasdaq 100 (EUR): " + ", ".join(str(i) for i in y.index[y["IN"] > y["NDX"]]))
for k, v in {"real": A, "long": B, "india": C}.items():
    v.to_csv(OUT / f"21_{k}.csv")
(OUT / "21_world_core.txt").write_text("\n".join(lines) + "\n")
