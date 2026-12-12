"""World IT, Nasdaq 100, or both?

Real UCITS funds in EUR: Amundi MSCI World IT (LYPG.XETRA, from Sep 2010) and
Invesco EQQQ Nasdaq 100 (EQQQ.XETRA). The long test from Jan 2002 uses US
listed stand ins converted to EUR: IXN for World IT (it already holds a few
percent Asia) and QQQ for the Nasdaq 100. Mixes are reset to target on the
first trading day of each year, 10 bps per unit traded.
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


def run(P, w, start, end=None, cost=10.0):
    P = P.loc[start:end].dropna()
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


def block(P, start, title, end=None):
    s0 = P.loc[start:].index[0]
    say(f"\n{title} ({s0.date()} to {(P.loc[:end].index[-1] if end else P.index[-1]).date()})")
    rows = []
    for name, w in [("World IT only", {"WIT": 1}), ("Nasdaq 100 only", {"NDX": 1}),
                    ("70 World IT / 30 Nasdaq 100", {"WIT": .7, "NDX": .3}),
                    ("50 / 50", {"WIT": .5, "NDX": .5}), ("30 World IT / 70 Nasdaq 100", {"WIT": .3, "NDX": .7})]:
        eq = run(P, w, s0, end)
        st = metrics.stats(eq)
        y = eq.resample("YE").last()
        m = eq.resample("ME").last()
        r5 = ((m / m.shift(60)) ** (1 / 5) - 1).dropna()
        rows.append({"portfolio": name, "per year": st["CAGR"], "vol": st["vol"], "worst fall": st["maxDD"],
                     "worst 12m": st["worst_12m"], "months under water": st["underwater_mo"],
                     "worst 5y (per year)": r5.min() if len(r5) else np.nan,
                     "2022": y.loc["2022"].iloc[0] / y.loc["2021"].iloc[0] - 1 if s0.year < 2022 else np.nan,
                     "EUR 10k became": 10000 * st["final_x"]})
    df = pd.DataFrame(rows).set_index("portfolio")
    f = df.copy()
    for c in f:
        f[c] = df[c].map((lambda v: f"{v:.0f}") if c == "months under water" else
                         (lambda v: f"{v:,.0f}") if c.startswith("EUR") else (lambda v: f"{v:.1%}"))
    say(f.to_string())
    return df


R = pd.concat([eur("LYPG.XETRA"), eur("EQQQ.XETRA")], axis=1, keys=["WIT", "NDX"]).ffill().dropna()
L = pd.concat([eur("IXN.US"), eur("QQQ.US")], axis=1, keys=["WIT", "NDX"]).ffill().dropna()
say("World IT, Nasdaq 100 or both, EUR, dividends included, reset each January")
A = block(R, "2010-10-01", "1. Real UCITS funds")
B = block(L, "2002-01-02", "2. Long test with US listed stand ins (IXN, QQQ)")
m = R.resample("ME").last().pct_change().dropna()
say(f"\nMonthly correlation of the two UCITS funds: {m.corr().iloc[0, 1]:.2f}")
y = R.resample("YE").last().pct_change().dropna().loc["2011":]
y.index = y.index.year
gap = (y["WIT"] - y["NDX"])
say(f"Yearly gap World IT minus Nasdaq 100 (points): median {gap.abs().median()*100:.1f} apart, "
    f"World IT ahead in {(gap > 0).sum()} of {len(gap)} years, largest gaps {gap.max()*100:+.1f} ({gap.idxmax()}) and {gap.min()*100:+.1f} ({gap.idxmin()})")
A.to_csv(OUT / "20_real.csv")
B.to_csv(OUT / "20_long.csv")
(OUT / "20_wit_plus_ndx.txt").write_text("\n".join(lines) + "\n")
