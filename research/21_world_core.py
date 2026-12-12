"""All world core plus a tech tilt (Nasdaq 100 or World IT): what does covering every country cost?

A cap weighted all world fund holds every country's companies at market
weight, so a new giant in India (or anywhere) enters automatically. The
Nasdaq 100 and MSCI World IT both leave out India and other emerging markets.
Real UCITS funds in EUR from Jun 2013: Vanguard FTSE All-World (VWRL.AS) and
either Invesco EQQQ Nasdaq 100 (EQQQ.XETRA) or Amundi MSCI World IT
(LYPG.XETRA). Long test from Apr 2008 with US listed stand ins converted to
EUR: ACWI (MSCI All Country World), QQQ, and IXN for World IT (IXN already
holds a few percent Asia). India fund (INDA) shown for reference. Reset to target each January, 10 bps per unit traded.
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


def block(P, start, title, extra=(), tilt="Nasdaq 100"):
    s0 = P.loc[start:].index[0]
    say(f"\n{title} ({s0.date()} to {P.index[-1].date()})")
    rows = []
    mixes = [("All world only", {"AW": 1}), (f"70 all world / 30 {tilt}", {"AW": .7, "NDX": .3}),
             ("50 / 50", {"AW": .5, "NDX": .5}), (f"30 all world / 70 {tilt}", {"AW": .3, "NDX": .7}),
             (f"{tilt} only", {"NDX": 1})] + list(extra)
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
say("\n\n==== Same test with World IT as the tilt ====")
RW = pd.concat([eur("VWRL.AS"), eur("LYPG.XETRA")], axis=1, keys=["AW", "NDX"]).ffill().dropna()
AW_ = block(RW, "2013-06-10", "4. Real UCITS funds, all world plus World IT", tilt="World IT")
LW = pd.concat([eur("ACWI.US"), eur("IXN.US")], axis=1, keys=["AW", "NDX"]).ffill().dropna()
BW = block(LW, "2008-04-01", "5. Long test with US listed stand ins (ACWI, IXN)", tilt="World IT")
say("\nRolling 5 year windows, 50/50 with World IT minus 50/50 with Nasdaq 100 (real UCITS funds):")
e1 = run(R, {"AW": .5, "NDX": .5}, "2013-06-10")
e2 = run(RW, {"AW": .5, "NDX": .5}, "2013-06-10")
m = pd.concat([e2, e1], axis=1).dropna().resample("ME").last()
d = ((m.iloc[:, 0] / m.iloc[:, 0].shift(60)) ** .2 - (m.iloc[:, 1] / m.iloc[:, 1].shift(60)) ** .2).dropna()
say(f"   World IT version ahead in {(d > 0).mean():.0%} of {len(d)} windows, gap from {d.min():+.1%} to {d.max():+.1%} a year")
mm = pd.concat([RW["NDX"], R["NDX"], R["AW"]], axis=1, keys=["WIT", "NDX", "AW"]).dropna().resample("ME").last().pct_change().dropna()
say(f"   Monthly correlation with all world: World IT {mm.corr().loc['WIT', 'AW']:.2f}, Nasdaq 100 {mm.corr().loc['NDX', 'AW']:.2f}")
AW_.to_csv(OUT / "21_real_worldit.csv")
BW.to_csv(OUT / "21_long_worldit.csv")
for k, v in {"real": A, "long": B, "india": C}.items():
    v.to_csv(OUT / f"21_{k}.csv")
(OUT / "21_world_core.txt").write_text("\n".join(lines) + "\n")
