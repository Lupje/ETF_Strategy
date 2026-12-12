"""How often and how deep do tech funds fall, and did buying in a fall pay?

All in EUR with dividends included (US series divided by EURUSD).
  World IT:   Amundi MSCI World IT UCITS (LYPG) from Sep 2010, IXN (global tech)
              from Nov 2001, XLK (US tech sector) from Dec 1998.
  Nasdaq 100: QQQ, before Mar 1999 the Nasdaq 100 index plus ~0.5% dividends.
  S&P 500:    SPY, before 1993 VFINX.
  All world:  ACWI (US listed) from Apr 2008, for the recent era only.
A "fall" runs from an all time high to the next all time high; its depth is
the lowest point in between.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf import data, market  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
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
    """parts newest first; each older part is scaled to meet the newer one."""
    out = parts[0].dropna()
    for p in parts[1:]:
        p = p.dropna().loc[:out.index[0]]
        out = pd.concat([p.iloc[:-1] / p.iloc[-1] * out.iloc[0], out])
    return out


S = {
    "World IT": splice(raw_eur("LYPG.XETRA"), raw_eur("IXN.US"), to_eur(U["XLK"].loc["1998-12-22":])),
    "Nasdaq 100": to_eur(U["QQQ"].loc["1986-01-01":]),
    "S&P 500": to_eur(U["SPY"].loc["1986-01-01":]),
    "All world (from 2008)": raw_eur("ACWI.US"),
}
say("Falls from a previous high, EUR, dividends included")
for n, s in S.items():
    say(f"   {n:22s} {s.index[0].date()} to {s.index[-1].date()}")


def episodes(s, min_depth=-0.10):
    peak = s.cummax()
    dd = s / peak - 1
    out, i, n = [], 0, len(s)
    v = dd.values
    while i < n:
        if v[i] < 0:
            j = i
            while j < n and v[j] < 0:
                j += 1
            seg = dd.iloc[i:j]
            depth = seg.min()
            if depth <= min_depth:
                p = s.index[i - 1] if i > 0 else s.index[0]
                t = seg.idxmin()
                rec = s.index[j] if j < n else None
                out.append({"high": p.date(), "low": t.date(), "depth": depth,
                            "months to low": (t - p).days / 30.44,
                            "months low to new high": ((rec - t).days / 30.44) if rec is not None else np.nan,
                            "total months below high": ((rec or s.index[-1]) - p).days / 30.44,
                            "recovered": rec is not None})
            i = j
        else:
            i += 1
    return pd.DataFrame(out)


def fmt(df):
    f = df.copy()
    f["depth"] = df["depth"].map(lambda v: f"{v:.0%}")
    for c in ["months to low", "months low to new high", "total months below high"]:
        f[c] = df[c].map(lambda v: f"{v:.0f}" if pd.notna(v) else "not yet")
    f["recovered"] = df["recovered"].map(lambda v: "" if v else "still below")
    return f.to_string(index=False)


say("\n1. Every fall of 15% or more, World IT")
E = episodes(S["World IT"], -0.15)
say(fmt(E))
say("\n   Every fall of 15% or more, Nasdaq 100")
EN = episodes(S["Nasdaq 100"], -0.15)
say(fmt(EN))

say("\n2. How often, per index (falls counted once, by their deepest point)")
rows = []
for n, s in S.items():
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    e = episodes(s, -0.10)
    dd = s / s.cummax() - 1
    r = {"index": n, "years": round(yrs, 1)}
    for k in [0.10, 0.20, 0.30, 0.50]:
        c = (e["depth"] <= -k).sum() if len(e) else 0
        r[f"falls >= {k:.0%}"] = c
        r[f"one every (yrs) >= {k:.0%}"] = round(yrs / c, 1) if c else np.nan
    for k in [0.10, 0.20, 0.30]:
        r[f"time >= {k:.0%} below high"] = (dd <= -k).mean()
    rows.append(r)
F = pd.DataFrame(rows).set_index("index")
f = F.copy()
for c in f:
    if c.startswith("time"):
        f[c] = F[c].map(lambda v: f"{v:.0%}")
say(f.to_string())

say("\n3. Did buying in a fall pay? Return per year after buying at a month end, by how far below the high")
rows = []
for n in ["World IT", "Nasdaq 100", "S&P 500"]:
    s = S[n]
    m = s.resample("ME").last()
    dd = m / s.cummax().resample("ME").last() - 1
    for h in [3, 5, 10]:
        fw = (m.shift(-12 * h) / m) ** (1 / h) - 1
        d = pd.DataFrame({"dd": dd, "fw": fw}).dropna()
        for lab, lo, hi in [("any month", -1.01, 0.01), ("within 10% of high", -0.10, 0.01),
                            ("10% to 20% below", -0.20, -0.10), ("20% to 35% below", -0.35, -0.20),
                            ("more than 35% below", -1.01, -0.35)]:
            x = d[(d["dd"] > lo) & (d["dd"] <= hi)]["fw"]
            if len(x) < 6:
                continue
            rows.append({"index": n, "hold (yrs)": h, "bought when": lab, "months": len(x),
                         "median per year": x.median(), "worst per year": x.min(), "share with a gain": (x > 0).mean()})
Fw = pd.DataFrame(rows)
f = Fw.copy()
for c in ["median per year", "worst per year", "share with a gain"]:
    f[c] = Fw[c].map(lambda v: f"{v:.1%}" if c != "share with a gain" else f"{v:.0%}")
say(f.to_string(index=False))

say("\n4. Buying at the 2000 high: one lump sum versus EUR 500 a month from Mar 2000")
for n in ["World IT", "Nasdaq 100"]:
    s = S[n].loc["2000-03-01":]
    m = s.resample("ME").last()
    lump = m / m.iloc[0]
    units = (500 / m).cumsum()
    val = units * m
    paid = 500 * np.arange(1, len(m) + 1)
    ratio = val / paid
    low = lump.idxmin()
    ok_lump = lump.loc[low:][lump.loc[low:] >= 1].index
    say(f"   {n}: lump sum fell to {lump.min():.0%} of its start ({low.date()}), back to break even "
        f"{ok_lump[0].date() if len(ok_lump) else 'never'}; monthly plan was "
        f"{ratio.min() - 1:+.0%} at its worst ({ratio.idxmin().date()}) and in profit for good from "
        f"{ratio[ratio < 1].index[-1].date() if (ratio < 1).any() else 'start'}; "
        f"by {s.index[-1].date()}: lump x{lump.iloc[-1]:.1f}, plan EUR {val.iloc[-1]:,.0f} for EUR {paid[-1]:,.0f} paid")

say("\n5. Where each index stands now")
for n, x in S.items():
    say(f"   {n:22s} {x.iloc[-1] / x.cummax().iloc[-1] - 1:+.1%} from its high of {x.idxmax().date()} (as of {x.index[-1].date()})")

E.to_csv(OUT / "22_worldit_falls.csv", index=False)
EN.to_csv(OUT / "22_nasdaq_falls.csv", index=False)
F.to_csv(OUT / "22_frequency.csv")
Fw.to_csv(OUT / "22_buy_in_falls.csv", index=False)
(OUT / "22_drawdowns.txt").write_text("\n".join(lines) + "\n")
