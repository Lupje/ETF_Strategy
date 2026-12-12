"""Data quality checks: adjusted_close vs own total return, outliers, proxy tracking."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf import data, universe  # noqa: E402

print("== 1. adjusted_close vs total return rebuilt from close + dividends + splits")
for t in ["SPY", "QQQ", "TLT", "GLD", "EEM", "VNQ", "TQQQ", "VFINX", "VUSTX"]:
    px = data.eod(t)
    dv = data.dividends(t)
    sp = data.splits(t)
    close = px["close"]
    # split factor per day: price on split day is post split, so ratio = new/old
    fac = pd.Series(1.0, index=close.index)
    for d, row in sp.iterrows():
        a, b = (float(x) for x in str(row["split"]).split("/"))
        if d in fac.index:
            fac.loc[d] = a / b
    div = pd.Series(0.0, index=close.index)
    for d, row in dv.iterrows():
        if d in div.index:
            div.loc[d] += float(row["value"])
    # EODHD dividend values are in post-split terms of the time; treat as per share on ex date
    tr = (close + div) / (close.shift(1) / fac)
    tr = tr.iloc[1:]
    mine = tr.prod()
    adj = px["adjusted_close"]
    theirs = adj.iloc[-1] / adj.iloc[0]
    yrs = (close.index[-1] - close.index[0]).days / 365.25
    print(f"{t:6s} {yrs:5.1f}y  own TR CAGR {mine**(1/yrs)-1:7.2%}  EODHD adj CAGR {theirs**(1/yrs)-1:7.2%}"
          f"  price only {(close.iloc[-1]*fac.prod()/close.iloc[0])**(1/yrs)-1:7.2%}  divs {len(dv)} splits {len(sp)}")

print("\n== 2. outliers: daily |return| > 20% on adjusted_close, and non-positive prices")
for t in universe.ALL:
    adj = data.eod(t)["adjusted_close"]
    r = adj.pct_change().dropna()
    bad = r[r.abs() > 0.20]
    nonpos = (adj <= 0).sum()
    if len(bad) or nonpos:
        print(f"{t:14s} {len(bad)} big moves, {nonpos} non positive; e.g. {[(str(d.date()), round(v,3)) for d, v in bad.head(4).items()]}")

print("\n== 3. proxy tracking in overlap (monthly returns): correlation, annual return gap")
pairs = [("SPY", "VFINX"), ("TLT", "VUSTX"), ("IEF", "VFITX"), ("SHY", "VFISX"), ("AGG", "VBMFX"),
         ("QQQ", "RYOCX"), ("EFA", "VTMGX"), ("VEU", "VGTSX"), ("EEM", "VEIEX"), ("VNQ", "VGSIX"),
         ("IWM", "NAESX"), ("GLD", "XAUUSD.FOREX"), ("TIP", "VIPSX"), ("HYG", "VWEHX"), ("LQD", "VWESX"),
         ("SCZ", "VINEX"), ("XLK", "FSPTX"), ("VGK", "VEURX")]
for etf, prx in pairs:
    p = data.prices([etf, prx]).dropna()
    m = p.resample("ME").last().pct_change().dropna()
    c = m.corr().iloc[0, 1]
    yrs = len(m) / 12
    g = ((1 + m).prod() ** (1 / yrs) - 1)
    print(f"{etf:5s} vs {prx:13s} {m.index[0].date()}..  corr {c:5.3f}  CAGR {g[etf]:6.2%} vs {g[prx]:6.2%}  gap {g[prx]-g[etf]:+6.2%}")
