"""Does World IT already give you "future tech", or do theme funds add something?

Theme funds (robotics, AI, quantum, disruptive innovation) against World IT
(Amundi MSCI World IT UCITS) and the Nasdaq 100 (Invesco EQQQ UCITS), each
measured from the theme fund's own launch so every pair covers the same days.
All in EUR with dividends included; US and London USD listings are divided by
EURUSD. Buy and hold, only the funds' own costs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf import data, metrics  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
OUT = Path("results")
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


fx = data.eod("EURUSD.FOREX")["close"].astype(float)
USD = {"US", "LSE"}


def eur(t):
    s = data.eod(t)["adjusted_close"].astype(float).dropna()
    if t.split(".")[1] in USD:
        s = s / fx.reindex(s.index).ffill()
    return s.dropna()


THEMES = {
    "Robotics: ROBO Global (US, 2013)": "ROBO.US",
    "Robotics: L&G ROBO (UCITS)": "ROBO.LSE",
    "Robotics: iShares Automation & Robotics (UCITS)": "RBOT.LSE",
    "Robotics & AI: Global X BOTZ (US)": "BOTZ.US",
    "Robotics: ARK Autonomous Tech (US)": "ARKQ.US",
    "Innovation: ARK Innovation (US)": "ARKK.US",
    "AI: WisdomTree AI (UCITS)": "WTAI.LSE",
    "AI: Xtrackers AI & Big Data (UCITS)": "XAIX.XETRA",
    "AI: L&G AI (UCITS)": "AIAI.LSE",
    "Quantum: Defiance QTUM (US, 2018)": "QTUM.US",
    "Quantum: VanEck Quantum (UCITS, 2025)": "QUTM.XETRA",
}
WIT, NDX = eur("LYPG.XETRA"), eur("EQQQ.XETRA")

say("Theme funds versus World IT and Nasdaq 100, EUR, from each theme fund's launch")
say(f"Data through {WIT.index[-1].date()}")
rows = []
for n, t in THEMES.items():
    s = eur(t)
    r = s.pct_change().dropna()
    flag = "  CHECK" if (r.abs() > 0.25).any() else ""
    a = s.index[0] + pd.Timedelta(days=5)   # skip launch days
    x = pd.concat([s, WIT, NDX], axis=1, keys=["theme", "wit", "ndx"]).ffill().loc[a:].dropna()
    st = {k: metrics.stats(x[k]) for k in x}
    m = x.resample("ME").last()
    ex = (m["theme"] / m["theme"].shift(36)) - (m["wit"] / m["wit"].shift(36))
    rows.append({"fund": n + flag, "from": x.index[0].date(), "years": round(st["theme"]["years"], 1),
                 "theme per year": st["theme"]["CAGR"], "World IT": st["wit"]["CAGR"], "Nasdaq 100": st["ndx"]["CAGR"],
                 "theme worst fall": st["theme"]["maxDD"], "World IT worst fall": st["wit"]["maxDD"],
                 "3y windows theme ahead of World IT": (ex.dropna() > 0).mean() if ex.notna().any() else np.nan,
                 "EUR 10k theme": 10000 * st["theme"]["final_x"], "EUR 10k World IT": 10000 * st["wit"]["final_x"]})
df = pd.DataFrame(rows).set_index("fund")
f = df.copy()
for c in f:
    if c in ("from", "years"):
        continue
    if c.startswith("EUR"):
        f[c] = df[c].map(lambda v: f"{v:,.0f}")
    else:
        f[c] = df[c].map(lambda v: f"{v:.1%}" if pd.notna(v) else "")
say(f.to_string())
say(f"\nTheme funds behind World IT over their own life: {(df['theme per year'] < df['World IT']).sum()} of {len(df)}")
df.to_csv(OUT / "19_future_tech.csv")
(OUT / "19_future_tech.txt").write_text("\n".join(lines) + "\n")
