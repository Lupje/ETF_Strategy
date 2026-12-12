"""Funds that hold the dominant "quality compounders" (Apple, Microsoft, Nvidia,
Alphabet, Amazon, Meta ...), compared in EUR with dividends included.

Four ways a fund ends up holding them:
  1. Size rules: Nasdaq 100 (EQQQ UCITS; QQQ), S&P 500 top 50 (XLG),
     US mega caps (MGC), US mega cap growth (MGK).
  2. Sector rules: MSCI World IT (Amundi LYPG UCITS; holds Apple, Microsoft,
     Nvidia but not Alphabet, Amazon, Meta).
  3. Quality factor rules: iShares MSCI World Quality Factor UCITS (IS3Q),
     picks high return on equity, stable earnings, low debt.
  4. Moat judgement: VanEck Morningstar US Wide Moat (MOAT), equal weights
     wide moat companies that analysts rate as cheap to fair value.
References: SPY (S&P 500) and iShares Core MSCI World (IWDA).

US listed funds are converted to EUR with EURUSD. Several UCITS versions are
too young for long tests, so their US twins stand in (section 4 checks them).
Buy and hold, no trading costs beyond the funds' own.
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


def eur(t):
    s = data.eod(t)["adjusted_close"].astype(float).dropna()
    if t.endswith(".US"):
        s = s / fx.reindex(s.index).ffill()
    return s.dropna()


FUNDS = {
    "Nasdaq 100 (EQQQ UCITS)": "EQQQ.XETRA",
    "Nasdaq 100 (QQQ, US)": "QQQ.US",
    "S&P 500 top 50 (XLG, US)": "XLG.US",
    "US mega caps (MGC, US)": "MGC.US",
    "US mega cap growth (MGK, US)": "MGK.US",
    "World IT (Amundi UCITS)": "LYPG.XETRA",
    "World quality factor (IS3Q UCITS)": "IS3Q.XETRA",
    "US quality factor (QUAL, US)": "QUAL.US",
    "US wide moat (MOAT, US)": "MOAT.US",
    "US sust. wide moat (GMVM UCITS)": "GMVM.XETRA",
    "Magnificent 7 (MAGS, US)": "MAGS.US",
    "ref: S&P 500 (SPY)": "SPY.US",
    "ref: MSCI World (IWDA UCITS)": "IWDA.AS",
}
S = {n: eur(t) for n, t in FUNDS.items()}
idx = sorted(set().union(*[s.index for s in S.values()]))
E = pd.DataFrame({n: s.reindex(idx) for n, s in S.items()}).ffill()
for n in E:
    E.loc[:S[n].index[0] - pd.Timedelta(days=1), n] = np.nan

say("Funds holding the dominant companies, EUR, dividends included")
say(f"Data through {E.index[-1].date()}")
say("\n0. Data checks (daily returns on each fund's own listing)")
for n, s in S.items():
    r = s.pct_change().dropna()
    say(f"   {n:36s} from {s.index[0].date()}  zero days {(r == 0).mean():4.1%}  max {r.max():+6.1%}  min {r.min():+6.1%}")


def table(start, names, title):
    s0 = E.loc[start:].index[0]
    say(f"\n{title} ({s0.date()} to {E.index[-1].date()})")
    rows = []
    for n in names:
        x = E[n].loc[s0:].dropna()
        if x.index[0] > s0 + pd.Timedelta(days=7):
            continue
        st = metrics.stats(x)
        y = x.resample("YE").last()
        r22 = y.loc["2022"].iloc[0] / y.loc["2021"].iloc[0] - 1 if s0.year <= 2021 else np.nan
        rows.append({"fund": n, "per year": st["CAGR"], "vol": st["vol"], "worst fall": st["maxDD"],
                     "worst 12m": st["worst_12m"], "months under water": st["underwater_mo"], "2022": r22,
                     "EUR 10k became": 10000 * st["final_x"]})
    df = pd.DataFrame(rows).set_index("fund")
    f = df.copy()
    for c in f:
        if c == "months under water":
            f[c] = df[c].map(lambda v: f"{v:.0f}")
        elif c == "EUR 10k became":
            f[c] = df[c].map(lambda v: f"{v:,.0f}")
        else:
            f[c] = df[c].map(lambda v: f"{v:+.1%}" if c == "2022" and pd.notna(v) else (f"{v:.1%}" if pd.notna(v) else ""))
    say(f.to_string())
    return df


ALL = [n for n in FUNDS if n != "Magnificent 7 (MAGS, US)"]
A = table("2014-10-08", ALL, "1. All funds from the World quality UCITS launch")
B = table("2008-01-02", ["Nasdaq 100 (EQQQ UCITS)", "S&P 500 top 50 (XLG, US)", "US mega caps (MGC, US)",
                         "US mega cap growth (MGK, US)", "ref: S&P 500 (SPY)"], "2. Long test through the 2008 crisis")
C = table("2012-05-01", ["Nasdaq 100 (EQQQ UCITS)", "World IT (Amundi UCITS)", "US wide moat (MOAT, US)",
                         "ref: S&P 500 (SPY)"], "3. Wide moat from its launch")

# ------------------------------------------------------------------ eras: biggest companies do not always win
say("\n4. Eras: does holding the biggest companies always win? Yearly return in EUR")
eras = [("2005-05-11", "2015-12-31"), ("2016-01-01", None)]
rows = []
for a, b in eras:
    r = {"period": f"{a[:4]} to {(b or str(E.index[-1].date()))[:4]}"}
    for n in ["S&P 500 top 50 (XLG, US)", "Nasdaq 100 (QQQ, US)", "ref: S&P 500 (SPY)"]:
        x = E[n].loc[a:b].dropna()
        r[n] = metrics.stats(x)["CAGR"]
    rows.append(r)
R4 = pd.DataFrame(rows).set_index("period")
say(R4.map(lambda v: f"{v:.1%}").to_string())

# ------------------------------------------------------------------ recent: Magnificent 7
D = table("2023-04-12", ["Magnificent 7 (MAGS, US)", "Nasdaq 100 (EQQQ UCITS)", "World IT (Amundi UCITS)",
                         "World quality factor (IS3Q UCITS)", "ref: S&P 500 (SPY)"],
          "5. Recent window, Magnificent 7 fund from its launch")

# ------------------------------------------------------------------ twins
say("\n6. UCITS funds versus the closest US fund (GMVM adds a sustainability screen; IS3Q is world, QUAL is US only)")
for u, t, a in [("Nasdaq 100 (EQQQ UCITS)", "Nasdaq 100 (QQQ, US)", "2003-07-01"),
                ("US sust. wide moat (GMVM UCITS)", "US wide moat (MOAT, US)", "2015-11-10"),
                ("World quality factor (IS3Q UCITS)", "US quality factor (QUAL, US)", "2014-10-08")]:
    x = E[[u, t]].loc[a:].dropna()
    say(f"   {u:36s} {metrics.stats(x[u])['CAGR']:.1%}   {t:30s} {metrics.stats(x[t])['CAGR']:.1%}   from {x.index[0].date()}")

M = E.loc["2014-10-08":].resample("ME").last().pct_change()
say("\n7. Monthly correlation with the Nasdaq 100, Oct 2014 onward")
say(M.corr()["Nasdaq 100 (EQQQ UCITS)"].drop("Magnificent 7 (MAGS, US)").round(2).to_string())

for k, v in {"A_from2014": A, "B_from2008": B, "C_moat": C, "D_recent": D, "eras": R4}.items():
    v.to_csv(OUT / f"18_{k}.csv")
(OUT / "18_quality_funds.txt").write_text("\n".join(lines) + "\n")
