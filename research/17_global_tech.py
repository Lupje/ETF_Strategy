"""World tech plus emerging markets tech: what does the 85/15 split do?

The full world tech index (MSCI ACWI Information Technology) was 77% US,
9% Taiwan, 5% Korea on 30 Oct 2026. UCITS "world tech" funds follow MSCI
World IT, which leaves out Taiwan and Korea. The idea tested here: hold
85% World IT plus 15% emerging markets tech to rebuild the full index.

The one UCITS fund that tracked MSCI EM Information Technology (Xtrackers,
LU0592217102) appears to have been liquidated (justETF marks it liquidated or
merged; Investing.com lists it as closed in July 2017) and EODHD has no prices
for it. So the 15% is tested with the fills a Dutch investor can actually buy,
plus one optimistic edge:

  TW+KR  64% Taiwan fund (EWT) and 36% Korea fund (EWY), the Taiwan to Korea
         ratio inside MSCI ACWI IT. Whole country funds, so they also hold
         banks and other non tech companies. UCITS funds track the same MSCI
         indexes (section 8 checks them).
  EM     broad emerging markets fund (EEM), the cheaper fill.
  TSMC   TSMC alone (TSM ADR) minus 0.65% a year, the real fund's fee. TSMC
         is the largest EM tech company today; choosing it is hindsight, so
         read this as the optimistic edge.
  SEMIS  global semiconductors (SOXX, holds TSMC and ASML as ADRs).

World IT is the real Amundi MSCI World IT UCITS ETF (LYPG.XETRA, EUR, from
29 Sep 2010). The long test splices IXN (US listed global tech) before that;
IXN already holds a few percent Asia, so the long test slightly understates
the gap between the two. Everything is in EUR, unhedged: US listed prices are
divided by EURUSD. Rebalance back to target on the first trading day of each
year at that day's close, 10 bps per unit traded.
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
OUT.mkdir(exist_ok=True)
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


END = None
TW, KR = 8.89, 4.99                     # MSCI ACWI IT country weights, 30 Oct 2026
TWK = TW / (TW + KR)
FEE_EMIT = 0.0065                       # yearly cost of the real EM IT fund
CRASH = {"2008 crisis": ("2007-10-09", "2009-03-09"), "2020 covid": ("2020-02-19", "2020-03-23"),
         "2022 rates shock": ("2021-12-31", "2022-10-14"), "2025 tariff drop": ("2025-02-19", "2025-04-08")}

# ------------------------------------------------------------------ prices in EUR
fx = data.eod("EURUSD.FOREX")["close"].astype(float)


def eur(t):
    s = data.eod(t)["adjusted_close"].astype(float)
    if t.endswith(".US"):
        s = s / fx.reindex(s.index).ffill()
    return s.dropna()


raw = {k: eur(t) for k, t in {"WIT_REAL": "LYPG.XETRA", "IXN": "IXN.US", "TW": "EWT.US", "KR": "EWY.US",
                               "EM": "EEM.US", "TSM": "TSM.US", "SEMIS": "SOXX.US", "QQQ": "QQQ.US",
                               "SPY": "SPY.US", "WORLD": "IWDA.AS"}.items()}
idx = sorted(set().union(*[s.index for s in raw.values()]))
E = pd.DataFrame({k: s.reindex(idx) for k, s in raw.items()}).ffill()
E = E.loc["2000-01-01":]
# TSMC after the real fund's fee
t = E["TSM"].dropna()
yrs = (t.index - t.index[0]).days / 365.25
E["TSMC"] = t * np.exp(-FEE_EMIT * yrs)


def splice(primary: pd.Series, proxy: pd.Series) -> pd.Series:
    p = primary.dropna()
    s0 = p.index[0]
    q = proxy.loc[:s0].dropna()
    q = q / q.iloc[-1] * p.iloc[0]
    return pd.concat([q.iloc[:-1], p])


E["WIT"] = splice(E["WIT_REAL"], E["IXN"])

FILL = {"TW+KR": {"TW": TWK, "KR": 1 - TWK}, "EM": {"EM": 1.0}, "TSMC": {"TSMC": 1.0}, "SEMIS": {"SEMIS": 1.0}}


def mix(core: float, fill: str) -> dict:
    w = {"WIT": core}
    for k, v in FILL[fill].items():
        w[k] = w.get(k, 0) + (1 - core) * v
    return w


# ------------------------------------------------------------------ engine
def run(weights: dict, start, end=None, rebalance="YS", cost_bps=10.0) -> pd.Series:
    cols = list(weights)
    P = E[cols].loc[start:end].dropna()
    w = np.array([weights[c] for c in cols], float)
    v = P.values
    if rebalance is None:
        reb = [0]
    else:
        first = P.groupby(P.index.to_period("Y" if rebalance == "YS" else "M")).head(1).index
        reb = list(P.index.get_indexer(first))
        if reb[0] != 0:
            reb = [0] + reb
    c = cost_bps / 1e4
    eq = np.empty(len(P))
    val, h = 1.0, np.zeros(len(cols))
    for k, s in enumerate(reb):
        e = reb[k + 1] if k + 1 < len(reb) else len(P) - 1
        cur = h if k else np.zeros(len(cols))
        val *= 1 - c * np.abs(w - cur).sum()
        rel = v[s:e + 1] / v[s]
        path = rel @ w
        eq[s:e + 1] = val * path
        val *= path[-1]
        h = w * rel[-1] / path[-1]
    return pd.Series(eq, index=P.index)


def row(name, eq, bench=None):
    s = metrics.stats(eq, bench=bench)
    out = {"portfolio": name, "start": s["start"], "CAGR": s["CAGR"], "vol": s["vol"], "maxDD": s["maxDD"],
           "worst_12m": s["worst_12m"], "underwater_mo": s["underwater_mo"],
           "end_value_10k": 10000 * s["final_x"]}
    for n, (a, b) in CRASH.items():
        x = eq.loc[a:b]
        out[n] = x.iloc[-1] / x.iloc[0] - 1 if len(x) > 1 and x.index[0] <= pd.Timestamp(a) + pd.Timedelta(days=7) else np.nan
    return out


def show(rows, cols=None):
    df = pd.DataFrame(rows).set_index("portfolio")
    if cols:
        df = df[cols]
    f = df.copy()
    for c in f.columns:
        if c in ("start",):
            continue
        if c == "underwater_mo":
            f[c] = df[c].map(lambda x: f"{x:.0f}")
        elif c == "end_value_10k":
            f[c] = df[c].map(lambda x: f"{x:,.0f}")
        elif c == "corr_core":
            f[c] = df[c].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
        else:
            f[c] = df[c].map(lambda x: f"{x:.1%}" if pd.notna(x) else "")
    say(f.to_string())
    return df


def rolling_vs(eq, base, years=5):
    m = pd.concat([eq, base], axis=1).dropna().resample("ME").last()
    n = 12 * years
    a = (m.iloc[:, 0] / m.iloc[:, 0].shift(n)) ** (1 / years) - 1
    b = (m.iloc[:, 1] / m.iloc[:, 1].shift(n)) ** (1 / years) - 1
    d = (a - b).dropna()
    return {"windows": len(d), "share_ahead": (d > 0).mean(), "median_gap": d.median(),
            "worst_gap": d.min(), "best_gap": d.max(), "worst_end": d.idxmin().date(), "best_end": d.idxmax().date()}


def yearly(eq):
    y = eq.resample("YE").last()
    first = eq.iloc[:1]
    y = pd.concat([first, y])
    r = y.pct_change().dropna()
    r.index = r.index.year
    return r.groupby(level=0).last()


# ------------------------------------------------------------------ 1. inputs
say("World tech plus emerging markets tech, all figures in EUR, total return")
say(f"Data through {E.index[-1].date()}. Taiwan share inside the EM tech stand in: {TWK:.0%}")
Mr = E[["WIT", "TW", "KR", "EM", "TSMC", "SEMIS", "QQQ"]].loc["2003-05-01":].resample("ME").last().pct_change()
say("\n1. Monthly correlation with World IT, May 2003 onward")
say(Mr.corr()["WIT"].round(2).to_string())

# ------------------------------------------------------------------ 2. real fund period
S1 = E["WIT_REAL"].dropna().index[0] + pd.Timedelta(days=2)
S1 = E.loc[S1:].index[0]
say(f"\n2. Real World IT fund period, {S1.date()} to {E.index[-1].date()}, rebalanced each January")
core = run({"WIT": 1.0}, S1)
rows = [row("World IT 100%", core)]
for f in FILL:
    rows.append(row(f"85 World IT / 15 {f}", run(mix(.85, f), S1), core))
rows += [row("ref: IXN global tech (US listed, holds Asia)", run({"IXN": 1}, S1), core),
         row("ref: QQQ", run({"QQQ": 1}, S1), core), row("ref: SPY", run({"SPY": 1}, S1), core),
         row("ref: MSCI World (IWDA)", run({"WORLD": 1}, S1), core)]
A = show(rows, ["start", "CAGR", "vol", "maxDD", "worst_12m", "underwater_mo", "end_value_10k",
                "2020 covid", "2022 rates shock", "2025 tariff drop"])

# ------------------------------------------------------------------ 3. long test
S2 = E.loc["2002-07-01":].index[0]
S2e = E.loc["2003-05-01":].index[0]
say(f"\n3. Long test from {S2.date()} (World IT before Oct 2010 is IXN, so the gap is slightly understated)")
core2 = run({"WIT": 1.0}, S2)
rows = [row("World IT 100%", core2)]
for f in FILL:
    s = S2e if f == "EM" else S2
    rows.append(row(f"85 World IT / 15 {f}" + (" (from May 2003)" if f == "EM" else ""), run(mix(.85, f), s), core2))
rows += [row("ref: QQQ", run({"QQQ": 1}, S2), core2), row("ref: SPY", run({"SPY": 1}, S2), core2)]
B = show(rows)
say("\n   World IT 100% from May 2003, for a like for like look at the EM row:",
    f"{metrics.stats(run({'WIT': 1.0}, S2e))['CAGR']:.1%} a year")

# ------------------------------------------------------------------ 4. two regimes
say("\n4. Two regimes: yearly return, World IT alone versus 85/15")
reg = []
for a, b in [("2002-07-01", "2010-12-31"), ("2011-01-01", None)]:
    c = run({"WIT": 1.0}, a, b)
    r = {"period": f"{a[:7]} to {(b or str(E.index[-1].date()))[:7]}", "World IT": metrics.stats(c)["CAGR"]}
    for f in ["TW+KR", "TSMC", "SEMIS"]:
        r[f"85/15 {f}"] = metrics.stats(run(mix(.85, f), a, b))["CAGR"]
    ae = max(a, "2003-05-01")
    r["85/15 EM*"] = metrics.stats(run(mix(.85, "EM"), ae, b))["CAGR"]
    r["World IT*"] = metrics.stats(run({"WIT": 1.0}, ae, b))["CAGR"]
    reg.append(r)
R4 = pd.DataFrame(reg).set_index("period")
say(R4.map(lambda x: f"{x:.1%}").to_string())
say("   * EM columns start May 2003 (EEM launch)")

# ------------------------------------------------------------------ 5. rolling 5 years
say("\n5. Rolling 5 year windows (monthly), 85/15 minus World IT alone, yearly return gap")
rl = []
for f in ["TW+KR", "EM", "TSMC", "SEMIS"]:
    s = S2e if f == "EM" else S2
    rl.append({"fill": f, **rolling_vs(run(mix(.85, f), s), run({"WIT": 1.0}, s))})
R5 = pd.DataFrame(rl).set_index("fill")
f5 = R5.copy()
for c in ["share_ahead", "median_gap", "worst_gap", "best_gap"]:
    f5[c] = R5[c].map(lambda x: f"{x:+.1%}" if c != "share_ahead" else f"{x:.0%}")
say(f5.to_string())

# ------------------------------------------------------------------ 6. calendar years
say("\n6. Calendar years: 85/15 TW+KR minus World IT alone (percentage points)")
yc = yearly(run({"WIT": 1.0}, S2))
yb = yearly(run(mix(.85, "TW+KR"), S2))
yt = yearly(run(mix(.85, "TSMC"), S2))
Y = pd.DataFrame({"World IT": yc, "85/15 TW+KR": yb, "gap TW+KR": yb - yc, "gap TSMC": yt - yc})
say(Y.map(lambda x: f"{x:+.1%}").to_string())
say(f"   2002 starts 1 Jul; 2026 ends {E.index[-1].date()}")
say(f"   years ahead (TW+KR): {(Y['gap TW+KR'] > 0).sum()} of {len(Y)}")

# ------------------------------------------------------------------ 7. sensitivity
say(f"\n7. Sensitivity, long test from {S2.date()}, TW+KR fill")
rows = []
for core_w in [1.0, .9, .85, .8, .7]:
    rows.append(row(f"{core_w*100:.0f} / {100-core_w*100:.0f} yearly", run(mix(core_w, "TW+KR") if core_w < 1 else {"WIT": 1}, S2), core2))
rows.append(row("85 / 15 monthly rebalance", run(mix(.85, "TW+KR"), S2, rebalance="MS"), core2))
rows.append(row("85 / 15 never rebalanced", run(mix(.85, "TW+KR"), S2, rebalance=None), core2))
C = show(rows, ["CAGR", "vol", "maxDD", "worst_12m", "underwater_mo", "end_value_10k"])
nb = run(mix(.85, "TW+KR"), S2, rebalance=None)
Pn = E[list(mix(.85, "TW+KR"))].loc[S2:].dropna()
wN = (Pn / Pn.iloc[0] * pd.Series(mix(.85, "TW+KR"))).iloc[-1]
say(f"   never rebalanced: the fill drifted from 15% to {1 - wN['WIT'] / wN.sum():.0%} by {Pn.index[-1].date()}")

# ------------------------------------------------------------------ 8. UCITS cross check
say("\n8. Cross check with UCITS funds a Dutch investor can buy (EUR listings on Xetra)")
for k, t in {"TW_U": "DBX5.XETRA", "KR_U": "DBX8.XETRA", "EM_U": "XMEM.XETRA"}.items():
    E[k] = eur(t).reindex(E.index).ffill()
    say(f"   {k}: {t} from {E[k].first_valid_index().date()}")
s8 = max(S1, E[["TW_U", "KR_U", "EM_U"]].apply(lambda c: c.first_valid_index()).max())
s8 = E.loc[s8:].index[0]
rows = [row("World IT 100%", run({"WIT": 1.0}, s8)),
        row("85 / 15 TW+KR (US listed stand ins)", run(mix(.85, "TW+KR"), s8)),
        row("85 / 15 TW+KR (Xtrackers UCITS Taiwan + Korea)", run({"WIT": .85, "TW_U": .15 * TWK, "KR_U": .15 * (1 - TWK)}, s8)),
        row("85 / 15 EM (US listed EEM)", run(mix(.85, "EM"), s8)),
        row("85 / 15 EM (Xtrackers UCITS EM)", run({"WIT": .85, "EM_U": .15}, s8))]
D = show(rows, ["start", "CAGR", "vol", "maxDD", "end_value_10k"])
D.to_csv(OUT / "17_ucits_check.csv")

# ------------------------------------------------------------------ save
A.to_csv(OUT / "17_real_period.csv")
B.to_csv(OUT / "17_long.csv")
R4.to_csv(OUT / "17_regimes.csv")
R5.to_csv(OUT / "17_rolling5y.csv")
Y.to_csv(OUT / "17_years.csv")
C.to_csv(OUT / "17_sensitivity.csv")
(OUT / "17_global_tech.txt").write_text("\n".join(lines) + "\n")
