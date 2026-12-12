"""Risk efficiency study: can a combination earn market like returns with less
risk, and does that lower risk (plus modest leverage) compound into more money?

Pre registered before running (written down here, not tuned afterwards):
* Window 1993-01 to 2026-12 (longest span where every building block has data,
  proxies before ETF launch). In sample (IS) 1993 to 2009, out of sample (OOS)
  2010 to 2026. Candidates are ranked on IS Sharpe only.
* Family A, static mixes rebalanced monthly: equity (SPY or QQQ), bonds (IEF or
  TLT), gold (GLD), commodities (DBC), 10% steps.
* Family B, risk parity: 7 asset sets x (inverse vol 63d, inverse vol 252d,
  equal risk contribution 252d), plus a trend filtered version of each set.
* Family C, volatility targeting on 5 base streams: target 10/15/20/25%,
  lookback 21/63 days, cap 1.0/1.5/2.0x, monthly or weekly (10% band).
* Family D, leverage: the IS top candidates of A and B scaled to the IS
  volatility of SPY (and of QQQ), financed at cash + 1.5% a year.
* Costs: 10 bps per unit traded, borrowing at cash + 1.5%, leveraged ETFs
  modelled as daily reset with 0.95% fee and cash + 0.8% financing.
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf import market, backtest, overlay as O, fast  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
OUT = Path("results")
T0 = time.time()

TICK = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "VNQ", "LQD", "HYG"]
P = market.load(TICK, extended=True)
P["BORROW"] = O.borrow_series(P, 0.015)
for base, L in [("QQQ", 2), ("QQQ", 3), ("SPY", 2), ("SPY", 3), ("TLT", 3), ("IEF", 3)]:
    P[f"{base}x{L}"] = market.synthetic_leveraged(P, base, L)
CASH = P["CASH"].pct_change()
START, IS_END, OOS_START = "1993-01-01", "2009-12-31", "2010-01-01"
P = P.loc["1990-01-01":]
MD = backtest.signal_dates(P.index, 0)
M = P.loc[MD]
WK = O.week_ends(P.index)
WINDOWS = {"IS": (START, IS_END), "OOS": (OOS_START, None), "FULL": (START, None)}


def window(eq, w):
    s, e = WINDOWS[w]
    x = eq.loc[s:e] if e else eq.loc[s:]
    return x / x.iloc[0]


def ev(eq, prefix=True):
    out = {}
    for w in WINDOWS:
        x = window(eq, w)
        q = fast.quick_stats(x, CASH)
        m = x.resample("ME").last()
        q["worst12"] = (m / m.shift(12) - 1).min()
        for k, v in q.items():
            out[f"{k}_{w}" if prefix else k] = v
    return out


def run(W, name, start=START):
    return backtest.run(P, O.finish(W.copy()), name, start=start).equity


def static(weights: dict, dates=MD):
    W = pd.DataFrame(0.0, index=dates, columns=list(weights))
    for k, v in weights.items():
        W[k] = v
    return W


lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


# ------------------------------------------------------------------ 1. volatility drag
say("1. Volatility drag, 1993-01 to 2026-12 (daily data, total return, USD)")
rows = []
for a in ["SPY", "QQQ", "IWM", "EFA", "TLT", "IEF", "GLD", "DBC", "VNQ", "SPYx2", "SPYx3", "QQQx2", "QQQx3"]:
    p = P[a].loc[START:]
    r = p.pct_change().dropna()
    yrs = (p.index[-1] - p.index[0]).days / 365.25
    cagr = (p.iloc[-1] / p.iloc[0]) ** (1 / yrs) - 1
    arith = r.mean() * 252
    vol = r.std() * np.sqrt(252)
    rows.append({"asset": a, "average yearly return": arith, "vol": vol, "CAGR": cagr,
                 "drag (avg minus CAGR)": arith - cagr, "vol^2/2": vol ** 2 / 2,
                 "maxDD": (p / p.cummax() - 1).min()})
drag = pd.DataFrame(rows).set_index("asset")
say((drag * 100).round(1).to_string())
drag.to_csv(OUT / "13_vol_drag.csv")

say("\nCorrelation of monthly returns")
mr = M[["SPY", "QQQ", "TLT", "IEF", "GLD", "DBC"]].pct_change()
for lab, (s, e) in {"1993-2009": (START, IS_END), "2010-2026": (OOS_START, None), "2022 only": ("2022-01-01", "2022-12-31")}.items():
    c = mr.loc[s:e] if e else mr.loc[s:]
    say(f"  {lab}: SPY/TLT {c.corr().loc['SPY','TLT']:+.2f}  SPY/IEF {c.corr().loc['SPY','IEF']:+.2f}  "
        f"SPY/GLD {c.corr().loc['SPY','GLD']:+.2f}  QQQ/GLD {c.corr().loc['QQQ','GLD']:+.2f}  "
        f"TLT/GLD {c.corr().loc['TLT','GLD']:+.2f}  SPY/DBC {c.corr().loc['SPY','DBC']:+.2f}")

# ------------------------------------------------------------------ 2. rebalancing bonus
say("\n2. Rebalancing bonus: CAGR of a monthly rebalanced mix vs the weighted CAGR of its parts, 1993-2026")
rows = []
for mix in [{"QQQ": .5, "GLD": .5}, {"QQQ": .5, "TLT": .5}, {"SPY": .6, "IEF": .4},
            {"QQQ": 1 / 3, "TLT": 1 / 3, "GLD": 1 / 3}, {"SPY": .25, "TLT": .25, "GLD": .25, "CASH": .25}]:
    eq = window(run(static(mix), "x"), "FULL")
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cg = eq.iloc[-1] ** (1 / yrs) - 1
    parts = {a: window(P[a].dropna(), "FULL") for a in mix}
    wsum = sum(w * (parts[a].iloc[-1] ** (1 / yrs) - 1) for a, w in mix.items())
    never = sum(w * parts[a] for a, w in mix.items())  # buy once, never rebalance
    cn = never.iloc[-1] ** (1 / yrs) - 1
    q = fast.quick_stats(eq, CASH)
    rows.append({"mix": " / ".join(f"{int(round(w*100))} {a}" for a, w in mix.items()), "CAGR rebalanced": cg,
                 "weighted CAGR of parts": wsum, "bonus": cg - wsum, "CAGR never rebalanced": cn,
                 "vol": q["vol"], "maxDD": q["maxDD"], "sharpe": q["sharpe"]})
rb = pd.DataFrame(rows).set_index("mix")
say(rb.round(3).to_string())
rb.to_csv(OUT / "13_rebalancing_bonus.csv")

# ------------------------------------------------------------------ benchmarks
bench = {}
for n, mix in {"SPY": {"SPY": 1}, "QQQ": {"QQQ": 1}, "60/40 SPY/IEF": {"SPY": .6, "IEF": .4}}.items():
    bench[n] = run(static(mix), n)
B = pd.DataFrame({n: ev(e) for n, e in bench.items()}).T
say("\nBenchmarks")
cols = [f"{k}_{w}" for w in WINDOWS for k in ("CAGR", "vol", "sharpe", "maxDD")]
say(B[cols].round(3).to_string())
B.to_csv(OUT / "13_benchmarks.csv")

# ------------------------------------------------------------------ 3. family A: static grid
say("\n3. Family A: static mixes")
steps = np.round(np.arange(0, 1.01, 0.1), 2)
seen, mixes = set(), []
for E, Bd in itertools.product(["SPY", "QQQ"], ["IEF", "TLT"]):
    for we, wb, wg in itertools.product(steps, steps, steps):
        wd = round(1 - we - wb - wg, 2)
        if wd < -1e-9:
            continue
        mix = {k: v for k, v in {E: we, Bd: wb, "GLD": wg, "DBC": wd}.items() if v > 1e-9}
        key = frozenset(mix.items())
        if key in seen:
            continue
        seen.add(key)
        mixes.append(mix)
say(f"  {len(mixes)} distinct mixes")
pan = fast.Panel(P)
colidx = pan.col
rowsA = []
for mix in mixes:
    Wv = np.zeros((len(pan.sig_dates), len(pan.cols)))
    for a, w in mix.items():
        Wv[:, colidx[a]] = w
    eq, _ = fast.backtest(pan, Wv, start=START)
    rowsA.append({"name": " / ".join(f"{int(round(w*100))} {a}" for a, w in mix.items()), **ev(eq)})
A = pd.DataFrame(rowsA).set_index("name")
A.to_csv(OUT / "13_familyA_static.csv")
say(f"  done in {time.time()-T0:.0f}s")


def family_summary(F, label):
    sp, qq = B.loc["SPY"], B.loc["QQQ"]
    rho = F[["sharpe_IS", "sharpe_OOS"]].rank().corr().iloc[0, 1]
    rhoc = F[["CAGR_IS", "CAGR_OOS"]].rank().corr().iloc[0, 1]
    rhod = F[["maxDD_IS", "maxDD_OOS"]].rank().corr().iloc[0, 1]
    say(f"  {label}: {len(F)} variants. Rank correlation IS to OOS: Sharpe {rho:+.2f}, CAGR {rhoc:+.2f}, maxDD {rhod:+.2f}")
    for w in ("IS", "OOS"):
        say(f"   {w}: Sharpe above SPY {np.mean(F[f'sharpe_{w}'] > sp[f'sharpe_{w}']):.0%}, above QQQ "
            f"{np.mean(F[f'sharpe_{w}'] > qq[f'sharpe_{w}']):.0%}; CAGR above SPY {np.mean(F[f'CAGR_{w}'] > sp[f'CAGR_{w}']):.0%}; "
            f"smaller maxDD than SPY {np.mean(F[f'maxDD_{w}'] > sp[f'maxDD_{w}']):.0%}")
    top = F.sort_values("sharpe_IS", ascending=False).head(10)
    say("   top 10 by IS Sharpe, and what they did OOS:")
    say(top[[f"{k}_{w}" for w in ("IS", "OOS") for k in ("CAGR", "vol", "sharpe", "maxDD")]].round(3).to_string())
    dec = pd.qcut(F["sharpe_IS"].rank(method="first"), 10, labels=False)
    g = F.groupby(dec)[["sharpe_IS", "sharpe_OOS", "CAGR_OOS", "maxDD_OOS"]].median()
    say("   by IS Sharpe decile (0 = worst), medians:")
    say(g.round(3).to_string())
    return top


topA = family_summary(A, "Family A")

# ------------------------------------------------------------------ 4. family B: risk parity
say("\n4. Family B: risk parity")
SETS = {"SPY TLT GLD": ["SPY", "TLT", "GLD"], "SPY IEF GLD": ["SPY", "IEF", "GLD"],
        "SPY TLT GLD DBC": ["SPY", "TLT", "GLD", "DBC"], "QQQ TLT GLD": ["QQQ", "TLT", "GLD"],
        "QQQ IEF GLD": ["QQQ", "IEF", "GLD"], "QQQ TLT GLD DBC": ["QQQ", "TLT", "GLD", "DBC"],
        "Broad 7": ["SPY", "EFA", "TLT", "IEF", "GLD", "DBC", "VNQ"]}
rowsB, wB, eqB = [], {}, {}
for sname, assets in SETS.items():
    for meth in ("iv63", "iv252", "erc252"):
        if meth.startswith("iv"):
            W = O.inverse_vol(P, MD, assets, int(meth[2:]))
        else:
            W = O.erc(P, MD, assets, 252)
        for tr in (False, True):
            Wx = O.with_trend(W, M) if tr else W
            n = f"RP {meth} {sname}" + (" + trend" if tr else "")
            eq = run(Wx, n)
            wB[n], eqB[n] = Wx, eq
            rowsB.append({"name": n, **ev(eq)})
FB = pd.DataFrame(rowsB).set_index("name")
FB.to_csv(OUT / "13_familyB_riskparity.csv")
topB = family_summary(FB, "Family B")
say(f"  done in {time.time()-T0:.0f}s")

# ------------------------------------------------------------------ 5. family C: vol targeting
say("\n5. Family C: volatility targeting")
bases = {"SPY": bench["SPY"], "QQQ": bench["QQQ"], "60/40 SPY/IEF": bench["60/40 SPY/IEF"],
         "RP iv63 SPY TLT GLD DBC": eqB["RP iv63 SPY TLT GLD DBC"],
         "RP iv63 QQQ TLT GLD": eqB["RP iv63 QQQ TLT GLD"]}
rowsC, eqC = [], {}
for bname, beq in bases.items():
    P["BASE"] = beq.reindex(P.index)
    for tgt, days, cap, freq in itertools.product((0.10, 0.15, 0.20, 0.25), (21, 63), (1.0, 1.5, 2.0), ("M", "W")):
        dates = MD if freq == "M" else WK
        W = O.vol_target(P["BASE"].dropna(), dates[dates >= beq.index[0]], tgt, days, cap,
                         band=0.0 if freq == "M" else 0.10)
        n = f"VT {bname} | {int(tgt*100)}% {days}d cap {cap} {freq}"
        eq = run(W, n, start=START)
        eqC[n] = eq
        rowsC.append({"name": n, "base": bname, "target": tgt, "days": days, "cap": cap, "freq": freq, **ev(eq)})
FC = pd.DataFrame(rowsC).set_index("name")
FC.to_csv(OUT / "13_familyC_voltarget.csv")
topC = family_summary(FC, "Family C")
say("   median OOS effect of vol targeting per base (vs the base itself):")
for bname, beq in bases.items():
    b = ev(beq)
    sub = FC[FC["base"] == bname]
    say(f"    {bname:26s} base OOS Sharpe {b['sharpe_OOS']:.2f} maxDD {b['maxDD_OOS']:.1%} CAGR {b['CAGR_OOS']:.1%} | "
        f"VT median Sharpe {sub['sharpe_OOS'].median():.2f}, share with higher Sharpe {np.mean(sub['sharpe_OOS'] > b['sharpe_OOS']):.0%}, "
        f"share with smaller maxDD {np.mean(sub['maxDD_OOS'] > b['maxDD_OOS']):.0%}")
say("   by parameter (median OOS Sharpe minus base OOS Sharpe):")
FC["dSharpe_OOS"] = [r["sharpe_OOS"] - ev(bases[r["base"]])["sharpe_OOS"] for _, r in FC.iterrows()]
FC["dSharpe_IS"] = [r["sharpe_IS"] - ev(bases[r["base"]])["sharpe_IS"] for _, r in FC.iterrows()]
for p_ in ("target", "days", "cap", "freq"):
    g = FC.groupby(p_)[["dSharpe_IS", "dSharpe_OOS"]].median()
    say(f"    {p_}: " + ", ".join(f"{k}: IS {r.dSharpe_IS:+.2f} OOS {r.dSharpe_OOS:+.2f}" for k, r in g.iterrows()))
FC.to_csv(OUT / "13_familyC_voltarget.csv")
P = P.drop(columns=["BASE"])
say(f"  done in {time.time()-T0:.0f}s")

# ------------------------------------------------------------------ 6. family D: leverage to market risk
say("\n6. Family D: lever the IS winners to the IS volatility of SPY and of QQQ (cash + 1.5% financing)")
cands = {}
for n in topA.index[:5]:
    mix = {}
    for part in n.split(" / "):
        w, a = part.split(" ")
        mix[a] = int(w) / 100
    cands[f"A: {n}"] = static(mix)
for n in topB.index[:5]:
    cands[f"B: {n}"] = wB[n]
rowsD, eqD = [], {}
for cname, W in cands.items():
    eq0 = run(W, cname)
    vol_is = fast.quick_stats(window(eq0, "IS"), CASH)["vol"]
    for tname in ("SPY", "QQQ"):
        L = min(3.0, B.loc[tname, "vol_IS"] / vol_is)
        WL = O.constant_leverage(O.finish(W.copy()), L)
        n = f"{cname} x{L:.2f} (= {tname} IS vol)"
        eq = run(WL, n)
        eqD[n] = eq
        rowsD.append({"name": n, "candidate": cname, "matched": tname, "L": L, **ev(eq)})
FD = pd.DataFrame(rowsD).set_index("name")
FD.to_csv(OUT / "13_familyD_levered.csv")
cols = ["L"] + [f"{k}_{w}" for w in ("IS", "OOS") for k in ("CAGR", "vol", "sharpe", "maxDD", "worst12")]
say(FD[cols].round(3).to_string())
say("   reference: " + ", ".join(f"{n} OOS CAGR {B.loc[n,'CAGR_OOS']:.1%} maxDD {B.loc[n,'maxDD_OOS']:.1%}" for n in B.index))

# known leveraged portfolios via leveraged ETFs (daily reset), pre registered
say("\n   Known leveraged mixes built from (synthetic) leveraged ETFs, rebalanced monthly:")
known = {"HFEA 55 SPYx3 / 45 TLTx3": {"SPYx3": .55, "TLTx3": .45},
         "40 SPYx3 / 60 IEFx3": {"SPYx3": .4, "IEFx3": .6},
         "Efficient core: 90 SPY / 60 IEF (1.5x 60/40, borrowed)": {"SPY": .9, "IEF": .6, "BORROW": -.5},
         "50 QQQx2 / 50 IEF": {"QQQx2": .5, "IEF": .5},
         "50 QQQx2 / 25 IEF / 25 GLD": {"QQQx2": .5, "IEF": .25, "GLD": .25},
         "33 QQQx3 / 67 IEF": {"QQQx3": 1 / 3, "IEF": 2 / 3},
         "60 SPYx2 / 20 IEF / 20 GLD": {"SPYx2": .6, "IEF": .2, "GLD": .2}}
rowsK = []
for n, mix in known.items():
    eq = run(static(mix), n)
    eqD[n] = eq
    rowsK.append({"name": n, **ev(eq)})
FK = pd.DataFrame(rowsK).set_index("name")
FK.to_csv(OUT / "13_known_levered.csv")
say(FK[cols[1:]].round(3).to_string())

(OUT / "13_efficiency.txt").write_text("\n".join(lines) + "\n")
pd.DataFrame({**{n: e for n, e in bench.items()}, **eqD}).resample("ME").last().to_csv(OUT / "13_equity_monthly.csv")
print(f"total {time.time()-T0:.0f}s")
