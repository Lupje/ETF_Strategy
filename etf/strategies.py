"""Signal rules. Each returns target weights indexed by signal date.

Inputs
* ``M``: total return prices sampled on signal dates (one row per month).
* ``P``: daily total return prices (only needed for daily indicators).
All rules only use rows up to the signal date, so there is no look ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------- momentum scores ----------

def ret(M: pd.DataFrame, n: int) -> pd.DataFrame:
    return M / M.shift(n) - 1


def score(M: pd.DataFrame, kind="12") -> pd.DataFrame:
    """Momentum score. kind: '12', '6', '3', '1', '13612w', '13612u', '136', 'sma10', '12-1'."""
    if kind == "13612w":  # Keller's fast weighted momentum
        return 12 * ret(M, 1) + 4 * ret(M, 3) + 2 * ret(M, 6) + ret(M, 12)
    if kind == "13612u":
        return (ret(M, 1) + ret(M, 3) + ret(M, 6) + ret(M, 12)) / 4
    if kind == "136":  # Accelerating Dual Momentum
        return ret(M, 1) + ret(M, 3) + ret(M, 6)
    if kind == "12-1":  # classic academic: skip the last month
        return M.shift(1) / M.shift(12) - 1
    if kind.startswith("sma"):
        n = int(kind[3:])
        return M / M.rolling(n).mean() - 1
    if kind.startswith("blend"):  # blend:3,6,12
        ns = [int(x) for x in kind.split(":")[1].split(",")]
        return sum(ret(M, n) for n in ns) / len(ns)
    return ret(M, int(kind))


def empty(M: pd.DataFrame, cols) -> pd.DataFrame:
    return pd.DataFrame(0.0, index=M.index, columns=list(dict.fromkeys(list(cols) + ["CASH"])))


# ---------- rules ----------

def buy_hold(M, weights: dict) -> pd.DataFrame:
    W = empty(M, weights)
    for k, v in weights.items():
        W[k] = v
    return W


def trend_filter(M, asset, safe="CASH", kind="sma10", threshold=0.0) -> pd.DataFrame:
    """Hold ``asset`` while its score is above threshold, otherwise ``safe``."""
    s = score(M[[asset]], kind)[asset]
    W = empty(M, [asset, safe])
    on = s > threshold
    W.loc[on, asset] = 1.0
    W.loc[~on & s.notna(), safe] = 1.0
    W.loc[s.isna(), asset] = 1.0  # before enough history: just hold the asset
    return W


def dual_momentum(M, risky, safe, kind="12", abs_ref="CASH", top=1) -> pd.DataFrame:
    """Antonacci style: best of ``risky`` by relative momentum, but only if it beats
    ``abs_ref`` (cash) over the same lookback; otherwise the best of ``safe``."""
    safe = [safe] if isinstance(safe, str) else list(safe)
    ref = [abs_ref] if abs_ref and abs_ref != "zero" else []
    S = score(M[list(dict.fromkeys(risky + safe + ref))], kind)
    W = empty(M, risky + safe)
    for d in M.index:
        s = S.loc[d, risky].dropna()
        if s.empty:
            continue
        best = s.sort_values(ascending=False).index[:top]
        hurdle = S.loc[d, abs_ref] if abs_ref and abs_ref != "zero" else 0.0
        hurdle = 0.0 if pd.isna(hurdle) else hurdle
        for b in best:
            if s[b] > hurdle:
                W.loc[d, b] += 1 / top
            else:
                ss = S.loc[d, safe].dropna()
                pick = ss.idxmax() if len(safe) > 1 and len(ss) else safe[0]
                W.loc[d, pick] += 1 / top
    return W


def rotation(M, universe, top=1, kind="12", abs_filter="zero", safe="CASH", P=None,
             weighting="equal", vol_days=63) -> pd.DataFrame:
    """Rank ``universe`` by momentum, hold the top N. Each slot whose asset fails
    the absolute filter ('zero', 'cash' or None) goes to ``safe`` (a ticker, or a
    list from which the strongest is picked)."""
    safe_list = [safe] if isinstance(safe, str) else list(safe)
    cols = list(dict.fromkeys(list(universe) + safe_list + ["CASH"]))
    S = score(M[cols], kind)
    W = empty(M, cols)
    if weighting == "invvol":
        vol = P[cols].pct_change().rolling(vol_days).std().reindex(M.index)
    for d in M.index:
        s = S.loc[d, list(universe)].dropna()
        if s.empty:
            continue
        best = list(s.sort_values(ascending=False).index[:top])
        if abs_filter == "zero":
            hurdle = 0.0
        elif abs_filter == "cash":
            hurdle = S.loc[d, "CASH"] if pd.notna(S.loc[d, "CASH"]) else 0.0
        else:
            hurdle = -np.inf
        if weighting == "invvol":
            iv = 1 / vol.loc[d, best].replace(0, np.nan)
            wts = (iv / iv.sum()).fillna(1 / len(best))
        else:
            wts = pd.Series(1 / len(best), index=best)
        for b in best:
            if s[b] > hurdle:
                W.loc[d, b] += wts[b]
            else:
                ss = S.loc[d, safe_list].dropna()
                pick = ss.idxmax() if len(ss) else safe_list[0]
                W.loc[d, pick] += wts[b]
    return W


def vaa(M, offensive, defensive, top=1, breadth=1) -> pd.DataFrame:
    """Keller & Keuning Vigilant Asset Allocation. If at least ``breadth`` offensive
    assets have negative 13612W momentum, go to the best defensive asset."""
    S = score(M[list(dict.fromkeys(offensive + defensive))], "13612w")
    W = empty(M, offensive + defensive)
    for d in M.index:
        so = S.loc[d, offensive].dropna()
        sd = S.loc[d, defensive].dropna()
        if len(so) < len(offensive) or sd.empty:
            continue
        bad = (so < 0).sum()
        if bad >= breadth:
            W.loc[d, sd.idxmax()] = 1.0
        else:
            for b in so.sort_values(ascending=False).index[:top]:
                W.loc[d, b] = 1 / top
    return W


def daa(M, risky, canary=("VWO", "BND"), cash=("SHY", "IEF", "LQD"), top=6) -> pd.DataFrame:
    """Defensive Asset Allocation: canary breadth sets the risky share (100/50/0%)."""
    canary, cash = list(canary), list(cash)
    S = score(M[list(dict.fromkeys(risky + canary + cash))], "13612w")
    W = empty(M, risky + canary + cash)
    for d in M.index:
        sc = S.loc[d, canary].dropna()
        sr = S.loc[d, risky].dropna()
        sk = S.loc[d, cash].dropna()
        if len(sc) < len(canary) or sr.empty or sk.empty:
            continue
        frac = 1 - (sc < 0).sum() / len(canary)
        for b in sr.sort_values(ascending=False).index[:top]:
            W.loc[d, b] += frac / min(top, len(sr))
        W.loc[d, sk.idxmax()] += 1 - frac
    return W


def haa(M, offensive=("SPY", "IWM", "VEA", "VWO", "VNQ", "DBC", "IEF", "TLT"),
        canary="TIP", defensive=("CASH", "IEF"), top=4) -> pd.DataFrame:
    """Hybrid Asset Allocation (Keller 2023): TIP canary plus dual momentum."""
    off, dfn = list(offensive), list(defensive)
    S = score(M[list(dict.fromkeys(off + dfn + [canary]))], "13612u")
    W = empty(M, off + dfn + [canary])
    for d in M.index:
        c = S.loc[d, canary]
        sd = S.loc[d, dfn].dropna()
        so = S.loc[d, off].dropna()
        if pd.isna(c) or sd.empty or len(so) < top:
            continue
        safe = sd.idxmax()
        if c < 0:
            W.loc[d, safe] = 1.0
            continue
        for b in so.sort_values(ascending=False).index[:top]:
            W.loc[d, b if so[b] > 0 else safe] += 1 / top
    return W


def gtaa(M, assets=("SPY", "EFA", "IEF", "VNQ", "DBC"), kind="sma10") -> pd.DataFrame:
    """Faber's timing model: equal weight, each sleeve to cash when below its 10 month SMA."""
    assets = list(assets)
    S = score(M[assets], kind)
    W = empty(M, assets)
    n = len(assets)
    for a in assets:
        W[a] = np.where(S[a] > 0, 1 / n, 0.0)
    W["CASH"] = 1 - W[assets].sum(axis=1)
    W = W[S.notna().all(axis=1)]
    return W.reindex(M.index).dropna(how="all").fillna(0.0)


def blend(*parts, weights=None) -> pd.DataFrame:
    """Combine several weight tables (e.g. three strategies, one third each)."""
    weights = weights or [1 / len(parts)] * len(parts)
    cols = list(dict.fromkeys(c for p in parts for c in p.columns))
    idx = parts[0].index
    for p in parts[1:]:
        idx = idx.intersection(p.index)
    out = pd.DataFrame(0.0, index=idx, columns=cols)
    for p, w in zip(parts, weights):
        out = out.add(p.reindex(index=idx, columns=cols).fillna(0.0) * w)
    # only keep dates where every part was live
    live = np.all([p.reindex(idx).sum(axis=1) > 0.99 for p in parts], axis=0)
    return out[live]
