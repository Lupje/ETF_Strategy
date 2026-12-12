"""Vectorised engine for parameter sweeps (thousands of runs). Same timing and
cost model as ``backtest.run``; verified against it in research/03_fast_check.py."""
from __future__ import annotations

import numpy as np
import pandas as pd


class Panel:
    """Pre computed arrays for one universe of daily prices."""

    def __init__(self, P: pd.DataFrame, offset: int = 0, lag: int = 1):
        from .backtest import signal_dates
        self.P = P
        self.cols = list(P.columns)
        self.col = {c: i for i, c in enumerate(self.cols)}
        self.dates = signal_dates(P.index, offset)
        self.M = P.loc[self.dates]
        sig_pos = P.index.get_indexer(self.dates)
        ex = sig_pos + lag
        ok = ex < len(P.index)
        self.sig_dates = self.dates[ok]
        self.exec_pos = ex[ok]
        self.Pv = P.ffill().fillna(1.0).values  # NaN before inception -> flat 1
        self.Mv = self.M.values[ok]
        self._ret = {}

    def ret(self, n: int) -> np.ndarray:
        if n not in self._ret:
            M = self.Mv
            out = np.full_like(M, np.nan)
            out[n:] = M[n:] / M[:-n] - 1
            self._ret[n] = out
        return self._ret[n]

    def score(self, kind: str) -> np.ndarray:
        r = self.ret
        if kind == "13612w":
            return 12 * r(1) + 4 * r(3) + 2 * r(6) + r(12)
        if kind == "13612u":
            return (r(1) + r(3) + r(6) + r(12)) / 4
        if kind == "136":
            return r(1) + r(3) + r(6)
        if kind == "12-1":
            M = self.Mv
            out = np.full_like(M, np.nan)
            out[12:] = M[11:-1] / M[:-12] - 1
            return out
        if kind.startswith("sma"):
            n = int(kind[3:])
            m = pd.DataFrame(self.Mv).rolling(n).mean().values
            return self.Mv / m - 1
        if kind.startswith("blend:"):
            ns = [int(x) for x in kind.split(":")[1].split(",")]
            return sum(r(n) for n in ns) / len(ns)
        return r(int(kind))

    def daily_vol(self, days=63) -> np.ndarray:
        R = pd.DataFrame(self.Pv).pct_change()
        v = R.rolling(days).std().values
        return v[self.exec_pos - 1]


def rotation_weights(pan: Panel, universe, top=1, kind="12", abs_filter="zero",
                     safe=("CASH",), safe_kind=None, weighting="equal", vol=None) -> np.ndarray:
    S = pan.score(kind)
    T, N = S.shape
    u = np.array([pan.col[c] for c in universe])
    sf = np.array([pan.col[c] for c in safe])
    Su = S[:, u]
    Ss = pan.score(safe_kind or kind)[:, sf]
    W = np.zeros((T, N))
    valid = ~np.isnan(Su).any(axis=1) if True else None
    order = np.argsort(-np.where(np.isnan(Su), -np.inf, Su), axis=1)[:, :top]
    if abs_filter == "zero":
        hurdle = np.zeros(T)
    elif abs_filter == "cash":
        hurdle = np.nan_to_num(S[:, pan.col["CASH"]])
    else:
        hurdle = np.full(T, -np.inf)
    # strongest safe asset each month (fall back to first if all NaN)
    sbest = sf[np.argmax(np.where(np.isnan(Ss), -np.inf, Ss), axis=1)]
    rows = np.arange(T)
    if weighting == "invvol":
        iv = 1 / np.maximum(vol[:, u], 1e-6)
        picks_iv = np.take_along_axis(iv, order, axis=1)
        wts = picks_iv / picks_iv.sum(axis=1, keepdims=True)
    else:
        wts = np.full((T, top), 1 / top)
    for k in range(top):
        a = u[order[:, k]]
        sc = Su[rows, order[:, k]]
        ok = sc > hurdle
        np.add.at(W, (rows[ok], a[ok]), wts[ok, k])
        np.add.at(W, (rows[~ok], sbest[~ok]), wts[~ok, k])
    W[~valid] = 0
    return W


def backtest(pan: Panel, W: np.ndarray, cost_bps=10.0, start=None, end=None):
    """Returns daily equity (pd.Series) and per trade turnover array."""
    live = W.sum(axis=1) > 0.5
    ex = pan.exec_pos[live]
    Wl = W[live]
    if start is not None:
        s = pan.P.index.searchsorted(pd.Timestamp(start))
        keep = ex >= s
        ex, Wl = ex[keep], Wl[keep]
    endpos = len(pan.P.index) - 1 if end is None else pan.P.index.searchsorted(pd.Timestamp(end), side="right") - 1
    keep = ex < endpos
    ex, Wl = ex[keep], Wl[keep]
    Pv = pan.Pv
    c = cost_bps / 1e4
    eq = np.empty(endpos - ex[0] + 1)
    v = 1.0
    h = np.zeros(Pv.shape[1])
    turns = np.empty(len(ex))
    base = ex[0]
    for k in range(len(ex)):
        e0 = ex[k]
        e1 = ex[k + 1] if k + 1 < len(ex) else endpos
        w = Wl[k]
        to = 0.5 * np.abs(w - h).sum() if k else 0.5 * np.abs(w).sum()
        turns[k] = to
        v *= 1 - c * 2 * to
        rel = Pv[e0:e1 + 1] / Pv[e0]
        path = rel @ w
        eq[e0 - base:e1 - base + 1] = v * path
        v = v * path[-1]
        h = w * rel[-1] / path[-1]
    idx = pan.P.index[base:endpos + 1]
    return pd.Series(eq, index=idx), pd.Series(turns, index=pan.P.index[ex])


def quick_stats(eq: pd.Series, cash_daily: pd.Series | None = None) -> dict:
    """Fast subset of metrics for sweeps."""
    v = eq.values
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (v[-1] / v[0]) ** (1 / yrs) - 1
    r = v[1:] / v[:-1] - 1
    vol = r.std() * np.sqrt(252)
    rf = 0.0 if cash_daily is None else cash_daily.reindex(eq.index[1:]).fillna(0).values
    sharpe = (r - rf).mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    peak = np.maximum.accumulate(v)
    dd = v / peak - 1
    mdd = dd.min()
    ulcer = np.sqrt(((dd * 100) ** 2).mean())
    return {"CAGR": cagr, "vol": vol, "sharpe": sharpe, "maxDD": mdd,
            "calmar": cagr / abs(mdd) if mdd < 0 else np.nan, "ulcer": ulcer,
            "upi": (cagr * 100) / ulcer if ulcer > 0 else np.nan}
