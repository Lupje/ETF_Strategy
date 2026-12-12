"""Portfolio construction for the risk efficiency study.

* ``borrow_series``: a price series that grows at cash + spread. A negative
  weight in it is a loan, so ``{"SPY": 1.5, "BORROW": -0.5}`` is 1.5x SPY paid
  for at the cash rate plus the spread.
* ``inverse_vol`` and ``erc``: risk parity weights from trailing daily returns.
* ``vol_target``: scale any return stream so its recent volatility matches a
  target, holding the rest in cash (or borrowing when the scale is above 1).
* ``constant_leverage``: hold L times a weight vector, financed with BORROW.

Every function only uses data up to and including the signal date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def borrow_series(P: pd.DataFrame, spread: float = 0.015) -> pd.Series:
    c = P["CASH"].pct_change().fillna(0.0)
    return (1 + c + spread / 252).cumprod()


def week_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(np.arange(len(index)), index=index)
    iso = index.isocalendar()
    last = s.groupby([iso.year.values, iso.week.values]).max().sort_values().values
    return index[last]


def _trailing_vol(R: pd.DataFrame, dates, days: int) -> pd.DataFrame:
    v = R.rolling(days, min_periods=int(days * 0.8)).std() * np.sqrt(252)
    return v.reindex(dates)


def inverse_vol(P: pd.DataFrame, dates, assets, days: int = 63) -> pd.DataFrame:
    R = P[list(assets)].pct_change()
    iv = 1 / _trailing_vol(R, dates, days)
    W = iv.div(iv.sum(axis=1), axis=0)
    return W.dropna(how="any")


def erc(P: pd.DataFrame, dates, assets, days: int = 252) -> pd.DataFrame:
    """Equal risk contribution: each asset adds the same amount of portfolio variance."""
    assets = list(assets)
    R = P[assets].pct_change()
    out = {}
    for d in dates:
        x = R.loc[:d].iloc[-days:].dropna()
        if len(x) < days * 0.8:
            continue
        C = np.cov(x.values.T)
        w = 1 / np.sqrt(np.diag(C))
        w /= w.sum()
        for _ in range(300):
            rc = w * (C @ w)
            w = w * np.sqrt(rc.mean() / rc)
            w /= w.sum()
        out[d] = w
    return pd.DataFrame(out, index=assets).T


def with_trend(W: pd.DataFrame, M: pd.DataFrame, months: int = 10, safe: str = "CASH") -> pd.DataFrame:
    """Send each sleeve to ``safe`` while its asset is below its N month average."""
    sma = M[W.columns].rolling(months).mean()
    on = (M[W.columns] > sma).reindex(W.index)
    ok = sma.reindex(W.index).notna().all(axis=1)
    X = W.where(on, 0.0)
    X[safe] = X.get(safe, 0.0) + (W.sum(axis=1) - X.sum(axis=1))
    return X[ok]


def finish(W: pd.DataFrame) -> pd.DataFrame:
    """Make sure CASH and BORROW columns exist."""
    for c in ("CASH", "BORROW"):
        if c not in W.columns:
            W[c] = 0.0
    return W.fillna(0.0)


def constant_leverage(W: pd.DataFrame, L: float) -> pd.DataFrame:
    """L times the weights; the extra (L - 1) is borrowed (or held in cash if L < 1)."""
    X = W.copy() * L
    X = finish(X)
    gap = 1 - X.drop(columns=["CASH", "BORROW"]).sum(axis=1) - X["CASH"] - X["BORROW"]
    X.loc[gap >= 0, "CASH"] += gap[gap >= 0]
    X.loc[gap < 0, "BORROW"] += gap[gap < 0]
    return X


def vol_target(base: pd.Series, dates, target: float, days: int = 63, cap: float = 1.5,
               band: float = 0.0, name: str = "BASE") -> pd.DataFrame:
    """Hold k = min(cap, target / trailing vol) of ``base``; the remainder in CASH
    (k < 1) or borrowed (k > 1). With ``band`` only trade when k moves by more
    than ``band`` from the position last set."""
    r = base.pct_change()
    vol = r.rolling(days, min_periods=int(days * 0.8)).std() * np.sqrt(252)
    vol = vol.reindex(dates).dropna()
    k = np.minimum(cap, target / vol)
    rows, last = [], None
    for d, kk in k.items():
        if band > 0 and last is not None and abs(kk - last) <= band:
            continue
        last = kk
        rows.append((d, kk))
    idx = [d for d, _ in rows]
    kv = np.array([x for _, x in rows])
    W = pd.DataFrame({name: kv, "CASH": np.clip(1 - kv, 0, None), "BORROW": np.clip(1 - kv, None, 0)}, index=idx)
    return W


def net_cash(W: pd.DataFrame) -> pd.DataFrame:
    """Replace CASH/BORROW by one net balance: lend the surplus at the cash rate,
    borrow any shortfall at cash + spread (a margin account)."""
    X = W.drop(columns=[c for c in ("CASH", "BORROW") if c in W.columns]).fillna(0.0)
    bal = 1 - X.sum(axis=1)
    X["CASH"] = bal.clip(lower=0)
    X["BORROW"] = bal.clip(upper=0)
    return X


def stack(base: pd.DataFrame, sleeve: pd.DataFrame, s: float) -> pd.DataFrame:
    """Keep 100% of ``base`` and add ``s`` times ``sleeve`` on top (leverage)."""
    idx = base.index.intersection(sleeve.index)
    cols = list(dict.fromkeys(list(base.columns) + list(sleeve.columns)))
    out = base.reindex(index=idx, columns=cols).fillna(0.0) + s * sleeve.reindex(index=idx, columns=cols).fillna(0.0)
    return net_cash(out)


def trend_sleeve(P: pd.DataFrame, M: pd.DataFrame, assets, long_short: bool = True, target: float = 0.10,
                 lookback: int = 12, vol_days: int = 63, cov_days: int = 126, gross_cap: float = 3.0) -> pd.DataFrame:
    """Time series momentum across asset classes (what managed futures funds do).

    Each asset is long when its 12 month return beat cash, short (or flat when
    long_short is False) otherwise; sized by inverse volatility and scaled so the
    sleeve's trailing volatility is ``target``. Fully funded: the rest is cash.
    """
    assets = list(assets)
    ex = (M[assets] / M[assets].shift(lookback)).sub(M["CASH"] / M["CASH"].shift(lookback), axis=0)
    sig = np.sign(ex)
    if not long_short:
        sig = sig.clip(lower=0)
    R = P[assets].pct_change()
    out = {}
    for d in M.index:
        if sig.loc[d].isna().any():
            continue
        x = R.loc[:d].iloc[-cov_days:].dropna()
        if len(x) < cov_days * 0.8:
            continue
        vol = x.iloc[-vol_days:].std().values * np.sqrt(252)
        raw = sig.loc[d].values / vol
        if not np.any(raw):
            out[d] = np.zeros(len(assets))
            continue
        C = np.cov(x.values.T) * 252
        pv = np.sqrt(raw @ C @ raw)
        w = raw * target / pv
        g = np.abs(w).sum()
        if g > gross_cap:
            w *= gross_cap / g
        out[d] = w
    W = pd.DataFrame(out, index=assets).T
    W["CASH"] = 1 - W.sum(axis=1)
    return W
