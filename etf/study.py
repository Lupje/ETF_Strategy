"""Shared setup for the risk efficiency studies (research/13 onwards)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import market, backtest, overlay as O, fast

TICK = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "VNQ", "LQD", "HYG"]
START, IS_END, OOS_START = "1993-01-01", "2009-12-31", "2010-01-01"
WINDOWS = {"IS": (START, IS_END), "OOS": (OOS_START, None), "FULL": (START, None)}
CRASHES = {"2000-02 tech crash": ("2000-03-24", "2002-10-09"), "2008 crisis": ("2007-10-09", "2009-03-09"),
           "2020 covid": ("2020-02-19", "2020-03-23"), "2022 rates shock": ("2021-12-31", "2022-10-14"),
           "2025 tariff drop": ("2025-02-19", "2025-04-08")}


def panel(spread: float = 0.015, letf_spread: float = 0.008, letf_fee: float = 0.0095) -> pd.DataFrame:
    P = market.load(TICK, extended=True)
    P["BORROW"] = O.borrow_series(P, spread)
    for base, L in [("QQQ", 2), ("QQQ", 3), ("SPY", 2), ("SPY", 3), ("TLT", 2), ("TLT", 3), ("IEF", 3), ("GLD", 2)]:
        P[f"{base}x{L}"] = market.synthetic_leveraged(P, base, L, fee=letf_fee, spread=letf_spread)
    return P.loc["1990-01-01":]


def window(eq: pd.Series, w: str) -> pd.Series:
    s, e = WINDOWS[w]
    x = eq.loc[s:e] if e else eq.loc[s:]
    return x / x.iloc[0]


def ev(eq: pd.Series, cash: pd.Series, crashes: bool = False) -> dict:
    out = {}
    for w in WINDOWS:
        x = window(eq, w)
        q = fast.quick_stats(x, cash)
        m = x.resample("ME").last()
        q["worst12"] = (m / m.shift(12) - 1).min()
        for k, v in q.items():
            out[f"{k}_{w}"] = v
    if crashes:
        for n, (s, e) in CRASHES.items():
            x = eq.loc[s:e]
            out[n] = x.iloc[-1] / x.iloc[0] - 1 if len(x) > 1 else np.nan
        y = eq.resample("YE").last()
        out["2022"] = y.loc["2022"].iloc[0] / y.loc["2021"].iloc[0] - 1
    return out


def run(P: pd.DataFrame, W: pd.DataFrame, name: str, start=START, cost_bps=10.0) -> pd.Series:
    return backtest.run(P, O.finish(W.copy()), name, start=start, cost_bps=cost_bps).equity


def static(weights: dict, dates) -> pd.DataFrame:
    W = pd.DataFrame(0.0, index=dates, columns=list(weights))
    for k, v in weights.items():
        W[k] = v
    return W
