"""Monthly rebalancing backtester.

Timing model (deliberately conservative):
* A strategy looks at prices up to and including the close of a signal day
  (by default the last trading day of each month).
* It trades at the close ``lag`` trading days later (default 1: the first
  trading day of the next month). No look ahead.
* Between trades holdings drift with the market.
* Costs: ``cost_bps`` per unit of one way turnover (10 bps = 0.10% of the
  amount traded), covering commission plus half the bid/ask spread.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def signal_dates(index: pd.DatetimeIndex, offset: int = 0) -> pd.DatetimeIndex:
    """Last trading day of each month, shifted ``offset`` trading days earlier."""
    s = pd.Series(np.arange(len(index)), index=index)
    last = s.groupby([index.year, index.month]).max().values
    pos = last - offset
    pos = pos[pos >= 0]
    return index[pos]


@dataclass
class Result:
    name: str
    equity: pd.Series            # time weighted equity curve, starts at 1
    weights: pd.DataFrame        # target weights per signal date
    turnover: pd.Series          # one way turnover per trade date
    costs: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().fillna(0.0)


def run(prices: pd.DataFrame, weights: pd.DataFrame, name: str = "strategy",
        cost_bps: float = 10.0, lag: int = 1, start=None, end=None) -> Result:
    """Simulate target weights (rows = signal dates) on daily total return prices."""
    prices = prices.loc[:, weights.columns]
    R = prices.pct_change()
    idx = prices.index
    W = weights.reindex(columns=prices.columns).fillna(0.0)
    W = W[W.index.isin(idx)]
    W = _live(W)
    # execution day = signal day + lag trading days
    pos = idx.get_indexer(W.index) + lag
    keep = pos < len(idx)
    W, pos = W[keep], pos[keep]
    exec_dates = idx[pos]
    W.index = exec_dates
    W = W[~W.index.duplicated(keep="last")]
    first = W.index[0] if start is None else max(W.index[0], pd.Timestamp(start))
    R = R.loc[first:]
    # carry the position that was already in force at the start date: sparse
    # (change only) signals would otherwise sit out until their next change
    prior = W[W.index <= R.index[0]]
    if len(prior):
        carry = prior.iloc[[-1]].copy()
        carry.index = [R.index[0]]
        W = pd.concat([carry, W[W.index > R.index[0]]])
    if end is not None:
        R = R.loc[:pd.Timestamp(end)]
    Rv = np.nan_to_num(R.values, nan=0.0)
    exec_map = {d: i for i, d in enumerate(W.index)}
    Wv = W.values
    n = Rv.shape[1]
    h = np.zeros(n)
    eq = np.empty(len(R))
    v = 1.0
    turn = []
    c = cost_bps / 1e4
    for t, d in enumerate(R.index):
        if t > 0:
            pr = h @ Rv[t]
            v *= 1 + pr
            if pr != -1:
                h = h * (1 + Rv[t]) / (1 + pr)
        if d in exec_map:
            tgt = Wv[exec_map[d]]
            to = 0.5 * np.abs(tgt - h).sum() if h.sum() > 0 else 0.5 * np.abs(tgt).sum()
            v *= 1 - c * 2 * to  # 2*to = traded notional (sells + buys)
            turn.append((d, to))
            h = tgt.copy()
        eq[t] = v
    equity = pd.Series(eq, index=R.index, name=name)
    turnover = pd.Series(dict(turn), name="turnover")
    return Result(name, equity, weights, turnover)


def run_contributions(prices: pd.DataFrame, weights: pd.DataFrame, amount: float = 500.0,
                      name: str = "dca", cost_bps: float = 10.0, lag: int = 1,
                      rebalance: bool = False, start=None) -> dict:
    """Monthly savings plan: each month ``amount`` is invested.

    rebalance=False: only the new money follows the signal, nothing is sold
    (the setup described by the 'buy whatever the model says this month' idea).
    rebalance=True: the whole pot is moved to the target each month.
    Returns final value, invested capital, money weighted return (IRR) and the
    value path.
    """
    prices = prices.loc[:, weights.columns]
    R = prices.pct_change()
    idx = prices.index
    W = weights.reindex(columns=prices.columns).fillna(0.0)
    W = W[W.index.isin(idx)]
    dead = W.sum(axis=1) < 0.5  # rule cannot compute yet: the deposit waits in cash
    W.loc[dead, "CASH"] = 1.0
    pos = idx.get_indexer(W.index) + lag
    keep = pos < len(idx)
    W = W[keep]
    W.index = idx[pos[keep]]
    if start is not None:
        W = W.loc[pd.Timestamp(start):]
    R = R.loc[W.index[0]:]
    Rv = np.nan_to_num(R.values, nan=0.0)
    exec_map = {d: i for i, d in enumerate(W.index)}
    hv = np.zeros(R.shape[1])
    c = cost_bps / 1e4
    vals, flows = [], []
    for t, d in enumerate(R.index):
        if t > 0:
            hv = hv * (1 + Rv[t])
        cf = 0.0
        if d in exec_map:
            tgt = W.values[exec_map[d]]
            if rebalance:
                total = hv.sum() + amount
                new = tgt * total
                traded = np.abs(new - hv).sum()
                hv = new * (1 - 0) - tgt * traded * c
            else:
                hv = hv + tgt * amount * (1 - c)
            cf = amount
        vals.append(hv.sum())
        flows.append(cf)
    value = pd.Series(vals, index=R.index, name=name)
    flow = pd.Series(flows, index=R.index)
    return {"name": name, "value": value, "flows": flow, "final": value.iloc[-1],
            "invested": flow.sum(), "irr": _irr(flow, value.iloc[-1]),
            "holdings": pd.Series(hv, index=R.columns)}


def _live(W: pd.DataFrame) -> pd.DataFrame:
    """Drop leading rows where the rule had no valid signal yet (all weights 0),
    so the run starts at the first real signal; any later empty row means cash."""
    ok = W.sum(axis=1) > 0.5
    if not ok.any():
        raise ValueError("rule never produced a valid signal")
    W = W.loc[ok.idxmax():].copy()
    dead = W.sum(axis=1) < 0.5
    if dead.any():
        W.loc[dead, "CASH"] = 1.0
    return W


def _irr(flows: pd.Series, final: float) -> float:
    """Annualised money weighted return of monthly deposits."""
    f = flows[flows > 0]
    years = (flows.index[-1] - f.index).days.values / 365.25

    def npv(r):
        return final - (f.values * (1 + r) ** years).sum()

    lo, hi = -0.99, 2.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if npv(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
