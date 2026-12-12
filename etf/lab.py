"""Convenience layer: one call from rule to statistics."""
from __future__ import annotations

import pandas as pd

from . import backtest, metrics, market


class Lab:
    def __init__(self, tickers, extended=False, start=None, end=None, offset=0, cost_bps=10.0, lag=1):
        tickers = list(dict.fromkeys(list(tickers) + ["SPY", "QQQ"]))
        self.P = market.load(tickers, extended=extended)
        if end is not None:
            self.P = self.P.loc[:pd.Timestamp(end)]
        self.offset, self.cost_bps, self.lag = offset, cost_bps, lag
        self.dates = backtest.signal_dates(self.P.index, offset)
        self.M = self.P.loc[self.dates]
        self.start, self.end = start, end
        self.cash = self.P["CASH"].pct_change()

    def run(self, W: pd.DataFrame, name: str, start=None, cost_bps=None) -> backtest.Result:
        start = start or self.start
        return backtest.run(self.P, W, name=name, cost_bps=self.cost_bps if cost_bps is None else cost_bps,
                            lag=self.lag, start=start, end=self.end)

    def stats(self, res: backtest.Result, bench="SPY", start=None, end=None) -> dict:
        eq = res.equity
        if start is not None:
            eq = eq.loc[pd.Timestamp(start):]
        if end is not None:
            eq = eq.loc[:pd.Timestamp(end)]
        s = metrics.stats(eq, cash=self.cash, bench=self.P[bench], turnover=res.turnover.loc[eq.index[0]:eq.index[-1]])
        s["name"] = res.name
        return s

    def compare(self, items: list[tuple[str, pd.DataFrame]], start=None, end=None, bench="SPY") -> tuple[pd.DataFrame, dict]:
        """Run every rule on a common window (latest start among them)."""
        res = {n: self.run(W, n) for n, W in items}
        s0 = max(r.equity.index[0] for r in res.values())
        if start is not None:
            s0 = max(s0, pd.Timestamp(start))
        rows = [self.stats(r, bench=bench, start=s0, end=end) for r in res.values()]
        return pd.DataFrame(rows).set_index("name"), res


def add_series(lab: "Lab", name: str, s: pd.Series) -> None:
    """Attach a derived price series (e.g. synthetic leverage) to a Lab."""
    from . import backtest as _bt
    lab.P[name] = s.reindex(lab.P.index)
    lab.M = lab.P.loc[lab.dates]
