"""Pre registered grid of rotation rules on extended data (2000-2026).

Question 1: across all reasonable variants, how often does rotation beat SPY/QQQ?
Question 2: does in sample (2000-2012) rank predict out of sample (2013-2026)?
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf import fast, market  # noqa: E402

UNIVERSES = {
    "B8 classic": ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "VNQ"],
    "B6 growth": ["QQQ", "SPY", "IWM", "EFA", "EEM", "GLD"],
    "US4": ["SPY", "QQQ", "IWM", "MDY"],
    "Equity5": ["SPY", "QQQ", "IWM", "EFA", "EEM"],
    "G12": ["SPY", "IWM", "QQQ", "VGK", "EWJ", "EEM", "VNQ", "DBC", "GLD", "TLT", "HYG", "LQD"],
    "Global10": ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "GLD", "DBC", "TLT", "LQD"],
    "Sectors9": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"],
    "ADM2": ["SPY", "SCZ"],
}
SCORES = ["1", "3", "6", "9", "12", "12-1", "136", "13612w", "13612u", "sma10"]
TOPS = [1, 2, 3]
FILTERS = ["zero", "cash", "none"]
SAFES = {"cash": ("CASH",), "IEF": ("IEF",), "TLT": ("TLT",), "best IEF/cash": ("IEF", "CASH"),
         "best TLT/IEF/GLD/cash": ("TLT", "IEF", "GLD", "CASH"), "best IEF/GLD/cash": ("IEF", "GLD", "CASH")}
PERIODS = {"full": ("2000-01-01", None), "IS": ("2000-01-01", "2012-12-31"), "OOS": ("2013-01-01", None)}

if __name__ == "__main__":
    tick = sorted({t for u in UNIVERSES.values() for t in u} | {"IEF", "TLT", "GLD"})
    P = market.load(tick, extended=True)
    pan = fast.Panel(P)
    cash = P["CASH"].pct_change()
    rows = []
    t0 = time.time()
    # benchmarks
    for b in ["SPY", "QQQ"]:
        W = np.zeros((len(pan.exec_pos), len(pan.cols)))
        W[:, pan.col[b]] = 1
        for pn, (s, e) in PERIODS.items():
            eq, _ = fast.backtest(pan, W, start=s, end=e)
            rows.append({"universe": "benchmark", "score": b, "top": 0, "filter": "", "safe": "", "period": pn,
                         **fast.quick_stats(eq, cash)})
    for un, sc, top, fl, (sn, safe) in itertools.product(UNIVERSES, SCORES, TOPS, FILTERS, SAFES.items()):
        u = UNIVERSES[un]
        if top > len(u) - 0 or (fl == "none" and sn != "cash"):
            continue  # with no absolute filter the safe asset is never used
        if top >= len(u):
            continue
        W = fast.rotation_weights(pan, u, top, sc, fl, safe)
        for pn, (s, e) in PERIODS.items():
            eq, to = fast.backtest(pan, W, start=s, end=e)
            st = fast.quick_stats(eq, cash)
            st["turnover_yr"] = to.sum() / ((eq.index[-1] - eq.index[0]).days / 365.25)
            rows.append({"universe": un, "score": sc, "top": top, "filter": fl, "safe": sn, "period": pn, **st})
    df = pd.DataFrame(rows)
    df.to_csv("results/04_sweep.csv", index=False)
    print(f"{len(df)//3} variants in {time.time()-t0:.0f}s")
