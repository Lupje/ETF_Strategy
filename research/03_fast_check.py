"""Verify the vectorised engine reproduces the reference engine."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf.lab import Lab  # noqa
from etf import strategies as S, fast  # noqa

B8 = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "VNQ"]
lab = Lab(B8 + ["IEF"], extended=True)
pan = fast.Panel(lab.P)
for top, kind in [(1, "12"), (2, "136"), (3, "13612w")]:
    Wslow = S.rotation(lab.M, B8, top, kind, "zero", ["IEF", "CASH"])
    r = lab.run(Wslow, "slow", start="2000-01-01")
    Wf = fast.rotation_weights(pan, B8, top, kind, "zero", ("IEF", "CASH"))
    eq, to = fast.backtest(pan, Wf, start="2000-01-01")
    a, b = r.equity, eq.reindex(r.equity.index)
    print(f"top{top} {kind:7s} slow final {a.iloc[-1]/a.iloc[0]:.6f} fast final {b.iloc[-1]/b.iloc[0]:.6f}  max path diff {np.nanmax(np.abs(a/a.iloc[0]-b/b.iloc[0])):.2e}")
