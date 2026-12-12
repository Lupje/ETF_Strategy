"""Daily checked trend rules (exit and re enter on any day, not just month end)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma_switch(P: pd.DataFrame, signal_asset: str, hold: str, safe: str, n: int = 200,
               band: float = 0.0, confirm: int = 1) -> pd.DataFrame:
    """Hold ``hold`` while ``signal_asset`` closes above its n day SMA (with an
    optional band to cut whipsaw and a confirmation of ``confirm`` closes),
    else ``safe``. Weights are emitted only on days the state changes."""
    px = P[signal_asset]
    sma = px.rolling(n).mean()
    up = px > sma * (1 + band)
    dn = px < sma * (1 - band)
    if confirm > 1:
        up = up.rolling(confirm).sum() == confirm
        dn = dn.rolling(confirm).sum() == confirm
    state = pd.Series(np.nan, index=P.index)
    state[up] = 1.0
    state[dn] = 0.0
    state = state.ffill()
    state[sma.isna()] = np.nan
    chg = state.ne(state.shift()) & state.notna()
    cols = list(dict.fromkeys([hold, safe, "CASH"]))
    W = pd.DataFrame(0.0, index=P.index[chg], columns=cols)
    W.loc[state[chg] == 1, hold] = 1.0
    W.loc[state[chg] == 0, safe] = 1.0
    return W
