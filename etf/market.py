"""Build aligned daily total return price panels, optionally extended with proxies.

``load(tickers, extended=False)`` returns a DataFrame of total return prices on
US trading days, plus a ``CASH`` column (BIL, or 13 week T bill yield before BIL).
With ``extended=True`` each ETF is chained backwards with a long history proxy
(mostly Vanguard index mutual funds) before its inception date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data

# ETF -> list of proxies tried in order (older first in the chain).
PROXIES: dict[str, list[str]] = {
    "SPY": ["VFINX"], "VTI": ["SPY"], "IVV": ["SPY"], "VOO": ["SPY"], "RSP": ["SPY"],
    "QQQ": ["NDX.INDX"], "IWM": ["NAESX"], "MDY": ["NAESX"],
    "EFA": ["VTMGX", "EAFE_MIX"], "VEA": ["EFA"], "VEU": ["VGTSX"], "VXUS": ["VEU"],
    "ACWI": [], "EEM": ["VEIEX"], "VWO": ["EEM"], "VGK": ["VEURX"],
    "SCZ": ["VINEX"], "VSS": ["SCZ"],
    "TLT": ["VUSTX"], "VGLT": ["TLT"], "EDV": ["TLT"], "TLH": ["TLT"],
    "IEF": ["VFITX"], "IEI": ["IEF"], "GOVT": ["IEF"],
    "SHY": ["VFISX"], "AGG": ["VBMFX"], "BND": ["AGG"],
    "LQD": ["VWESX"], "HYG": ["VWEHX"], "TIP": ["VIPSX"],
    "VNQ": ["VGSIX", "FRESX"], "IYR": ["VNQ"],
    "GLD": ["XAUUSD.FOREX"], "IAU": ["GLD"],
    "DBC": ["SPGSCITR.INDX"], "GSG": ["SPGSCITR.INDX"], "PDBC": ["DBC"],
    "XLK": [], "SMH": [],
}

# Annual drag applied to proxies that are not funds (index or spot): fee estimate.
PROXY_FEE = {"NDX.INDX": -0.002 + 0.005,  # price index: add ~0.5% dividend, minus 0.2% fee
             "XAUUSD.FOREX": -0.004,
             "SPGSCITR.INDX": -0.0075}


def _clean_returns(r: pd.Series, mkt: pd.Series) -> pd.Series:
    """Zero out single day jumps in mutual fund data that are distribution artifacts.

    A day is flagged when the fund moves more than 10% while the S&P 500 moved
    less than 3%. These are December capital gains distributions that the data
    vendor did not adjust for (RYOCX, NAESX, VINEX, FSPTX show them).
    """
    m = mkt.reindex(r.index).fillna(0)
    bad = (r.abs() > 0.10) & (m.abs() < 0.03)
    r = r.copy()
    r[bad] = 0.0
    return r


def _series(t: str) -> pd.Series:
    return data.eod(t)["adjusted_close"].astype(float)


def trading_days() -> pd.DatetimeIndex:
    return _series("VFINX").index.union(_series("SPY").index)


def _returns(t: str, idx: pd.DatetimeIndex, mkt: pd.Series) -> pd.Series:
    if t == "EAFE_MIX":  # developed ex US before VTMGX existed: Europe 65%, Pacific 35%
        return 0.65 * _returns("VEURX", idx, mkt) + 0.35 * _returns("VPACX", idx, mkt)
    p = _series(t).reindex(idx).ffill()
    r = p.pct_change()
    r[p.isna() | p.shift(1).isna()] = np.nan
    if t in ("NDX.INDX", "XAUUSD.FOREX", "SPGSCITR.INDX") or t.endswith("X") and len(t) == 5:
        r = _clean_returns(r, mkt)
    if t in PROXY_FEE:
        r = r + PROXY_FEE[t] / 252
    return r


def extended_returns(t: str, idx: pd.DatetimeIndex, mkt: pd.Series, _seen=None) -> pd.Series:
    """Daily returns of t, chained backwards through its proxies."""
    _seen = _seen or set()
    r = _returns(t, idx, mkt)
    first = r.first_valid_index()
    for p in PROXIES.get(t, []):
        if p in _seen:
            continue
        pr = extended_returns(p, idx, mkt, _seen | {t}) if p in PROXIES else _returns(p, idx, mkt)
        if first is None:
            r = pr
        else:
            r = r.where(r.index >= first, pr)
        first = r.first_valid_index()
    return r


def cash_returns(idx: pd.DatetimeIndex) -> pd.Series:
    bil = _series("BIL").reindex(idx).ffill().pct_change()
    irx = data.eod("IRX.INDX")["close"].astype(float)
    irx = irx.reindex(idx.union(irx.index)).ffill().reindex(idx).shift(1) / 100 / 252
    first = _series("BIL").index[0]
    out = bil.where(idx > first, irx)
    return out.fillna(0.0)


def load(tickers, extended: bool = False, start=None, end=None) -> pd.DataFrame:
    """Total return price index (starts at 1 where data begins) for tickers + CASH."""
    idx = _series("SPY").index  # US trading calendar
    if extended:
        idx = trading_days()
        idx = idx[idx.dayofweek < 5]
    mkt = _series("VFINX").reindex(idx).ffill().pct_change()
    rets = {}
    for t in tickers:
        rets[t] = extended_returns(t, idx, mkt) if extended else _returns(t, idx, mkt)
    rets["CASH"] = cash_returns(idx)
    R = pd.DataFrame(rets, index=idx)
    if start is not None:
        R = R.loc[pd.Timestamp(start):]
    if end is not None:
        R = R.loc[:pd.Timestamp(end)]
    P = (1 + R.fillna(0)).cumprod()
    P[R.isna() & R.bfill().notna()] = np.nan  # keep NaN before inception
    P = P.where(R.notna().cummax())
    return P


def synthetic_leveraged(P: pd.DataFrame, base: str, L: float, fee: float = 0.0095,
                        spread: float = 0.008) -> pd.Series:
    """Daily rebalanced L x fund on ``base``: L*r - (L-1)*(cash + spread) - fee.

    Matches how 2x/3x ETFs work (daily reset, so volatility decay is included).
    """
    r = P[base].pct_change()
    c = P["CASH"].pct_change().fillna(0)
    rl = L * r - (L - 1) * (c + spread / 252) - fee / 252
    out = (1 + rl.fillna(0)).cumprod()
    return out.where(P[base].notna())
