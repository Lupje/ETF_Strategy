"""Performance and risk statistics on a daily equity curve."""
from __future__ import annotations

import numpy as np
import pandas as pd

TD = 252


def drawdown(eq: pd.Series) -> pd.Series:
    return eq / eq.cummax() - 1


def max_dd_duration_months(eq: pd.Series) -> float:
    """Longest stretch (in months) spent below a previous peak."""
    under = eq < eq.cummax()
    if not under.any():
        return 0.0
    grp = (~under).cumsum()
    spans = under.groupby(grp).apply(lambda s: (s.index[-1] - s.index[0]).days if s.any() else 0)
    return spans.max() / 30.44


def ulcer(eq: pd.Series) -> float:
    dd = drawdown(eq) * 100
    return float(np.sqrt((dd ** 2).mean()))


def stats(eq: pd.Series, cash: pd.Series | None = None, bench: pd.Series | None = None,
          turnover: pd.Series | None = None) -> dict:
    eq = eq.dropna()
    r = eq.pct_change().dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(TD)
    rf = cash.reindex(r.index).fillna(0) if cash is not None else 0 * r
    ex = r - rf
    sharpe = ex.mean() / r.std() * np.sqrt(TD) if r.std() > 0 else np.nan
    down = ex[ex < 0]
    sortino = ex.mean() * TD / (np.sqrt((down ** 2).sum() / len(ex)) * np.sqrt(TD)) if len(down) else np.nan
    dd = drawdown(eq)
    mdd = dd.min()
    first = eq.iloc[:1].copy()
    first.index = [eq.index[0] - pd.Timedelta(days=1)]
    m = pd.concat([first, eq.resample("ME").last()])
    mr = m.pct_change().dropna()
    y = pd.concat([first, eq.resample("YE").last()])
    yr = y.pct_change().dropna()
    roll12 = m.pct_change(12).dropna()
    out = {
        "start": eq.index[0].date(), "end": eq.index[-1].date(), "years": round(yrs, 1),
        "CAGR": cagr, "vol": vol, "sharpe": sharpe, "sortino": sortino,
        "maxDD": mdd, "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "ulcer": ulcer(eq), "underwater_mo": max_dd_duration_months(eq),
        "worst_12m": roll12.min() if len(roll12) else np.nan,
        "worst_year": yr.min() if len(yr) else np.nan, "best_year": yr.max() if len(yr) else np.nan,
        "pct_pos_months": (mr > 0).mean(),
        "final_x": eq.iloc[-1] / eq.iloc[0],
    }
    if bench is not None:
        b = bench.reindex(eq.index).ffill()
        br = b.pct_change().dropna()
        al = pd.concat([r, br], axis=1).dropna()
        cov = np.cov(al.iloc[:, 0], al.iloc[:, 1])
        out["beta"] = cov[0, 1] / cov[1, 1]
        out["corr"] = al.corr().iloc[0, 1]
        bfirst = b.iloc[:1].copy()
        bfirst.index = first.index
        bm = pd.concat([bfirst, b.resample("ME").last()])
        ex36 = (m.pct_change(36) - bm.pct_change(36)).dropna()
        out["win_36m"] = (ex36 > 1e-6).mean() if len(ex36) else np.nan
        ex12 = (m.pct_change(12) - bm.pct_change(12)).dropna()
        out["win_12m"] = (ex12 > 1e-6).mean() if len(ex12) else np.nan
    if turnover is not None and len(turnover):
        out["turnover_yr"] = turnover.sum() / yrs
        out["switches_yr"] = (turnover > 0.01).sum() / yrs
    return out


def table(rows: list[dict], cols=None) -> pd.DataFrame:
    df = pd.DataFrame(rows).set_index("name")
    pct = ["CAGR", "vol", "maxDD", "worst_12m", "worst_year", "best_year", "pct_pos_months",
           "win_36m", "win_12m"]
    if cols:
        df = df[cols]
    return df, pct


def fmt(df: pd.DataFrame) -> pd.DataFrame:
    pct = {"CAGR", "vol", "maxDD", "worst_12m", "worst_year", "best_year", "pct_pos_months",
           "win_36m", "win_12m", "IRR"}
    out = df.copy().astype(object)
    for c in df.columns:
        if c in pct:
            out[c] = df[c].map(lambda v: f"{v*100:6.1f}%" if pd.notna(v) else "")
        elif df[c].dtype.kind == "f":
            out[c] = df[c].map(lambda v: f"{v:6.2f}" if pd.notna(v) else "")
    return out
