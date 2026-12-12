"""EODHD data access with a local parquet cache.

Authentication
--------------
* Locally: export EODHD_API_KEY=... and the key is sent as the ``api_token``
  query parameter (EODHD's documented method).
* In the Claude cloud environment the key is stored as a network secret and the
  proxy injects ``Authorization: Bearer <key>``; no variable is needed there.

Raw data lands in ``data/`` which is git-ignored on purpose: the repository is
public and EODHD data is licensed to the subscriber.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://eodhd.com/api"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data"
CACHE.mkdir(exist_ok=True)

_session = requests.Session()


def _get(path: str, **params) -> list | dict:
    key = os.environ.get("EODHD_API_KEY")
    if key:
        params["api_token"] = key
    params.setdefault("fmt", "json")
    for attempt in range(5):
        r = _session.get(f"{BASE}/{path}", params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt)
            continue
        raise RuntimeError(f"EODHD {path}: HTTP {r.status_code} {r.text[:200]}")
    raise RuntimeError(f"EODHD {path}: gave up after retries")


def _cached(name: str, fetch, refresh: bool) -> pd.DataFrame:
    f = CACHE / f"{name}.parquet"
    if f.exists() and not refresh:
        return pd.read_parquet(f)
    df = fetch()
    df.to_parquet(f)
    return df


def eod(ticker: str, refresh: bool = False) -> pd.DataFrame:
    """Daily OHLC, close and adjusted_close (split and dividend adjusted)."""
    sym = ticker if "." in ticker else f"{ticker}.US"

    def fetch():
        rows = _get(f"eod/{sym}", period="d", order="a")
        df = pd.DataFrame(rows)
        if df.empty:
            raise RuntimeError(f"no data for {sym}")
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date").sort_index()

    return _cached(f"eod_{sym}", fetch, refresh)


def dividends(ticker: str, refresh: bool = False) -> pd.DataFrame:
    sym = ticker if "." in ticker else f"{ticker}.US"

    def fetch():
        rows = _get(f"div/{sym}")
        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(columns=["value"], index=pd.DatetimeIndex([], name="date"))
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date").sort_index()

    return _cached(f"div_{sym}", fetch, refresh)


def splits(ticker: str, refresh: bool = False) -> pd.DataFrame:
    sym = ticker if "." in ticker else f"{ticker}.US"

    def fetch():
        rows = _get(f"splits/{sym}")
        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(columns=["split"], index=pd.DatetimeIndex([], name="date"))
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date").sort_index()

    return _cached(f"split_{sym}", fetch, refresh)


def prices(tickers, field: str = "adjusted_close", refresh: bool = False) -> pd.DataFrame:
    """Wide frame of one field for many tickers, aligned on the union of dates."""
    cols = {t: eod(t, refresh)[field] for t in tickers}
    return pd.DataFrame(cols).sort_index()
