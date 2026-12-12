"""Download and cache every ticker in the universe. Safe to rerun (uses cache)."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf import data, universe  # noqa: E402

refresh = "--refresh" in sys.argv


def load(t):
    try:
        df = data.eod(t, refresh=refresh)
        return t, df.index[0].date(), df.index[-1].date(), len(df), None
    except Exception as e:  # keep going, report at the end
        return t, None, None, 0, str(e)[:80]


with ThreadPoolExecutor(8) as ex:
    rows = list(ex.map(load, universe.ALL))

for t, a, b, n, err in rows:
    print(f"{t:14s} {a} -> {b}  {n:6d} rows  {err or ''}")
