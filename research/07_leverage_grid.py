"""Is the leveraged trend result a lucky parameter pick? Grid over SMA length,
band, leverage and safe asset; stats per era."""
import itertools
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf.lab import Lab, add_series  # noqa: E402
from etf import market, daily, fast  # noqa: E402

lab = Lab(["SPY", "QQQ", "IEF", "TLT", "GLD", "SHY"], extended=True)
for L in [2, 3]:
    add_series(lab, f"QQQx{L}", market.synthetic_leveraged(lab.P, "QQQ", L))
P = lab.P
cash = P["CASH"].pct_change()
rows = []
for n, band, L, safe in itertools.product([50, 100, 150, 200, 250, 300], [0, .01, .02, .03, .04, .05],
                                           [1, 2, 3], ["IEF", "CASH", "TLT"]):
    hold = "QQQ" if L == 1 else f"QQQx{L}"
    W = daily.sma_switch(P, "QQQ", hold, safe, n, band)
    r = lab.run(W, "x", start="1993-01-01")
    for per, (s, e) in {"1993-2026": ("1993-01-01", None), "2000-2012": ("2000-01-01", "2012-12-31"),
                        "2013-2026": ("2013-01-01", None)}.items():
        eq = r.equity.loc[s:e] if e else r.equity.loc[s:]
        st = fast.quick_stats(eq, cash)
        st["trades_yr"] = (r.turnover.loc[eq.index[0]:eq.index[-1]] > 0.01).sum() / ((eq.index[-1] - eq.index[0]).days / 365.25)
        rows.append({"sma": n, "band": band, "L": L, "safe": safe, "period": per, **st})
df = pd.DataFrame(rows)
df.to_csv("results/07_leverage_grid.csv", index=False)
pd.set_option("display.width", 250)
for L in [1, 2, 3]:
    for per in ["1993-2026", "2000-2012", "2013-2026"]:
        sub = df[(df.L == L) & (df.safe == "IEF") & (df.period == per)]
        print(f"\n{L}x QQQ, safe IEF, {per}: CAGR by SMA length (rows) x band (cols)")
        print((sub.pivot(index="sma", columns="band", values="CAGR") * 100).round(1).to_string())
    sub = df[(df.L == L) & (df.safe == "IEF") & (df.period == "1993-2026")]
    print(f"{L}x maxDD 1993-2026:")
    print((sub.pivot(index="sma", columns="band", values="maxDD") * 100).round(0).to_string())
print("\nSafe asset comparison (median over grid):")
print(df.groupby(["L", "safe", "period"])[["CAGR", "sharpe", "maxDD"]].median().round(3).unstack("period").to_string())
