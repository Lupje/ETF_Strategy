import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

pd.set_option("display.width", 250)
df = pd.read_csv("results/04_sweep.csv", dtype={"score": str}).fillna({"filter": "-", "safe": "-"})
key = ["universe", "score", "top", "filter", "safe"]
wide = df.pivot_table(index=key, columns="period", values=["CAGR", "sharpe", "maxDD", "upi", "ulcer"])
bench = wide.loc["benchmark"]
strat = wide.drop("benchmark", level=0)
print("Benchmarks:\n", bench.round(3).to_string())
spy = bench.xs("SPY", level=0).iloc[0] if isinstance(bench.index, pd.MultiIndex) else None
b = df[df.universe == "benchmark"].set_index(["score", "period"])
print(f"\nVariants: {len(strat)}")
for per in ["full", "IS", "OOS"]:
    c = strat[("CAGR", per)]; s = strat[("sharpe", per)]; m = strat[("maxDD", per)]
    print(f"{per:4s}: beat SPY CAGR {np.mean(c > b.loc[('SPY', per), 'CAGR']):5.1%} | beat SPY Sharpe {np.mean(s > b.loc[('SPY', per), 'sharpe']):5.1%}"
          f" | beat QQQ CAGR {np.mean(c > b.loc[('QQQ', per), 'CAGR']):5.1%} | beat QQQ Sharpe {np.mean(s > b.loc[('QQQ', per), 'sharpe']):5.1%}"
          f" | shallower DD than SPY {np.mean(m > b.loc[('SPY', per), 'maxDD']):5.1%} | median CAGR {c.median():.1%} Sharpe {s.median():.2f}")

print("\nDoes in sample rank predict out of sample? (Spearman rank correlation across all variants)")
for met in ["CAGR", "sharpe", "maxDD", "upi"]:
    rho, p = spearmanr(strat[(met, "IS")], strat[(met, "OOS")])
    print(f"  {met:7s} rho = {rho:+.2f}")

print("\nTop 10 by in sample Sharpe, and what happened next:")
top = strat.sort_values(("sharpe", "IS"), ascending=False).head(10)
show = pd.DataFrame({"IS CAGR": top[("CAGR", "IS")], "IS Sharpe": top[("sharpe", "IS")], "IS maxDD": top[("maxDD", "IS")],
                     "OOS CAGR": top[("CAGR", "OOS")], "OOS Sharpe": top[("sharpe", "OOS")], "OOS maxDD": top[("maxDD", "OOS")],
                     "OOS rank pct": strat[("sharpe", "OOS")].rank(pct=True).loc[top.index]})
print(show.round(3).to_string())

print("\nMedian OOS Sharpe by in sample Sharpe decile (1 = worst IS, 10 = best IS):")
dec = pd.qcut(strat[("sharpe", "IS")], 10, labels=False) + 1
print(strat.groupby(dec)[[("sharpe", "OOS"), ("CAGR", "OOS"), ("maxDD", "OOS")]].median().round(3).to_string())

print("\nWhich design choices matter? Median full period stats per choice:")
for k in key:
    g = strat.groupby(level=k)[[("CAGR", "full"), ("sharpe", "full"), ("maxDD", "full"), ("sharpe", "IS"), ("sharpe", "OOS")]].median()
    print(f"\n-- {k}"); print(g.round(3).to_string())
