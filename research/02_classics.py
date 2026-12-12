"""Benchmarks vs published ETF rotation strategies, rules as published (no tuning)."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf.lab import Lab  # noqa: E402
from etf import strategies as S, metrics  # noqa: E402

pd.set_option("display.width", 250)
G12 = ["SPY", "IWM", "QQQ", "VGK", "EWJ", "EEM", "VNQ", "DBC", "GLD", "TLT", "HYG", "LQD"]
BASKET8 = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "VNQ"]
SECT = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
tick = set(G12 + BASKET8 + SECT + ["IEF", "AGG", "SCZ", "LQD", "SHY", "VWO", "BND", "TIP", "VEA", "EFA", "DBC"])


def rules(M):
    return [
        ("SPY buy and hold", S.buy_hold(M, {"SPY": 1})),
        ("QQQ buy and hold", S.buy_hold(M, {"QQQ": 1})),
        ("60/40 SPY/IEF", S.buy_hold(M, {"SPY": .6, "IEF": .4})),
        ("SPY 10m trend, else IEF", S.trend_filter(M, "SPY", "IEF", "sma10")),
        ("QQQ 10m trend, else IEF", S.trend_filter(M, "QQQ", "IEF", "sma10")),
        ("GEM dual momentum", S.dual_momentum(M, ["SPY", "EFA"], "AGG", "12", "CASH")),
        ("Accelerating dual mom", S.dual_momentum(M, ["SPY", "SCZ"], "TLT", "136", "zero")),
        ("VAA G4", S.vaa(M, ["SPY", "EFA", "EEM", "AGG"], ["LQD", "IEF", "SHY"], top=1, breadth=1)),
        ("VAA G12 (top2, B4)", S.vaa(M, G12, ["LQD", "IEF", "SHY"], top=2, breadth=4)),
        ("DAA G12", S.daa(M, G12, ("VWO", "BND"), ("SHY", "IEF", "LQD"), top=6)),
        ("HAA balanced", S.haa(M, ("SPY", "IWM", "VEA", "VWO", "VNQ", "DBC", "IEF", "TLT"), "TIP", ("CASH", "IEF"), 4)),
        ("GTAA5 Faber", S.gtaa(M, ("SPY", "EFA", "IEF", "VNQ", "DBC"))),
        ("Basket8 top1 12m", S.rotation(M, BASKET8, 1, "12", "zero", ["IEF", "CASH"])),
        ("Basket8 top2 12m", S.rotation(M, BASKET8, 2, "12", "zero", ["IEF", "CASH"])),
        ("Basket8 top3 12m", S.rotation(M, BASKET8, 3, "12", "zero", ["IEF", "CASH"])),
        ("Sectors top3 12m", S.rotation(M, SECT, 3, "12", "zero", ["IEF", "CASH"])),
    ]


COLS = ["CAGR", "vol", "sharpe", "maxDD", "calmar", "ulcer", "worst_year", "underwater_mo", "win_36m", "switches_yr"]
out = {}
for label, ext, start in [("extended 2000-2026 (proxies before ETF inception)", True, "2000-01-01"),
                          ("ETF era 2008-2026 (real ETFs only)", False, "2008-01-01")]:
    lab = Lab(sorted(tick), extended=ext)
    tab, res = lab.compare(rules(lab.M), start=start)
    print(f"\n=== {label}: common window {tab['start'].iloc[0]} .. {tab['end'].iloc[0]}")
    print(metrics.fmt(tab[COLS]).to_string())
    out[label] = tab
Path("results").mkdir(exist_ok=True)
pd.concat(out).to_csv("results/02_classics.csv")
