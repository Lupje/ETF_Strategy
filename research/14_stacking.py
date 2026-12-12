"""Return stacking and levered risk parity.

Idea: if a mix has a better return per unit of risk than stocks alone, borrowing
a little to bring its risk up to the stock market's level should earn more than
the stock market. Two ways to do that, both pre registered before running:

* Stacking: keep 100% in SPY or QQQ and add s = 25/50/75/100% of a diversifying
  sleeve on top, financed at cash + 1.5%. Sleeves: IEF, TLT, GLD, IEF+GLD,
  TLT+GLD, inverse vol TLT/GLD, long only trend, long/short trend (managed
  futures style, 6 asset classes, 10% target volatility).
* Levered risk parity: inverse volatility QQQ or SPY + TLT or IEF + GLD, held at
  1.0x to 2.5x, financed at cash + 1.5%.

Same windows as 13: IS 1993 to 2009, OOS 2010 to 2026.
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf import backtest, overlay as O, study as U  # noqa: E402

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
OUT = Path("results")
T0 = time.time()
P = U.panel()
CASH = P["CASH"].pct_change()
MD = backtest.signal_dates(P.index, 0)
M = P.loc[MD]
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


TREND6 = ["SPY", "EFA", "TLT", "IEF", "GLD", "DBC"]
sleeves = {
    "IEF": U.static({"IEF": 1}, MD), "TLT": U.static({"TLT": 1}, MD), "GLD": U.static({"GLD": 1}, MD),
    "IEF+GLD": U.static({"IEF": .5, "GLD": .5}, MD), "TLT+GLD": U.static({"TLT": .5, "GLD": .5}, MD),
    "RP TLT/GLD": O.inverse_vol(P, MD, ["TLT", "GLD"], 63),
    "Trend long only": O.trend_sleeve(P, M, TREND6, long_short=False),
    "Trend long/short": O.trend_sleeve(P, M, TREND6, long_short=True),
}

# the sleeves on their own (fully funded, no leverage)
rows = []
for n, W in sleeves.items():
    eq = U.run(P, O.net_cash(W), n)
    rows.append({"name": n, **U.ev(eq, CASH, crashes=True)})
SL = pd.DataFrame(rows).set_index("name")
crash_cols = list(U.CRASHES) + ["2022"]
cols = [f"{k}_{w}" for w in ("IS", "OOS", "FULL") for k in ("CAGR", "vol", "sharpe", "maxDD")]
say("Sleeves on their own (1x, no leverage)")
say(SL[cols].round(3).to_string())
say(SL[crash_cols].round(3).to_string())

rows, eqs = [], {}
for base in ("SPY", "QQQ"):
    bW = U.static({base: 1}, MD)
    eq = U.run(P, bW, base)
    eqs[base] = eq
    rows.append({"name": base, "base": base, "sleeve": "none", "s": 0.0, **U.ev(eq, CASH, crashes=True)})
    for (sn, sW), s in itertools.product(sleeves.items(), (0.25, 0.5, 0.75, 1.0)):
        n = f"{base} + {int(s*100)}% {sn}"
        eq = U.run(P, O.stack(bW, sW, s), n)
        eqs[n] = eq
        rows.append({"name": n, "base": base, "sleeve": sn, "s": s, **U.ev(eq, CASH, crashes=True)})
ST = pd.DataFrame(rows).set_index("name")
ST.to_csv(OUT / "14_stacking.csv")
say(f"\nStacking ({len(ST)-2} variants, financed at cash + 1.5%), {time.time()-T0:.0f}s")
for base in ("SPY", "QQQ"):
    b = ST.loc[base]
    sub = ST[(ST.base == base) & (ST.s > 0)]
    say(f"\n {base} alone: IS CAGR {b.CAGR_IS:.1%} vol {b.vol_IS:.1%} maxDD {b.maxDD_IS:.1%} | OOS CAGR {b.CAGR_OOS:.1%} "
        f"vol {b.vol_OOS:.1%} maxDD {b.maxDD_OOS:.1%} | FULL CAGR {b.CAGR_FULL:.1%} Sharpe {b.sharpe_FULL:.2f}")
    for w in ("IS", "OOS"):
        say(f"  {w}: higher CAGR than {base} {np.mean(sub[f'CAGR_{w}'] > b[f'CAGR_{w}']):.0%}, higher Sharpe "
            f"{np.mean(sub[f'sharpe_{w}'] > b[f'sharpe_{w}']):.0%}, smaller maxDD {np.mean(sub[f'maxDD_{w}'] > b[f'maxDD_{w}']):.0%}")
    both = sub[(sub.CAGR_IS > b.CAGR_IS) & (sub.CAGR_OOS > b.CAGR_OOS)]
    say(f"  higher CAGR in both halves: {len(both)} of {len(sub)}; of those also smaller maxDD in both: "
        f"{int(((both.maxDD_IS > b.maxDD_IS) & (both.maxDD_OOS > b.maxDD_OOS)).sum())}")
    piv = sub.pivot_table(index="sleeve", columns="s", values=["CAGR_IS", "CAGR_OOS"])
    say("  CAGR by sleeve and stack size (IS | OOS):")
    say(piv.round(3).to_string())
    piv = sub.pivot_table(index="sleeve", columns="s", values=["maxDD_IS", "maxDD_OOS"])
    say("  maxDD by sleeve and stack size (IS | OOS):")
    say(piv.round(3).to_string())
    say("  crash windows for the 50% stacks:")
    sel = [base] + [f"{base} + 50% {sn}" for sn in sleeves]
    say(ST.loc[sel, crash_cols].round(3).to_string())

# ------------------------------------------------------------------ levered risk parity
say(f"\nLevered risk parity (inverse vol 63d, monthly, financed at cash + 1.5%), {time.time()-T0:.0f}s")
rows = []
for sname, assets in {"QQQ TLT GLD": ["QQQ", "TLT", "GLD"], "QQQ IEF GLD": ["QQQ", "IEF", "GLD"],
                      "SPY TLT GLD": ["SPY", "TLT", "GLD"], "SPY IEF GLD": ["SPY", "IEF", "GLD"]}.items():
    W = O.finish(O.inverse_vol(P, MD, assets, 63))
    for L in (1.0, 1.5, 2.0, 2.5):
        n = f"RP {sname} x{L}"
        eq = U.run(P, O.constant_leverage(W, L), n)
        eqs[n] = eq
        rows.append({"name": n, "set": sname, "L": L, **U.ev(eq, CASH, crashes=True)})
LR = pd.DataFrame(rows).set_index("name")
LR.to_csv(OUT / "14_levered_rp.csv")
say(LR[cols].round(3).to_string())
say(LR[crash_cols].round(3).to_string())
say("average weights of RP QQQ TLT GLD: " + str(O.inverse_vol(P, MD, ["QQQ", "TLT", "GLD"], 63).loc["1993":].mean().round(2).to_dict()))

# ------------------------------------------------------------------ the same ideas with leveraged ETFs (daily reset)
say(f"\nThe same with leveraged ETFs instead of a loan (daily reset, 0.95% fee, cash + 0.8% inside), {time.time()-T0:.0f}s")
rows = []
letf = {"50 QQQx2 / 50 IEF  (= QQQ + 50% IEF)": {"QQQx2": .5, "IEF": .5},
        "50 QQQx2 / 50 TLT  (= QQQ + 50% TLT)": {"QQQx2": .5, "TLT": .5},
        "50 QQQx2 / 25 TLT / 25 GLD  (= QQQ + 50% TLT+GLD)": {"QQQx2": .5, "TLT": .25, "GLD": .25},
        "50 QQQx2 / 25 IEF / 25 GLD  (= QQQ + 50% IEF+GLD)": {"QQQx2": .5, "IEF": .25, "GLD": .25},
        "50 SPYx2 / 25 TLT / 25 GLD  (= SPY + 50% TLT+GLD)": {"SPYx2": .5, "TLT": .25, "GLD": .25},
        "RP of QQQx2 TLTx2 GLDx2  (= RP QQQ TLT GLD x2)": None}
for n, mix in letf.items():
    if mix is None:
        W = O.inverse_vol(P, MD, ["QQQ", "TLT", "GLD"], 63).rename(columns={"QQQ": "QQQx2", "TLT": "TLTx2", "GLD": "GLDx2"})
    else:
        W = U.static(mix, MD)
    eq = U.run(P, W, n)
    eqs[n] = eq
    rows.append({"name": n, **U.ev(eq, CASH, crashes=True)})
LE = pd.DataFrame(rows).set_index("name")
LE.to_csv(OUT / "14_letf_versions.csv")
say(LE[cols].round(3).to_string())
say(LE[crash_cols].round(3).to_string())

(OUT / "14_stacking.txt").write_text("\n".join(lines) + "\n")
pd.DataFrame(eqs).resample("ME").last().to_csv(OUT / "14_equity_monthly.csv")
print(f"total {time.time()-T0:.0f}s")
