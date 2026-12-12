"""What each rule holds now (latest month end signal, real ETF data only), and
the finalists seen in euros (EUR based investor, unhedged)."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from etf.lab import Lab  # noqa: E402
from etf import strategies as S, daily, data, backtest, fast  # noqa: E402

B8 = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "VNQ"]
HAA_OFF = ("SPY", "IWM", "VEA", "VWO", "VNQ", "DBC", "IEF", "TLT")
lab = Lab(B8 + ["IEF", "SCZ", "VEA", "VWO", "DBC", "TIP", "AGG", "LQD", "SHY"], extended=False)
M, P = lab.M, lab.P
last = P.index[-1]
complete = M.index[M.index < pd.Timestamp(last.year, last.month, 1)][-1]


def rules_at(Mx):
    return {
        "QQQ 10m trend, else IEF": S.trend_filter(Mx, "QQQ", "IEF", "sma10"),
        "HAA balanced": S.haa(Mx, HAA_OFF, "TIP", ("CASH", "IEF"), 4),
        "Accelerating dual momentum": S.dual_momentum(Mx, ["SPY", "SCZ"], "TLT", "136", "zero"),
        "GEM dual momentum": S.dual_momentum(Mx, ["SPY", "EFA"], "AGG", "12", "CASH"),
        "Basket8 top1 12m": S.rotation(Mx, B8, 1, "12", "zero", ["IEF", "CASH"]),
    }


lines = [f"Data through {last.date()}.", ""]
for label, Mx in [(f"Official signal, close of {complete.date()} (held through this month)", M.loc[:complete]),
                  (f"If the month ended at the close of {last.date()}", M)]:
    lines.append(label)
    for n, W in rules_at(Mx).items():
        w = W.iloc[-1]
        w = w[w > 1e-9]
        lines.append(f"  {n:28s} " + ", ".join(f"{k} {v:.0%}" for k, v in w.items()))
    lines.append("")
q = P["QQQ"]
lines.append(f"QQQ vs its 10 month SMA at {complete.date()}: {M['QQQ'].loc[:complete].iloc[-1] / M['QQQ'].loc[:complete].rolling(10).mean().iloc[-1] - 1:+.1%}")
lines.append(f"QQQ vs its 200 day SMA at {last.date()}: {q.iloc[-1] / q.rolling(200).mean().iloc[-1] - 1:+.1%}")
sc = S.score(M[["SPY", "SCZ", "TLT"]].loc[:complete], "136").iloc[-1]
lines.append(f"ADM scores at {complete.date()} (1+3+6 month returns): " + ", ".join(f"{k} {v:+.1%}" for k, v in sc.items()))
cols = list(dict.fromkeys(list(HAA_OFF) + ["TIP", "CASH"]))
haa_sc = S.score(M[cols].loc[:complete], "13612u").iloc[-1].sort_values(ascending=False)
lines.append(f"HAA momentum at {complete.date()} (13612U): " + ", ".join(f"{k} {v:+.1%}" for k, v in haa_sc.items()))
for t in ["SPY", "QQQ"]:
    p = P[t]
    lines.append(f"{t}: {p.loc[:complete].iloc[-1] / p.loc[:f'{last.year - 1}-12-31'].iloc[-1] - 1:+.1%} year to {complete.date()}, "
                 f"{p.iloc[-1] / p.loc[:f'{last.year - 1}-12-31'].iloc[-1] - 1:+.1%} year to {last.date()}, "
                 f"{p.iloc[-1] / p.cummax().iloc[-1] - 1:+.1%} from its high")
txt = "\n".join(lines)
print(txt)
Path("results/11_current_signals.txt").write_text(txt + "\n")


def holding(W):
    w = W.iloc[-1]
    return ", ".join(f"{k} {v:.0%}" for k, v in w[w > 1e-9].items())


off, live = rules_at(M.loc[:complete]), rules_at(M)
ctx = {
    "complete": str(complete.date()), "last": str(last.date()),
    "rows": [[n, holding(off[n]), holding(live[n])] for n in off],
    "qqq_sma10": float(M["QQQ"].loc[:complete].iloc[-1] / M["QQQ"].loc[:complete].rolling(10).mean().iloc[-1] - 1),
    "qqq_sma200": float(q.iloc[-1] / q.rolling(200).mean().iloc[-1] - 1),
    "adm": {k: float(v) for k, v in sc.items()},
    "haa": {k: float(v) for k, v in haa_sc.items()},
    "ytd": {t: [float(P[t].loc[:complete].iloc[-1] / P[t].loc[:f"{last.year - 1}-12-31"].iloc[-1] - 1),
                float(P[t].iloc[-1] / P[t].loc[:f"{last.year - 1}-12-31"].iloc[-1] - 1),
                float(P[t].iloc[-1] / P[t].cummax().iloc[-1] - 1)] for t in ["SPY", "QQQ"]},
}
import json  # noqa: E402
Path("results/11_current_signals.json").write_text(json.dumps(ctx, indent=1))

# EUR view of finalists on extended data
lab2 = Lab(["SPY", "QQQ", "IEF", "TLT", "IWM", "VEA", "VWO", "VNQ", "DBC", "TIP"], extended=True)
M2, P2 = lab2.M, lab2.P
haa = S.haa(M2, HAA_OFF, "TIP", ("CASH", "IEF"), 4)
fin = {"SPY buy and hold": S.buy_hold(M2, {"SPY": 1}), "QQQ buy and hold": S.buy_hold(M2, {"QQQ": 1}),
       "QQQ 10m trend, else IEF": S.trend_filter(M2, "QQQ", "IEF", "sma10"),
       "50 QQQ + 50 HAA": S.blend(S.buy_hold(M2, {"QQQ": 1}), haa)}
fx = data.eod("EURUSD.FOREX")["close"].reindex(P2.index).ffill()
rows = []
for n, W in fin.items():
    r = backtest.run(P2, W, n, start="2001-08-01")
    usd = r.equity
    eur = usd / fx.reindex(usd.index)
    for cur, eq in [("USD", usd), ("EUR", eur)]:
        st = fast.quick_stats(eq.dropna())
        rows.append({"rule": n, "currency": cur, "CAGR": st["CAGR"], "maxDD": st["maxDD"], "vol": st["vol"]})
eurt = pd.DataFrame(rows).pivot(index="rule", columns="currency")
print("\n2001-2026 in USD vs in EUR (unhedged):")
print((eurt * 100).round(1).to_string())
eurt.to_csv("results/11_eur_view.csv")
