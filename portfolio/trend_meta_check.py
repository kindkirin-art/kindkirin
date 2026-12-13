"""P1 ver2 yearly trend review (run once, at the year-end rebalance). Prints, for each asset,
the two review lines of the 'trend gone' rule and whether either is crossed, now and one year ago.

  ① whipsaw streak: consecutive sell->rebuy round trips that rebought higher (cash interest and fees counted)
  ② trailing net effect of the filter: strategy / comparison - 1 over N years
     TQQQ: 5y, TQQQ switching (no SCHD profit-taking) vs QQQ hold
     gold: 10y, KRW gold filter vs KRW gold hold;  PDBC: 10y, DBC filter vs DBC hold;  ETH: 2y, filter vs hold
Alarm = either line crossed. First alarm: record only. Same asset two years in a row: move half of its
target weight to its waiting asset. Thresholds sit just outside the worst values in the full history
(trend_meta_tripwires.py).  python3 trend_meta_check.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import trend_meta as T

RULES = {  # asset: (label, streak limit, years, net-effect limit, comparison)
    "TQQQ": ("TQQQ", 20, 5, -0.50, "QQQ 보유"),
    "GOLD_KRW": ("금(원화)", 3, 10, -0.30, "원화 금 보유"),
    "DBC": ("PDBC(DBC)", 3, 10, -0.25, "DBC 보유"),
    "ETH": ("이더리움", 7, 2, -0.50, "ETH 보유"),
}


def streak(ep):
    run, cost = 0, 1.0
    for e in ep.edge.values:
        if e < 0:
            run, cost = run + 1, cost * (1 + e)
        else:
            run, cost = 0, 1.0
    return run, cost - 1


def at(s, d):
    s = s.loc[:d]
    return s.iloc[-1] if len(s) else np.nan


def check(name, asof):
    label, smax, n, lim, comp = RULES[name]
    b = T.build(name)
    s, bh = T.to_ts(b["strat"]), T.to_ts(b["bh"])
    if name == "TQQQ":
        q = T.raw["QQQ"].dropna()
        bh = q.reindex(s.index.union(q.index)).ffill().reindex(s.index)
    s, bh = s.loc[:asof], bh.loc[:asof]
    start = s.index[-1] - pd.DateOffset(years=n)
    net = (s.iloc[-1] / at(s, start)) / (bh.iloc[-1] / at(bh, start)) - 1
    ep = T.episodes(T.to_ts(b["px"]).loc[:asof], T.to_ts(b["h"]).loc[:asof], T.to_ts(b["cr"]).loc[:asof])
    done = ep.dropna(subset=["edge"])
    run, cost = streak(done)
    pos = int(T.to_ts(b["h"]).loc[:asof].iloc[-1])
    alarm = run >= smax or net <= lim
    return dict(자산=label, 기준일=s.index[-1].date(), 상태="보유" if pos else "매도 대기",
                연속휩쏘=f"{run}회 ({cost:+.0%})", 휩쏘기준=f"{smax}회", 순효과=f"{net:+.0%}",
                순효과기준=f"{n}년 {comp} 대비 {lim:.0%} 이하", 경보="경보" if alarm else "-"), alarm


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.unicode.east_asian_width", True)
    today = pd.Timestamp.today().normalize()
    for lab, d in [("지금", today), ("1년 전", today - pd.DateOffset(years=1))]:
        rows = [check(k, d)[0] for k in RULES]
        print(f"\n[{lab}]")
        print(pd.DataFrame(rows).to_string(index=False))
