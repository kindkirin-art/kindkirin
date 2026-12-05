"""P1 ver1 weight grid: TQQQ switching 30~50, gold 20~40, BTC 10~25, SGOV 0~15 (5%p steps, sum 100) = 56 combos.

Rules fixed at ver1 (all in KRW): TQQQ SMA200 1% band buy 3 / sell 2 with SCHD ladder, gold held (KRX gold
= USD gold x USD/KRW), BTC/KRW SMA30 2% band (KRW cash when out), SGOV, year-end rebalancing.
A) Actual history (rs.fixed, same engine as p1_krw_optimized.py variant D):
   - LONG 1999-01~ (proxy: before the 2017 year-end rebalance the BTC weight goes to TQQQ switching)
   - its 2018~ part
   - 10Y 2016-11~ (BTC from start)
B) Block bootstrap (bootstrap.py data and sleeves, block 182 days, 1,000 paths of 10 years, seed 42):
   every combo is evaluated on the same paths.
Usage: python weight_grid.py [npath]
"""
import itertools
import os
import sys
import numpy as np
import pandas as pd
import portfolio_long as pb
import gold_regime_switch as rs
import compare_three as C
import p1_krw_optimized as P
import bootstrap as B

HERE = os.path.dirname(os.path.abspath(__file__))
NPATH = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
B.BLOCK = 182                                   # bootstrap.py reads argv[1] as its block size
CUR = (40, 30, 20, 10)
COMBOS = [c for c in itertools.product(range(30, 51, 5), range(20, 41, 5), range(10, 26, 5), range(0, 16, 5))
          if sum(c) == 100]
KEYS = ("TQQQ_SW", "GLD", "BTC", "SGOV")


def weights(c):
    t, g, b, s = (x / 100 for x in c)
    post = {k: v for k, v in zip(KEYS, (t, g, b, s)) if v > 0}
    pre = {k: v for k, v in zip(("TQQQ_SW", "GLD", "SGOV"), (t + b, g, s)) if v > 0}
    return pre, post


def actual():
    P.curve(btc=P.btc30)                       # sets rs.SL with the BTC/KRW SMA30 2% sleeve
    rows = []
    for c in COMBOS:
        pre, post = weights(c)
        lg = rs.fixed(pre, post, "1999-01-04", pb.SWITCH)
        tn = rs.fixed(post, post, "2016-11-07", "2016-11-07")
        row = {"T": c[0], "G": c[1], "B": c[2], "S": c[3]}
        for tag, x in (("L", lg), ("L18", lg.loc["2018-01-01":]), ("10", tn)):
            m = C.metrics(x) if tag != "L18" else pb.stats(x)
            row.update({f"{tag}_CAGR": m["CAGR"], f"{tag}_MDD": m["MDD"], f"{tag}_Sharpe": m["Sharpe"],
                        f"{tag}_Calmar": m["Calmar"]})
        rows.append(row)
    return pd.DataFrame(rows)


def path_sleeves(A, start="2000-01-01"):
    g = {c: A[:, i] for i, c in enumerate(B.COLS)}
    lvl = lambda r: np.cumprod(1 + r)
    t, s, gold, fx, bk = lvl(g["TQQQ"]), lvl(g["SCHD"]), lvl(g["GOLD"]), lvl(g["FX"]), lvl(g["BTCK"])
    tq = B.sleeve_tqqq(t, s, g["CASHU"], g["STOCK"]) * fx
    goldk = gold * fx
    btc = B.sleeve_trend(g["BTCK"], bk, B.sma(bk, 30), 0.02, 1, g["CASHK"], 0.0005)
    sgov = lvl(g["CASHU"]) * fx
    days = pd.date_range(start, periods=len(t), freq="D")
    stock = g["STOCK"] > 0
    years = days.year.values
    reb = np.zeros(len(t), bool)
    for y in np.unique(years):
        ii = np.where((years == y) & stock)[0]
        if len(ii):
            reb[ii[-1]] = True
    w0 = int(B.WARM * 365)
    sl = np.column_stack([tq, goldk, btc, sgov])[w0:]
    return sl / sl[0], reb[w0:], stock[w0:]


def grid_curves(sl, reb, W):
    """sl: days x 4 sleeve levels (start 1), W: combos x 4 weights. Returns days x combos equity."""
    out = np.empty((len(sl), len(W)))
    units = W / sl[0]
    cuts = np.concatenate([[0], np.where(reb)[0] + 1, [len(sl)]])
    for a, b in zip(cuts[:-1], cuts[1:]):
        if a >= b:
            continue
        out[a:b] = sl[a:b] @ units.T
        if b < len(sl):
            v = out[b - 1]
            units = v[:, None] * W / sl[b - 1]
    return out


def path_metrics(eq, stock):
    x = eq[stock]
    cagr = x[-1] ** (1 / B.YEARS) - 1
    mdd = (x / np.maximum.accumulate(x, axis=0) - 1).min(axis=0)
    r = x[1:] / x[:-1] - 1
    sharpe = r.mean(axis=0) / r.std(axis=0) * np.sqrt(252)
    return np.stack([cagr, mdd, sharpe])


def bootstrap(npath):
    W = np.array(COMBOS, float) / 100
    n = int((B.YEARS + B.WARM) * 365)
    rng = np.random.default_rng(42)
    res = np.empty((npath, 3, len(W)))
    for p in range(npath):
        sl, reb, stock = path_sleeves(B.sample_path(rng, n))
        res[p] = path_metrics(grid_curves(sl, reb, W), stock)
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 100)
    ci = COMBOS.index(CUR)

    act = actual()
    act.to_csv(os.path.join(HERE, "weight_grid_actual.csv"), index=False, float_format="%.4f")

    res = bootstrap(NPATH)
    cagr, mdd, sh = res[:, 0], res[:, 1], res[:, 2]
    bs = pd.DataFrame({"T": [c[0] for c in COMBOS], "G": [c[1] for c in COMBOS],
                       "B": [c[2] for c in COMBOS], "S": [c[3] for c in COMBOS],
                       "BS_CAGR_med": np.median(cagr, 0), "BS_CAGR_p5": np.percentile(cagr, 5, 0),
                       "BS_MDD_med": np.median(mdd, 0), "BS_MDD_p5": np.percentile(mdd, 5, 0),
                       "BS_Sharpe_med": np.median(sh, 0), "BS_Calmar_med": np.median(cagr / -mdd, 0),
                       "BS_P_MDD_lt_-30": (mdd < -0.30).mean(0), "BS_P_CAGR_lt_10": (cagr < 0.10).mean(0),
                       "BS_Sharpe_beats_cur": (sh > sh[:, [ci]]).mean(0),
                       "BS_CAGR_beats_cur": (cagr > cagr[:, [ci]]).mean(0),
                       "BS_MDD_beats_cur": (mdd > mdd[:, [ci]]).mean(0)})
    bs.to_csv(os.path.join(HERE, "weight_grid_bootstrap.csv"), index=False, float_format="%.4f")

    df = act.merge(bs, on=["T", "G", "B", "S"])
    rank_cols = ["L_Sharpe", "L18_Sharpe", "10_Sharpe", "BS_Sharpe_med", "L_Calmar", "10_Calmar", "BS_Calmar_med"]
    print(f"{len(COMBOS)} combos, bootstrap {NPATH} paths x {B.YEARS}y, block {B.BLOCK}d")
    print("\nCurrent 40/30/20/10 rank (1 = best of 56):")
    for c in rank_cols + ["L_CAGR", "10_CAGR", "BS_CAGR_med", "L_MDD", "10_MDD", "BS_MDD_med"]:
        r = df[c].rank(ascending=False).iloc[ci]
        print(f"  {c:14s} {df[c].iloc[ci]:8.3f}  rank {r:4.0f}  (best {df[c].max():.3f}, worst {df[c].min():.3f})")
    # per-path Sharpe rank of the current combo
    pr = (sh > sh[:, [ci]]).sum(1) + 1
    print(f"\nPer-path Sharpe rank of current: median {np.median(pr):.0f}, 25~75% [{np.percentile(pr,25):.0f}, {np.percentile(pr,75):.0f}]")
    # neighbours: combos one 5%p move away
    nb = [i for i, c in enumerate(COMBOS) if sum(abs(a - b) for a, b in zip(c, CUR)) == 10]
    print("\nNeighbours (move 5%p between two assets):")
    show = ["T", "G", "B", "S", "L_CAGR", "L_MDD", "L_Sharpe", "L18_CAGR", "L18_MDD", "10_CAGR", "10_MDD", "10_Sharpe",
            "BS_CAGR_med", "BS_MDD_med", "BS_Sharpe_med", "BS_P_MDD_lt_-30", "BS_Sharpe_beats_cur"]
    print(df.iloc[[ci] + nb][show].round(3).to_string(index=False))
    print("\nTop 10 by bootstrap median Sharpe:")
    print(df.sort_values("BS_Sharpe_med", ascending=False).head(10)[show].round(3).to_string(index=False))
    print("\nTop 10 by long Sharpe:")
    print(df.sort_values("L_Sharpe", ascending=False).head(10)[show].round(3).to_string(index=False))
    print("\nTop 10 by 10y Sharpe:")
    print(df.sort_values("10_Sharpe", ascending=False).head(10)[show].round(3).to_string(index=False))
    df.to_csv(os.path.join(HERE, "weight_grid.csv"), index=False, float_format="%.4f")
