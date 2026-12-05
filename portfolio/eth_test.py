"""Replace P1's BTC 20% with ETH (Upbit KRW-ETH) and pick a trend filter (KRW).

Data: Upbit KRW-ETH / KRW-BTC daily closes (09:00 KST) from 2017-09-25 (fetch_upbit_eth.py).
Rule as for BTC: MA (SMA/EMA, N calendar days), buy after k closes above MA*(1+b), sell after k closes
below MA*(1-b); KRW cash (short rate) when out; fee 0.05%. Out until the MA exists.
Window 2018-05-01~ (after the SMA200 warm-up); P1 = TQQQ switching 40 / gold held 30 / crypto 20 / SGOV 10.
  python3 eth_test.py          actual-history grid (ETH and BTC with the same rules) -> eth_grid.csv
  python3 eth_test.py boot     block bootstrap on 2017-09~ data (182-day blocks, 1000 x 10y)
"""
import sys
MODE = sys.argv[1] if len(sys.argv) > 1 else "actual"
sys.argv = sys.argv[:1]
import os
import numpy as np
import pandas as pd
import gold_krw as K
import gold_regime_switch as rs
import portfolio_long as pb

HERE = os.path.dirname(os.path.abspath(__file__))
FEE, START = 0.0005, "2018-05-01"
rd = lambda f: pd.read_csv(os.path.join(HERE, f), index_col=0, parse_dates=True)["close"]
ETH, BTC = rd("upbit_krw_eth.csv"), rd("upbit_krw_btc_now.csv")
ETH, BTC = ETH[ETH.index < pb.END], BTC[BTC.index < pb.END]
CASH = (K.rate_m / 100 / 365).reindex(ETH.index.union(K.rate_m.index)).ffill().reindex(ETH.index).fillna(0)


def held(px, kind, n, band, k):
    ma = px.rolling(n).mean() if kind == "sma" else px.ewm(span=n, adjust=False, min_periods=n).mean()
    pos, up, dn, out = 0, 0, 0, []
    for p, m in zip(px.values, ma.values):
        if m == m:
            up = up + 1 if p > m * (1 + band) else 0
            dn = dn + 1 if p < m * (1 - band) else 0
            if pos == 0 and up >= k:
                pos = 1
            elif pos == 1 and dn >= k:
                pos = 0
        out.append(pos)
    return pd.Series(out, index=px.index)


def sleeve(px, rule):
    r = px.pct_change().fillna(0)
    h = pd.Series(1, index=px.index) if rule == "hold" else held(px, *rule)
    prev = h.shift().fillna(h.iloc[0])
    cash = CASH.reindex(px.index).fillna(0)
    return (1 + r * prev + (1 - prev) * cash - (h != prev) * FEE).cumprod(), h


def cm(s, a, b=None):
    s = s.loc[a:b]
    s = s / s.iloc[0]
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    return s.iloc[-1] ** (1 / yrs) - 1, (s / s.cummax() - 1).min()


def p1(eqs, w=None):
    """eqs: {'BTC': crypto sleeve} or {'BTC': .., 'ETH': ..} with weights w (dict)."""
    sl = K.SLK.copy()
    for c, e in eqs.items():
        e = e.reindex(sl.index).ffill().fillna(1.0)
        sl[c] = e / e.iloc[0]
    rs.SL = sl
    ww = w or K.P1[1]
    x = rs.fixed(ww, ww, START, START)
    return x


def name(r):
    return "hold" if r == "hold" else f"{r[0]}{r[1]} {r[2]:.0%} k{r[3]}"


GRID = [("sma", n, b, k) for n in (10, 20, 30, 50, 60, 90, 120, 150, 200) for b in (0, .01, .02, .03, .05) for k in (1, 2, 3)]
GRID += [("ema", n, b, k) for n in (20, 50, 100, 150, 200) for b in (0, .01, .02, .03, .05) for k in (1, 2, 3)]


def evaluate(px, rule):
    eq, h = sleeve(px, rule)
    a, e1, e2 = cm(eq, START), cm(eq, START, "2020-12-31"), cm(eq, "2021-01-01")
    x = p1({"BTC": eq})
    s, s21 = pb.stats(x), pb.stats(x.loc["2021-01-01":])
    return {"trades/yr": h.loc[START:].diff().abs().sum() / 2 / ((h.index[-1] - pd.Timestamp(START)).days / 365.25),
            "in%": h.loc[START:].mean(), "CAGR": a[0], "MDD": a[1], "18-20": e1[0], "21~": e2[0], "21~ MDD": e2[1],
            "P1 CAGR": s["CAGR"], "P1 MDD": s["MDD"], "P1 Sh": s["Sharpe"], "P1 21~": s21["CAGR"], "P1 21~ MDD": s21["MDD"]}


def plateau(df, col):
    """Mean of col over the rule and its neighbours (adjacent N, band, k within the same MA kind)."""
    out = {}
    for r in GRID:
        ns = sorted({g[1] for g in GRID if g[0] == r[0]})
        bs, ks = [0, .01, .02, .03, .05], [1, 2, 3]
        i, j, l = ns.index(r[1]), bs.index(r[2]), ks.index(r[3])
        nb = [(r[0], n, b, k) for n in ns[max(0, i - 1):i + 2] for b in bs[max(0, j - 1):j + 2] for k in ks[max(0, l - 1):l + 2]]
        out[name(r)] = df.loc[[name(x) for x in nb], col].mean()
    return pd.Series(out)


FMT = None


def show(df, cols=None):
    df = df[cols] if cols else df
    fmt = {c: "{:.1%}".format for c in df.columns}
    for c in df.columns:
        if "Sh" in c or c == "trades/yr":
            fmt[c] = "{:.2f}".format
    print(df.to_string(formatters=fmt))


if __name__ == "__main__" and MODE == "actual":
    pd.set_option("display.width", 260)
    for lab, px in [("ETH", ETH), ("BTC", BTC)]:
        a, b, c = cm(px, START), cm(px, START, "2020-12-31"), cm(px, "2021-01-01")
        print(f"{lab}/KRW buy&hold {START}~: {a[0]:.1%} / {a[1]:.1%} | 18-20 {b[0]:.1%} / {b[1]:.1%} | 21~ {c[0]:.1%} / {c[1]:.1%}")
    res = {}
    for lab, px in [("ETH", ETH), ("BTC", BTC)]:
        rows = {name(r): evaluate(px, r) for r in ["hold"] + GRID}
        df = pd.DataFrame(rows).T
        pl = plateau(df, "P1 Sh")
        df["P1 Sh nbhd"] = pl.reindex(df.index)
        res[lab] = df
    both = pd.concat({k: v for k, v in res.items()}, axis=1)
    both.to_csv(os.path.join(HERE, "eth_grid.csv"), float_format="%.4f")
    e, b = res["ETH"], res["BTC"]
    cols = ["trades/yr", "in%", "CAGR", "MDD", "18-20", "21~", "21~ MDD", "P1 CAGR", "P1 MDD", "P1 Sh", "P1 Sh nbhd", "P1 21~"]
    print(f"\n== ETH: top 25 by neighbourhood P1 Sharpe (window {START}~)")
    show(e.sort_values("P1 Sh nbhd", ascending=False).head(25), cols)
    print("\n== ETH: top 15 by raw P1 Sharpe")
    show(e.sort_values("P1 Sh", ascending=False).head(15), cols)
    keys = ["hold", "sma20 2% k1", "sma30 2% k1", "sma50 2% k1", "sma60 2% k1", "sma90 2% k1", "sma120 1% k1", "sma200 1% k1",
            "ema50 2% k1", "ema100 2% k1"]
    print("\n== Reference rules: ETH")
    show(e.loc[keys], cols)
    print("\n== Same rules: BTC (current P1 uses sma30 2% k1)")
    show(b.loc[keys], cols)
    print("\n== ETH by MA length (best band/k per N by neighbourhood Sharpe)")
    e2 = e.drop("hold").copy()
    e2["N"] = [i.split()[0] for i in e2.index]
    show(e2.loc[e2.groupby("N")["P1 Sh nbhd"].idxmax()].sort_values("P1 Sh nbhd", ascending=False), cols)
    # mixes and yearly
    best_e = ("sma", 50, .02, 1)
    eqb, _ = sleeve(BTC, ("sma", 30, .02, 1))
    curves = {"P1 BTC sma30 2%": p1({"BTC": eqb})}
    for r in [("sma", 30, .02, 1), ("sma", 50, .02, 1), ("sma", 90, .02, 1), ("ema", 50, .02, 1)]:
        curves[f"P1 ETH {name(r)}"] = p1({"BTC": sleeve(ETH, r)[0]})
    w = dict(K.P1[1]); w["BTC"] = .10; w["ETH"] = .10
    curves["P1 BTC10 + ETH10 (sma30/sma50)"] = p1({"BTC": eqb, "ETH": sleeve(ETH, best_e)[0]}, w)
    curves["P1 BTC10 + ETH10 (both sma30)"] = p1({"BTC": eqb, "ETH": sleeve(ETH, ("sma", 30, .02, 1))[0]}, w)
    curves["P1 ETH sma20 2% k1"] = p1({"BTC": sleeve(ETH, ("sma", 20, .02, 1))[0]})
    c = pd.DataFrame(curves)
    print("\n== P1 variants (KRW)")
    for k in c:
        s, s21, s23 = pb.stats(c[k]), pb.stats(c[k].loc["2021-01-01":]), pb.stats(c[k].loc["2023-01-01":])
        print(f"  {k:34s} {START[:7]}~ {s['CAGR']:6.1%} / {s['MDD']:6.1%} Sh {s['Sharpe']:.2f} | 21~ {s21['CAGR']:6.1%} / {s21['MDD']:6.1%} | 23~ {s23['CAGR']:6.1%} / {s23['MDD']:6.1%}")
    x = c.loc[c.index.isin(pb.stock)]
    y = pd.concat([x.iloc[:1], x.resample("YE").last()]).pct_change().dropna()
    y.index = y.index.year
    print((y * 100).round(1).T.to_string())
    m = pd.concat([ETH, BTC], axis=1, keys=["ETH", "BTC"]).loc[START:].resample("ME").last().pct_change().dropna()
    print(f"\nmonthly corr ETH/BTC (KRW) {m.corr().iloc[0, 1]:.2f}; ETH/BTC ratio {START}~: {(ETH / BTC).loc[START:].iloc[[0, -1]].round(4).tolist()}")


if __name__ == "__main__" and MODE == "boot":
    import bootstrap as S
    R = S.R.copy()
    R["ETHK"] = ETH.reindex(S.cal).ffill().pct_change().fillna(0.0).values
    R["BTCK"] = BTC.reindex(S.cal).ffill().pct_change().fillna(0.0).values
    keep = S.cal >= "2017-09-26"
    cols = list(R.columns)
    S.RA, S.WD = R.values[keep], S.cal.weekday.values[keep]
    n, w0 = int((S.YEARS + S.WARM) * 365), int(S.WARM * 365)
    days = pd.date_range("2000-01-01", periods=n, freq="D")
    years = days.year.values
    RULES = {"BTC sma30 2%": ("BTCK", 30, .02), "ETH sma10 2%": ("ETHK", 10, .02), "ETH sma20 2%": ("ETHK", 20, .02),
             "ETH sma30 2%": ("ETHK", 30, .02), "ETH sma50 2%": ("ETHK", 50, .02), "ETH sma90 2%": ("ETHK", 90, .02),
             "ETH sma120 1%": ("ETHK", 120, .01), "ETH hold": ("ETHK", 0, 0)}

    def ports(A):
        g = {c: A[:, i] for i, c in enumerate(cols)}
        lvl = lambda r: np.cumprod(1 + r)
        t, s, gold, fx = lvl(g["TQQQ"]), lvl(g["SCHD"]), lvl(g["GOLD"]), lvl(g["FX"])
        tq = S.sleeve_tqqq(t, s, g["CASHU"], g["STOCK"]) * fx
        sgov, goldk = lvl(g["CASHU"]) * fx, gold * fx
        cr = {}
        for k, (c, nn, b) in RULES.items():
            p = lvl(g[c])
            cr[k] = p if nn == 0 else S.sleeve_trend(g[c], p, S.sma(p, nn), b, 1, g["CASHK"], FEE)
        stock = g["STOCK"] > 0
        reb = np.zeros(n, bool)
        for yy in np.unique(years):
            ii = np.where((years == yy) & stock)[0]
            if len(ii):
                reb[ii[-1]] = True

        def port(sleeves, w):
            sl = np.column_stack(sleeves)[w0:]
            sl = sl / sl[0]
            units = np.array(w) / sl[0]
            out = np.empty(len(sl))
            rb = reb[w0:]
            for i in range(len(sl)):
                v = units @ sl[i]
                out[i] = v
                if rb[i]:
                    units = v * np.array(w) / sl[i]
            return out, stock[w0:]
        o = {k: port([tq, goldk, cr[k], sgov], [.4, .3, .2, .1]) for k in RULES}
        o["BTC10+ETH10 (both sma30 2%)"] = port([tq, goldk, cr["BTC sma30 2%"], cr["ETH sma30 2%"], sgov], [.4, .3, .1, .1, .1])
        o["crypto alone: ETH sma30 2%"] = (cr["ETH sma30 2%"][w0:] / cr["ETH sma30 2%"][w0], stock[w0:])
        o["crypto alone: BTC sma30 2%"] = (cr["BTC sma30 2%"][w0:] / cr["BTC sma30 2%"][w0], stock[w0:])
        return o

    rng = np.random.default_rng(42)
    res = {}
    for _ in range(S.NPATH):
        for k, v in ports(S.sample_path(rng, n)).items():
            res.setdefault(k, []).append(S.metrics(*v))
    res = {k: np.array(v) for k, v in res.items()}
    base = res["BTC sma30 2%"]
    print(f"2017-09~ block bootstrap (blocks {S.BLOCK}d), {S.NPATH} x {S.YEARS}y, KRW (vs P1 with BTC sma30 2%)")
    print(f"{'':30s} CAGR med    5%   MDD med     5%  P(MDD<-30) Sharpe | CAGR>  MDD>  Sh>  dCAGR med")
    for k, v in res.items():
        c, d, s = v[:, 0], v[:, 1], v[:, 2]
        cmp = "" if k.startswith("crypto") else f"| {np.mean(c > base[:, 0]):4.0%} {np.mean(d > base[:, 1]):4.0%} {np.mean(s > base[:, 2]):4.0%}  {np.median(c - base[:, 0]):+.2%}"
        print(f"{k:30s} {np.median(c):7.1%} {np.percentile(c, 5):6.1%} {np.median(d):8.1%} {np.percentile(d, 5):6.1%} {np.mean(d < -.3):8.0%} {np.median(s):8.2f} {cmp}")
