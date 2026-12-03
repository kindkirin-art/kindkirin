"""Compare two BTC-free portfolios (KRW), both with fixed weights for the whole period:
  A = TQQQ switching 50 / gold 40 / SGOV 10
  B = TQQQ switching 40 / gold 30 / PDBC 20 (monthly SMA10 5% band, SGOV when out) / SGOV 10
Current P1 (BTC 20 from 2018) shown for reference.
  python3 tg_vs_pdbc_test.py          actual history
  python3 tg_vs_pdbc_test.py long     block bootstrap 1999~
  python3 tg_vs_pdbc_test.py recent   block bootstrap 2014-09~ (also shows current P1 with BTC)
"""
import sys

MODE = sys.argv[1] if len(sys.argv) > 1 else "actual"
sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
import gold_to_dbc_test as G

A_, D, pb, K, rs, C = G.A, G.D, G.pb, G.K, G.rs, G.C
stock = pb.stock
WA = {"TQQQ_SW": .5, "GLD": .4, "SGOV": .1}
WB = {"TQQQ_SW": .4, "GLD": .3, "DF": .2, "SGOV": .1}
WH = {"TQQQ_SW": .4, "GLD": .3, "DH": .2, "SGOV": .1}


def actual():
    sl = D.base_sleeves()
    D.add(sl, "DF", D.sleeve_usd(G.held(("sma", 10, 0.05, 1))))
    D.add(sl, "DH", D.sleeve_usd())
    P = {"A TQQQ50/gold40/SGOV10": (WA, WA), "B TQQQ40/gold30/PDBC20f/SGOV10": (WB, WB),
         "B' PDBC unfiltered": (WH, WH), "ref: current P1 (BTC)": K.P1}
    rows, curves = {}, {}
    for k, w in P.items():
        rows[k] = G.evaluate(sl, w)
        rs.SL = sl
        curves[k] = rs.fixed(*w)
        rows[k]["Vol"] = C.metrics(curves[k])["Vol"]
        rows[k]["Calmar"] = C.metrics(curves[k])["Calmar"]
        rows[k]["Longest DD d"] = C.metrics(curves[k])["Longest DD (days)"]
    df = pd.DataFrame(rows).T
    df.to_csv("tg_vs_pdbc.csv", float_format="%.4f")
    fm = {c: ("{:.2f}".format if c in ("Sh", "06~ Sh", "18~ Sh", "10y Sh", "Calmar") else "{:.0f}".format if c == "Longest DD d" else "{:.1%}".format) for c in df.columns}
    print(df.to_string(formatters=fm))
    c2 = pd.DataFrame(curves)
    c2 = c2.loc[c2.index.isin(stock)]
    y = pd.concat([c2.iloc[:1], c2.resample("YE").last()]).pct_change().dropna()
    y.index = y.index.year
    y.columns = ["A", "B", "B'", "P1"]
    print("\nYearly % (KRW)")
    print((y * 100).round(1).T.to_string())
    print(f"B beats A in {(y.B > y.A).sum()} of {len(y)} years; mean diff {(y.B - y.A).mean():+.1%}; "
          f"A's 5 worst years: {', '.join(f'{i} A {y.A[i]:+.1%} / B {y.B[i]:+.1%}' for i in y.A.nsmallest(5).index)}")
    dd = c2 / c2.cummax() - 1
    for c in c2.columns[:2]:
        t = dd[c].idxmin()
        print(f"MDD {c}: {dd[c].min():.1%} {c2[c][:t].idxmax().date()} -> {t.date()}")
    for a, b in [("1999-01-04", "2002-12-31"), ("2003-01-01", "2007-12-31"), ("2008-01-01", "2009-12-31"), ("2010-01-01", "2015-12-31"),
                 ("2016-01-01", "2020-12-31"), ("2021-01-01", None)]:
        s = {c: pb.stats(c2[c].loc[a:b]) for c in c2.columns[:2]}
        print(f"  {a[:4]}~{(b or 'now')[:4]}: " + " | ".join(f"{c.split()[0]} {s[c]['CAGR']:.1%} / {s[c]['MDD']:.1%}" for c in s))
    r = c2.pct_change().dropna()
    print("daily return corr A vs B:", round(r.iloc[:, 0].corr(r.iloc[:, 1]), 3), "| rolling 3y CAGR diff B-A min/median/max:",
          tuple(np.round(((c2.iloc[:, 1] / c2.iloc[:, 1].shift(756)) ** (1 / 3) - (c2.iloc[:, 0] / c2.iloc[:, 0].shift(756)) ** (1 / 3)).dropna().quantile([0, .5, 1]).values, 3)))


def boot(recent):
    if recent:
        import bootstrap as S
        R = S.R.copy()
        R["DBC"] = (1 + D.dbc_r).cumprod().reindex(S.cal.union(stock)).ffill().reindex(S.cal).pct_change().fillna(0.0).values
        cols_ = list(R.columns)
        S.RA = R.values
        n, w0 = int((S.YEARS + S.WARM) * 365), int(S.WARM * 365)
        days = pd.date_range("2000-01-01", periods=n, freq="D")
        npath, years, metrics = S.NPATH, S.YEARS, S.metrics
    else:
        import bootstrap_long as B
        R = B.R.copy()
        R["DBC"] = D.dbc_r.reindex(B.days).fillna(0).values
        cols_, RA = list(R.columns), R.values
        n, w0 = int((B.YEARS + B.WARM) * B.TD), int(B.WARM * B.TD)
        days = pd.bdate_range("2000-01-03", periods=n)
        npath, years = B.NPATH, B.YEARS
    from bootstrap import sleeve_tqqq, sleeve_trend, sma
    months, yrs = (days.year * 12 + days.month).values, days.year.values
    wmap = {"A TQQQ50/gold40/SGOV10": {"TQ": .5, "GLD": .4, "SGOV": .1},
            "B TQQQ40/gold30/PDBC20f": {"TQ": .4, "GLD": .3, "sma10m 5% k1": .2, "SGOV": .1},
            "B' PDBC unfiltered": {"TQ": .4, "GLD": .3, "hold": .2, "SGOV": .1},
            "B'' PDBC 250d 2%": {"TQ": .4, "GLD": .3, "250d 2% k1": .2, "SGOV": .1}}
    if recent:
        wmap["ref: current P1 (BTC)"] = {"TQ": .4, "GLD": .3, "BTC": .2, "SGOV": .1}
    rng = np.random.default_rng(42 if recent else 7)
    res = {k: [] for k in wmap}
    for _ in range(npath):
        if recent:
            P = S.sample_path(rng, n)
        else:
            idx = []
            while len(idx) < n:
                a = rng.integers(0, len(RA) - B.BLOCK)
                idx.extend(range(a, a + B.BLOCK))
            P = RA[np.array(idx[:n])]
        g = {c: P[:, i] for i, c in enumerate(cols_)}
        lvl = lambda r: np.cumprod(1 + r)
        fx = lvl(g["FX"])
        st = g["STOCK"] > 0 if recent else np.ones(n, bool)
        cols = {"TQ": sleeve_tqqq(lvl(g["TQQQ"]), lvl(g["SCHD"]), g["CASHU"], st.astype(float)) * fx, "GLD": lvl(g["GOLD"]) * fx,
                "SGOV": lvl(g["CASHU"]) * fx}
        if recent:
            bk = lvl(g["BTCK"])
            cols["BTC"] = sleeve_trend(g["BTCK"], bk, sma(bk, 30), 0.02, 1, g["CASHK"], 0.0005)
        cols.update({k: v * fx for k, v in G.dbc_sleeves(g["DBC"], g["CASHU"], st, months).items()})
        if recent:
            reb = np.zeros(n, bool)
            for y in np.unique(yrs):
                j = np.where((yrs == y) & st)[0]
                if len(j):
                    reb[j[-1]] = True
        else:
            reb = np.r_[yrs[1:] != yrs[:-1], False]
        out = A_.combine(cols, wmap, reb, w0)
        for k in res:
            res[k].append(S.metrics(out[k], st[w0:]) if recent else B.metrics(out[k], years))
    A_.report({k: np.array(v) for k, v in res.items()}, "A TQQQ50/gold40/SGOV10",
              f"{'2014-09~' if recent else '1999~'} block bootstrap, {npath} paths x {years}y, KRW (vs A)")


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    {"actual": actual, "long": lambda: boot(False), "recent": lambda: boot(True)}[MODE]()
