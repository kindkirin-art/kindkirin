"""Replace the 20% BTC of P1 with PDBC under a trend filter (KRW). Filter grid and helpers from gold_to_dbc_test.py.

PDBC variant: TQQQ switching 40 / gold 30 / PDBC 20 / SGOV 10 for the whole period (DBC/GSCI proxy before 2006).
Bases: current P1 (BTC 20 from 2018, its weight in TQQQ before) and "no BTC" (TQQQ 60 / gold 30 / SGOV 10 throughout).
  python3 btc_to_dbc_test.py          filter grid on actual history
  python3 btc_to_dbc_test.py long     block bootstrap 1999~ (no BTC data: base = TQQQ 60 / gold 30 / SGOV 10)
  python3 btc_to_dbc_test.py btc      block bootstrap 2014-09~ (base = current P1 with BTC)
"""
import sys

MODE = sys.argv[1] if len(sys.argv) > 1 else "actual"
sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
import gold_to_dbc_test as G

A, D, pb, K, rs = G.A, G.D, G.pb, G.K, G.rs
stock = pb.stock
NOBTC = (K.P1[0], K.P1[0])
PD = lambda key="DF", w=0.20: ({"TQQQ_SW": .6 - w, "GLD": .3, key: w, "SGOV": .1},) * 2


def actual():
    sl = D.base_sleeves()
    rows = {"current P1 (BTC 20 from 2018)": G.evaluate(sl, K.P1), "no BTC (TQQQ 60 / gold 30 / SGOV 10)": G.evaluate(sl, NOBTC)}
    for r in G.RULES:
        D.add(sl, "DF", D.sleeve_usd(G.held(r)))
        rows[f"PDBC 20 {G.name(r)}"] = G.evaluate(sl, PD())
    df = pd.DataFrame(rows).T
    df.to_csv("btc_to_dbc_grid.csv", float_format="%.4f")
    fm = {c: ("{:.2f}".format if "Sh" in c else "{:.1%}".format) for c in df.columns}
    nb, cur = df.iloc[1], df.iloc[0]
    d = df.iloc[2:]
    print(f"P1 (KRW): bases, then top 20 of {len(d)} PDBC rules by 06~ Sharpe (real DBC period)")
    print(pd.concat([df.iloc[:2], d.sort_values("06~ Sh", ascending=False).head(20)]).to_string(formatters=fm))
    print("\nWorst 5:")
    print(d.sort_values("06~ Sh").head(5).to_string(formatters=fm))
    print(f"\nPDBC rules beating 'no BTC' on 99~ CAGR {(d.CAGR > nb.CAGR).sum()}, 99~ Sharpe {(d.Sh > nb.Sh).sum()}, 99~ MDD {(d.MDD > nb.MDD).sum()}, "
          f"06~ Sharpe {(d['06~ Sh'] > nb['06~ Sh']).sum()} | beating current P1 on 18~ CAGR {(d['18~'] > cur['18~']).sum()}, "
          f"10y CAGR {(d['10y'] > cur['10y']).sum()}, 10y MDD {(d['10y MDD'] > cur['10y MDD']).sum()} (of {len(d)})")
    # mixes with the chosen filter
    for r in [("sma", 10, 0.05, 1), ("d", 250, 0.02, 1)]:
        D.add(sl, "DF", D.sleeve_usd(G.held(r)))
        for lab, w in [("BTC 10 + PDBC 10", ({"TQQQ_SW": .6, "GLD": .3, "SGOV": .1}, {"TQQQ_SW": .4, "GLD": .3, "BTC": .1, "DF": .1, "SGOV": .1})),
                       ("PDBC 10 (BTC weight half to TQQQ)", PD(w=0.10))]:
            e = G.evaluate(sl, w)
            print(f"  {lab} [{G.name(r)}]: 99~ {e['CAGR']:.1%}/{e['MDD']:.1%} Sh {e['Sh']:.2f} | 06~ {e['06~']:.1%} Sh {e['06~ Sh']:.2f} | "
                  f"18~ {e['18~']:.1%}/{e['18~ MDD']:.1%} | 10y {e['10y']:.1%}/{e['10y MDD']:.1%} Sh {e['10y Sh']:.2f}")


def boot_long():
    import bootstrap_long as B
    from bootstrap import sleeve_tqqq
    R = B.R.copy()
    R["DBC"] = D.dbc_r.reindex(B.days).fillna(0).values
    cols_, RA = list(R.columns), R.values
    wmap = {"no BTC (base)": {"TQ": .6, "GLD": .3, "SGOV": .1}, **{f"PDBC 20 {G.name(r)}": {"TQ": .4, "GLD": .3, G.name(r): .2, "SGOV": .1} for r in G.SEL}}
    n = int((B.YEARS + B.WARM) * B.TD)
    dts = pd.bdate_range("2000-01-03", periods=n)
    months, yrs = (dts.year * 12 + dts.month).values, dts.year.values
    reb = np.r_[yrs[1:] != yrs[:-1], False]
    rng = np.random.default_rng(7)
    res = {k: [] for k in wmap}
    for _ in range(B.NPATH):
        idx = []
        while len(idx) < n:
            a = rng.integers(0, len(RA) - B.BLOCK)
            idx.extend(range(a, a + B.BLOCK))
        P = RA[np.array(idx[:n])]
        g = {c: P[:, i] for i, c in enumerate(cols_)}
        lvl = lambda r: np.cumprod(1 + r)
        fx = lvl(g["FX"])
        cols = {"TQ": sleeve_tqqq(lvl(g["TQQQ"]), lvl(g["SCHD"]), g["CASHU"], np.ones(n)) * fx, "GLD": lvl(g["GOLD"]) * fx, "SGOV": lvl(g["CASHU"]) * fx}
        cols.update({k: v * fx for k, v in G.dbc_sleeves(g["DBC"], g["CASHU"], np.ones(n, bool), months).items()})
        out = A.combine(cols, wmap, reb, int(B.WARM * B.TD))
        for k in res:
            res[k].append(B.metrics(out[k], B.YEARS))
    A.report({k: np.array(v) for k, v in res.items()}, "no BTC (base)",
             f"Long bootstrap 1999~: block {B.BLOCK} trading days, {B.NPATH} paths x {B.YEARS}y, KRW")


def boot_btc():
    import bootstrap as S
    R = S.R.copy()
    R["DBC"] = (1 + D.dbc_r).cumprod().reindex(S.cal.union(stock)).ffill().reindex(S.cal).pct_change().fillna(0.0).values
    cols_ = list(R.columns)
    S.RA = R.values
    wmap = {"BTC 20 (current P1)": {"TQ": .4, "GLD": .3, "BTC": .2, "SGOV": .1}, "no BTC": {"TQ": .6, "GLD": .3, "SGOV": .1},
            **{f"PDBC 20 {G.name(r)}": {"TQ": .4, "GLD": .3, G.name(r): .2, "SGOV": .1} for r in G.SEL},
            "BTC 10 + PDBC 10 sma10m": {"TQ": .4, "GLD": .3, "BTC": .1, "sma10m 5% k1": .1, "SGOV": .1}}
    n, w0 = int((S.YEARS + S.WARM) * 365), int(S.WARM * 365)
    days = pd.date_range("2000-01-01", periods=n, freq="D")
    months, yrs = (days.year * 12 + days.month).values, days.year.values
    rng = np.random.default_rng(42)
    res = {k: [] for k in wmap}
    for _ in range(S.NPATH):
        P = S.sample_path(rng, n)
        g = {c: P[:, i] for i, c in enumerate(cols_)}
        lvl = lambda r: np.cumprod(1 + r)
        fx, bk = lvl(g["FX"]), lvl(g["BTCK"])
        st = g["STOCK"] > 0
        cols = {"TQ": S.sleeve_tqqq(lvl(g["TQQQ"]), lvl(g["SCHD"]), g["CASHU"], g["STOCK"]) * fx, "GLD": lvl(g["GOLD"]) * fx,
                "BTC": S.sleeve_trend(g["BTCK"], bk, S.sma(bk, 30), 0.02, 1, g["CASHK"], 0.0005), "SGOV": lvl(g["CASHU"]) * fx}
        cols.update({k: v * fx for k, v in G.dbc_sleeves(g["DBC"], g["CASHU"], st, months).items()})
        reb = np.zeros(n, bool)
        for y in np.unique(yrs):
            j = np.where((yrs == y) & st)[0]
            if len(j):
                reb[j[-1]] = True
        out = A.combine(cols, wmap, reb, w0)
        for k in res:
            res[k].append(S.metrics(out[k], st[w0:]))
    A.report({k: np.array(v) for k, v in res.items()}, "BTC 20 (current P1)",
             f"BTC-era bootstrap 2014-09~: block {S.BLOCK} days, {S.NPATH} paths x {S.YEARS}y, KRW")


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    {"actual": actual, "long": boot_long, "btc": boot_btc}[MODE]()
