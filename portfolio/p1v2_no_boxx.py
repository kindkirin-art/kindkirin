"""P1 ver2 (TQQQ 40 / gold 30 / PDBC 10 / ETH 10 / BOXX 10) vs no-BOXX (TQQQ 40 / gold 30 / PDBC 20 / ETH 10). KRW.

Sleeves exactly as ver2 (eth_lowturn_test.py): TQQQ switching (200d 1%, SCHD profit-taking, BOXX when out),
gold KRW monthly SMA12 5% 2-month confirm, PDBC = DBC adj. close monthly SMA10 5% (BOXX when out),
ETH = Upbit KRW-ETH SMA30 5% 1-day confirm (KRW cash when out), BOXX = SGOV/T-bill. Year-end rebalance.
Long windows: before 2018-05 the ETH slot is KRW cash in both (so the difference is only BOXX 10 vs PDBC 10);
DBC before 2006-02 is the GSCI proxy of dbc_test.py.
  python3 p1v2_no_boxx.py   -> p1v2_no_boxx.csv
"""
import sys

sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
import eth_lowturn_test as L
import btc_slot_scan as S

K, stock = S.K, S.pb.stock
sl = L.base.copy()
_, h = L.ev({"n": 30, "bb": .05, "bs": .05})
eth = L.lv(L.sleeve(h)).fillna(1.0)
cash = (1 + K.cash_krw_d).cumprod().reindex(sl.index).ffill()
r = cash.pct_change().fillna(0).where(sl.index < "2018-05-01", eth.pct_change().fillna(0))
sl["ETH"] = (1 + r).cumprod()

A = {"TQQQ_SW": .4, "GLD": .3, "PDBC": .1, "ETH": .1, "SGOV": .1}
B = {"TQQQ_SW": .4, "GLD": .3, "PDBC": .2, "ETH": .1}
P = {"A ver2 (BOXX 10)": A, "B no BOXX (PDBC 20)": B}
WIN = {"18-05~": ("2018-05-01", None), "21~": ("2021-01-04", None), "23~": ("2023-01-03", None),
       "07-07~ (ETH=cash to 18-04)": ("2007-07-02", None), "99~ (DBC proxy to 06)": ("1999-01-04", None)}


def vol(x):
    x = x.loc[x.index.isin(stock)]
    return x.pct_change().std() * 252 ** 0.5


def rolling3(a, b, start):
    a, b = a.loc[start:], b.loc[start:]
    a, b = a[a.index.isin(stock)], b[b.index.isin(stock)]
    sh = lambda x: x.pct_change().mean() / x.pct_change().std() * 252 ** 0.5
    rows = []
    for s0 in a.resample("ME").last().index:
        e = s0 + pd.DateOffset(years=3)
        if e > a.index[-1]:
            break
        xa, xb = a.loc[s0:e], b.loc[s0:e]
        ra, rb = xa.iloc[-1] / xa.iloc[0] - 1, xb.iloc[-1] / xb.iloc[0] - 1
        ma, mb = (xa / xa.cummax() - 1).min(), (xb / xb.cummax() - 1).min()
        rows.append({"start": s0, "ret A": ra, "ret B": rb, "Sh A": sh(xa), "Sh B": sh(xb), "MDD A": ma, "MDD B": mb})
    df = pd.DataFrame(rows).set_index("start")
    cagr = lambda r: (1 + r) ** (1 / 3) - 1
    return {"windows": len(df), "B ret > A": (df["ret B"] > df["ret A"]).mean(),
            "B Sh > A": (df["Sh B"] > df["Sh A"]).mean(), "B MDD better": (df["MDD B"] > df["MDD A"]).mean(),
            "3y CAGR diff median": (cagr(df["ret B"]) - cagr(df["ret A"])).median(),
            "3y CAGR diff min": (cagr(df["ret B"]) - cagr(df["ret A"])).min(),
            "3y CAGR diff max": (cagr(df["ret B"]) - cagr(df["ret A"])).max(),
            "Sh diff median": (df["Sh B"] - df["Sh A"]).median(),
            "worst 3y A": cagr(df["ret A"]).min(), "worst 3y B": cagr(df["ret B"]).min()}


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    pct = S.pct
    rows = {}
    for lab, w in P.items():
        e = {}
        for k, (a, z) in WIN.items():
            x = S.port(sl, w, a).loc[:z]
            c, m, s = S.stats(x)
            e.update({f"{k} CAGR": c, f"{k} MDD": m, f"{k} Sh": s, f"{k} vol": vol(x)})
            xs = x[x.index.isin(stock)]
            e[f"{k} worst1y"] = xs.pct_change(252).min()
        rows[lab] = e
    df = pd.DataFrame(rows).T
    print(f"KRW, data to {S.port(sl, A, '2018-05-01').index[-1].date()}")
    for k in WIN:
        cols = [c for c in df.columns if c.startswith(k + " ")]
        print(f"\n[{k}]")
        print(df[cols].to_string(formatters={c: ("{:.2f}".format if c.endswith("Sh") else pct) for c in cols}))
    full = {lab: S.port(sl, w, "1999-01-04") for lab, w in P.items()}
    yr = pd.DataFrame({lab: {y: S.year_ret(x, y) for y in range(2000, 2026)} for lab, x in full.items()})
    eth_era = {lab: S.port(sl, w, "2018-05-01") for lab, w in P.items()}
    for lab, x in eth_era.items():
        xs = x[x.index.isin(stock)]
        yr.loc["2026 ytd", lab] = xs.iloc[-1] / xs.loc[:"2025-12-31"].iloc[-1] - 1
    yr["B-A"] = yr.iloc[:, 1] - yr.iloc[:, 0]
    print("\nCalendar-year returns (from 1999 runs; ETH slot is KRW cash before 2018-05):")
    print(yr.to_string(formatters={c: pct for c in yr.columns}))
    roll = {}
    for k, a in [("18-05~", "2018-05-01"), ("07-07~", "2007-07-02"), ("99~", "1999-01-04")]:
        roll[k] = rolling3(S.port(sl, A, a), S.port(sl, B, a), a)
    rd = pd.DataFrame(roll).T
    print("\nRolling 3-year windows (monthly starts), B vs A:")
    print(rd.to_string(formatters={c: ("{:.0f}".format if c == "windows" else "{:.2f}".format if "Sh diff" in c else pct) for c in rd.columns}))
    wk = sl.loc["2018-05-01":, ["PDBC", "SGOV", "TQQQ_SW", "GLD", "ETH"]]
    wk = wk[wk.index.isin(stock)].resample("W-FRI").last().pct_change().dropna()
    print("\nWeekly KRW return correlation 2018-05~:")
    print(wk.corr().round(2).to_string())
    df.to_csv("p1v2_no_boxx.csv", float_format="%.4f")
    rd.to_csv("p1v2_no_boxx_rolling.csv", float_format="%.4f")
    yr.to_csv("p1v2_no_boxx_years.csv", float_format="%.4f")
