"""Scan of non-crypto candidates for the 20% BTC slot of P1 (KRW investor).

P1 ver1 rules for the other sleeves (TQQQ switching 40 / gold held 30 / SGOV 10, year-end rebalance).
Each candidate takes the 20% slot, either held or under a trend filter on its own adjusted close
(daily SMA n with band b and k-day confirmation, or month-end SMA n months); out = SGOV (USD assets)
or KRW cash (KRX assets). Fee 0.1% per switch. USD sleeves are converted to KRW.
Baselines: current P1 (BTC 20, valid 2018~ only), BTC slot to TQQQ / gold / SGOV / half TQQQ half gold.
Windows start after a 250-day warm-up of the candidate: 08~ (2007-07~), 12~ (2012~), 12-24 (2012~2024, before the 2025-26 Korea rally), 18~ (2018~), 22~ (2022~).
  python3 btc_slot_scan.py          grid on actual history -> btc_slot_scan.csv, btc_slot_corr.csv
  python3 btc_slot_scan.py detail   chosen rules, mixes, PDBC (ver2) reference, rolling 3-year Sharpe -> btc_slot_detail.csv
"""
import sys

MODE = sys.argv[1] if len(sys.argv) > 1 else "scan"
sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
import yfinance as yf
import dbc_test as D
from bootstrap import trend_pos

pb, K = D.pb, D.K
stock, cal = pb.stock, pb.sleeves.index
FEE = 0.001
USD = {"TLT": "US long Treasury 20y+", "EDV": "US Treasury STRIPS 25y", "TMF": "TLT 3x",
       "EEM": "emerging markets", "EDC": "EEM 3x", "IWM": "US small cap", "TNA": "IWM 3x",
       "EFA": "developed ex-US", "EWJ": "Japan", "EWY": "Korea (USD)", "EWT": "Taiwan", "INDA": "India",
       "SPY": "S&P 500", "SSO": "S&P 500 2x", "USMV": "US min vol", "MTUM": "US momentum",
       "XLE": "energy", "ERX": "energy 2x", "XLV": "health care", "XLU": "utilities", "XLP": "staples",
       "VNQ": "US REITs", "SLV": "silver", "CPER": "copper", "USO": "crude oil", "URA": "uranium",
       "DBMF": "managed futures (SG CTA replication)", "KMLM": "managed futures (KFA MLM)",
       "FXY": "Japanese yen", "UUP": "US dollar index"}
KRW = {"069500.KS": "KODEX 200", "122630.KS": "KODEX leverage (KOSPI200 2x)", "229200.KS": "KODEX KOSDAQ150",
       "148070.KS": "KOSEF Korea Treasury 10y"}
raw = yf.download(list(USD) + list(KRW), start="1995-01-01", end=pb.END, auto_adjust=True, progress=False)["Close"]

RULES = [("hold",)] + [("d", n, b, k) for n in (50, 100, 150, 200, 250) for b in (0.0, 0.01, 0.02, 0.03) for k in (1, 3)]
RULES += [("m", n, b, 1) for n in (10, 12) for b in (0.0, 0.05)]
name = lambda r: "hold" if r[0] == "hold" else (f"{r[1]}d {r[2]:.0%} k{r[3]}" if r[0] == "d" else f"sma{r[1]}m {r[2]:.0%}")
WIN = {"08~": ("2007-07-02", None), "12~": ("2012-01-03", None), "12-24": ("2012-01-03", "2024-12-31"),
       "18~": ("2018-01-02", None), "22~": ("2022-01-03", None)}
REB = pb.rebal
cash_k = K.cash_krw_d


def px(t):
    """Adjusted close after the last data gap over 30 days (069500.KS has none from 2007-02 to 2009-04 on Yahoo)."""
    p = raw[t].dropna()
    g = np.where(p.index.to_series().diff().dt.days > 30)[0]
    return p.iloc[g[-1]:] if len(g) else p


def held_of(p, r):
    if r[0] == "hold":
        return pd.Series(1.0, index=p.index)
    if r[0] == "d":
        return pd.Series(trend_pos(p.values, p.rolling(r[1]).mean().values, r[2], r[3], start_pos=1), index=p.index)
    me = p.groupby([p.index.year, p.index.month]).tail(1)
    h = pd.Series(trend_pos(me.values, me.rolling(r[1]).mean().values, r[2], r[3], start_pos=1), index=me.index)
    return h.reindex(p.index).ffill()


def sleeve(t, r):
    """KRW level of the candidate sleeve on cal (cash before inception)."""
    p = px(t)
    h = held_of(p, r)
    if t in USD:
        ret, cash = p.reindex(stock).pct_change(fill_method=None), pb.cash_r
        h = h.reindex(stock).ffill().fillna(0)
        idx = stock
    else:
        idx = p.index
        ret, cash = p.pct_change(), cash_k.reindex(stock.union(idx)).ffill().reindex(idx).fillna(0)
    prev = h.shift().fillna(0)
    lvl = (1 + (ret.fillna(0) * prev + (1 - prev) * cash - (h != prev) * FEE).where(ret.notna() | (prev == 0), 0)).cumprod()
    if t in USD:
        s = lvl.reindex(cal.union(idx)).ffill().reindex(cal) * K.fx_cal
    else:
        s = lvl.reindex(cal.union(idx)).ffill().reindex(cal).fillna(1.0)
    return s / s.iloc[0], h


def port(sl, w, start):
    s = sl.loc[start:, list(w)]
    a = s.values / s.values[0]
    wv = np.array(list(w.values()))
    rb = np.where(s.index.isin(REB))[0]
    out, units, i0 = np.empty(len(s)), wv.copy(), 0
    for j in list(rb) + [len(s) - 1]:
        out[i0:j + 1] = a[i0:j + 1] @ units
        units = out[j] * wv / a[j]
        i0 = j + 1
    return pd.Series(out, index=s.index)


def stats(x):
    x = x.loc[x.index.isin(stock)]
    yrs = (x.index[-1] - x.index[0]).days / 365.25
    r = x.pct_change().dropna()
    return (x.iloc[-1] / x.iloc[0]) ** (1 / yrs) - 1, (x / x.cummax() - 1).min(), r.mean() / r.std() * 252 ** 0.5


def year_ret(x, y):
    x = x.loc[x.index.isin(stock)]
    a, b = x.loc[:f"{y - 1}-12-31"], x.loc[:f"{y}-12-31"]
    return b.iloc[-1] / a.iloc[-1] - 1 if len(a) else np.nan


def evaluate(sl, w, first=None):
    out = {}
    for k, (st, en) in WIN.items():
        ok = first is None or first <= pd.Timestamp(st)
        c, m, s = stats(port(sl, w, st).loc[:en]) if ok else (np.nan,) * 3
        out.update({k: c, f"{k} MDD": m, f"{k} Sh": s})
    full = port(sl, w, WIN["08~"][0])
    for y in (2008, 2020, 2022):
        out[str(y)] = year_ret(full, y) if first is None or first <= pd.Timestamp(f"{y - 1}-12-01") else np.nan
    return out


BASE = {"TQQQ_SW": .4, "GLD": .3, "SGOV": .1}
BASELINES = {"BTC 20 (current P1)": {**BASE, "BTC": .2}, "-> TQQQ (60/30/10)": {**BASE, "TQQQ_SW": .6},
             "-> gold (40/50/10)": {**BASE, "GLD": .5}, "-> SGOV (40/30/30)": {**BASE, "SGOV": .3},
             "-> TQQQ 10 + gold 10 (50/40/10)": {**BASE, "TQQQ_SW": .5, "GLD": .4}}


def actual():
    sl = D.base_sleeves()
    rows = {}
    for lab, w in BASELINES.items():
        rows[(lab, "")] = evaluate(sl, w)
    for k in ("08~", "12~", "12-24", "22~"):           # BTC sleeve is flat before 2014-09, so P1 with BTC only from 2018
        for c in ("", " MDD", " Sh"):
            rows[("BTC 20 (current P1)", "")][k + c] = np.nan
    for c in ("2008",):
        rows[("BTC 20 (current P1)", "")][c] = np.nan
    corr, alone = {}, {}
    wk = lambda s: s.loc[s.index.isin(stock)].resample("W-FRI").last().pct_change()
    for t in list(USD) + list(KRW):
        p = px(t)
        first = p.index[min(250, len(p) - 1)]
        for r in RULES:
            s, h = sleeve(t, r)
            sl["X"] = s
            e = evaluate(sl, {**BASE, "X": .2}, first)
            hh = h.loc[first:]
            e["in%"], e["trades/yr"] = hh.mean(), hh.diff().abs().sum() / ((hh.index[-1] - hh.index[0]).days / 365.25)
            rows[(t, name(r))] = e
            if r[0] == "hold":
                a = max(first, pd.Timestamp("2012-01-03"))
                x = pd.concat({"X": wk(s.loc[a:]), "TQQQ_SW": wk(sl["TQQQ_SW"].loc[a:]), "GLD": wk(sl["GLD"].loc[a:]),
                               "BTC": wk(sl["BTC"].loc[max(a, pd.Timestamp("2018-01-02")):])}, axis=1).dropna()
                corr[t] = {"desc": USD.get(t, KRW.get(t)), "from": a.date(), "corr TQQQ_SW": x.X.corr(x.TQQQ_SW),
                           "corr gold": x.X.corr(x.GLD), "corr BTC sleeve": x.X.corr(x.BTC)}
                alone[t] = dict(zip(("alone CAGR", "alone MDD", "alone Sh"), stats(s.loc[a:])))
    df = pd.DataFrame(rows).T
    df.index.names = ["asset", "rule"]
    df.to_csv("btc_slot_scan.csv", float_format="%.4f")
    cr = pd.concat([pd.DataFrame(corr).T, pd.DataFrame(alone).T], axis=1)
    cr.to_csv("btc_slot_corr.csv", float_format="%.3f")
    return df, cr


def pct(x):
    return "" if x != x else f"{x:.1%}"


def scan():
    df, cr = actual()
    fm = {c: ("{:.2f}".format if ("Sh" in c or c == "trades/yr") else pct) for c in df.columns}
    print("Correlations (weekly KRW returns, held) and candidate alone (KRW):")
    print(cr.to_string(formatters={c: "{:.2f}".format for c in cr.columns if "corr" in c or "Sh" in c} |
                       {c: pct for c in ("alone CAGR", "alone MDD")}))
    print("\nBaselines:")
    print(df.loc[list(BASELINES)].to_string(formatters=fm))
    cand = df.drop(index=list(BASELINES), level=0)
    filt = cand[cand.index.get_level_values(1) != "hold"]
    summ = {}
    for t in cand.index.get_level_values(0).unique():
        h, f = cand.loc[(t, "hold")], filt.loc[t]
        key = "12~ Sh" if f["12~ Sh"].notna().any() else "18~ Sh" if f["18~ Sh"].notna().any() else "22~ Sh"
        best = f[key].astype(float).idxmax()
        summ[t] = {"hold 12~ Sh": h["12~ Sh"], "hold 18~ Sh": h["18~ Sh"], "filt med 12~ Sh": f["12~ Sh"].median(),
                   "filt med 18~ Sh": f["18~ Sh"].median(), "best rule": best, "best 12~": f.loc[best, "12~"],
                   "best 12~ MDD": f.loc[best, "12~ MDD"], "best 12~ Sh": f.loc[best, "12~ Sh"],
                   "best 18~": f.loc[best, "18~"], "best 18~ MDD": f.loc[best, "18~ MDD"], "best 18~ Sh": f.loc[best, "18~ Sh"]}
    sm = pd.DataFrame(summ).T.sort_values("filt med 12~ Sh", ascending=False)
    print("\nCandidates (P1 with the candidate in the 20% slot): Sharpe held / median over 44 filters / best filter")
    print(sm.to_string(formatters={c: ("{:.2f}".format if "Sh" in c else pct) for c in sm.columns if c != "best rule"}))


# ---- detail: chosen rules, mixes, PDBC (ver2) for reference, rolling 3-year comparison
PICK = {"XLE 200d 2%": ("XLE", ("d", 200, 0.02, 1)), "XLE sma10m 5%": ("XLE", ("m", 10, 0.05, 1)),
        "KODEX200 hold": ("069500.KS", ("hold",)), "KODEX200 100d 0%": ("069500.KS", ("d", 100, 0.0, 1)),
        "KODEX200 200d 2%": ("069500.KS", ("d", 200, 0.02, 1)),
        "TLT sma12m 5%": ("TLT", ("m", 12, 0.05, 1)), "XLV hold": ("XLV", ("hold",)), "KMLM hold": ("KMLM", ("hold",)),
        "DBMF hold": ("DBMF", ("hold",)), "KTB10y hold": ("148070.KS", ("hold",))}
MIXES = {"XLE 10 + KODEX200 10 (200d 2%)": {"XLE 200d 2%": .1, "KODEX200 200d 2%": .1},
         "PDBC 10 + KODEX200 10 (200d 2%)": {"PDBC sma10m 5% (ver2)": .1, "KODEX200 200d 2%": .1},
         "XLE 10 + TLT 10": {"XLE 200d 2%": .1, "TLT sma12m 5%": .1},
         "XLE 10 + TQQQ 10": {"XLE 200d 2%": .1, "TQQQ_SW": .1},
         "XLE 10 + gold 10": {"XLE 200d 2%": .1, "GLD": .1},
         "KODEX200 10 + TQQQ 10 (200d 2%)": {"KODEX200 200d 2%": .1, "TQQQ_SW": .1},
         "XLE 7 + KODEX200 7 + TLT 6": {"XLE 200d 2%": .07, "KODEX200 200d 2%": .07, "TLT sma12m 5%": .06}}


def detail():
    sl = D.base_sleeves()
    first = {}
    for lab, (t, r) in PICK.items():
        sl[lab], _ = sleeve(t, r)
        p = px(t)
        first[lab] = p.index[min(250, len(p) - 1)]
    sl["PDBC sma10m 5% (ver2)"] = D.sleeve_usd(D.held_monthly("sma", 10, 0.05, 1)).reindex(cal).ffill() * K.fx_cal
    sl["PDBC sma10m 5% (ver2)"] /= sl["PDBC sma10m 5% (ver2)"].iloc[0]
    first["BTC 20 (current P1)"] = pd.Timestamp("2018-01-02")         # BTC sleeve is flat before 2014-09
    W = dict(BASELINES)
    W.update({lab: {**BASE, lab: .2} for lab in list(PICK) + ["PDBC sma10m 5% (ver2)"]})
    for lab, mix in MIXES.items():
        x = dict(BASE)
        for k, v in mix.items():
            x[k] = x.get(k, 0) + v
        W[lab] = x
    rows, curves = {}, {}
    for lab, w in W.items():
        f = max([first.get(k, pd.Timestamp("1999-01-04")) for k in w])
        first.setdefault(lab, f)
        rows[lab] = evaluate(sl, w, f)
        curves[lab] = port(sl, w, "2012-01-03")
    for k in ("08~", "12~", "12-24", "22~"):
        for c in ("", " MDD", " Sh"):
            rows["BTC 20 (current P1)"][k + c] = np.nan
    rows["BTC 20 (current P1)"]["2008"] = np.nan
    df = pd.DataFrame(rows).T
    fm = {c: ("{:.2f}".format if "Sh" in c else pct) for c in df.columns}
    print(df.to_string(formatters=fm))
    # rolling 3-year Sharpe vs '-> TQQQ 10 + gold 10', month-end starts 2012~ (or 2018~ where needed)
    c = pd.DataFrame(curves)
    c = c.loc[c.index.isin(stock)]
    ref = "-> TQQQ 10 + gold 10 (50/40/10)"
    sh = lambda x: x.pct_change().mean() / x.pct_change().std() * 252 ** 0.5
    out = {}
    starts = c.resample("ME").last().index
    for lab in c:
        win, tot, dd = 0, 0, []
        for s0 in starts:
            seg = c.loc[s0:s0 + pd.DateOffset(years=3)]
            if seg.empty or seg.index[-1] < s0 + pd.DateOffset(years=3) - pd.DateOffset(days=7) or seg[lab].isna().any():
                continue
            if lab in first and seg.index[0] < first[lab]:
                continue
            tot += 1
            win += sh(seg[lab]) > sh(seg[ref])
        out[lab] = {"3y windows": tot, "Sharpe > ref": win / tot if tot else np.nan}
    print(f"\nRolling 3-year windows (monthly starts from 2012) where Sharpe beats '{ref}':")
    print(pd.DataFrame(out).T.to_string(formatters={"Sharpe > ref": pct}))
    df.to_csv("btc_slot_detail.csv", float_format="%.4f")


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 500)
    {"scan": scan, "detail": detail}[MODE]()
