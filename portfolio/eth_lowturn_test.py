"""ETH 10% sleeve of P1 ver2 with fewer trades (Upbit KRW-ETH, 09:00 KST daily closes).

ver2 = TQQQ switching 40 / gold monthly filter 30 / PDBC filter 10 / ETH filter 10 / SGOV(BOXX) 10, year-end rebalance.
Current ETH rule: SMA20, 2% band, 1-day confirm. Variants: wider/asymmetric bands, k-day confirm,
longer SMA, weekly decisions (Monday 09:00 close only), minimum holding/waiting days after a switch.
  python3 eth_lowturn_test.py   -> eth_lowturn_test.csv
"""
import sys

sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
import eth_test as E
import btc_slot_scan as S

D, K = S.D, S.K
stock = S.pb.stock
base = D.base_sleeves(gold_filter=True)
p = D.sleeve_usd(D.held_monthly("sma", 10, 0.05, 1)).reindex(S.cal).ffill() * K.fx_cal
base["PDBC"] = p / p.iloc[0]
lv = lambda s: s.reindex(S.cal.union(s.index)).ffill().reindex(S.cal)
W = {"TQQQ_SW": .4, "GLD": .3, "PDBC": .1, "ETH": .1, "SGOV": .1}
WIN = {"18-05~": "2018-05-01", "21~": "2021-01-04", "23~": "2023-01-03"}
PX = E.ETH


def held(px, n=20, bb=.02, bs=.02, kb=1, ks=1, minhold=0, weekly=False):
    ma = px.rolling(n).mean().values
    wd = px.index.weekday.values
    pos, up, dn, since, out = 0, 0, 0, 10 ** 6, []
    for i, (q, m) in enumerate(zip(px.values, ma)):
        since += 1
        if m == m:
            up = up + 1 if q > m * (1 + bb) else 0
            dn = dn + 1 if q < m * (1 - bs) else 0
            ok = (not weekly or wd[i] == 0) and since >= minhold
            if ok and pos == 0 and up >= kb:
                pos, since = 1, 0
            elif ok and pos == 1 and dn >= ks:
                pos, since = 0, 0
        out.append(pos)
    return pd.Series(out, index=px.index)


def sleeve(h):
    r = PX.pct_change().fillna(0)
    prev = h.shift().fillna(h.iloc[0])
    cash = E.CASH.reindex(PX.index).fillna(0)
    return (1 + r * prev + (1 - prev) * cash - (h != prev) * E.FEE).cumprod()


def ev(rule):
    h = held(PX, **rule)
    hh = h.loc["2018-05-01":]
    yrs = (hh.index[-1] - hh.index[0]).days / 365.25
    sl = base.copy()
    e = lv(sleeve(h)).fillna(1.0)
    sl["ETH"] = e / e.iloc[0]
    out = {"trades/yr": (hh.diff().abs() == 1).sum() / yrs, "in %": hh.mean()}
    ce, me = E.cm(sleeve(h), "2018-05-01")
    out.update({"ETH CAGR": ce, "ETH MDD": me})
    for k, a in WIN.items():
        c, m, s = S.stats(S.port(sl, W, a))
        out.update({k: c, f"{k} MDD": m, f"{k} Sh": s})
    return out, h


def nm(r):
    s = f"sma{r.get('n', 20)} "
    bb, bs = r.get("bb", .02), r.get("bs", .02)
    s += f"{bb:.0%}" if bb == bs else f"buy{bb:.0%}/sell{bs:.0%}"
    kb, ks = r.get("kb", 1), r.get("ks", 1)
    if kb > 1 or ks > 1:
        s += f" k{kb}" if kb == ks else f" k{kb}/{ks}"
    if r.get("minhold"):
        s += f" min{r['minhold']}d"
    if r.get("weekly"):
        s += " weekly"
    return s


RULES = [{}]
for n in (20, 30, 40, 50, 60):
    for b in (.02, .03, .04, .05, .07):
        for k in (1, 2, 3):
            RULES.append({"n": n, "bb": b, "bs": b, "kb": k, "ks": k})
for n in (20, 30):
    for bb, bs in [(.02, .04), (.02, .05), (.03, .05), (.04, .02), (.05, .03), (.03, .06), (.02, .07)]:
        for k in (1, 2):
            RULES.append({"n": n, "bb": bb, "bs": bs, "kb": k, "ks": k})
for n in (20, 30, 50):
    for b in (.02, .03, .05):
        for mh in (7, 14, 21, 30):
            RULES.append({"n": n, "bb": b, "bs": b, "minhold": mh})
        RULES.append({"n": n, "bb": b, "bs": b, "weekly": True})
        RULES.append({"n": n, "bb": b, "bs": b, "kb": 2, "ks": 2, "minhold": 14})
seen, R2 = set(), []
for r in RULES:
    key = nm(r)
    if key not in seen:
        seen.add(key); R2.append(r)

if __name__ == "__main__":
    pd.set_option("display.width", 320)
    rows, H = {}, {}
    for r in R2:
        rows[nm(r)], H[nm(r)] = ev(r)
    df = pd.DataFrame(rows).T
    df.to_csv("eth_lowturn_test.csv", float_format="%.4f")
    f = {c: ("{:.2f}".format if ("Sh" in c or "trades" in c) else S.pct) for c in df.columns}
    b = df.loc["sma20 2%"]
    print("current:", b.round(4).to_dict())
    cand = df[df["trades/yr"] <= b["trades/yr"] * 0.67].sort_values("18-05~ Sh", ascending=False)
    print(f"\n{len(cand)} of {len(df)} rules with <= 2/3 of current trades, top 30 by Sharpe 18-05~:")
    print(cand.head(30).to_string(formatters=f))
    print("\nall rules sorted by trades/yr (ETH sleeve stats incl.):")
    print(df.sort_values("trades/yr").to_string(formatters=f))
