"""When has trend following stopped working for each P1 ver2 asset? (meta-rule study)

Each sleeve is the bare ver2 filter (no SCHD profit-taking for TQQQ), long/flat, cash when out:
  TQQQ : synthetic 3x NDX before 2010-02-11 (3*r - 2*rf - 0.95%/yr), real TQQQ after. Daily SMA200 1% band,
         3 closes above to buy, 2 below to sell. Cash = 13w T-bill. 1985~
  GOLD : KRW gold (monthly avg gold USD x monthly avg USD/KRW), 12m SMA 5% band, 2-month confirm.
         Cash = KRW 3m rate (12%/yr assumed before 1991). 1981~.  Also USD gold 1971-08~ (cash T-bill).
  DBC  : DBC total return, before 2006-02 proxy rf + a + b*r(^SPGSCI) fitted on 2006~ (as dbc_test.py).
         Month-end vs 10m SMA, 5% band, 1-month confirm. Cash = T-bill. 1984~
  ETH  : Upbit KRW-ETH 09:00 KST closes, SMA30 5% band, 1-day confirm. Cash = KRW rate. 2017-09~
         Cross-checks: Upbit KRW-BTC same rule, BTC-USD 2014~ same rule.
Fee 0.1% per switch. Downloads Yahoo (yfinance) and Upbit data on import; local CSVs: gold_monthly_1960_2026.csv,
data_krw/EXKOUS.csv, data_krw/IR3TIB01KRM156N.csv (extended with GC=F and KRW=X monthly means).
Used by trend_meta_check.py (yearly review), trend_meta_switch.py, trend_meta_tripwires.py, trend_meta_persist.py.

Per asset:
  1) sell->rebuy episodes: edge = sell price / rebuy price (x cash growth) - 1 (negative = whipsaw)
  2) relative curve REL = strategy / buy&hold, its drawdowns
  3) spread = mean period return while the signal says IN minus while OUT (trailing window).
     <= 0 means the signal no longer separates good from bad periods = "trend gone".
  4) does a bad trailing value predict a bad future? (month-end snapshots, forward window)
"""
import json
import os
import time
import urllib.request
import numpy as np
import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
PF = HERE + "/"
FEE = 0.001
TICKERS = ["^NDX", "^IRX", "^SPGSCI", "DBC", "TQQQ", "QQQ", "GC=F", "BTC-USD", "KRW=X"]
raw = yf.download(TICKERS, start="1960-01-01", auto_adjust=True, progress=False)["Close"]


def held(px, n, bb, bs, kb, ks, start=0):
    ma = px.rolling(n).mean().values
    pos, up, dn, out = start, 0, 0, []
    for q, m in zip(px.values, ma):
        if m == m:
            up = up + 1 if q > m * (1 + bb) else 0
            dn = dn + 1 if q < m * (1 - bs) else 0
            if pos == 0 and up >= kb:
                pos = 1
            elif pos == 1 and dn >= ks:
                pos = 0
        out.append(pos)
    return pd.Series(out, index=px.index)


def run(px, cash_r, h):
    r = px.pct_change().fillna(0)
    prev = h.shift().fillna(h.iloc[0])
    cr = cash_r.reindex(px.index).ffill().fillna(0)
    strat = (1 + r * prev + (1 - prev) * cr - (h != prev) * FEE).cumprod()
    bh = (1 + r).cumprod()
    return strat, bh, r, prev, cr


def episodes(px, h, cr):
    d = h.diff()
    sells, buys = list(px.index[d == -1]), list(px.index[d == 1])
    rows = []
    for s in sells:
        b = [x for x in buys if x > s]
        if not b:
            rows.append({"sell": s, "buy": None, "edge": np.nan, "days": (px.index[-1] - s).days})
            continue
        b = b[0]
        g = (1 + cr.loc[s:b].iloc[1:]).prod()
        rows.append({"sell": s, "buy": b, "edge": px[s] / px[b] * g * (1 - FEE) ** 2 - 1, "days": (b - s).days})
    return pd.DataFrame(rows)


# ---------------- data ----------------
rf_d = (raw["^IRX"].ffill() / 100 / 252)

ndx = raw["^NDX"].dropna()
r3 = 3 * ndx.pct_change() - 2 * rf_d.reindex(ndx.index).ffill() - 0.0095 / 252
tq = raw["TQQQ"].dropna()
t0 = tq.index[0]
r_tq = r3.where(r3.index <= t0, tq.pct_change().reindex(r3.index)).fillna(0)
TQQQ = (1 + r_tq).cumprod()

gm = pd.read_csv(PF + "gold_monthly_1960_2026.csv")
gm.index = pd.PeriodIndex(gm["Date"], freq="M")
gold_usd = gm["Price"].astype(float)
gcf = raw["GC=F"].dropna()
ext = gcf.groupby(gcf.index.to_period("M")).mean()
gold_usd = pd.concat([gold_usd, ext[ext.index > gold_usd.index[-1]]])
fx = pd.read_csv(PF + "data_krw/EXKOUS.csv")
fx.index = pd.PeriodIndex(fx["observation_date"], freq="M")
fx = fx["EXKOUS"].astype(float)
kx = raw["KRW=X"].dropna()
kxe = kx.groupby(kx.index.to_period("M")).mean()
fx = pd.concat([fx, kxe[kxe.index > fx.index[-1]]])
cur = pd.Timestamp.today().to_period("M")
GOLD_KRW = (gold_usd * fx).dropna()
GOLD_KRW = GOLD_KRW[GOLD_KRW.index < cur]
kr = pd.read_csv(PF + "data_krw/IR3TIB01KRM156N.csv")
kr.index = pd.PeriodIndex(kr["observation_date"], freq="M")
kr = kr["IR3TIB01KRM156N"].astype(float)
kr_m = (kr / 100 / 12).reindex(pd.period_range("1960-01", cur, freq="M")).ffill()
kr_m = kr_m.fillna(0.12 / 12)
GOLD_USD = gold_usd.loc["1971-08":]
GOLD_USD = GOLD_USD[GOLD_USD.index < cur]
irx_m = raw["^IRX"].dropna()
irx_m = (irx_m.groupby(irx_m.index.to_period("M")).mean() / 100 / 12)

rr = raw[["DBC", "^SPGSCI"]].pct_change(fill_method=None)
fit = pd.concat([rr, rf_d.rename("rf")], axis=1).dropna()
X = np.column_stack([np.ones(len(fit)), fit["^SPGSCI"]])
coef, *_ = np.linalg.lstsq(X, (fit["DBC"] - fit["rf"]).values, rcond=None)
proxy = (rf_d + coef[0] + coef[1] * rr["^SPGSCI"]).dropna()
d0 = raw["DBC"].first_valid_index()
dbc_r = rr["DBC"].where(rr.index > d0, proxy).dropna()
dbc_d = (1 + dbc_r).cumprod()
DBC = dbc_d.groupby(dbc_d.index.to_period("M")).last()
DBC = DBC[DBC.index < cur]


def upbit(market):
    """Upbit daily candles (09:00 KST close), full history; the still-open candle is dropped."""
    rows, to = [], ""
    while True:
        url = f"https://api.upbit.com/v1/candles/days?market={market}&count=200" + (f"&to={to}" if to else "")
        data = json.load(urllib.request.urlopen(url, timeout=20))
        if not data:
            break
        rows += data
        to = data[-1]["candle_date_time_utc"] + "Z"
        time.sleep(0.15)
    df = pd.DataFrame(rows).drop_duplicates("candle_date_time_utc")
    df["date"] = pd.to_datetime(df["candle_date_time_kst"]).dt.normalize()
    u = df.set_index("date").sort_index()["trade_price"].astype(float)
    now_kst = pd.Timestamp.utcnow().tz_localize(None) + pd.Timedelta(hours=9)
    open_day = (now_kst - pd.Timedelta(hours=9)).normalize()
    return u[u.index < open_day]


ETH = upbit("KRW-ETH")
UBTC = upbit("KRW-BTC")
BTCU = raw["BTC-USD"].dropna()
kr_d = (kr / 100 / 365)
kr_d.index = kr_d.index.to_timestamp()

ASSETS = {
    # name: (price, cash per period, rule, periods per year)
    "TQQQ": (TQQQ, rf_d, dict(n=200, bb=.01, bs=.01, kb=3, ks=2), 252),
    "GOLD_KRW": (GOLD_KRW, kr_m, dict(n=12, bb=.05, bs=.05, kb=2, ks=2, start=1), 12),
    "GOLD_USD": (GOLD_USD, irx_m, dict(n=12, bb=.05, bs=.05, kb=2, ks=2, start=1), 12),
    "DBC": (DBC, irx_m, dict(n=10, bb=.05, bs=.05, kb=1, ks=1, start=1), 12),
    "ETH": (ETH, kr_d, dict(n=30, bb=.05, bs=.05, kb=1, ks=1), 365),
    "BTC_KRW": (UBTC, kr_d, dict(n=30, bb=.05, bs=.05, kb=1, ks=1), 365),
    "BTC_USD": (BTCU, rf_d, dict(n=30, bb=.05, bs=.05, kb=1, ks=1), 365),
}


def to_ts(s):
    if isinstance(s.index, pd.PeriodIndex):
        s = s.copy()
        s.index = s.index.to_timestamp(how="end").normalize()
    return s


def build(name):
    px, cash, rule, ppy = ASSETS[name]
    h = held(px, **rule)
    if isinstance(px.index, pd.PeriodIndex):
        cr = cash.reindex(px.index).ffill().fillna(cash.dropna().iloc[0])
    else:
        cr = cash.reindex(px.index.union(cash.index)).ffill().reindex(px.index)
    strat, bh, r, prev, cr = run(px, cr, h)
    first = px.rolling(rule["n"]).mean().first_valid_index()
    return dict(px=px, h=h, strat=strat.loc[first:], bh=bh.loc[first:] / bh.loc[first],
                r=r.loc[first:], prev=prev.loc[first:], cr=cr.loc[first:], ppy=ppy)
