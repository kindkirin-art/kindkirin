"""Do PDBC's large December distributions distort the monthly SMA10 5% filter?

The backtests compute the signal on DBC adjusted close (distributions added back; GSCI proxy before 2006).
Here the same rule (month-end vs 10-month SMA of month-ends, 5% band, k=1) is run on:
  raw   = PDBC price as quoted by a broker (distribution drops included)
  adj   = PDBC total-return price (distributions reinvested)
  dbc   = DBC adjusted close (what the backtests use)
Every variant earns PDBC total return when in and T-bill when out (fee 0.1% per switch), USD, 2015-01~.
The 2026-12 distribution is not yet in Yahoo's dividend table, so it is inferred from the gap
between PDBC and DBC (same index) on the ex-date.
"""
import pandas as pd
import yfinance as yf
from gold_filter_grid import signal

FEE = 0.001
raw = yf.download(["PDBC", "DBC", "^IRX"], start="2014-11-01", auto_adjust=False, progress=False)
close, adjc = raw["Close"], raw["Adj Close"]
p, dbc = close["PDBC"].dropna(), adjc["DBC"].dropna()
rf = (close["^IRX"].ffill() / 100 / 252).reindex(p.index).ffill()
div = yf.Ticker("PDBC").dividends
div.index = div.index.tz_localize(None).normalize()
div = div.reindex(p.index).fillna(0.0)
# infer a distribution missing from Yahoo: PDBC gap vs DBC same day (> 5%)
gap = (p / p.shift() - dbc.reindex(p.index) / dbc.reindex(p.index).shift())
for d in gap[gap < -0.05].index:
    if div.loc[d] == 0:
        div.loc[d] = p.shift().loc[d] * (dbc.loc[d] / dbc.shift().loc[d]) - p.loc[d]
        print(f"inferred distribution {d.date()}: ${div.loc[d]:.2f} ({div.loc[d] / p.shift().loc[d]:.1%} of prior close)")
tr_r = ((p + div) / p.shift() - 1).fillna(0.0)
tr = (1 + tr_r).cumprod() * p.iloc[0]


def me(s):
    return s.groupby([s.index.year, s.index.month]).tail(1)


def run(sig_px, name):
    m = me(sig_px.reindex(p.index).ffill())
    sma = m.rolling(10).mean()
    h = signal(m, "sma", 10, 0.05, 1).reindex(p.index).ffill().fillna(1)
    prev = h.shift().fillna(1)
    eq = (1 + tr_r * prev + (1 - prev) * rf - (h != prev) * FEE).cumprod().loc["2016-01-01":]
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    mdd = (eq / eq.cummax() - 1).min()
    sw = (h.loc["2016":].diff().abs() == 1)
    print(f"\n[{name}] CAGR {cagr:.1%}  MDD {mdd:.1%}  switches {int(sw.sum())}")
    for d in h.loc["2016":].index[sw]:
        print(f"   {d.date()} -> {'IN ' if h.loc[d] else 'OUT'}")
    last = m.index[-1]
    print(f"   latest {last.date()}: price {m.iloc[-1]:.2f} vs SMA10 {sma.iloc[-1]:.2f} ({m.iloc[-1] / sma.iloc[-1] - 1:+.1%}), "
          f"sell line {sma.iloc[-1] * 0.95:.2f}")
    return h


pd.set_option("display.width", 200)
H = {"raw": run(p, "raw PDBC price (broker chart)"), "adj": run(tr, "PDBC total return"), "dbc": run(dbc, "DBC adjusted (backtest)")}
x = pd.DataFrame(H).loc["2016":]
print(f"\ndays raw differs from adj: {(x['raw'] != x['adj']).mean():.1%}; adj differs from dbc: {(x['adj'] != x['dbc']).mean():.1%}")
