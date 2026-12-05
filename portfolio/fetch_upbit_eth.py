"""Download Upbit KRW-ETH and KRW-BTC daily candles (09:00 KST close) to upbit_krw_eth.csv / upbit_krw_btc_now.csv."""
import json, time, urllib.request
import pandas as pd


def fetch(market):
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
    df["date"] = pd.to_datetime(df["candle_date_time_utc"]).dt.normalize()
    df = df.set_index("date").sort_index()[["opening_price", "high_price", "low_price", "trade_price"]]
    df.columns = ["open", "high", "low", "close"]
    return df


for m, f in [("KRW-ETH", "upbit_krw_eth.csv"), ("KRW-BTC", "upbit_krw_btc_now.csv")]:
    d = fetch(m)
    d.to_csv(f)
    print(m, d.index[0].date(), d.index[-1].date(), len(d))
