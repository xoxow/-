"""Yahoo 차트 API(query1)에서 일별 OHLCV와 배당을 받아 data/*.csv 로 저장."""
import json, sys, time, urllib.request, pandas as pd
TICKERS = {"GSPC": "^GSPC", "SP500TR": "^SP500TR", "IRX": "^IRX", "KS11": "^KS11",
           "KODEX200": "069500.KS", "BTC": "BTC-USD", "KRW": "KRW=X"}
def get(sym):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}"
           f"?period1=-2208988800&period2={int(time.time())}&interval=1d&events=div%2Csplit&includeAdjustedClose=true")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    r = json.load(urllib.request.urlopen(req, timeout=60))["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    df = pd.DataFrame({k.capitalize(): q[k] for k in ["open", "high", "low", "close", "volume"]},
                      index=pd.to_datetime(r["timestamp"], unit="s").normalize())
    df["AdjClose"] = r["indicators"].get("adjclose", [{}])[0].get("adjclose")
    divs = r.get("events", {}).get("dividends", {})
    df["Div"] = 0.0
    for v in divs.values():
        d = pd.to_datetime(v["date"], unit="s").normalize()
        if d in df.index: df.loc[d, "Div"] += v["amount"]
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["Close"])
    df.index.name = "Date"
    return df
import urllib.parse
for k, s in TICKERS.items():
    try:
        d = get(s); d.to_csv(f"data/{k}.csv")
        eq = (d.Open == d.Close).groupby(d.index.year).mean()
        print(f"{k:9s} {len(d):6d} {d.index[0].date()} ~ {d.index[-1].date()}  open==close 비율>50%인 마지막 해: {eq[eq>.5].index.max() if (eq>.5).any() else '-'}  배당 {int((d.Div>0).sum())}건")
    except Exception as e: print(k, "ERR", e)
