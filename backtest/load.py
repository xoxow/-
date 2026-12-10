"""시장 데이터를 '실제로 들고 있었으면 받았을 돈' 기준으로 만든다.

각 시장은 같은 모양의 DataFrame 을 돌려준다.
  open, high, low, close : 가격 지수 (배당 제외)
  div   : 그 봉을 들고 있으면 받는 배당 수익률 (소수, 봉 하나 기준)
  cash  : 그 봉 동안 현금으로 있으면 받는 이자 (소수, 봉 하나 기준)
  days  : 직전 봉과의 달력 일수 (이자·배당을 일할 계산할 때 씀)

왜 이렇게 하나:
  v1 은 배당과 현금 이자를 모두 0 으로 뒀다. 배당은 '계속 들고 있는 쪽'에,
  이자는 '자주 현금으로 빠지는 쪽'에 유리하다. 둘을 빼면 비교가 어느 쪽으로 기울지
  미리 알 수 없으므로, 둘 다 넣어야 공정하다.
"""
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(__file__).parent / "data"

# 한국은행 기준금리(1999.5~ 콜금리 목표 포함), 연 %. 변경일 기준 계단식.
# 출처: 한국은행 기준금리 변동 이력을 기억에서 옮긴 값. 영상에 쓰기 전에
# https://www.bok.or.kr 의 '한국은행 기준금리 추이'와 대조해야 한다.
# 1997~1999.4 는 외환위기기 콜금리를 거칠게 근사한 값이다 (불확실성 큼).
BOK_RATE = [
    ("1997-01-01", 12.5), ("1997-12-15", 25.0), ("1998-03-01", 20.0), ("1998-06-01", 15.0),
    ("1998-08-01", 9.0), ("1998-10-01", 7.0), ("1999-01-01", 5.0), ("1999-05-06", 4.75),
    ("2000-02-10", 5.00), ("2000-10-05", 5.25), ("2001-02-08", 5.00), ("2001-07-05", 4.75),
    ("2001-08-09", 4.50), ("2001-09-19", 4.00), ("2002-05-07", 4.25), ("2003-05-13", 4.00),
    ("2003-07-10", 3.75), ("2004-08-12", 3.50), ("2004-11-11", 3.25), ("2005-10-11", 3.50),
    ("2005-12-08", 3.75), ("2006-02-09", 4.00), ("2006-06-08", 4.25), ("2006-08-10", 4.50),
    ("2007-07-12", 4.75), ("2007-08-09", 5.00), ("2008-08-07", 5.25), ("2008-10-09", 5.00),
    ("2008-10-27", 4.25), ("2008-11-07", 4.00), ("2008-12-11", 3.00), ("2009-01-09", 2.50),
    ("2009-02-12", 2.00), ("2010-07-09", 2.25), ("2010-11-16", 2.50), ("2011-01-13", 2.75),
    ("2011-03-10", 3.00), ("2011-06-10", 3.25), ("2012-07-12", 3.00), ("2012-10-11", 2.75),
    ("2013-05-09", 2.50), ("2014-08-14", 2.25), ("2014-10-15", 2.00), ("2015-03-12", 1.75),
    ("2015-06-11", 1.50), ("2016-06-09", 1.25), ("2017-11-30", 1.50), ("2018-11-30", 1.75),
    ("2019-07-18", 1.50), ("2019-10-16", 1.25), ("2020-03-17", 0.75), ("2020-05-28", 0.50),
    ("2021-08-26", 0.75), ("2021-11-25", 1.00), ("2022-01-14", 1.25), ("2022-04-14", 1.50),
    ("2022-05-26", 1.75), ("2022-07-13", 2.25), ("2022-08-25", 2.50), ("2022-10-12", 3.00),
    ("2022-11-24", 3.25), ("2023-01-13", 3.50), ("2024-10-11", 3.25), ("2024-11-28", 3.00),
    ("2025-02-25", 2.75), ("2025-05-29", 2.50),
]
KR_DIV_BEFORE_2009 = 0.015  # KODEX200 배당 이력이 없는 기간의 코스피 배당수익률 가정 (연)


def _px(name):
    d = pd.read_csv(D / f"{name}.csv", index_col=0, parse_dates=True)
    d.columns = [c.lower() for c in d.columns]
    return d[["open", "high", "low", "close", "volume"]].astype(float)


def _daily(ann, days):
    """연율(소수)을 봉 사이 달력 일수만큼 복리로 나눈다."""
    return (1 + ann) ** (days / 365.0) - 1


def _finish(px, div_ann, cash_ann):
    px = px.copy()
    days = px.index.to_series().diff().dt.days.fillna(1).clip(upper=10).values
    px["days"] = days
    px["div"] = _daily(div_ann.reindex(px.index).ffill().bfill().values, days)
    px["cash"] = _daily(cash_ann.reindex(px.index).ffill().bfill().values, days)
    # 시가가 없거나 장중 범위를 벗어나면 종가로 대체
    bad = ~((px.open > 0) & (px.open <= px.high * 1.001) & (px.open >= px.low * 0.999))
    px.loc[bad, "open"] = px.close.shift(1)[bad]
    return px.dropna(subset=["open", "close"])


def us_cash():
    """미국 3개월 국채(^IRX, 할인수익률 %) → 연 수익률 소수."""
    r = _px("IRX").close
    r = r[(r > -1) & (r < 25)] / 100
    return r.resample("D").last().ffill()


WARMUP = 300  # 지표 준비 기간(봉). 이 기간은 평가에서 뺀다


def spx():
    px = _px("GSPC")  # 1928~ 전체. 지표 준비용. 평가는 1962년부터 (그 전은 시가 = 종가)
    s = pd.read_csv(D / "shiller_monthly.csv", index_col=0, parse_dates=True)
    y = (s.Dividend / s.SP500).dropna()          # 실러: 최근 12개월 배당 합 ÷ 월평균 지수
    y.index = y.index + pd.offsets.MonthEnd(0)   # 그 달 말부터 알려진 값으로 취급
    y = y.resample("D").last().ffill()
    return _finish(px, y, us_cash())


def kospi():
    px = _px("KS11").loc["1997-01-03":]
    k = pd.read_csv(D / "KODEX200.csv", index_col=0, parse_dates=True)
    ttm = (k.Div.rolling("365D").sum() / k.Close).loc["2009-06-01":]
    y = pd.concat([pd.Series(KR_DIV_BEFORE_2009, index=pd.date_range("1997-01-01", "2009-05-31")), ttm])
    y = y[~y.index.duplicated()].resample("D").last().ffill()
    r = pd.Series({pd.Timestamp(d): v / 100 for d, v in BOK_RATE}).resample("D").last().ffill()
    return _finish(px, y, r)


def btc():
    px = _px("BTC")
    return _finish(px, pd.Series(0.0, index=px.index), us_cash())


FULL = {"S&P500": spx, "KOSPI": kospi, "BTC": btc}
EVAL_START = {"S&P500": "1962-01-02"}


def eval_offset(name, full):
    """평가 시작 위치. 지표가 다 계산된 뒤부터 평가해야 '아직 신호가 없어 현금'인 착시가 없다."""
    i = WARMUP
    if name in EVAL_START:
        i = max(i, int(full.index.searchsorted(pd.Timestamp(EVAL_START[name]))))
    return i


def market(name):
    """(전체 데이터, 평가 시작 위치)."""
    full = FULL[name]()
    return full, eval_offset(name, full)


MARKETS = {k: (lambda k=k: (lambda f, i: f.iloc[i:])(*market(k))) for k in FULL}  # 평가 구간만


def check_spx_tr():
    """배당 근사가 맞는지 공식 총수익 지수(^SP500TR)와 비교한다."""
    p = MARKETS["S&P500"]().loc["1988-01-04":]
    mine = (p.close.pct_change().fillna(0) + p["div"]).add(1).cumprod()
    tr = _px("SP500TR").close.reindex(p.index).ffill()
    tr = tr / tr.iloc[0]
    yrs = (p.index[-1] - p.index[0]).days / 365.25
    cm, ct = mine.iloc[-1] ** (1 / yrs) - 1, tr.iloc[-1] ** (1 / yrs) - 1
    yearly = pd.DataFrame({"mine": mine.resample("YE").last().pct_change(),
                           "official": tr.resample("YE").last().pct_change()}).dropna()
    return cm, ct, (yearly.mine - yearly.official).abs().max()


if __name__ == "__main__":
    for k, f in MARKETS.items():
        p = f()
        yrs = (p.index[-1] - p.index[0]).days / 365.25
        print(f"{k:7s} {p.index[0].date()}~{p.index[-1].date()} {len(p)}봉  "
              f"연 배당 {p['div'].sum()/yrs:.2%}  연 현금이자 {p.cash.sum()/yrs:.2%}")
    cm, ct, mx = check_spx_tr()
    print(f"S&P500 총수익 검증 1988~: 내 계산 연 {cm:.3%}, 공식 TR 연 {ct:.3%}, 연도별 최대 차이 {mx:.2%}")
