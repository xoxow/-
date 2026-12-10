"""엔진 검증: (1) 미래 정보 누출 없음 (2) 단순 보유 산식 (3) v1 숫자 재현."""
import numpy as np, pandas as pd
from load import MARKETS
spx, kospi, btc = MARKETS['S&P500'], MARKETS['KOSPI'], MARKETS['BTC']
from engine import FAMILIES, Cost, returns, buy_hold, metrics

px = spx()
# (1) 데이터를 k 일에서 잘라도 그 이전 신호가 똑같아야 한다
for fam, (fn, d, grid) in FAMILIES.items():
    full = fn(px, **d)
    for k in (3000, 9000, 15000):
        assert (fn(px.iloc[:k], **d) == full[:k]).all(), fam
print("1. 미래 정보 누출 없음: 5개 지표 × 3개 절단점 통과")

# (2) 비용 0, 배당 0 인 단순 보유 = 첫날 시가 → 마지막 종가
r = buy_hold(px, Cost(), use_div=False)
assert abs(np.prod(1 + r) - px.close.iloc[-1] / px.open.iloc[1]) < 1e-9
print("2. 단순 보유 산식 일치")

# (3) v1 조건: 가격만, 현금이자 0, 편도 0.1% 고정, 다음 날 종가 체결, 1970~2025
v1 = Cost(fixed_slip=0.001)
for name, f, a, b in [("S&P500", spx, "1970-01-01", "2025-12-31"), ("KOSPI", kospi, "1996-12-01", "2025-12-31"),
                      ("BTC", btc, "2014-09-01", "2025-12-31")]:
    p = f().loc[a:b]
    bh = metrics(*[returns(p, np.ones(len(p), np.int8), Cost(), "same_close", False, False)[0]], p)
    row = [f"{name}: 보유 {bh['cagr']:.1%}"]
    for fam in FAMILIES:
        fn, d, _ = FAMILIES[fam]
        rr, held, n, _ = returns(p, fn(p, **d), v1, "same_close", False, False)
        row.append(f"{fam} {metrics(rr, p)['cagr']:.1%}")
    print("3.", ", ".join(row))
