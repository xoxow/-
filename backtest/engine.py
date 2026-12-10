"""지표 신호 → 포지션 → 일별 수익률. 미래 정보를 쓰지 않도록 시점을 엄격히 나눈다.

시점 규칙
  t일 종가까지의 정보로 신호 pos[t] 를 만든다.
  그 신호는 t+1일 시가에 체결된다. 그래서 t+1일 하루의 수익은
    계속 보유 : close[t+1]/close[t] - 1 + 배당
    새로 매수 : 현금이자(밤사이) 없이 close[t+1]/open[t+1] - 1 + 배당
    새로 매도 : open[t+1]/close[t] - 1  (시가에 팔고 나머지 하루는 현금)
    계속 현금 : 현금 이자
  비용은 체결하는 그 봉에서 곱으로 뺀다.

비용 모델 (편도)
  매수 : 수수료 + 스프레드 절반 + 충격
  매도 : 수수료 + 매도 세금 + 스프레드 절반 + 충격
  충격 = k × (어제까지 20봉 일간 변동성). 시장이 거칠수록 비싸진다.
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


# ---------- 지표 (모두 t일 종가까지의 정보만 사용) ----------
def sma(x, n):
    return x.rolling(n, min_periods=n).mean()


def ema(x, n):
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(x, n):
    d = x.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn)


def hold_rule(cond):
    """조건이 참인 동안 보유. 지표가 아직 계산되지 않은 구간은 현금."""
    return cond.fillna(False).astype(np.int8).values


def signal_rule(buy, sell):
    """현금일 때 buy 가 참이면 사고, 보유 중 sell 이 참이면 판다."""
    b, s = buy.fillna(False).values, sell.fillna(False).values
    out = np.zeros(len(b), np.int8)
    p = 0
    for i in range(len(b)):
        if not p and b[i]:
            p = 1
        elif p and s[i]:
            p = 0
        out[i] = p
    return out


def gc(px, f, s):
    c = px.close
    return hold_rule(sma(c, f) > sma(c, s))


def ma(px, n):
    c = px.close
    return hold_rule(c > sma(c, n))


def rsi_rule(px, n, lo, hi):
    r = rsi(px.close, n)
    return signal_rule(r < lo, r > hi)


def macd(px, f, s, g):
    c = px.close
    m = ema(c, f) - ema(c, s)
    return hold_rule(m > ema(m, g))


def bb(px, n, k):
    c = px.close
    m, sd = sma(c, n), c.rolling(n, min_periods=n).std()
    return signal_rule(c < m - k * sd, c > m + k * sd)


# 교과서 기본값(첫 번째)과 민감도 격자. 기본값은 결과를 보기 전에 고정한 것이다.
FAMILIES = {
    "골든크로스": (gc, dict(f=50, s=200),
               [dict(f=f, s=s) for f in (10, 20, 30, 50, 75, 100) for s in (100, 150, 200, 250, 300) if f < s]),
    "이평선 위": (ma, dict(n=200), [dict(n=n) for n in (20, 50, 100, 150, 200, 250)]),
    "RSI": (rsi_rule, dict(n=14, lo=30, hi=70),
            [dict(n=n, lo=lo, hi=hi) for n in (7, 14, 21) for lo in (20, 25, 30, 35) for hi in (65, 70, 75, 80)]),
    "MACD": (macd, dict(f=12, s=26, g=9),
             [dict(f=f, s=s, g=g) for f in (8, 12, 16) for s in (21, 26, 35) for g in (5, 9, 12)]),
    "볼린저": (bb, dict(n=20, k=2.0), [dict(n=n, k=k) for n in (10, 20, 30, 50) for k in (1.5, 2.0, 2.5)]),
}


def label(fam, p):
    return fam + "(" + ",".join(str(v) for v in p.values()) + ")"


# ---------- 비용 ----------
@dataclass
class Cost:
    fee: float = 0.0        # 편도 수수료
    tax: float = 0.0        # 매도 세금 (소수)
    spread: float = 0.0     # 호가 간격 전체 (절반을 편도로 냄)
    k: float = 0.0          # 충격 계수: 편도 비용 += k × 20봉 일간 변동성
    fixed_slip: float = 0.0 # 고정 슬리피지 (v1 재현용)
    tax_by_date: list = field(default_factory=list)  # [(시작일, 세율)] 이 있으면 tax 대신 사용

    def arrays(self, px):
        r = np.log(px.close).diff()
        vol = r.rolling(20, min_periods=20).std().shift(1)  # 어제까지 정보
        vol = vol.fillna(r.std()).values
        base = self.fee + self.spread / 2 + self.fixed_slip + self.k * vol
        tax = np.full(len(px), self.tax)
        for d, t in self.tax_by_date:
            tax[px.index >= pd.Timestamp(d)] = t
        return base, base + tax


# 현실 비용 기본값 (소액 개인 주문 기준).
# 충격 계수 k=0.02: 평소 변동성(주식 1%, 코인 3%)에서 편도 0.02~0.06%, 폭락기(변동성 3~4배)엔 그만큼 커진다.
# 큰 주문은 √(주문량/거래량)에 비례해 커지므로 analysis 에서 비용 ×2, ×3 시나리오를 따로 본다.
COSTS = {
    # 국내 증권사로 미국 지수 ETF(SPY 등) 매매: 수수료 0.07%, 스프레드 0.01%
    "S&P500": Cost(fee=0.0007, spread=0.0001, k=0.02),
    # 코스피 지수 ETF(KODEX200 등) 매매: 수수료 0.015%, ETF 는 증권거래세 면제, 스프레드 0.03%
    "KOSPI": Cost(fee=0.00015, spread=0.0003, k=0.02),
    # 국내 원화 거래소: 수수료 0.05%, 스프레드 0.02%
    "BTC": Cost(fee=0.0005, spread=0.0002, k=0.02),
}
# 코스피를 ETF 가 아니라 주식 바스켓으로 산다고 보면 붙는 매도세 (증권거래세+농특세)
KR_STOCK_TAX = [("1997-01-01", 0.003), ("2019-06-03", 0.0025), ("2021-01-01", 0.0023),
                ("2023-01-01", 0.0020), ("2024-01-01", 0.0018), ("2025-01-01", 0.0015),
                ("2026-01-01", 0.0020)]


# ---------- 수익률 계산 ----------
def returns(px, pos, cost, execution="open", use_div=True, use_cash=True):
    """pos[t]: t일 종가 기준 신호. 반환: 일별 수익률(넘파이), 보유 여부, 체결 횟수, 낸 비용 합."""
    c, o = px.close.values, px.open.values
    dv = px["div"].values if use_div else np.zeros(len(px))
    ca = px["cash"].values if use_cash else np.zeros(len(px))
    cb, cs = cost.arrays(px)
    held = np.zeros(len(px), np.int8)
    held[1:] = pos[:-1]
    prev = np.zeros(len(px), np.int8)
    prev[1:] = held[:-1]
    cc = np.ones(len(px))
    cc[1:] = c[1:] / c[:-1]
    if execution == "open":
        enter = c / o
        exitr = np.ones(len(px))
        exitr[1:] = o[1:] / c[:-1]
    elif execution == "close":  # 다음 봉 종가 체결: 진입일 수익 없음, 청산일은 하루치 다 받음
        enter = np.ones(len(px))
        exitr = cc
    else:  # "same_close" (v1): 신호를 낸 그 종가에 체결. 실제로는 불가능에 가까운 낙관적 가정
        enter = cc
        exitr = 1 + ca
    h, p = held.astype(bool), prev.astype(bool)
    buy, sell = h & ~p, ~h & p
    g = np.where(h & p, cc + dv, np.where(buy, enter + dv, np.where(sell, exitr, 1 + ca)))
    g = g * np.where(buy, 1 - cb, 1) * np.where(sell, 1 - cs, 1)
    g[0] = 1.0
    return g - 1, held, int(buy.sum() + sell.sum()), float(cb[buy].sum() + cs[sell].sum())


def buy_hold(px, cost, use_div=True):
    pos = np.ones(len(px), np.int8)
    pos[0] = 1
    r, held, _, _ = returns(px, pos, cost, use_div=use_div, use_cash=True)
    return r


# ---------- 성과 지표 ----------
def metrics(r, px, held=None):
    eq = np.cumprod(1 + r)
    yrs = (px.index[-1] - px.index[0]).days / 365.25
    ppy = len(r) / yrs
    ex = r - px["cash"].values
    sd = ex.std(ddof=1)
    dd = eq / np.maximum.accumulate(eq) - 1
    out = dict(final=eq[-1], cagr=eq[-1] ** (1 / yrs) - 1, vol=r.std(ddof=1) * np.sqrt(ppy),
               sharpe=ex.mean() / sd * np.sqrt(ppy) if sd > 0 else np.nan, mdd=dd.min())
    out["calmar"] = out["cagr"] / -out["mdd"] if out["mdd"] < 0 else np.nan
    if held is not None:
        out["expo"] = held.mean()
    return out


def drawdowns_in(r, idx, start, end):
    """주어진 구간 안에서의 최대 낙폭 (그 구간 시작 시점 고점 기준)."""
    m = (idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))
    eq = np.cumprod(1 + r[m])
    return (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min()
