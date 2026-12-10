"""'이긴 것처럼 보이는 결과'가 우연인지 가려내는 도구들.

각 도구가 답하는 질문
  random_timing   : 같은 시간 동안 시장에 있고 같은 횟수로 드나들되, 시점만 무작위면?
                    → '타이밍 능력'만 떼어서 본다. 노출 비율 차이로 생기는 착시를 없앤다.
  bootstrap_ci    : 이 차이가 다른 역사(재표본)에서도 유지될까? → 신뢰구간
  spa_test        : 여러 설정을 시험해 가장 좋은 것을 골랐다면, 그 최고값도 우연으로 나올 수 있나?
                    (Hansen 2005, Superior Predictive Ability) → 다중검정 보정
  deflated_sharpe : 시험 횟수 N 을 감안하면 관측한 샤프가 0보다 클 확률은?
                    (Bailey & López de Prado 2014)
"""
import numpy as np
from scipy.stats import norm, skew, kurtosis


def stationary_idx(T, B, mean_block, rng):
    """Politis-Romano 정상 블록 부트스트랩 인덱스 (B × T).
    자기상관(추세, 변동성 군집)을 보존하려고 연속 구간을 통째로 뽑는다."""
    p = 1.0 / mean_block
    idx = np.empty((B, T), np.int64)
    idx[:, 0] = rng.integers(0, T, B)
    new = rng.random((B, T)) < p
    jumps = rng.integers(0, T, (B, T))
    for t in range(1, T):
        idx[:, t] = np.where(new[:, t], jumps[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def bootstrap_ci(d, ppy, B=2000, mean_block=60, seed=1):
    """일별 차이 d(전략 - 보유)의 연율 평균에 대한 95% 구간과 'd>0' 비율."""
    rng = np.random.default_rng(seed)
    idx = stationary_idx(len(d), B, mean_block, rng)
    m = d[idx].mean(1) * ppy
    return np.percentile(m, 2.5), np.percentile(m, 97.5), (m > 0).mean()


def spa_test(D, B=1000, mean_block=60, seed=2):
    """D: (T × K) 일별 성과 차이 (전략 k 로그수익 - 기준 로그수익).
    귀무가설: K 개 중 어느 것도 기준보다 기대 성과가 높지 않다.
    반환: (최고 설정 열 번호, 보정 전 p, SPA p)."""
    T, K = D.shape
    rng = np.random.default_rng(seed)
    mu = D.mean(0)
    sd = D.std(0, ddof=1) * np.sqrt(T) / np.sqrt(T)  # 일별 표준편차
    # 블록 부트스트랩으로 평균의 표준오차 추정
    idx = stationary_idx(T, B, mean_block, rng)
    boot = np.stack([D[i].mean(0) for i in idx])  # B × K
    omega = boot.std(0, ddof=1)
    omega = np.where(omega > 0, omega, np.inf)
    t_obs = (mu / omega).max()
    # Hansen 의 재중심화: 확실히 나쁜 전략은 귀무 분포를 부풀리지 않게 0 대신 평균을 둔다
    thr = -np.sqrt(2 * np.log(np.log(T))) * omega
    mu_c = np.where(mu >= thr, 0.0, mu)
    t_boot = ((boot - mu + mu_c) / omega).max(1)
    best = int(np.argmax(mu / omega))
    p_single = 1 - norm.cdf(mu[best] / omega[best])
    return best, p_single, float((t_boot >= t_obs).mean())


def deflated_sharpe(r, n_trials, sr_var):
    """r: 평가할 일별 초과수익. n_trials: 시험한 설정 수. sr_var: 시험한 설정들의 (일 단위) 샤프 분산.
    반환: (일 단위 샤프, 우연으로 기대되는 최고 샤프 SR0, DSR 확률)."""
    T = len(r)
    sr = r.mean() / r.std(ddof=1)
    g = 0.5772156649
    sr0 = np.sqrt(sr_var) * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e)))
    sk, ku = skew(r), kurtosis(r, fisher=False)
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2)
    return sr, sr0, norm.cdf(z)


def random_timing(held, sims, seed, fn):
    """보유 구간 길이들과 현금 구간 길이들을 각각 섞어서 다시 이어 붙인다.
    시장 노출 비율과 매매 횟수는 그대로이고, 시점만 무작위다.
    fn(pos) → 최종 성과 값. 반환: 시뮬레이션 성과 배열."""
    rng = np.random.default_rng(seed)
    n = len(held)
    cut = np.flatnonzero(np.diff(held)) + 1
    segs = np.split(held, cut)
    ins = np.array([len(s) for s in segs if s[0] == 1])
    outs = np.array([len(s) for s in segs if s[0] == 0])
    if len(ins) == 0 or len(outs) == 0:
        return None
    res = np.empty(sims)
    for q in range(sims):
        a, b = rng.permutation(ins), rng.permutation(outs)
        first_in = rng.random() < len(ins) / (len(ins) + len(outs))
        A, Bv, va = (a, b, 1) if first_in else (b, a, 0)
        pos = np.empty(n, np.int8)
        i = 0
        for m in range(max(len(A), len(Bv))):
            if m < len(A):
                pos[i:i + A[m]] = va; i += A[m]
            if m < len(Bv):
                pos[i:i + Bv[m]] = 1 - va; i += Bv[m]
        res[q] = fn(pos[:n])
    return res
