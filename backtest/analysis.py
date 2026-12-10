"""v2 백테스트 전체 실행. 결과는 results/ 에 CSV 로 남는다.

실행: python3 analysis.py          (전체, 몇 분)
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from load import market
from engine import FAMILIES, COSTS, KR_STOCK_TAX, Cost, returns, buy_hold, metrics, label, drawdowns_in
from stats import bootstrap_ci, spa_test, deflated_sharpe, random_timing

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
_M = {k: market(k) for k in ("S&P500", "KOSPI", "BTC")}
PX = {k: f.iloc[i:] for k, (f, i) in _M.items()}   # 평가 구간


def sig(mk, fn, p):
    """지표는 준비 기간을 포함한 전체 데이터로 계산하고, 평가 구간만 잘라 쓴다."""
    f, i = _M[mk]
    return fn(f, **p)[i:]


def ppy(px):
    return len(px) / ((px.index[-1] - px.index[0]).days / 365.25)


def vol_matched(r_bh, cash, target_vol, ppy_):
    """단순 보유를 현금과 섞어 변동성을 target 에 맞춘다 (매일 비중 고정).
    '지표가 덜 잃은 건 그냥 덜 들고 있어서인가?'를 가리는 기준선."""
    w = min(1.0, target_vol / (r_bh.std(ddof=1) * np.sqrt(ppy_)))
    return w * r_bh + (1 - w) * cash, w


# ---------- A. v1 → v2 가정 분해 ----------
def decomposition():
    rows = []
    steps = [
        ("v1: 가격만, 이자 0, 편도 0.1%, 신호 당일 종가", dict(execution="same_close", use_div=False, use_cash=False), "v1"),
        ("+ 다음 날 시가 체결", dict(execution="open", use_div=False, use_cash=False), "v1"),
        ("+ 배당 포함", dict(execution="open", use_div=True, use_cash=False), "v1"),
        ("+ 현금 이자", dict(execution="open", use_div=True, use_cash=True), "v1"),
        ("+ 현실 비용 (변동성 비례 충격)", dict(execution="open", use_div=True, use_cash=True), "real"),
    ]
    for mk, px in PX.items():
        for s_i, (name, kw, cmode) in enumerate(steps):
            cost = Cost(fixed_slip=0.001) if cmode == "v1" else COSTS[mk]
            bh, _, _, _ = returns(px, np.ones(len(px), np.int8), cost, **kw)
            mb = metrics(bh, px)
            for fam, (fn, d, _) in FAMILIES.items():
                r, held, n, _ = returns(px, sig(mk, fn, d), cost, **kw)
                m = metrics(r, px)
                rows.append(dict(market=mk, step=s_i, step_name=name, family=fam,
                                 cagr=m["cagr"], bh_cagr=mb["cagr"], diff=m["cagr"] - mb["cagr"],
                                 mdd=m["mdd"], bh_mdd=mb["mdd"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "A_decomposition.csv", index=False)
    return df


# ---------- B. 기본값 상세 ----------
def main_table(sims=1000):
    rows, curves = [], {}
    for mk, px in PX.items():
        cost, P = COSTS[mk], ppy(px)
        bh = buy_hold(px, cost)
        mb = metrics(bh, px)
        rows.append(dict(market=mk, family="단순 보유", **mb, expo=1.0, trades_per_yr=0, cost_per_yr=0))
        curves[(mk, "단순 보유")] = bh
        lbh = np.log1p(bh)
        for fam, (fn, d, _) in FAMILIES.items():
            pos = sig(mk, fn, d)
            r, held, n, paid = returns(px, pos, cost)
            m = metrics(r, px, held)
            yrs = len(px) / P
            vm, w = vol_matched(bh, px["cash"].values, m["vol"], P)
            mv = metrics(vm, px)
            lo, hi, pr = bootstrap_ci(np.log1p(r) - lbh, P, B=1000)
            fin = lambda p_: np.prod(1 + returns(px, p_, cost)[0])
            rt = random_timing(held[1:].copy(), sims, 7, lambda p_: fin(np.r_[p_, p_[-1]]))
            pct = (rt < m["final"]).mean() if rt is not None else np.nan
            costx = {f"cagr_cost_x{x}": metrics(returns(px, pos, Cost(fee=cost.fee * x, spread=cost.spread * x, k=cost.k * x))[0], px)["cagr"]
                     for x in (0, 2, 3)}
            rows.append(dict(market=mk, family=fam, **m, trades_per_yr=n / yrs, cost_per_yr=paid / yrs,
                             vm_weight=w, vm_cagr=mv["cagr"], vm_mdd=mv["mdd"], vm_sharpe=mv["sharpe"],
                             logdiff_lo=lo, logdiff_hi=hi, boot_p_pos=pr, random_pct=pct, **costx))
            curves[(mk, fam)] = r
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "B_main.csv", index=False)
    pd.to_pickle(curves, OUT / "curves.pkl")
    return df


# ---------- C. 전체 격자 + 다중검정 ----------
def grid():
    rows, tests = [], []
    for mk, px in PX.items():
        cost, P = COSTS[mk], ppy(px)
        bh = buy_hold(px, cost)
        mb = metrics(bh, px)
        lbh, cash = np.log1p(bh), px["cash"].values
        D_ret, D_risk, names, sr_d = [], [], [], []
        for fam, (fn, d, g) in FAMILIES.items():
            for p in g:
                r, held, n, _ = returns(px, sig(mk, fn, p), cost)
                m = metrics(r, px, held)
                vm, _ = vol_matched(bh, cash, m["vol"], P)
                mv = metrics(vm, px)
                rows.append(dict(market=mk, family=fam, params=json.dumps(p), name=label(fam, p),
                                 default=(p == d), **m, d_cagr=m["cagr"] - mb["cagr"],
                                 d_sharpe=m["sharpe"] - mb["sharpe"], d_cagr_vm=m["cagr"] - mv["cagr"],
                                 d_mdd_vm=m["mdd"] - mv["mdd"]))
                D_ret.append(np.log1p(r) - lbh)
                D_risk.append(np.log1p(r) - np.log1p(vm))
                names.append(label(fam, p))
        for tag, D in (("수익: 단순 보유 대비", D_ret), ("위험조정: 같은 변동성의 보유 대비", D_risk)):
            D = np.column_stack(D)
            best, p1, pspa = spa_test(D, B=500)
            sr_all = D.mean(0) / D.std(0, ddof=1)
            sr, sr0, dsr = deflated_sharpe(D[:, best], D.shape[1], sr_all.var(ddof=1))
            tests.append(dict(market=mk, test=tag, n_configs=D.shape[1], best=names[best],
                              best_ann_logdiff=D[:, best].mean() * P, n_positive=int((D.mean(0) > 0).sum()),
                              p_single=p1, p_spa=pspa, best_ir=sr * np.sqrt(P), sr0_ann=sr0 * np.sqrt(P), dsr=dsr))
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "C_grid.csv", index=False)
    t = pd.DataFrame(tests)
    t.to_csv(OUT / "C_tests.csv", index=False)
    return g, t


# ---------- D. 워크포워드: 과거 10년 최고 설정을 다음 1년에 쓴다 ----------
def walk_forward(lookback=10):
    rows, curves = [], {}
    for mk, px in PX.items():
        cost, P = COSTS[mk], ppy(px)
        cash = px["cash"].values
        pos_all, ex_all = {}, {}
        for fam, (fn, d, g) in FAMILIES.items():
            for p in g:
                k = (fam, label(fam, p))
                pos_all[k] = sig(mk, fn, p)
                ex_all[k] = returns(px, pos_all[k], cost)[0] - cash
        yr = px.index.year.values
        years = sorted(set(yr))
        lb = 4 if mk == "BTC" else lookback  # 비트코인은 역사가 짧아 4년 학습
        start_y = years[0] + lb
        for scope in list(FAMILIES) + ["전체 중 최고"]:
            cand = [k for k in pos_all if scope == "전체 중 최고" or k[0] == scope]
            pos = np.zeros(len(px), np.int8)
            picks = []
            for y in range(start_y, years[-1] + 1):
                tr = (yr >= y - lb) & (yr < y)
                sc = {k: ex_all[k][tr].mean() / ex_all[k][tr].std(ddof=1) if ex_all[k][tr].std() > 0 else -np.inf for k in cand}
                best = max(sc, key=sc.get)
                te = yr == y
                pos[te] = pos_all[best][te]
                picks.append(f"{y}:{best[1]}")
            oos = yr >= start_y
            r, held, n, _ = returns(px, pos, cost)      # 전환 비용까지 포함해 전체로 계산
            bh = buy_hold(px, cost)
            po = px[oos]
            m, mb = metrics(r[oos], po, held[oos]), metrics(bh[oos], po)
            rows.append(dict(market=mk, scope=scope, oos_start=str(po.index[0].date()), cagr=m["cagr"],
                             bh_cagr=mb["cagr"], d_cagr=m["cagr"] - mb["cagr"], sharpe=m["sharpe"],
                             bh_sharpe=mb["sharpe"], mdd=m["mdd"], bh_mdd=mb["mdd"],
                             n_distinct=len(set(p.split(":")[1] for p in picks)), picks=" ".join(picks)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "D_walkforward.csv", index=False)
    return df


# ---------- E. 롤링 10년, F. 위기 구간 ----------
CRISES = {
    "S&P500": [("1973~74 오일쇼크", "1973-01-11", "1974-10-03"), ("1987 블랙먼데이", "1987-08-25", "1987-12-04"),
               ("2000~02 닷컴", "2000-03-24", "2002-10-09"), ("2007~09 금융위기", "2007-10-09", "2009-03-09"),
               ("2020 코로나", "2020-02-19", "2020-03-23"), ("2022 긴축", "2022-01-03", "2022-10-12")],
    "KOSPI": [("1997~98 외환위기", "1997-06-17", "1998-06-16"), ("2000 닷컴", "2000-01-04", "2000-12-22"),
              ("2008 금융위기", "2007-10-31", "2008-10-24"), ("2020 코로나", "2020-01-22", "2020-03-19"),
              ("2021~22 하락", "2021-06-25", "2022-09-30")],
    "BTC": [("2018 겨울", "2017-12-16", "2018-12-15"), ("2020.3 폭락", "2020-02-13", "2020-03-12"),
            ("2021~22 하락", "2021-11-08", "2022-11-21")],
}


def rolling_and_crises(win=10):
    curves = pd.read_pickle(OUT / "curves.pkl")
    roll, cr = [], []
    for mk, px in PX.items():
        idx = px.index
        bh = curves[(mk, "단순 보유")]
        eqb = pd.Series(np.cumprod(1 + bh), idx)
        for fam in FAMILIES:
            r = curves[(mk, fam)]
            eq = pd.Series(np.cumprod(1 + r), idx)
            m = eq.resample("ME").last()
            mb_ = eqb.resample("ME").last()
            n = win * 12
            if len(m) > n + 12:
                a = (m / m.shift(n)) ** (1 / win) - 1
                b = (mb_ / mb_.shift(n)) ** (1 / win) - 1
                ok = a.notna()
                roll.append(dict(market=mk, family=fam, windows=int(ok.sum()), win_share=float((a[ok] > b[ok]).mean()),
                                 median_diff=float((a - b)[ok].median()), worst_diff=float((a - b)[ok].min()),
                                 best_diff=float((a - b)[ok].max())))
            for nm, s, e in CRISES[mk]:
                cr.append(dict(market=mk, crisis=nm, family=fam, dd=drawdowns_in(r, idx, s, e),
                               bh_dd=drawdowns_in(bh, idx, s, e)))
    pd.DataFrame(roll).to_csv(OUT / "E_rolling10y.csv", index=False)
    pd.DataFrame(cr).to_csv(OUT / "F_crises.csv", index=False)
    return pd.DataFrame(roll), pd.DataFrame(cr)


# ---------- G. 가정 민감도 (불확실한 입력값) ----------
def sensitivity():
    rows = []
    px = PX["KOSPI"]
    fn = FAMILIES["골든크로스"][0]
    mk = "KOSPI"
    variants = {
        "기본 (ETF, 기준금리 이자)": (COSTS["KOSPI"], True),
        "현금 이자 0": (COSTS["KOSPI"], False),
        "주식 직접 매매 (매도세 연도별)": (Cost(fee=0.00015, spread=0.0005, k=0.02, tax_by_date=KR_STOCK_TAX), True),
        "2000년 이후만 (외환위기 금리 제외)": (COSTS["KOSPI"], True),
    }
    full = px
    for nm, (cost, use_cash) in variants.items():
        keep = full.index >= pd.Timestamp("2000-01-01") if nm.startswith("2000") else np.ones(len(full), bool)
        px = full[keep]
        bh = returns(px, np.ones(len(px), np.int8), cost, use_cash=use_cash)[0]
        mb = metrics(bh, px)
        for fam, (fn, d, _) in FAMILIES.items():
            r = returns(px, sig(mk, fn, d)[keep], cost, use_cash=use_cash)[0]
            m = metrics(r, px)
            rows.append(dict(market="KOSPI", variant=nm, family=fam, cagr=m["cagr"], bh_cagr=mb["cagr"],
                             diff=m["cagr"] - mb["cagr"], sharpe=m["sharpe"], bh_sharpe=mb["sharpe"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "G_sensitivity.csv", index=False)
    return df


if __name__ == "__main__":
    import sys, time
    todo = sys.argv[1:] or ["A", "B", "C", "D", "E", "G"]
    fns = dict(A=decomposition, B=main_table, C=grid, D=walk_forward, E=rolling_and_crises, G=sensitivity)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    for k in todo:
        t = time.time()
        out = fns[k]()
        print(f"\n===== {k} ({time.time()-t:.0f}s) =====")
        for o in (out if isinstance(out, tuple) else (out,)):
            print(o.round(4).to_string(max_rows=60))
