"""results/*.csv → charts/*.png (보고서와 영상용). 실행: python3 charts.py"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

R = Path(__file__).parent / "results"
C = Path(__file__).parent / "charts"
C.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "WenQuanYi Zen Hei", "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8a8a",
                     "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .8, "axes.axisbelow": True})
INK, MUT = "#191919", "#666666"
FAM = ["골든크로스", "이평선 위", "MACD", "볼린저", "RSI"]
COL = dict(zip(FAM, ["#257de0", "#00b894", "#f47230", "#ee7fac", "#6a4ce2"]))  # 검증된 기본 팔레트 슬롯
HOLD, GOLD = "#7a8698", "#a87a1f"
MK = ["S&P500", "KOSPI", "BTC"]
MKN = {"S&P500": "S&P500 1962~2026", "KOSPI": "코스피 1998~2026", "BTC": "비트코인 2015~2026"}


def save(fig, name, note):
    fig.text(0.01, 0.005, note, fontsize=8.5, color=MUT, ha="left", va="bottom")
    fig.savefig(C / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_decomposition():
    d = pd.read_csv(R / "A_decomposition.csv")
    steps = ["v1\n가정", "다음 날\n시가 체결", "+ 배당", "+ 현금\n이자", "+ 현실\n비용"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), sharey=False)
    for ax, mk in zip(axs, MK):
        x = d[d.market == mk]
        ends = {}
        for f in FAM:
            y = x[x.family == f].sort_values("step")["diff"].values * 100
            ax.plot(range(5), y, color=COL[f], lw=2, marker="o", ms=5, label=f)
            ends[f] = y[-1]
        lo, hi = ax.get_ylim()
        gap, placed = (hi - lo) * 0.055, []
        for f, v in sorted(ends.items(), key=lambda kv: kv[1]):  # 끝 라벨이 겹치지 않게 밀어 올림
            yv = v if not placed or v - placed[-1] >= gap else placed[-1] + gap
            placed.append(yv)
            ax.annotate(f"{v:+.1f}", (4, v), xytext=(4.15, yv), textcoords="data", va="center", fontsize=9, color=INK)
        ax.axhline(0, color=INK, lw=1)
        ax.set_xticks(range(5), steps, fontsize=9)
        ax.set_title(MKN[mk], fontsize=12, color=INK, loc="left")
        ax.set_xlim(-.3, 4.75)
    axs[0].set_ylabel("지표 - 단순 보유 (연복리 %p)")
    axs[0].legend(ncol=5, loc="upper left", bbox_to_anchor=(0, 1.22), frameon=False, fontsize=10)
    fig.suptitle("가정을 하나씩 현실로 바꿀 때 '지표 수익 - 단순 보유 수익' 연복리 차이", x=0.01, y=1.08, ha="left", fontsize=14, color=INK)
    save(fig, "01_decomposition.png", "0 위 = 지표가 보유보다 더 벌었음. 지표 기본값: 골든크로스 50/200, 이평 200, MACD 12/26/9, 볼린저 20/2, RSI 14 (30/70). 현실 비용: 수수료+스프레드+변동성 비례 충격(k=0.02).")


def fig_heatmap():
    g = pd.read_csv(R / "C_grid.csv")
    g = g[g.family == "골든크로스"].copy()
    g["f"] = g.params.map(lambda s: json.loads(s)["f"])
    g["s"] = g.params.map(lambda s: json.loads(s)["s"])
    cmap = LinearSegmentedColormap.from_list("div", ["#b5483a", "#f4f4f4", "#2f6f8f"])
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.6))
    for row, (col, ttl) in enumerate([("d_cagr", "단순 보유 대비 연복리 차이 (%p)"),
                                      ("d_cagr_vm", "같은 변동성으로 맞춘 보유 대비 연복리 차이 (%p)")]):
        for ax, mk in zip(axs[row], MK):
            p = g[g.market == mk].pivot(index="f", columns="s", values=col) * 100
            lim = max(1, np.nanmax(np.abs(p.values)))
            ax.imshow(p.values, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
            for i in range(p.shape[0]):
                for j in range(p.shape[1]):
                    v = p.values[i, j]
                    if v == v:
                        b = p.index[i] == 50 and p.columns[j] == 200
                        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=9.5,
                                color=INK, fontweight="bold" if b else "normal")
                        if b:
                            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=INK, lw=1.6))
            ax.set_xticks(range(p.shape[1]), p.columns)
            ax.set_yticks(range(p.shape[0]), p.index)
            ax.grid(False)
            ax.set_xlabel("긴 이평 (일)")
            if mk == "S&P500":
                ax.set_ylabel("짧은 이평 (일)")
            ax.set_title(f"{MKN[mk]}" if row == 0 else "", fontsize=12, loc="left", color=INK)
        axs[row][0].annotate(ttl, (0, 1.13 if row == 0 else 1.04), xycoords="axes fraction", fontsize=11.5, color=INK)
    fig.suptitle("골든크로스 짧은·긴 이평 조합 26개의 성과", x=0.01, y=1.04, ha="left", fontsize=14, color=INK)
    fig.tight_layout()
    save(fig, "02_goldencross_grid.png", "굵은 테두리 = 교과서 기본값 50/200. 파랑 = 지표가 나음, 빨강 = 보유가 나음. 아래 줄은 보유를 현금과 섞어 지표와 같은 변동성으로 맞춘 비교.")


def fig_equity():
    cv = pd.read_pickle(R / "curves.pkl")
    from load import MARKETS
    px = MARKETS['S&P500']()
    idx = px.index
    bh, gc = cv[("S&P500", "단순 보유")], cv[("S&P500", "골든크로스")]
    P = len(px) / ((idx[-1] - idx[0]).days / 365.25)
    w = min(1, gc.std() / bh.std())
    vm = w * bh + (1 - w) * px["cash"].values
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6.8), height_ratios=[2.2, 1], sharex=True)
    for r, nm, c, lw in [(bh, "단순 보유", HOLD, 1.6), (vm, f"보유 {w:.0%} + 현금 {1-w:.0%} (같은 변동성)", "#00b894", 1.6),
                         (gc, "골든크로스 50/200", "#257de0", 2.2)]:
        eq = np.cumprod(1 + r)
        a.plot(idx, eq, color=c, lw=lw, label=f"{nm}: 최종 {eq[-1]:,.0f}배, 최대 낙폭 {(eq / np.maximum.accumulate(eq) - 1).min():.0%}")
        dd = eq / np.maximum.accumulate(eq) - 1
        b.plot(idx, dd * 100, color=c, lw=1.2)
    a.set_yscale("log")
    a.set_ylabel("1에서 시작한 자산 (로그 눈금)")
    a.legend(frameon=False, loc="upper left")
    b.set_ylabel("고점 대비 낙폭 %")
    a.set_title("S&P500 1962~2026: 배당·현금 이자·비용 포함 자산 곡선과 낙폭", loc="left", fontsize=14, color=INK)
    save(fig, "03_spx_equity.png", "배당 재투자, 현금일 때 미국 3개월 국채 이자, 수수료 0.07%+스프레드+변동성 비례 충격, 신호 다음 날 시가 체결.")


def fig_rolling():
    cv = pd.read_pickle(R / "curves.pkl")
    from load import MARKETS
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    for ax, mk in zip(axs, MK):
        idx = MARKETS[mk]().index
        n = 5 if mk == "BTC" else 10
        b = pd.Series(np.cumprod(1 + cv[(mk, "단순 보유")]), idx).resample("ME").last()
        for f in ["골든크로스", "MACD"]:
            e = pd.Series(np.cumprod(1 + cv[(mk, f)]), idx).resample("ME").last()
            d = ((e / e.shift(12 * n)) ** (1 / n) - (b / b.shift(12 * n)) ** (1 / n)) * 100
            ax.plot(d.index, d.values, color=COL[f], lw=1.8, label=f)
        ax.axhline(0, color=INK, lw=1)
        ax.set_title(f"{MKN[mk].split()[0]} (직전 {n}년)", loc="left", fontsize=12, color=INK)
        import matplotlib.dates as mdates
        ax.xaxis.set_major_locator(mdates.YearLocator(2 if mk == "BTC" else (4 if mk == "KOSPI" else 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axs[0].set_ylabel("지표 - 보유 (연복리 %p)")
    axs[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.25), ncol=2)
    fig.suptitle("어느 시점에 시작했느냐에 따라 달라지는 승패: 롤링 구간 연복리 차이", x=0.01, y=1.1, ha="left", fontsize=14, color=INK)
    save(fig, "04_rolling.png", "각 점 = 그 달에 끝나는 직전 10년(비트코인 5년) 동안 지표와 단순 보유의 연복리 차이.")


if __name__ == "__main__":
    for f in (fig_decomposition, fig_heatmap, fig_equity, fig_rolling):
        try:
            f(); print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
