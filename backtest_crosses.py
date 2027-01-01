"""
均线金叉信号回测 (5 年)
=====================
问题: 在满足趋势模板的强势股里, 10/20 金叉 和 20/50 金叉 哪个有效?

做法
- 股票池 = 当前 scanner 股票池 (S&P 1500 + 全美市值 >= $20 亿). 注意: 有幸存者偏差, 绝对数值偏乐观, 组间对比更有参考价值.
- 6 年日线, 前 ~1 年给 200 日线和 52 周高低点预热, 信号期约 5 年.
- 信号当天必须满足完整趋势模板 6 条 + 流动性 (同 scanner).
- 高 RS = 当天 3M/6M 超额收益综合排名在全股票池前 20%.
- 结果 = 信号后 10/20/40/60 个交易日相对 SPY 的超额收益, 和 20 日内最大不利波动 (MAE).

用法: python3 backtest_crosses.py          (首次会下载 6 年数据, 缓存到 data/prices_6y.pkl)
      python3 backtest_crosses.py --cached
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

import scanner

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "prices_6y.pkl"
OUT = ROOT / "data" / "backtest_crosses.json"
H = [10, 20, 40, 60]
ETFS = {"SPY", "XLK", "XLC", "XLY", "XLP", "XLE", "XLF", "XLV", "XLI", "XLB", "XLRE", "XLU",
        "SMH", "IGV", "XBI", "KRE", "ITA", "XHB", "GDX", "XOP", "XRT"}


def load_prices(cached: bool) -> dict[str, pd.DataFrame]:
    if cached and CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    uni = scanner.build_universe()
    syms = sorted(set(uni) | {"SPY"})
    out = {}
    for i in range(0, len(syms), 150):
        batch = syms[i:i + 150]
        print(f"download {i // 150 + 1}/{(len(syms) + 149) // 150}", flush=True)
        for _ in range(2):
            try:
                df = yf.download(batch, period="6y", interval="1d", auto_adjust=True,
                                 group_by="ticker", threads=True, progress=False)
                break
            except Exception as e:  # noqa: BLE001
                print("retry", e)
                time.sleep(3)
        else:
            continue
        for s in batch:
            try:
                d = df[s][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                if len(d) > 300:
                    out[s] = d.astype("float32")
            except Exception:  # noqa: BLE001
                pass
    with open(CACHE, "wb") as f:
        pickle.dump(out, f)
    return out


def main():
    P = load_prices("--cached" in sys.argv)
    if "--download-only" in sys.argv:
        print(len(P), "stocks saved")
        return
    spy = P["SPY"]["Close"].astype(float)
    syms = [s for s in P if s not in ETFS]
    print(f"{len(syms)} stocks, {spy.index[0].date()} → {spy.index[-1].date()}")

    closes = pd.DataFrame({s: P[s]["Close"] for s in syms}).reindex(spy.index).astype(float)
    sp_r = lambda n: spy / spy.shift(n) - 1  # noqa: E731
    ex3 = (closes / closes.shift(63) - 1).sub(sp_r(63), axis=0)
    ex6 = (closes / closes.shift(126) - 1).sub(sp_r(126), axis=0)
    rsp = 0.6 * ex3.rank(axis=1, pct=True) + 0.4 * ex6.rank(axis=1, pct=True)
    fwd_spy = {h: spy.shift(-h) / spy - 1 for h in H}

    events = []  # (signal, date, year, fwd..., mae20)
    rng = np.random.default_rng(0)
    for s in syms:
        d = P[s].reindex(spy.index)
        c, h, l, v = (d[k].astype(float) for k in ("Close", "High", "Low", "Volume"))
        if c.notna().sum() < 320:
            continue
        m10, m20, m50, m200 = (c.rolling(n).mean() for n in (10, 20, 50, 200))
        hi52, lo52 = h.rolling(252).max(), l.rolling(252).min()
        trend = ((c > m50) & (m50 > m200) & (m200 > m200.shift(21)) & (c >= 1.3 * lo52) & (c >= 0.75 * hi52)
                 & ((c / c.shift(126) - 1) > sp_r(126)) & (c >= 10) & ((c * v).rolling(50).mean() >= 2e7))
        hirs = rsp[s] >= 0.8
        ext = (c / m50 - 1) > 0.25
        x1020 = (m10 > m20) & (m10.shift(1) <= m20.shift(1))
        x2050 = (m20 > m50) & (m20.shift(1) <= m50.shift(1))
        brk = (c > h.shift(1).rolling(20).max()) & (v > 1.5 * v.rolling(50).mean())
        fwd = np.column_stack([((c.shift(-k) / c - 1) - fwd_spy[k]).values for k in H])
        mae = (l[::-1].rolling(20, min_periods=20).min()[::-1].shift(-1) / c - 1).values  # 未来 20 日最低点
        sigs = {
            "基准: 趋势股任意一天": trend,
            "基准: 趋势+高RS任意一天": trend & hirs,
            "10/20 金叉": trend & x1020,
            "10/20 金叉 + 高RS": trend & hirs & x1020,
            "10/20 金叉 + 高RS + 20在50上": trend & hirs & x1020 & (m20 > m50),
            "20/50 金叉": trend & x2050,
            "20/50 金叉 + 高RS": trend & hirs & x2050,
            "20/50 金叉 + 高RS + 未延伸": trend & hirs & x2050 & ~ext,
            "放量突破20日高 + 高RS": trend & hirs & brk,
        }
        valid = np.arange(len(c)) >= 260
        valid &= np.arange(len(c)) < len(c) - max(H)
        for name, mask in sigs.items():
            idx = np.where(mask.fillna(False).values & valid)[0]
            if name.startswith("基准"):
                idx = idx[rng.random(len(idx)) < 0.1]  # 抽样 10%
            for i in idx:
                events.append((name, c.index[i], *fwd[i], mae[i]))

    cols = ["sig", "date"] + [f"f{h}" for h in H] + ["mae20"]
    E = pd.DataFrame(events, columns=cols).dropna()
    E["year"] = E["date"].dt.year
    order = list(dict.fromkeys(E["sig"]))

    def stats(g):
        r = {"n": len(g), "dates": g["date"].nunique()}
        for h in H:
            x = g[f"f{h}"]
            r[f"mean{h}"], r[f"med{h}"], r[f"win{h}"] = x.mean(), x.median(), (x > 0).mean()
        r["mae_med"] = g["mae20"].median()
        # 按日期聚类后的 t 值 (同一天大量股票一起出信号, 不能当独立样本)
        daily = g.groupby("date")["f40"].mean()
        r["t40_clustered"] = daily.mean() / (daily.std(ddof=1) / np.sqrt(len(daily))) if len(daily) > 2 else np.nan
        return r

    print(f"\n信号期 {E['date'].min().date()} → {E['date'].max().date()}")
    print(f"{'信号':<26}{'次数':>7}{'天数':>6}  " + "  ".join(f"{h}日 均/中/胜" for h in H) + "   20日MAE中位  t40(按日聚类)")
    summary = {}
    for name in order:
        r = stats(E[E.sig == name])
        summary[name] = r
        print(f"{name:<26}{r['n']:>7}{r['dates']:>6}  "
              + "  ".join(f"{r[f'mean{h}'] * 100:+5.1f}/{r[f'med{h}'] * 100:+5.1f}/{r[f'win{h}'] * 100:3.0f}%" for h in H)
              + f"   {r['mae_med'] * 100:+5.1f}%      {r['t40_clustered']:+.2f}")

    print("\n按年份 (40 日超额 均值 / 中位 / 胜率 / 次数)")
    years = sorted(E["year"].unique())
    print(f"{'信号':<26}" + "".join(f"{y:>22}" for y in years))
    by_year = {}
    for name in order:
        g = E[E.sig == name]
        cells = []
        by_year[name] = {}
        for y in years:
            gy = g[g.year == y]
            if len(gy) < 15:
                cells.append(f"{'n<15':>22}")
                continue
            by_year[name][int(y)] = {"mean": gy.f40.mean(), "med": gy.f40.median(), "win": (gy.f40 > 0).mean(), "n": len(gy)}
            cells.append(f"{gy.f40.mean() * 100:+6.1f}/{gy.f40.median() * 100:+5.1f}/{(gy.f40 > 0).mean() * 100:3.0f}%/{len(gy):>4}")
        print(f"{name:<26}" + "".join(cells))

    OUT.write_text(json.dumps({"summary": summary, "by_year": by_year,
                               "period": [str(E['date'].min().date()), str(E['date'].max().date())]},
                              ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
