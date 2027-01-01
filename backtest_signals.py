"""
趋势股买入信号 & 组合回测 (5 年)
=================================================
所有信号都要求当天满足完整趋势模板 6 条 + 流动性 + 高 RS (3M/6M 超额综合排名前 20%), 除非另注.

两套评估:
  A. 前瞻超额 — 信号后 20/40/60 日收益 减 同期全股票池等权平均 (横截面去均值, 去掉大盘/大小盘风格影响)
  B. 交易模拟 — 信号次日开盘买 (收盘后才看得到信号); 跌 8% 止损, 跳空低开就按开盘价成交;
     收盘跌破 50 日线则次日开盘卖; 最长持有 60 日; 买卖各扣 0.1% 成本
     (旧版假设信号日收盘就买到、止损必定成交在 -8%, 结果偏乐观; 留作对照列)
另外:
  - t40 按日期聚类 (同一天很多股票同时出信号, 不能当独立样本)
  - 分年份看稳定性
  - RS 分档: 只按 RS 选股、不择时, 看 RS 本身有没有用

注意: 股票池是当前存活的股票 (幸存者偏差), 绝对收益偏乐观; 信号之间的对比更可信.
用法: python3 backtest_signals.py   (需要先跑过 backtest_crosses.py 生成 data/prices_6y.pkl)
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
P = pickle.load(open(ROOT / "data" / "prices_6y.pkl", "rb"))
OUT = ROOT / "data" / "backtest_signals.json"
H = [20, 40, 60]
ETFS = {"SPY", "XLK", "XLC", "XLY", "XLP", "XLE", "XLF", "XLV", "XLI", "XLB", "XLRE", "XLU",
        "SMH", "IGV", "XBI", "KRE", "ITA", "XHB", "GDX", "XOP", "XRT"}
STOP, MAXHOLD, COST = 0.08, 60, 0.001
SP1500 = {s for s, v in json.loads(max((ROOT / "data" / "local" / "universe.json", ROOT / "data" / "universe.json"),
          key=lambda f: f.stat().st_mtime if f.exists() else 0).read_text())["symbols"].items() if v["index"].startswith("SP")}

spy = P["SPY"]["Close"].astype(float)
syms = [s for s in P if s not in ETFS]
idx = spy.index
closes = pd.DataFrame({s: P[s]["Close"] for s in syms}).reindex(idx).astype(float)
sp_r = lambda n: spy / spy.shift(n) - 1  # noqa: E731
ex3 = (closes / closes.shift(63) - 1).sub(sp_r(63), axis=0)
ex6 = (closes / closes.shift(126) - 1).sub(sp_r(126), axis=0)
RSP = 0.6 * ex3.rank(axis=1, pct=True) + 0.4 * ex6.rank(axis=1, pct=True)
# 全股票池等权前瞻收益 (基准)
EW = {h: (closes.shift(-h) / closes - 1).clip(-0.9, 5).mean(axis=1) for h in H}

rng = np.random.default_rng(0)
events = []


def first(mask: pd.Series, n: int = 5) -> pd.Series:
    """信号首次出现 (前 n 天没出现过), 避免同一段行情重复计数."""
    m = mask.fillna(False)
    return m & ~m.shift(1).rolling(n, min_periods=1).max().fillna(0).astype(bool)


for s in syms:
    d = P[s].reindex(idx)
    o, c, h, l, v = (d[k].astype(float) for k in ("Open", "Close", "High", "Low", "Volume"))
    if c.notna().sum() < 320:
        continue
    m10, m20, m50, m200 = (c.rolling(n).mean() for n in (10, 20, 50, 200))
    hi52, lo52 = h.rolling(252).max(), l.rolling(252).min()
    trend = ((c > m50) & (m50 > m200) & (m200 > m200.shift(21)) & (c >= 1.3 * lo52) & (c >= 0.75 * hi52)
             & ((c / c.shift(126) - 1) > sp_r(126)) & (c >= 10) & ((c * v).rolling(50).mean() >= 2e7))
    rsp = RSP[s]
    hirs = rsp >= 0.8
    vol50 = v.rolling(50).mean().shift(1)
    up = c > c.shift(1)

    x1020 = (m10 > m20) & (m10.shift(1) <= m20.shift(1))
    x2050 = (m20 > m50) & (m20.shift(1) <= m50.shift(1))
    x2050_10d = x2050.rolling(10, min_periods=1).max().fillna(0).astype(bool)
    brk20 = (c > h.shift(1).rolling(20).max()) & (v > 1.5 * vol50)
    # 平台突破: 前 40 日振幅 <= 20%, 首次收盘站上平台高点, 放量
    bh, bl = h.shift(1).rolling(40).max(), l.shift(1).rolling(40).min()
    base_brk = ((bh - bl) / bh <= 0.20) & (c > bh) & (c.shift(1) <= bh) & (v > 1.5 * vol50)
    # 52 周新高突破 (放量, 首次)
    p52 = h.shift(1).rolling(252).max()
    nh_brk = (c > p52) & (c.shift(1) <= p52.shift(1)) & (v > 1.5 * vol50)
    # VCP / 窄幅整理后突破: 前 10 日振幅 <= 10% 且缩量, 今天放量突破 10 日高
    rng10 = (h.rolling(10).max() - l.rolling(10).min()) / c
    tight = (rng10.shift(1) <= 0.10) & (v.rolling(10).mean().shift(1) < 0.8 * vol50)
    vcp = tight & (c > h.shift(1).rolling(10).max()) & (v > 1.3 * vol50)
    # Pocket pivot: 上涨日成交量 > 前 10 日最大下跌日量, 收在 10 日线附近 (0~4%)
    dnv = v.where(c < c.shift(1)).shift(1).rolling(10, min_periods=1).max()
    pp = up & (v > dnv) & (c > m10) & (c / m10 - 1 <= 0.04)
    # 强势跳空: 全天在前一日最高价之上, 涨 >= 4%, 量 >= 2 倍
    gap = (l > h.shift(1)) & (c / c.shift(1) - 1 >= 0.04) & (v > 2 * vol50)
    # 回踩 20 日线: 近 10 日曾高于 20MA 5% 以上, 今天低点碰到 20MA(1%内), 收在 20MA 上且收涨
    pb20 = ((h.rolling(10).max().shift(1) / m20.shift(1) - 1) >= 0.05) & (l <= m20 * 1.01) & (c > m20) & up
    # 首次回踩 50 日线: 前 10 日低点都在 50MA 2% 以上
    pb50 = (l <= m50 * 1.01) & (c > m50) & up & ((l.shift(1).rolling(10).min() / m50.shift(1)) > 1.02)
    # RS 线 (股价/SPY) 创 52 周新高, 股价自己还离高点 >= 5% = "RS 先行"
    rsl = c / spy
    rsl_nh = rsl >= rsl.shift(1).rolling(252).max()
    rs_lead = rsl_nh & (c < 0.95 * hi52)

    base = trend & hirs
    sigs = {
        "基准: 趋势+高RS 任意一天": base,
        "10/20 金叉": base & x1020,
        "20/50 金叉": base & x2050,
        "放量突破 20 日高": base & first(brk20),
        "★20/50金叉(10日内)+放量突破": base & x2050_10d & first(brk20),
        "平台突破 (40日振幅≤20%)": base & base_brk,
        "52 周新高突破 (放量)": base & nh_brk,
        "52周新高突破 + RS线同步新高": base & nh_brk & rsl_nh,
        "窄幅整理(VCP)后突破": base & first(vcp),
        "Pocket pivot": base & first(pp),
        "强势跳空 (≥4%, 2倍量)": base & gap,
        "回踩 20 日线收回": base & first(pb20),
        "首次回踩 50 日线": base & first(pb50),
        "RS 线先创新高": base & first(rs_lead, 10),
        "平台突破 + 20/50金叉(10日内)": base & base_brk & x2050_10d,
        "VCP突破 + RS线新高": base & first(vcp) & rsl_nh,
    }
    valid = np.zeros(len(c), bool)
    valid[260:len(c) - MAXHOLD - 2] = True
    oa, ca, la, m50a = o.values, c.values, l.values, m50.values
    fw = {hh: (c.shift(-hh) / c - 1 - EW[hh]).values for hh in H}

    def trade(i):
        e = oa[i + 1]
        for k in range(i + 1, i + 1 + MAXHOLD):
            px = None
            if k > i + 1 and oa[k] <= e * (1 - STOP):
                px = oa[k]  # 跳空跌破止损: 只能按开盘价出
            elif la[k] <= e * (1 - STOP):
                px = e * (1 - STOP)
            elif ca[k] < m50a[k]:
                px = oa[k + 1]
            if px is not None:
                return px * (1 - COST) / (e * (1 + COST)) - 1, k - i
        return ca[i + MAXHOLD] * (1 - COST) / (e * (1 + COST)) - 1, MAXHOLD

    def trade_old(i):
        e = ca[i]
        for j in range(1, MAXHOLD + 1):
            k = i + j
            if la[k] <= e * (1 - STOP):
                return -STOP, j
            if ca[k] < m50a[k]:
                return ca[k] / e - 1, j
        return ca[i + MAXHOLD] / e - 1, MAXHOLD

    for name, mask in sigs.items():
        ii = np.where(mask.fillna(False).values & valid)[0]
        if name.startswith("基准"):
            ii = ii[rng.random(len(ii)) < 0.1]
        for i in ii:
            tr, hold = trade(i)
            events.append((name, idx[i], *[fw[hh][i] for hh in H], tr, hold, rsp.iloc[i], trade_old(i)[0], s in SP1500))
    # RS 分档 (只要在趋势模板里, 按 RS 选, 不择时; 抽样 10%)
    ii = np.where(trend.fillna(False).values & valid & (rng.random(len(c)) < 0.1))[0]
    for i in ii:
        tr, hold = trade(i)
        r = rsp.iloc[i]
        b = ("RS <50%" if r < 0.5 else "RS 50-70%" if r < 0.7 else "RS 70-80%" if r < 0.8
             else "RS 80-90%" if r < 0.9 else "RS 90-95%" if r < 0.95 else "RS 95%+")
        events.append(("分档|" + b, idx[i], *[fw[hh][i] for hh in H], tr, hold, r, trade_old(i)[0], s in SP1500))

cols = ["sig", "date"] + [f"f{h}" for h in H] + ["trade", "hold", "rs", "old", "sp"]
E = pd.DataFrame(events, columns=cols).dropna(subset=["f60", "trade"])
E["year"] = E["date"].dt.year


def stats(g):
    t = g["trade"]
    wins, losses = t[t > 0], t[t <= 0]
    daily = g.groupby("date")["f40"].mean()
    tt = daily.mean() / (daily.std(ddof=1) / np.sqrt(len(daily))) if len(daily) > 2 else np.nan
    return {
        "n": len(g), "dates": g["date"].nunique(),
        **{f"m{h}": g[f"f{h}"].mean() for h in H},
        "med40": g["f40"].median(), "win40": (g["f40"] > 0).mean(), "t40": tt,
        "tr_exp": t.mean(), "tr_win": (t > 0).mean(), "tr_avgw": wins.mean(), "tr_avgl": losses.mean(),
        "tr_pf": wins.sum() / -losses.sum() if len(losses) and losses.sum() < 0 else np.nan,
        "hold": g["hold"].mean(),
    }


def show(names, title):
    print(f"\n{title}")
    print(f"{'信号':<30}{'次数':>6}{'天数':>6} | {'20日':>6}{'40日':>6}{'60日':>6}{'40中位':>7}{'40胜率':>6}{'t40':>6} |"
          f" {'期望':>6}{'胜率':>5}{'均赢':>6}{'均亏':>6}{'盈亏比':>6}{'持有':>5}")
    out = {}
    for n in names:
        g = E[E.sig == n]
        if len(g) < 30:
            print(f"{n:<30}{len(g):>6}  样本太少")
            continue
        r = stats(g)
        out[n] = r
        print(f"{n:<30}{r['n']:>6}{r['dates']:>6} | {r['m20']*100:+6.1f}{r['m40']*100:+6.1f}{r['m60']*100:+6.1f}"
              f"{r['med40']*100:+7.1f}{r['win40']*100:5.0f}%{r['t40']:+6.2f} | {r['tr_exp']*100:+6.2f}{r['tr_win']*100:4.0f}%"
              f"{r['tr_avgw']*100:+6.1f}{r['tr_avgl']*100:+6.1f}{r['tr_pf']:6.2f}{r['hold']:5.0f}")
    return out


sig_names = [n for n in dict.fromkeys(E.sig) if not n.startswith("分档|")]
res = show(sig_names, "A. 前瞻超额 (vs 全股票池等权)  |  B. 交易模拟 (次日开盘买, -8% 止损含跳空, 破 50MA 次日走, 最长 60 日, 含成本)")
bands = ["分档|RS <50%", "分档|RS 50-70%", "分档|RS 70-80%", "分档|RS 80-90%", "分档|RS 90-95%", "分档|RS 95%+"]
res_b = show(bands, "RS 分档 (趋势模板内, 不择时)")

years = sorted(E.year.unique())
print("\n分年份: 40 日超额均值 (次数)  — 看是不是每年都成立")
print(f"{'信号':<30}" + "".join(f"{y:>14}" for y in years) + f"{'正年份':>8}")
by_year = {}
for n in sig_names + bands:
    g = E[E.sig == n]
    cells, pos, tot = [], 0, 0
    by_year[n] = {}
    for y in years:
        gy = g[g.year == y]
        if len(gy) < 20:
            cells.append(f"{'—':>14}")
            continue
        m = gy.f40.mean()
        by_year[n][int(y)] = {"m40": m, "n": len(gy), "trade": gy.trade.mean()}
        pos += m > 0
        tot += 1
        cells.append(f"{m*100:+7.1f}% ({len(gy):>4})")
    print(f"{n:<30}" + "".join(cells) + f"{pos:>5}/{tot}")

OUT.write_text(json.dumps({"signals": res, "rs_bands": res_b, "by_year": by_year}, ensure_ascii=False, indent=1, default=float))

# ---- 大盘环境拆分: SPY 在 50 日线和 200 日线上方 = 顺风; 否则 = 逆风
spy_m50, spy_m200 = spy.rolling(50).mean(), spy.rolling(200).mean()
regime = ((spy > spy_m50) & (spy > spy_m200)).rename("bull")
E["bull"] = E["date"].map(regime)
print("\n大盘环境拆分 (SPY 同时在 50MA/200MA 上方 = 顺风)")
print(f"{'信号':<30}{'顺风次数':>8}{'40日':>7}{'期望':>7}{'盈亏比':>7} |{'逆风次数':>8}{'40日':>7}{'期望':>7}{'盈亏比':>7}")
reg_out = {}
for n in sig_names + bands:
    g = E[E.sig == n]
    cells = []
    reg_out[n] = {}
    for flag in (True, False):
        gg = g[g.bull == flag]
        if len(gg) < 30:
            cells.append(f"{len(gg):>8}{'—':>7}{'—':>7}{'—':>7}")
            continue
        t = gg.trade
        pf = t[t > 0].sum() / -t[t <= 0].sum()
        reg_out[n]["bull" if flag else "bear"] = {"n": len(gg), "m40": gg.f40.mean(), "exp": t.mean(), "pf": pf}
        cells.append(f"{len(gg):>8}{gg.f40.mean()*100:+7.1f}{t.mean()*100:+7.2f}{pf:7.2f}")
    print(f"{n:<30}{cells[0]} |{cells[1]}")
print(f"\n顺风天数占比: {regime.loc[E.date.min():E.date.max()].mean()*100:.0f}%")
OUT.write_text(json.dumps({"signals": res, "rs_bands": res_b, "by_year": by_year, "regime": reg_out}, ensure_ascii=False, indent=1, default=float))

# ---- 稳健性: 旧假设 vs 新假设; 只看标普 1500 (幸存者偏差较小); 去掉最好的一年
print("\n稳健性 (每笔期望 %, 盈亏比)")
pf = lambda t: t[t > 0].sum() / -t[t <= 0].sum() if (t <= 0).any() else float("nan")  # noqa: E731
rob = {}
print(f"{'信号':<30}{'环境':>4}{'次数':>6}{'旧假设':>9}{'新假设':>9}{'盈亏比':>7}{'中位':>7} |{'仅标普1500':>10}{'次数':>6} |{'去掉最好一年':>10}")
for n in sig_names:
    for flag, lab in ((True, "顺"), (False, "逆")):
        g = E[(E.sig == n) & (E.bull == flag)]
        if len(g) < 30:
            continue
        sp = g[g.sp]
        ym = g.groupby("year")["trade"].sum()
        ex = g[g.year != ym.idxmax()]
        r = {"n": len(g), "old": g.old.mean(), "new": g.trade.mean(), "pf": pf(g.trade), "median": g.trade.median(),
             "sp1500": sp.trade.mean(), "sp_n": len(sp), "ex_best": ex.trade.mean(), "best_year": int(ym.idxmax())}
        rob[f"{n}|{'bull' if flag else 'bear'}"] = r
        print(f"{n:<30}{lab:>4}{r['n']:>6}{r['old']*100:+9.2f}{r['new']*100:+9.2f}{r['pf']:7.2f}{r['median']*100:+7.1f} |"
              f"{r['sp1500']*100:+10.2f}{r['sp_n']:>6} |{r['ex_best']*100:+10.2f} (去 {r['best_year']})")
OUT.write_text(json.dumps({"signals": res, "rs_bands": res_b, "by_year": by_year, "regime": reg_out, "robust": rob},
                          ensure_ascii=False, indent=1, default=float))
