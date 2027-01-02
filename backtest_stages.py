"""
四阶段 / VCP / 缩量回踩 回测 (5 年)
==================================
判定代码直接用 stages.py (和页面完全同一套), 交易规则和 backtest_signals.py 一致:
  信号次日开盘买; 跌 8% 止损 (跳空低开按开盘价); 收盘跌破 50 日线次日开盘卖; 最长 60 日; 买卖各 0.1% 成本.
另算一套"按准则的止损": 止损放在形态低点下方 1%, 第 3 天还收在 50 日线 (EMA) 下方就次日卖.

股票池是现在还活着的股票 (幸存者偏差), 数字偏乐观; 看信号之间的差别比看绝对值可靠.
用法: python3 backtest_stages.py [财报日期.pkl]    (需要 data/prices_6y.pkl, 见 backtest_crosses.py)
  财报日期.pkl = {代码: [财报后第一天, ...]}; 没给的股票不剔除财报日
"""
from __future__ import annotations

import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import stages as S

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "backtest_stages.json"
ETFS = {"SPY", "XLK", "XLC", "XLY", "XLP", "XLE", "XLF", "XLV", "XLI", "XLB", "XLRE", "XLU",
        "SMH", "IGV", "XBI", "KRE", "ITA", "XHB", "GDX", "XOP", "XRT"}
STOP, MAXHOLD, COST = 0.08, 60, 0.001
MIN_PRICE, MIN_DV = 10.0, 20e6


def exit_trade(o, l, c, line, i, stop, grace):
    """次日开盘进; stop = 止损价; 收盘连续 grace 天在 line 下方 -> 次日开盘出."""
    e = o[i + 1]
    under = 0
    for k in range(i + 1, i + 1 + MAXHOLD):
        if k > i + 1 and o[k] <= stop:
            px = o[k]
        elif l[k] <= stop:
            px = min(stop, o[k]) if k > i + 1 else stop
        else:
            under = under + 1 if c[k] < line[k] else 0
            if under < grace:
                continue
            px = o[k + 1]
        return px * (1 - COST) / (e * (1 + COST)) - 1, k - i
    return c[i + MAXHOLD] * (1 - COST) / (e * (1 + COST)) - 1, MAXHOLD


def one(args):
    s, d, earn = args
    r = S.analyze(d, earn)
    if r is None:
        return s, [], None
    f = r["f"]
    wk = S.to_weekly(d)
    rw = S.analyze_weekly(wk)
    n = f["n"]
    # 每一天能看到的周线阶段 = 上一个走完的周 (周五当天收盘后 = 本周)
    wst = np.full(n, -1)
    if rw is not None:
        idx = pd.DatetimeIndex(d.index).normalize()
        mon = idx - pd.to_timedelta(idx.weekday, unit="D")
        pos = wk.index.get_indexer(mon)
        last_of_week = np.r_[mon[1:] != mon[:-1], True]
        p = np.where(last_of_week, pos, pos - 1)
        ok = p >= 0
        wst[ok] = rw["st"][np.minimum(p[ok], len(rw["st"]) - 1)]
    o, h, l, c, v = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    dv = pd.Series(c * v).rolling(50).mean().values
    liq = (c >= MIN_PRICE) & (np.nan_to_num(dv) >= MIN_DV)
    sma50 = pd.Series(c).rolling(50).mean().values
    ev = []
    fwd = {k: np.r_[c[k:] / c[:-k] - 1, np.full(k, np.nan)] for k in (20, 40, 60)}

    def add(name, t, stop=None, tag=""):
        if t >= n - MAXHOLD - 2 or not liq[t] or not o[t + 1] > 0:
            return
        a, ha = exit_trade(o, l, c, sma50, t, o[t + 1] * (1 - STOP), 1)
        b, hb = (np.nan, np.nan)
        if stop is not None and stop < o[t + 1]:
            b, hb = exit_trade(o, l, c, f["e50"], t, stop, 3)
        ev.append((name, tag, s, d.index[t], int(wst[t]), int(r["st"][t]), fwd[20][t], fwd[40][t], fwd[60][t], a, ha, b,
                   float(1 - stop / o[t + 1]) if stop is not None else np.nan))

    for e in r["events"]:
        t = e["t"]
        if e["k"] == "s12":
            low = l[max(0, t - 9):t + 1].min() * 0.99
            add("1→2", t, low, ("筑底" if e["base"] else "无筑底") + "|" + ("区间" if e["via"] == "range" else "200线"))
        elif e["k"] == "s12q":
            add("1→2 没放量", t, l[max(0, t - 9):t + 1].min() * 0.99)
    for x in r["vcps"]:
        add("VCP 突破", x["t"], x["stop"], f"{len(x['legs'])}次")
    for x in r["dry"]:
        add("缩量回踩", x["t"], x["stop"], str(x["ma"]))
    # 基准: 各阶段里任意一天 (抽样)
    rng = np.random.default_rng(sum(map(ord, s)))
    for t in np.where(liq & (rng.random(n) < 0.03))[0]:
        if t >= f["start"]:
            add(f"基准 日线阶段{r['st'][t]}", t)
    return s, ev, (r["st"], wst)


def main():
    P = pickle.load(open(ROOT / "data" / "prices_6y.pkl", "rb"))
    earn = pickle.load(open(sys.argv[1], "rb")) if len(sys.argv) > 1 else {}
    spy = P["SPY"]["Close"].astype(float)
    syms = [s for s in P if s not in ETFS and len(P[s]) >= 320]
    jobs = [(s, P[s], earn.get(s, ())) for s in syms]
    rows, daily = [], {}
    with ProcessPoolExecutor() as ex:
        for s, ev, st in ex.map(one, jobs, chunksize=20):
            rows += ev
            daily[s] = st
    cols = ["sig", "tag", "sym", "date", "wk", "day", "f20", "f40", "f60", "trade", "hold", "rule", "risk"]
    E = pd.DataFrame(rows, columns=cols)
    idx = spy.index
    closes = pd.DataFrame({s: P[s]["Close"] for s in syms}).reindex(idx).astype(float)
    for k in (20, 40, 60):
        ew = (closes.shift(-k) / closes - 1).clip(-0.9, 5).mean(axis=1)
        E[f"x{k}"] = E[f"f{k}"] - E["date"].map(ew)
    m50, m200 = spy.rolling(50).mean(), spy.rolling(200).mean()
    light = pd.Series(np.where((spy > m50) & (spy > m200), "绿", np.where((spy > m50) | (spy > m200), "黄", "红")), index=idx)
    E["light"] = E["date"].map(light)
    sp = spy / spy.shift(63) - 1, spy / spy.shift(126) - 1
    rs = (0.6 * (closes / closes.shift(63) - 1).sub(sp[0], axis=0).rank(axis=1, pct=True)
          + 0.4 * (closes / closes.shift(126) - 1).sub(sp[1], axis=0).rank(axis=1, pct=True)).stack()
    E["rs"] = rs.reindex(pd.MultiIndex.from_arrays([E["date"], E["sym"]])).values
    E["earn_known"] = E["sym"].isin(earn)
    E["year"] = E["date"].dt.year
    E.to_pickle(ROOT / "data" / "bt_stages_events.pkl")
    if earn:
        print(f"== 有财报日期、已剔除财报日的 {E[E.earn_known].sym.nunique()} 只 ==")
        report(E[E.earn_known])
        print("\n== 全部股票 ==")
    report(E)


def line(g, col="trade"):
    t = g[col].dropna()
    if len(t) < 20:
        return f"{len(t):>6}  样本太少"
    w, lo = t[t > 0], t[t <= 0]
    pf = w.sum() / -lo.sum() if lo.sum() < 0 else np.nan
    best = g.loc[t.index].groupby("year")[col].sum().idxmax()
    ex = t[g.loc[t.index, "year"] != best]
    yrs = g.loc[t.index].groupby("year")[col].agg(["mean", "size"])
    yrs = yrs[yrs["size"] >= 10]
    return (f"{len(t):>6}{t.mean() * 100:+8.2f}%{pf:7.2f}{(t > 0).mean() * 100:6.0f}%{t.median() * 100:+7.1f}%{ex.mean() * 100:+9.2f}%"
            f"{(yrs['mean'] > 0).sum():>5}/{len(yrs)}  | 40日超额 {g['x40'].mean() * 100:+5.1f}%")


def report(E):
    print(f"{E.date.min().date()} → {E.date.max().date()}   事件 {len(E)}")
    head = f"{'':<34}{'次数':>6}{'每笔':>8}{'获利因子':>6}{'胜率':>6}{'中位':>7}{'去掉最好年':>8}{'正年份':>6}"
    print(head)
    for s in sorted(x for x in E.sig.unique() if x.startswith("基准")):
        print(f"{s:<32}", line(E[E.sig == s]))
    for s in ("1→2", "1→2 没放量", "VCP 突破", "缩量回踩"):
        g = E[E.sig == s]
        print(f"\n{s:<32}", line(g))
        print(f"{'  周线二阶段':<30}", line(g[g.wk == 2]))
        print(f"{'  周线不在二阶段':<28}", line(g[g.wk != 2]))
        print(f"{'  周二 + RS前20%':<30}", line(g[(g.wk == 2) & (g.rs >= 0.8)]))
        for lt in "绿黄红":
            print(f"{'  周二 · ' + lt + '灯':<30}", line(g[(g.wk == 2) & (g.light == lt)]))
        print(f"{'  周二 · 按准则止损和卖出':<25}", line(g[g.wk == 2], "rule"))
        for tg in sorted(g.tag.unique()):
            if tg:
                print(f"{'  周二 · ' + tg:<30}", line(g[(g.wk == 2) & (g.tag == tg)]))


if __name__ == "__main__":
    main()
