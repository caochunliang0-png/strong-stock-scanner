"""
阶段 / VCP 判定的检查: python3 test_stages.py   (约 10 秒; 第一次会下载 14 只股票的历史, 存在 data/local/)

1) 用 KovaView 大师课公开例子里写明的日期和价格核对  2) 造出来的假数据核对边界
"""
from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

import chartdata
import scanner
import stages as S

CACHE = scanner.ROOT / "data" / "local" / "test_prices.pkl"
SYMS = ["NET", "XOM", "CRWD", "NVDA", "TSLA", "WMT", "INTC", "PYPL", "ADBE", "JPM", "AVGO", "DIS", "BA", "UBER"]
bad = []


def check(name: str, ok: bool, got="") -> None:
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"   实际: {got}"))
    if not ok:
        bad.append(name)


def data() -> dict[str, pd.DataFrame]:
    try:
        return pickle.loads(CACHE.read_bytes())
    except Exception:  # noqa: BLE001
        import yfinance as yf
        out = {}
        for s in SYMS:
            d = yf.Ticker(s).history(start="2013-01-01", auto_adjust=False)
            d.index = pd.DatetimeIndex([scanner._naive_day(x) for x in d.index])
            out[s] = d[["Open", "High", "Low", "Close", "Volume"]]
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_bytes(pickle.dumps(out))
        return out


def examples() -> None:
    P = data()
    R = {s: S.analyze(P[s]) for s in SYMS}

    def st(s, a, b):
        m = (P[s].index >= a) & (P[s].index <= b)
        return R[s]["st"][m]

    def first(s, k, a, b):
        x = [P[s].index[t] for t in np.where(R[s]["st"] == k)[0] if t and R[s]["st"][t - 1] != k and a <= f"{P[s].index[t]:%Y-%m-%d}" <= b]
        return f"{x[0]:%Y-%m-%d}" if x else None

    for s, k, a, b, want in [("NET", 2, "2023-08-01", "2024-02-01", "2023-11-24"), ("XOM", 2, "2020-09-01", "2021-06-01", "2021-02-05"),
                             ("CRWD", 2, "2023-07-01", "2023-12-31", "2023-09-06"), ("NVDA", 4, "2022-01-01", "2022-08-01", "2022-04-29"),
                             ("TSLA", 4, "2022-01-01", "2022-07-01", "2022-05-23")]:
        got = first(s, k, a, b)
        check(f"{s} 进入{S.STAGE_NAME[k]} {want}", got == want, got)
    for s, k, a, b in [("WMT", 2, "2024-02-06", "2025-01-30"), ("INTC", 4, "2024-06-15", "2025-04-30"), ("PYPL", 4, "2021-12-01", "2022-07-22")]:
        x = st(s, a, b)
        check(f"{s} {a}→{b} 一直{S.STAGE_NAME[k]}", bool((x == k).all()), np.unique(x, return_counts=True))
    s12 = [f"{P['NET'].index[e['t']]:%Y-%m-%d}" for e in R["NET"]["events"] if e["k"] == "s12"]
    check("NET 2023-11-24 给出 1→2 买入信号", "2023-11-24" in s12, s12)

    def shape(s, day):
        """只看形态 (不管当时在第几阶段). 只给到前一天的数据."""
        d = P[s].iloc[:P[s].index.get_loc(pd.Timestamp(day))]
        f = S.analyze(d)["f"]
        pc = d.Close.shift()
        tr = pd.concat([d.High - d.Low, (d.High - pc).abs(), (d.Low - pc).abs()], axis=1).max(axis=1)
        atrp = (tr.rolling(14).mean() / d.Close).values
        return S.find_vcp([S.swings(f, atrp, k) for k in S.ZZ_ATR], f, len(d) - 1)

    v = shape("JPM", "2016-08-05")
    check("JPM 2016-08 VCP 形态: 13.8 / 5.5 / 2.5%, 买点 64.98, 止损 62.75",
          bool(v) and [round(x["dep"] * 100, 1) for x in v["legs"]] == [13.8, 5.5, 2.5] and round(v["pivot"], 2) == 64.98 and round(v["stop"], 2) == 62.75, v)
    check("JPM 当时还在第一阶段, 按准则不给买入信号", R["JPM"]["st"][P["JPM"].index.get_loc(pd.Timestamp("2016-08-05"))] == 1)
    check("UBER 2022-05 越跌越深, 不是 VCP", shape("UBER", "2022-05-16") is None)
    check("PYPL 2024-12 底部太短, 不是 VCP", shape("PYPL", "2024-12-04") is None)
    # 没有未来函数: 截断后再算, 过去的阶段不变
    d = P["AVGO"]
    a, b = S.analyze(d.iloc[:-300])["st"], R["AVGO"]["st"][:-300]
    check("截断历史后阶段不变 (没用到未来数据)", bool((a == b).all()), int((a != b).sum()))


def synth(close, vol=None) -> pd.DataFrame:
    c = np.asarray(close, float)
    idx = pd.bdate_range("2022-01-03", periods=len(c))
    return pd.DataFrame({"Open": c, "High": c * 1.005, "Low": c * 0.995, "Close": c, "Volume": np.full(len(c), 1e6) if vol is None else vol}, index=idx)


def edges() -> None:
    check("历史不够长返回 None", S.analyze(synth(np.linspace(50, 60, 200))) is None)
    up = S.analyze(synth(50 * 1.003 ** np.arange(500)))
    check("一路上涨 = 第二阶段", up["st"][-1] == 2, up["st"][-1])
    dn = S.analyze(synth(200 * 0.997 ** np.arange(500)))
    check("一路下跌 = 第四阶段", dn["st"][-1] == 4, dn["st"][-1])
    flat = S.analyze(synth(100 * 0.997 ** np.minimum(np.arange(600), 250) * (1 + 0.03 * np.sin(np.arange(600) / 8))))
    check("跌完横着走 = 筑底", flat["st"][-1] == 1, flat["st"][-1])
    # 筑底后突破: 有放量才给买入信号, 没放量不给
    base = np.r_[200 * 0.995 ** np.arange(200), 200 * 0.995 ** 200 * (1 + 0.04 * np.sin(np.arange(260) / 7))]
    c = np.r_[base, base[-1] * 1.012 ** np.arange(1, 41)]
    v = np.full(len(c), 1e6)
    v2 = v.copy()
    v2[460:470] = 3e6
    k = lambda r: [e["k"] for e in r["events"] if e["t"] >= 460]  # noqa: E731
    a, b = k(S.analyze(synth(c, v2))), k(S.analyze(synth(c, v)))
    check("放量突破筑底区间 → 1→2 信号", "s12" in a, a)
    check("没放量 → 不给 1→2 信号", "s12" not in b, b)
    d = synth(50 * 1.003 ** np.arange(760))
    w = S.to_weekly(d)
    check("周线合成: 收盘 = 当周最后一天, 量 = 当周之和", w.Close.iloc[10] == d.Close[d.index < w.index[11]].iloc[-1] and w.Volume.iloc[10] == 5e6)
    sun = w.copy()
    sun.index = [t - pd.Timedelta(days=1) for t in sun.index]  # Yahoo 有时标成周日
    f = scanner.sync_week(sun, d)
    check("周线标成周日也不会重复一周", len(f) == len(w) and f.index.is_unique and set(f.index.weekday) == {0}, (len(f), len(w)))
    o = chartdata.weekly("X", f, d, {"past": [], "next": None}, True)
    check("周 K 每根都有阶段 (满 40 多周之后)", all("s" in b for b in o["bars"][60:]))
    idx = pd.bdate_range("2026-01-01", "2026-12-31")
    sp = {f"{x:%m-%d}" for x in idx[S.special_days(idx)]}
    check("调仓日: 罗素 2026 年是 6-26 和 12-11, 期权到期 12-18", {"06-26", "12-11", "12-18"} <= sp and "11-13" not in sp, sorted(sp))
    pin = synth(np.r_[50 * 1.002 ** np.arange(400), np.full(30, 50 * 1.002 ** 400 * 1.3)])
    pin.loc[pin.index[-30:], "High"] = pin["Close"].iloc[-1] * 1.001
    pin.loc[pin.index[-30:], "Low"] = pin["Close"].iloc[-1] * 0.999
    g = scanner.stage_info(pin)
    check("被收购价钉住的股票: 标出来, 不给买点", g["pin"] and not g["sig"] and g["setup"] is None, g)
    check("普通股票不会误标被收购", not scanner.stage_info(synth(50 * 1.003 ** np.arange(500)))["pin"])


if __name__ == "__main__":
    edges()
    examples()
    print(f"\n{'全部通过' if not bad else str(len(bad)) + ' 项没过: ' + '; '.join(bad)}")
    sys.exit(bool(bad))
