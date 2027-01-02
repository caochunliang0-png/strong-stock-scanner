"""
股票四阶段 + 阶段转换 + VCP + 缩量回踩
=====================================
按 Alex 给的准则实现. 口径用 KovaView 大师课里公开例子的日期和价格核对过 (test_stages.py).

均线      这里用 EMA (准则写的是"偏重近期收盘价的平均线"); 页面上原有的 6 条筛选和图上的 MA 仍是简单均线.
方向      均线比 20 个交易日前高 1% 以上 = 向上, 低 1% 以上 = 向下, 其余 = 走平.
量能比    当天成交量 / 前 20 个交易日平均量. 财报后第一天、期权到期日、指数调仓日的量不算.
周线      10 周线 ≈ 50 日线, 40 周线 ≈ 200 日线, 20 个交易日 ≈ 4 周; 只用走完的周.

准则没写明数字、由我补上的地方 (改这里就行):
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

TURN = 0.01          # 走平的界线 (准则)
HEAVY = 1.5          # 放量 (准则)
DRY = 0.8            # 缩量 (准则)
BUY_ZONE = 0.05      # 买点上方 5% 以内才算买入区 (准则)
STOP_MAX, STOP_MAX_YELLOW = 0.08, 0.05  # 止损上限: 绿灯 / 黄灯 (准则)

SIDE_MIN = 10        # [补] "在 200 日线上下来回" = 近 3 个月里线上、线下的收盘各至少 10 天 (周线 2 周)
BASE_DEPTH = 0.50    # 筑底区间深度上限 (准则: 超过 50% 不算)
DIST_MIN = 3         # [补] "放量下跌日变多" = 近 50 个交易日至少 3 天, 而且比放量上涨日多
OSC50 = 3            # [补] "在 50 日线上下来回" = 近 20 日线上、线下的收盘各至少 3 天
EXIT_BARS = 5        # [补] 三条件连续 5 天 (一周) 不成立, 才算离开第二阶段 (准则: "看一周")
TOP_TO_BASE = 126    # [补] 见顶后没走第四阶段、直接横着走的: 离开第二阶段满半年才可能算筑底
FAILED_S2 = 63       # [补] 进入第二阶段不到 3 个月就掉出来 = 转换失败, 底部继续算
HOLD_BARS = 20       # [补] 没有放量确认、但三条件连续成立满 20 天, 也承认是第二阶段 (不给买入信号)
BRK_VALID = 40       # [补] 放量突破区间之后 40 天内, 200 日线转向上才算同一次转换
RECENT = 20          # [补] "刚进入第二阶段" = 20 个交易日以内
VCP_MIN_LEN = 25     # 底部至少 5 周 (准则链接《合格的底部结构》)
VCP_FIRST = (0.10, 0.50)  # 第一次收缩深度 (同上: 10%-35%, 超过 35% 要小心, 超过 50% 不算)
VCP_LAST = 0.10      # 最后一次回调不超过 10% (准则)
VCP_PRIOR = 0.30     # 底部之前至少涨过 30% (同上)
VCP_SPREAD = 0.10    # [补] "10/20/50 日线离得很开" = 三条线最高和最低相差超过 10%
ZZ_ATR = (1.5, 2.0)  # [补] 一次回调至少要有 1.5 倍 ATR 才数进收缩次数, 更小的当噪音; 数不出来再用 2 倍数一遍

STAGE_NAME = {0: "过渡", 1: "筑底", 2: "上升", 3: "派发", 4: "下跌"}


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


# ---------------------------------------------------------------- 特殊日子 (量不算)
@functools.lru_cache(maxsize=512)
def _special_cached(key: bytes) -> np.ndarray:
    idx = pd.DatetimeIndex(np.frombuffer(key, dtype="datetime64[ns]"))
    days = set()
    for per in pd.period_range(idx[0], idx[-1], freq="M"):
        m0 = per.start_time.normalize()
        fri = m0 + pd.Timedelta(days=(4 - m0.weekday()) % 7)
        cand = [fri + pd.Timedelta(days=14)]                        # 月度期权到期 (第三个周五; 季末同时是标普调仓)
        if per.month in (2, 5, 8, 11):                              # MSCI 调仓: 当月最后一个交易日
            cand.append(pd.offsets.BMonthEnd().rollforward(m0))
        if per.month == 6:                                          # 罗素调仓: 六月第四个周五
            cand.append(fri + pd.Timedelta(days=21))
        if per.month == 12 and per.year >= 2026:                    # 罗素 2026 年起增加十二月第二个周五 (首次 2026-12-11)
            cand.append(fri + pd.Timedelta(days=7))
        for x in cand:
            pos = idx.searchsorted(x, side="right") - 1             # 当天休市就往前挪一天
            if x <= idx[-1] and pos >= 0 and (x - idx[pos]).days <= 3:
                days.add(pos)
    out = np.zeros(len(idx), bool)
    out[list(days)] = True
    return out


def special_days(idx: pd.DatetimeIndex) -> np.ndarray:
    naive = pd.DatetimeIndex(idx).tz_localize(None) if idx.tz is not None else pd.DatetimeIndex(idx)
    naive = naive.normalize().as_unit("ns") if hasattr(naive, "as_unit") else naive.normalize()
    raw = naive.values.astype("datetime64[ns]")
    return _special_cached(raw.tobytes())


def earnings_days(idx: pd.DatetimeIndex, rvol: np.ndarray, earn) -> np.ndarray:
    """财报后第一天. 只知道公布日期、不知道盘前还是盘后, 所以取当天和次日里量更大的那天."""
    out = np.zeros(len(idx), bool)
    if not len(earn or ()):
        return out
    naive = pd.DatetimeIndex(idx).tz_localize(None).normalize() if idx.tz is not None else pd.DatetimeIndex(idx).normalize()
    for e in earn:
        i = naive.searchsorted(pd.Timestamp(e))
        if i >= len(naive) or (naive[i] - pd.Timestamp(e)).days > 4:
            continue
        j = i
        if i + 1 < len(naive) and np.nan_to_num(rvol[i + 1]) > np.nan_to_num(rvol[i]):
            j = i + 1
        out[j] = True
    return out


# ---------------------------------------------------------------- 指标
def features(d: pd.DataFrame, earn=(), weekly: bool = False) -> dict:
    c, h, l, v = (d[k].astype(float) for k in ("Close", "High", "Low", "Volume"))
    fast, slow, look, quarter, year = (10, 40, 4, 13, 52) if weekly else (50, 200, 20, 63, 252)
    f = {"n": len(d), "idx": d.index, "weekly": weekly, "look": look, "quarter": quarter}
    f["c"], f["h"], f["l"], f["v"] = c.values, h.values, l.values, v.values
    e50, e200 = ema(c, fast), ema(c, slow)
    f["e50"], f["e200"] = e50.values, e200.values
    f["s50"], f["s200"] = (e50 / e50.shift(look) - 1).values, (e200 / e200.shift(look) - 1).values
    rvol = (v / v.shift(1).rolling(20).mean()).values
    f["rvol"] = rvol
    special = np.zeros(len(d), bool) if weekly else (special_days(d.index) | earnings_days(d.index, rvol, earn))
    f["special"] = special
    pc = c.shift(1).values
    rv0 = np.nan_to_num(rvol)
    f["up"], f["dn"] = c.values > pc, c.values < pc
    f["dist"] = (rv0 >= HEAVY) & f["dn"] & ~special      # 放量下跌日
    f["acc"] = (rv0 >= HEAVY) & f["up"] & ~special       # 放量上涨日
    f["top"] = h.shift(1).rolling(quarter).max().values  # 前 3 个月区间上沿 (不含今天)
    f["bot"] = l.shift(1).rolling(quarter).min().values
    f["above200"] = pd.Series(f["c"] > f["e200"]).rolling(quarter).sum().values
    f["hi_y"] = h.rolling(year, min_periods=quarter).max().values
    f["lo_y"] = l.rolling(year, min_periods=quarter).min().values
    f["lo_20"] = l.rolling(look).min().values
    osc = pd.Series(f["c"] > f["e50"]).rolling(20 if not weekly else 8).sum().values
    f["osc"] = (osc >= (OSC50 if not weekly else 2)) & (osc <= (20 - OSC50 if not weekly else 6))
    f["dist50"] = pd.Series(f["dist"]).rolling(50, min_periods=1).sum().values
    f["acc50"] = pd.Series(f["acc"]).rolling(50, min_periods=1).sum().values
    # 三条件 (严格按准则)
    with np.errstate(invalid="ignore"):
        f["s2raw"] = (f["c"] > f["e50"]) & (f["e50"] > f["e200"]) & (f["s200"] >= TURN)
        f["s4raw"] = (f["c"] < f["e50"]) & (f["e50"] < f["e200"]) & (f["s200"] <= -TURN)
        side = 2 if weekly else SIDE_MIN
        width_ok = 1 - f["bot"] / f["top"] <= BASE_DEPTH
        f["s1raw"] = ((np.abs(f["s200"]) < TURN) & (f["above200"] >= side) & (f["above200"] <= quarter - side)
                      & width_ok & (f["lo_20"] > f["lo_y"]))
        f["s3raw"] = (f["s50"] < TURN) & f["osc"] & (f["hi_y"] >= 1.3 * f["lo_y"])
        if not weekly:
            f["s3raw"] &= (f["dist50"] >= DIST_MIN) & (f["dist50"] > f["acc50"])
    f["start"] = slow + look if not weekly else slow + look  # 200 日线要先走够
    return f


# ---------------------------------------------------------------- 阶段状态机
def run_stages(f: dict) -> dict:
    """逐日往前推, 只用当天及以前的数据 (不回头改写). 返回 st (每天的阶段) 和 events (阶段转换)."""
    n, weekly = f["n"], f["weekly"]
    st = np.zeros(n, np.int8)
    pend = np.zeros(n, bool)       # 三条件已满足, 但从底部出来时还没有放量确认 -> 不当作第二阶段
    below = np.zeros(n, np.int16)  # 连续收在 50 日线下方第几天
    events: list[dict] = []
    exit_bars = 2 if weekly else EXIT_BARS
    c, e50, e200 = f["c"], f["e50"], f["e200"]
    s1, s2, s3, s4 = f["s1raw"], f["s2raw"], f["s3raw"], f["s4raw"]
    cur, was2, seen = 0, False, False     # was2: 过渡状态是从第二阶段掉下来的
    run2 = fail2 = 0
    last2, run_start = -10**6, -10**7                 # 最后一天处在第二阶段 / 这一轮第二阶段从哪天开始
    brk_t, brk_top, brk_bot = -10**6, np.nan, np.nan  # 最近一次放量突破 3 个月区间
    x_t = -10**6                                      # 最近一次站上 200 日线
    for t in range(1, n):
        below[t] = below[t - 1] + 1 if c[t] < e50[t] else 0
        if c[t] > e200[t] and c[t - 1] <= e200[t - 1]:
            x_t = t
        elif c[t] < e200[t]:
            x_t = -10**6
        if f["acc"][t] and c[t] > f["top"][t]:
            brk_t, brk_top, brk_bot = t, f["top"][t], f["bot"][t]
        if t < f["start"]:
            continue
        run2 = run2 + 1 if s2[t] else 0
        fail2 = 0 if s2[t] else fail2 + 1
        new, ev = cur, None
        if s4[t]:
            new = 4
        elif cur == 2:
            if s3[t]:
                new = 3
            elif fail2 >= exit_bars:
                new = 0
        elif cur == 3:
            if s2[t] and f["s50"][t] >= TURN:
                new = 2
            elif s1[t] and (last2 - run_start < FAILED_S2 or t - last2 > TOP_TO_BASE):
                new = 1
        elif cur == 0 and was2:
            if s2[t]:
                new = 2
            elif s3[t]:
                new = 3
            elif s1[t] and (last2 - run_start < FAILED_S2 or t - last2 > TOP_TO_BASE):
                new = 1
        else:  # 1, 4, 或者数据一开始还没定下来
            if s2[t]:
                if weekly or not seen and cur == 0:
                    new = 2
                else:
                    a = t - brk_t <= BRK_VALID and c[t] > brk_top            # 放量突破区间上沿, 现在还在上面
                    b = t - x_t >= 4 and bool(f["acc"][max(x_t, 0):x_t + 5].any())  # 放量站上 200 日线, 站住一周以上
                    if a or b:
                        new = 2
                        ev = {"k": "s12", "base": cur == 1, "via": "range" if a else "line",
                              "brk": brk_t if a else x_t + int(np.argmax(f["acc"][x_t:x_t + 5])),
                              "top": float(brk_top) if a else None, "bot": float(brk_bot) if a else None}
                    elif run2 >= HOLD_BARS:
                        new = 2
                    else:
                        pend[t] = True
            elif s1[t]:
                new = 1
            elif cur == 1 and c[t] < f["bot"][t]:
                new = 0  # 跌破区间下沿: 底部作废
        if new != cur:
            e = {"t": t, "from": cur, "to": new, "k": "stage"}
            if ev:
                e.update(ev)
            elif new == 2 and cur in (1, 4) and not weekly:
                e["k"] = "s12q"  # 没放量, 站稳 20 天才承认
            events.append(e)
            was2 = new == 0 and cur in (2, 3)
            if new == 2 and cur in (1, 4):
                run_start = t
            cur = new
        if cur == 2:
            last2 = t
        seen = seen or cur != 0
        st[t] = cur
    return {"st": st, "pend": pend, "below": below, "events": events}


# ---------------------------------------------------------------- VCP
def swings(f: dict, atrp: np.ndarray, mult: float = ZZ_ATR[0]) -> list[tuple[int, int, float, int]]:
    """之字形拐点: (类型 +1 高 / -1 低, 位置, 价格, 确认日). 反向走出 mult 倍 ATR 才确认."""
    h, l, n = f["h"], f["l"], f["n"]
    out = []
    d = 0
    hi, hi_i, lo, lo_i = h[0], 0, l[0], 0
    for t in range(1, n):
        th = mult * atrp[t]
        if not th == th:
            th = 0.05
        if d >= 0:  # 正在找高点
            if h[t] >= hi:
                hi, hi_i = h[t], t
            elif l[t] <= hi * (1 - th):
                out.append((1, hi_i, hi, t))
                d, lo, lo_i = -1, l[t], t
                continue
        if d <= 0:
            if l[t] <= lo:
                lo, lo_i = l[t], t
            elif h[t] >= lo * (1 + th):
                out.append((-1, lo_i, lo, t))
                d, hi, hi_i = 1, h[t], t
    return out


def _contractions(sw, f: dict, end: int, lookback: int = 260) -> list[dict]:
    """到 end 当天收盘为止的回调列表. 低点又被跌破的, 算同一次回调还没跌完 -> 合并."""
    h, l = f["h"], f["l"]
    pairs, hi = [], None
    for k, i, px, conf in sw:
        if conf > end:
            break
        if k == 1:
            hi = (i, px)
        elif hi is not None:
            pairs.append([hi[0], hi[1], i, px])
            hi = None
    if hi is not None and end > hi[0]:  # 最后一次回调还在进行
        j = hi[0] + 1 + int(np.argmin(l[hi[0] + 1:end + 1]))
        pairs.append([hi[0], hi[1], j, l[j]])
    elif pairs:  # 已经往上走: 之后又跌破低点就更新
        seg = l[pairs[-1][2]:end + 1]
        j = pairs[-1][2] + int(np.argmin(seg))
        pairs[-1][2], pairs[-1][3] = j, l[j]
    stack: list[list] = []
    for p in pairs:
        if end - p[0] > lookback:
            continue
        p = list(p)
        while stack and p[3] < stack[-1][3]:
            q = stack.pop()
            if q[1] >= p[1]:
                p[0], p[1] = q[0], q[1]
        stack.append(p)
    return [{"hi": a, "hp": float(b), "lo": i, "lp": float(x), "dep": float(1 - x / b)} for a, b, i, x in stack]


def find_vcp(sws, f: dict, end: int) -> dict | None:
    for sw in sws:
        s = vcp_shape(sw, f, end)
        if s:
            return s
    return None


def vcp_shape(sw, f: dict, end: int) -> dict | None:
    """end 当天收盘为止, 是不是一个合格的 VCP (还没突破). 返回收缩列表、买点、止损."""
    legs = _contractions(sw, f, end)
    if len(legs) < 2:
        return None
    rv = np.nan_to_num(f["rvol"], nan=1.0)
    last = legs[-1]
    if end - last["hi"] < 3:  # 最后一次收缩至少要有几天
        return None
    for i, x in enumerate(legs):
        x["end"] = end if i == len(legs) - 1 else x["lo"]
        x["rv"] = float(np.mean(rv[x["hi"]:x["end"] + 1]))
    if last["dep"] > VCP_LAST:
        return None
    seg = rv[last["hi"]:end + 1]
    if not (seg < DRY).mean() > 0.5:
        return None
    chain = [last]
    for x in reversed(legs[:-1]):
        if len(chain) == 4 or not (x["dep"] > chain[0]["dep"] and x["rv"] > chain[0]["rv"]):
            break
        chain.insert(0, x)
    # 第一次收缩的深度、底部长度、之前的涨幅
    while len(chain) >= 2:
        a = chain[0]
        prior = f["l"][max(0, a["hi"] - 252):a["hi"] + 1].min()
        if VCP_FIRST[0] <= a["dep"] <= VCP_FIRST[1] and end + 1 - a["hi"] >= VCP_MIN_LEN and a["hp"] >= (1 + VCP_PRIOR) * prior:
            break
        chain = chain[1:]
    if len(chain) < 2:
        return None
    m = [f["e10"][end], f["e20"][end], f["e50"][end]]
    spread = max(m) / min(m) - 1
    if spread > VCP_SPREAD:
        return None
    return {"legs": chain, "pivot": last["hp"], "stop": last["lp"] * 0.99, "spread": float(spread), "end": end,
            "len": end + 1 - chain[0]["hi"]}


# ---------------------------------------------------------------- 一只股票的全部判定
def analyze(d: pd.DataFrame, earn=(), hist: int | None = None) -> dict | None:
    """d: 已收盘的日线 (Open/High/Low/Close/Volume). hist: 只找最近多少天的买点 (None = 全部)."""
    d = d.dropna(subset=["Close"])
    if len(d) < 230:
        return None
    f = features(d, earn)
    c, h, l = d["Close"].astype(float), d["High"].astype(float), d["Low"].astype(float)
    f["e10"], f["e20"] = ema(c, 10).values, ema(c, 20).values
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atrp = (tr.rolling(14).mean() / c).values
    r = run_stages(f)
    r["f"] = f
    n = f["n"]
    lo = max(f["start"], n - hist) if hist else f["start"]
    f["pos"] = np.where(f["h"] > f["l"], (f["c"] - f["l"]) / np.maximum(f["h"] - f["l"], 1e-9), 0.5)  # 收盘在当天区间的位置

    # VCP: 放量收盘过买点
    sws = [swings(f, atrp, k) for k in ZZ_ATR]
    rv5 = pd.Series(f["rvol"]).rolling(5).mean().shift(1).values
    vcps, used = [], set()
    cand = np.where(f["s2raw"] & f["acc"] & (f["pos"] >= 0.5) & (np.nan_to_num(rv5, nan=9) < 1.0))[0]
    for t in cand:
        if t < lo:
            continue
        s = find_vcp(sws, f, t - 1)
        if s is None or s["legs"][-1]["hi"] in used:
            continue
        if not (s["pivot"] < f["c"][t] <= s["pivot"] * (1 + BUY_ZONE)):
            continue
        s["risk"] = float(1 - s["stop"] / f["c"][t])
        if s["risk"] > STOP_MAX:
            continue
        used.add(s["legs"][-1]["hi"])
        s["t"] = int(t)
        vcps.append(s)
    r["vcps"] = vcps
    # 还没突破、正在收窄的
    r["setup"] = None
    if f["s2raw"][-1]:
        s = find_vcp(sws, f, n - 1)
        if s and f["c"][-1] <= s["pivot"] and s["legs"][-1]["hi"] not in used:
            s["risk"] = float(1 - s["stop"] / s["pivot"])
            s["gap"] = float(s["pivot"] / f["c"][-1] - 1)
            if s["risk"] <= STOP_MAX:
                r["setup"] = s

    # 第二阶段里缩量回踩 20 / 50 日线
    r["dry"] = _dry_pullbacks(f, lo)
    return r


def _dry_pullbacks(f: dict, lo: int) -> list[dict]:
    """收盘高过前一天最高价 + 之前几天多数缩量、没有放量下跌、低点碰到 20 或 50 日线 (上下 2%)."""
    c, h, l, rv = f["c"], f["h"], f["l"], np.nan_to_num(f["rvol"], nan=1.0)
    out, last_p = [], -1
    ph = np.r_[np.nan, h[:-1]]
    with np.errstate(invalid="ignore"):
        cand = np.where(f["s2raw"] & (f["s50"] >= TURN) & (c > ph) & f["up"])[0]
    for t in cand:
        if t < max(lo, 30):
            continue
        p = t - 25 + int(np.argmax(h[t - 25:t]))  # 回调前的高点
        if t - p < 4 or p == last_p or c[t] > h[p]:
            continue
        seg = slice(p + 1, t)
        if (rv[seg] < DRY).mean() <= 0.5 or ((rv[seg] >= HEAVY) & f["dn"][seg]).any():
            continue
        under = (c[seg] < f["e50"][seg]).astype(int)
        if len(under) >= 3 and np.convolve(under, [1, 1, 1], "valid").max() == 3:
            continue
        k = p + 1 + int(np.argmin(l[seg]))
        d20, d50 = l[k] / f["e20"][k] - 1, l[k] / f["e50"][k] - 1
        ma = 50 if abs(d50) <= 0.02 else 20 if abs(d20) <= 0.02 else None
        if ma is None:
            continue
        stop = l[k] * 0.99
        risk = float(1 - stop / c[t])
        if risk > STOP_MAX:
            continue
        last_p = p
        out.append({"t": int(t), "hi": int(p), "lo": int(k), "ma": ma, "stop": float(stop), "risk": risk, "rv": float(rv[seg].mean())})
    return out


def to_weekly(d: pd.DataFrame) -> pd.DataFrame:
    """日线合成周线 (标签 = 周一)."""
    idx = pd.DatetimeIndex(d.index)
    naive = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    wk = naive - pd.to_timedelta(naive.weekday, unit="D")
    g = d.groupby(np.asarray(wk))
    w = pd.DataFrame({"Open": g["Open"].first(), "High": g["High"].max(), "Low": g["Low"].min(),
                      "Close": g["Close"].last(), "Volume": g["Volume"].sum()})
    w.index = pd.DatetimeIndex(w.index)
    return w


def week_complete(last_day: pd.Timestamp, now: pd.Timestamp | None = None) -> bool:
    """最后一根日线所在的周走完没有. 周五休市的周 (比如元旦) 看日历: 周五收盘时间过了就算走完."""
    last_day = pd.Timestamp(last_day)
    if last_day.weekday() >= 4:
        return True
    now = now if now is not None else pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    friday = last_day.normalize() + pd.Timedelta(days=4 - last_day.weekday())
    return now >= friday + pd.Timedelta(hours=17)


def analyze_weekly(w: pd.DataFrame, complete: bool = True) -> dict | None:
    """w: 周线. complete=False 时最后一根 (没走完的周) 不参与判定."""
    w = w.dropna(subset=["Close"])
    if not complete:
        w = w.iloc[:-1]
    if len(w) < 48:
        return None
    f = features(w, weekly=True)
    r = run_stages(f)
    r["f"] = f
    return r
