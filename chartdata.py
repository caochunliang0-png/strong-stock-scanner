"""
图表数据: 日K / 周K 的 K 线 + 均线 + 量能比 + 阶段 + 买点 / VCP 标注.
本地服务 (server.py) 和云端静态页 (build_static.py) 共用, 保证两边画的一样, 也和扫描结果用同一套判定 (stages.py).

每根 K 线: t,o,h,l,c,v  mv=20 日均量  rv=量能比  atr  maN  s=阶段 (0-4)  x=1 财报后第一天/期权到期/调仓日 (量不算)
标注 (note): ev = 标记; base = 筑底区间; vcp = 收缩线 + 买点 + 止损
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import stages

D_MAS, W_MAS = [10, 20, 50, 200], [10, 20, 40]


def num(x, nd=3):
    try:
        x = float(x)
    except Exception:  # noqa: BLE001
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, nd)


def bars(df: pd.DataFrame, mas: list[int], keep: int, extra: dict[str, dict] | None = None) -> list[dict]:
    """extra: {日期: {字段: 值}} 合并进对应的 K 线."""
    df = df.dropna(subset=["Close"]).copy()
    c, v = df["Close"], df["Volume"]
    for m in mas:
        df[f"ma{m}"] = c.rolling(m).mean()
    df["mv"] = v.rolling(20).mean()
    df["rv"] = v / v.shift(1).rolling(20).mean()  # 量能比: 和前 20 根 (不含当天) 的平均比
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - c.shift()).abs(), (df["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    out = []
    for ts, r in df.iloc[-keep:].iterrows():
        t = ts.strftime("%Y-%m-%d")
        b = {"t": t, "o": num(r["Open"]), "h": num(r["High"]), "l": num(r["Low"]), "c": num(r["Close"]),
             "v": num(r["Volume"], 0), "mv": num(r["mv"], 0), "rv": num(r["rv"], 2), "atr": num(r["atr"])}
        for m in mas:
            b[f"ma{m}"] = num(r[f"ma{m}"])
        if extra and t in extra:
            b.update(extra[t])
        out.append(b)
    return out


def _stage_bars(r: dict, days: list[str]) -> dict[str, dict]:
    f = r["f"]
    out = {}
    for t in range(f["start"], len(days)):
        b = {"s": int(r["st"][t]), "e50": num(f["e50"][t]), "e200": num(f["e200"][t])}
        if f["special"][t]:
            b["x"] = 1
        if r["pend"][t]:
            b["p"] = 1
        out[days[t]] = b
    return out


def daily(sym: str, d: pd.DataFrame, earn: dict, keep: int = 400) -> dict:
    """earn: {"past": [日期], "next": 日期}"""
    d = d.dropna(subset=["Close"])
    out = {"sym": sym, "tf": "d", "mas": D_MAS, "earnings": earn}
    r = stages.analyze(d, earn.get("past") or ())
    if r is None:
        out["bars"] = bars(d, D_MAS, keep)
        return out
    days = [ts.strftime("%Y-%m-%d") for ts in d.index]
    out["bars"] = bars(d, D_MAS, keep, _stage_bars(r, days))
    f, n = r["f"], len(d)
    lo = max(0, n - keep)
    ev = []

    def mark(k, t, **kw):
        if t >= lo:
            ev.append({"k": k, "t": days[t], **kw})

    for t in np.where(f["dist"])[0]:
        mark("dist", t)
    for t in np.where(r["below"] == 3)[0]:  # 收盘跌破 50 日线第 3 天还没收回
        if r["st"][t] in (0, 2, 3):
            mark("brk50", t)
    bases = []
    for e in r["events"]:
        if e["k"] == "s12":
            t = e["t"]
            stop = float(f["l"][max(0, t - 9):t + 1].min() * 0.99)
            mark("s12", t, stop=num(stop, 2), risk=num(1 - stop / f["c"][t], 4), base=bool(e["base"]))
            if e["brk"] != t:
                mark("vol", e["brk"], via=e["via"])
            if e["via"] == "range" and e["brk"] >= lo:
                a = max(lo, e["brk"] - f["quarter"])
                bases.append({"a": days[a], "b": days[t], "top": num(e["top"], 2), "bot": num(e["bot"], 2)})
    for x in r["dry"]:
        mark("dpb", x["t"], ma=x["ma"], stop=num(x["stop"], 2), risk=num(x["risk"], 4))
    vcps = []

    def vcp(s, t):
        if s["legs"][0]["hi"] < lo:
            return
        vcps.append({"legs": [{"a": days[x["hi"]], "ap": num(x["hp"], 2), "b": days[x["lo"]], "bp": num(x["lp"], 2),
                               "dep": num(x["dep"], 4), "rv": num(x["rv"], 2)} for x in s["legs"]],
                     "pivot": num(s["pivot"], 2), "stop": num(s["stop"], 2), "risk": num(s["risk"], 4),
                     "t": days[t] if t is not None else None, "end": days[min(n - 1, t + 10) if t is not None else n - 1]})
        if t is not None:
            mark("vcp", t, stop=num(s["stop"], 2), risk=num(s["risk"], 4), pivot=num(s["pivot"], 2))

    for s in r["vcps"]:
        vcp(s, s["t"])
    if r["setup"]:
        vcp(r["setup"], None)
    out["note"] = {"ev": ev, "base": bases, "vcp": vcps}
    return out


def weekly(sym: str, w: pd.DataFrame, d: pd.DataFrame, earn: dict, week_done: bool, keep: int = 260) -> dict:
    """w: 周线 (可以比日线长); 阶段只用日线 d 合成的周线判, 和扫描结果保持一致."""
    extra = {}
    if d is not None and len(d):
        wk = stages.to_weekly(d.dropna(subset=["Close"]))
        r = stages.analyze_weekly(wk, week_done)
        if r is not None:
            extra = _stage_bars(r, [ts.strftime("%Y-%m-%d") for ts in r["f"]["idx"]])  # 两边都用周一做标签 (sync_week)
    return {"sym": sym, "tf": "w", "mas": W_MAS, "earnings": earn, "bars": bars(w, W_MAS, keep, extra)}
