"""
生成静态网站 (给 GitHub Pages / iPad 用)
=====================================
1. 跑一次完整扫描 (scanner.run_scan)
2. 给页面上会出现的每只股票预先生成 日K / 周K / 分时 图表数据
3. 输出到 site/:  index.html (静态模式) + data/scan.json + c/<SYM>.json

用法: python3 build_static.py            (完整: 下载行情 + 扫描 + 生成)
      python3 build_static.py --cached   (用已缓存的日线, 本地测试用)
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

import scanner
import stages
from chartdata import daily, num, weekly

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
REPO_URL = os.environ.get("REPO_URL", "")  # GitHub Actions 里自动传入, 用于"手动重新扫描"链接


def batch_download(syms: list[str], **kw) -> dict[str, pd.DataFrame]:
    """分批下载; 被限流漏掉的隔一会儿再单独补两轮."""
    out: dict[str, pd.DataFrame] = {}
    for wait in (0, 10, 30):
        left = [s for s in syms if s not in out]
        if not left:
            break
        time.sleep(wait)
        for i in range(0, len(left), 120):
            chunk = left[i:i + 120]
            try:
                with scanner.YF_LOCK:
                    df = yf.download(chunk, group_by="ticker", threads=True, progress=False, **kw)
            except Exception as e:  # noqa: BLE001
                print("retry", e)
                continue
            for s in chunk:
                try:
                    d = df[s] if isinstance(df.columns, pd.MultiIndex) else df
                    d = d.dropna(subset=["Close"])
                    if len(d):
                        out[s] = d
                except Exception:  # noqa: BLE001
                    pass
    return out


def intraday_payload(df: pd.DataFrame, sym: str, session) -> dict | None:
    if df is None or df.empty:
        return None
    df = df.copy()
    df.index = df.index.tz_convert("America/New_York")
    # 只画到最近一个已收盘的交易日: 云端任务常常拖到次日盘前才跑, 否则只剩几根盘前的点
    df = df[[d.date() <= session.date() for d in df.index]]
    if df.empty:
        return None
    days = sorted({d.date() for d in df.index})
    day = df[[d.date() == days[-1] for d in df.index]]
    prev_close = None
    if len(days) > 1:
        prev = df[[d.date() == days[-2] for d in df.index]]
        reg = prev.between_time("09:30", "15:55")
        prev_close = float((reg if len(reg) else prev)["Close"].iloc[-1])
    pts = []
    for ts, r in day.iterrows():
        hm = ts.hour * 60 + ts.minute
        sess = "pre" if hm < 570 else ("post" if hm >= 960 else "reg")
        pts.append({"t": int(ts.tz_localize(None).timestamp()), "o": num(r["Open"]), "h": num(r["High"]), "l": num(r["Low"]),
                    "c": num(r["Close"]), "v": num(r["Volume"], 0), "s": sess})
    reg = day.between_time("09:30", "15:55")
    vwap = None
    if len(reg) and reg["Volume"].sum() > 0:
        tp = (reg["High"] + reg["Low"] + reg["Close"]) / 3
        vw = (tp * reg["Volume"]).cumsum() / reg["Volume"].cumsum()
        vwap = [{"t": int(ts.tz_localize(None).timestamp()), "v": num(x)} for ts, x in vw.items()]
    if not pts:
        return None
    return {"sym": sym, "date": str(days[-1]), "prev_close": num(prev_close), "points": pts, "vwap": vwap}


def main():
    cached = "--cached" in sys.argv
    t0 = time.time()
    scan = scanner.run_scan(refresh_prices=not cached)
    with open(scanner.PRICES_FILE, "rb") as f:
        prices = pickle.load(f)["data"]
    session = pd.Timestamp(scan["data_date"])

    rows = scan["watchlist"] + scan["retained"] + scan["candidates_more"] + scan["removed"]
    for g in scan.get("by_group", {}).values():
        rows += g
    rows += scan.get("rows", {}).values()
    syms = sorted({r["sym"] for r in rows})
    print(f"building charts for {len(syms)} symbols")

    wk = batch_download(syms, period="10y", interval="1wk", auto_adjust=True)
    n_weekly = len(wk)
    wk = {s: scanner.sync_week(wk.get(s), prices.get(s)) for s in syms}  # 还是没有的, 用三年日线合成周线
    intra = batch_download(syms, period="5d", interval="5m", prepost=True, auto_adjust=False)
    earn = scanner.past_earnings(syms)
    nxt = {r["sym"]: r.get("earn_date") for r in rows if r.get("earn_date")}

    if n_weekly < 0.8 * len(syms) or len(intra) < 0.8 * len(syms):
        scan["warnings"].append(f"图表数据不全: 周K {n_weekly}/{len(syms)}, 分时 {len(intra)}/{len(syms)}")
    if SITE.exists():
        shutil.rmtree(SITE)
    (SITE / "c").mkdir(parents=True)
    (SITE / "data").mkdir()
    n_ok = 0
    week_done = stages.week_complete(session)
    for s in syms:
        e = {"past": earn.get(s, []), "next": nxt.get(s)}
        payload = {}
        d = prices.get(s)
        if d is not None and len(d) > 30:
            payload["d"] = daily(s, d, e)
        w = wk.get(s)
        if w is not None and len(w) > 10:
            payload["w"] = weekly(s, w, d, e, week_done)
        try:
            ip = intraday_payload(intra.get(s), s, session)
        except Exception:  # noqa: BLE001
            ip = None
        if ip:
            payload["i"] = ip
        if payload:
            (SITE / "c" / f"{s}.json").write_text(json.dumps(payload, separators=(",", ":")))
            n_ok += 1
    scan["static"] = {"built": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "repo": REPO_URL, "charts": n_ok}
    (SITE / "data" / "scan.json").write_text(json.dumps(scan, ensure_ascii=False, separators=(",", ":")))
    html = (ROOT / "dashboard.html").read_text()
    inject = f'<script>window.STATIC_MODE=true;window.REPO_URL={json.dumps(REPO_URL)};</script>\n'
    html = html.replace("<script src=\"https://unpkg.com/lightweight-charts", inject + "<script src=\"https://unpkg.com/lightweight-charts", 1)
    (SITE / "index.html").write_text(html)
    (SITE / ".nojekyll").write_text("")
    size = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file()) / 1e6
    print(f"site built: {n_ok}/{len(syms)} charts, {size:.1f} MB, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
