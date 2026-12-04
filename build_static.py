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
import math
import os
import pickle
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yfinance as yf

import scanner

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
EARN_CACHE = ROOT / "data" / "earnings_cache.json"
REPO_URL = os.environ.get("REPO_URL", "")  # GitHub Actions 里自动传入, 用于"手动重新扫描"链接


def _f(x, nd=3):
    try:
        x = float(x)
    except Exception:  # noqa: BLE001
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, nd)


def bars(df: pd.DataFrame, mas: list[int], keep: int) -> list[dict]:
    df = df.dropna(subset=["Close"]).copy()
    c = df["Close"]
    for m in mas:
        df[f"ma{m}"] = c.rolling(m).mean()
    df["mv"] = df["Volume"].rolling(20).mean()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - c.shift()).abs(), (df["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    out = []
    for ts, r in df.iloc[-keep:].iterrows():
        b = {"t": ts.strftime("%Y-%m-%d"), "o": _f(r["Open"]), "h": _f(r["High"]), "l": _f(r["Low"]), "c": _f(r["Close"]),
             "v": _f(r["Volume"], 0), "mv": _f(r["mv"], 0), "atr": _f(r["atr"])}
        for m in mas:
            b[f"ma{m}"] = _f(r[f"ma{m}"])
        out.append(b)
    return out


def batch_download(syms: list[str], **kw) -> dict[str, pd.DataFrame]:
    out = {}
    for i in range(0, len(syms), 120):
        chunk = syms[i:i + 120]
        for attempt in range(3):
            try:
                df = yf.download(chunk, group_by="ticker", threads=True, progress=False, **kw)
                break
            except Exception as e:  # noqa: BLE001
                print("retry", e)
                time.sleep(3 + attempt * 3)
        else:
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


def intraday_payload(df: pd.DataFrame, sym: str) -> dict | None:
    if df is None or df.empty:
        return None
    df = df.copy()
    df.index = df.index.tz_convert("America/New_York")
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
        pts.append({"t": int(ts.tz_localize(None).timestamp()), "o": _f(r["Open"]), "h": _f(r["High"]), "l": _f(r["Low"]),
                    "c": _f(r["Close"]), "v": _f(r["Volume"], 0), "s": sess})
    reg = day.between_time("09:30", "15:55")
    vwap = None
    if len(reg) and reg["Volume"].sum() > 0:
        tp = (reg["High"] + reg["Low"] + reg["Close"]) / 3
        vw = (tp * reg["Volume"]).cumsum() / reg["Volume"].cumsum()
        vwap = [{"t": int(ts.tz_localize(None).timestamp()), "v": _f(x)} for ts, x in vw.items()]
    if not pts:
        return None
    return {"sym": sym, "date": str(days[-1]), "prev_close": _f(prev_close), "points": pts, "vwap": vwap}


def past_earnings(syms: list[str]) -> dict[str, list[str]]:
    cache = json.loads(EARN_CACHE.read_text()) if EARN_CACHE.exists() else {}
    now = time.time()
    todo = [s for s in syms if now - cache.get(s, {}).get("_ts", 0) > 5 * 86400]

    def one(s):
        try:
            ed = yf.Ticker(s).get_earnings_dates(limit=12)
            nowts = pd.Timestamp.now(tz=ed.index.tz)
            return s, sorted({t.strftime("%Y-%m-%d") for t in ed.index if t <= nowts})
        except Exception:  # noqa: BLE001
            return s, cache.get(s, {}).get("past", [])

    if todo:
        print(f"earnings dates: {len(todo)} symbols")
        with ThreadPoolExecutor(6) as ex:
            for s, past in ex.map(one, todo):
                cache[s] = {"_ts": now, "past": past}
        EARN_CACHE.write_text(json.dumps(cache))
    return {s: cache.get(s, {}).get("past", []) for s in syms}


def main():
    cached = "--cached" in sys.argv
    t0 = time.time()
    scan = scanner.run_scan(refresh_prices=not cached)
    prices = pickle.load(open(scanner.PRICES_FILE, "rb"))["data"]

    rows = scan["watchlist"] + scan.get("retained", []) + scan.get("candidates_more", []) + scan.get("removed", [])
    for g in scan.get("by_group", {}).values():
        rows += g
    syms = sorted({r["sym"] for r in rows})
    print(f"building charts for {len(syms)} symbols")

    weekly = batch_download(syms, period="10y", interval="1wk", auto_adjust=True)
    intra = batch_download(syms, period="5d", interval="5m", prepost=True, auto_adjust=False)
    earn = past_earnings(syms)
    nxt = {r["sym"]: r.get("earn_date") for r in rows if r.get("earn_date")}

    if SITE.exists():
        shutil.rmtree(SITE)
    (SITE / "c").mkdir(parents=True)
    (SITE / "data").mkdir()
    n_ok = 0
    for s in syms:
        e = {"past": earn.get(s, []), "next": nxt.get(s)}
        payload = {}
        d = prices.get(s)
        if d is not None and len(d) > 30:
            payload["d"] = {"sym": s, "tf": "d", "mas": [10, 20, 50, 200], "bars": bars(d, [10, 20, 50, 200], 400), "earnings": e}
        w = weekly.get(s)
        if w is not None and len(w) > 10:
            payload["w"] = {"sym": s, "tf": "w", "mas": [10, 20, 40], "bars": bars(w, [10, 20, 40], 260), "earnings": e}
        try:
            ip = intraday_payload(intra.get(s), s)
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
