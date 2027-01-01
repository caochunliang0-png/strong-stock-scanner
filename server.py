"""
本地服务: 仪表盘 + 行情 API
    python3 server.py            -> http://localhost:8765
API:
    GET  /api/scan               最新扫描结果
    POST /api/rescan             重新扫描 (后台运行, 约 1-3 分钟)
    GET  /api/status             扫描进度
    GET  /api/chart?sym=X&tf=d   日线 (MA10/20/50/200) / tf=w 周线 (MA10/20/40) + 财报日期
    GET  /api/intraday?sym=X     分时 (5 分钟, 含盘前盘后)
    GET  /api/quotes?syms=A,B    即时报价
    GET  /api/moomoo/status      Moomoo "Scanner" 分组状态 (需要 OpenD)
    POST /api/moomoo/add?syms=X  加入 Scanner 分组
    POST /api/moomoo/sync        同步整体前 20 (新进加入, 按规则移出的从分组移出)
"""
from __future__ import annotations

import json
import math
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import yfinance as yf

import moomoo_sync
import scanner

ROOT = Path(__file__).resolve().parent
PORT = 8765

_cache: dict[str, tuple[float, object]] = {}
_lock = threading.Lock()
_scan_lock = threading.Lock()
status = {"running": False, "msg": "空闲", "frac": 0.0, "error": None, "started": None}


def cached(key: str, ttl: float, fn):
    now = time.time()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
    val = fn()
    with _lock:
        _cache[key] = (now, val)
    return val


def _f(x, nd=4):
    try:
        x = float(x)
    except Exception:  # noqa: BLE001
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, nd)


def history(sym: str, **kw) -> pd.DataFrame:
    """单只股票的 K 线. 用 Ticker.history (线程安全, 不会和正在跑的扫描互相干扰), 被限流就等几秒重试."""
    err = None
    for wait in (0, 2, 5):
        time.sleep(wait)
        try:
            df = yf.Ticker(sym).history(**kw)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            if len(df):
                return df
        except Exception as e:  # noqa: BLE001
            err = e
    if err is not None and "rate" in str(err).lower():
        raise ValueError("Yahoo 限流, 过一会儿再点开试试")
    raise ValueError(f"{sym}: 无数据")


def _session() -> pd.Timestamp:
    return cached("session", 600, scanner.last_session)


def earnings_dates(sym: str) -> dict:
    def go():
        past, nxt = [], None
        try:
            ed = yf.Ticker(sym).get_earnings_dates(limit=16)
            if ed is not None and len(ed):
                now = pd.Timestamp.now(tz=ed.index.tz)
                for ts in ed.index:
                    d = ts.strftime("%Y-%m-%d")
                    if ts <= now:
                        past.append(d)
                    elif nxt is None or d < nxt:
                        nxt = d
        except Exception:  # noqa: BLE001
            pass
        if nxt is None:
            info = scanner.fetch_info([sym]).get(sym, {})
            if info.get("earn_ts") and info["earn_ts"] > time.time() - 86400:
                nxt = pd.Timestamp(info["earn_ts"], unit="s").strftime("%Y-%m-%d")
        if not past and nxt is None:
            raise LookupError(sym)  # 没拿到就不缓存, 下次再试
        return {"past": sorted(set(past)), "next": nxt}

    try:
        return cached(f"earn:{sym}", 6 * 3600, go)
    except LookupError:
        return {"past": [], "next": None}


def daily(sym: str) -> pd.DataFrame:
    """日线; 最新一个已收盘的交易日缺失时用小时线补上, 和扫描结果保持一致."""
    def go():
        df = history(sym, period="3y", interval="1d", auto_adjust=True)
        if scanner._naive_day(df.index[-1]) < _session():
            box = {sym: df}
            scanner.finalize_days(box, _session())
            df = box[sym]
        return df

    return cached(f"daily:{sym}", 120, go).copy()


def chart(sym: str, tf: str) -> dict:
    def go():
        if tf == "w":
            df = scanner.sync_week(history(sym, period="10y", interval="1wk", auto_adjust=True), daily(sym))
            mas = [10, 20, 40]
            keep = 260
        else:
            df = daily(sym)
            mas = [10, 20, 50, 200]
            keep = 520
        c = df["Close"]
        out = {"sym": sym, "tf": tf, "mas": mas}
        for m in mas:
            df[f"ma{m}"] = c.rolling(m).mean()
        df["mavol20"] = df["Volume"].rolling(20).mean()
        tr = pd.concat([df["High"] - df["Low"], (df["High"] - c.shift()).abs(), (df["Low"] - c.shift()).abs()], axis=1).max(axis=1)
        df["atr14"] = tr.rolling(14).mean()
        df = df.iloc[-keep:]
        bars = []
        for ts, r in df.iterrows():
            b = {"t": ts.strftime("%Y-%m-%d"), "o": _f(r["Open"], 3), "h": _f(r["High"], 3), "l": _f(r["Low"], 3),
                 "c": _f(r["Close"], 3), "v": _f(r["Volume"], 0), "mv": _f(r["mavol20"], 0), "atr": _f(r["atr14"], 3)}
            for m in mas:
                b[f"ma{m}"] = _f(r[f"ma{m}"], 3)
            bars.append(b)
        out["bars"] = bars
        out["earnings"] = earnings_dates(sym)
        return out

    return cached(f"chart:{sym}:{tf}", 120, go)


def intraday(sym: str) -> dict:
    def go():
        df = history(sym, period="5d", interval="5m", prepost=True, auto_adjust=False)
        idx = df.index.tz_convert("America/New_York")
        df.index = idx
        last_day = idx[-1].date()
        days = sorted({d.date() for d in idx})
        day = df[[d.date() == last_day for d in idx]]
        # 前收 = 上一交易日常规时段最后一根
        prev_close = None
        if len(days) > 1:
            prev = df[[d.date() == days[-2] for d in idx]]
            reg = prev.between_time("09:30", "15:55")
            prev_close = float(reg["Close"].iloc[-1]) if len(reg) else float(prev["Close"].iloc[-1])
        pts = []
        for ts, r in day.iterrows():
            hm = ts.hour * 60 + ts.minute
            sess = "pre" if hm < 570 else ("post" if hm >= 960 else "reg")
            # 时间戳平移成纽约本地时间显示 (图表库按 UTC 画)
            local = int(ts.tz_localize(None).timestamp())
            pts.append({"t": local, "o": _f(r["Open"], 3), "h": _f(r["High"], 3), "l": _f(r["Low"], 3), "c": _f(r["Close"], 3),
                        "v": _f(r["Volume"], 0), "s": sess})
        reg = day.between_time("09:30", "15:55")
        vwap = None
        if len(reg) and reg["Volume"].sum() > 0:
            tp = (reg["High"] + reg["Low"] + reg["Close"]) / 3
            vw = (tp * reg["Volume"]).cumsum() / reg["Volume"].cumsum()
            vwap = [{"t": int(ts.tz_localize(None).timestamp()), "v": _f(x, 3)} for ts, x in vw.items()]
        return {"sym": sym, "date": str(last_day), "prev_close": _f(prev_close, 3), "points": pts, "vwap": vwap}

    return cached(f"intra:{sym}", 60, go)


def quotes(syms: list[str]) -> dict:
    syms = [s for s in syms if s][:80]

    def go():
        with scanner.YF_LOCK:
            df = yf.download(syms, period="5d", interval="1d", auto_adjust=True, group_by="ticker", progress=False, threads=True)
        out = {}
        for s in syms:
            try:
                d = df[s] if isinstance(df.columns, pd.MultiIndex) else df
                c = d["Close"].dropna()
                out[s] = {"price": _f(c.iloc[-1], 3), "chg": _f(c.iloc[-1] / c.iloc[-2] - 1), "date": c.index[-1].strftime("%Y-%m-%d")}
            except Exception:  # noqa: BLE001
                pass
        return out

    return cached("q:" + ",".join(sorted(syms)), 45, go)


def start_scan():
    with _scan_lock:  # 连点两次也只跑一个
        if status["running"]:
            return False
        status.update(running=True, error=None, started=time.time(), msg="开始扫描", frac=0.0)

    def prog(msg, frac):
        status.update(msg=msg, frac=frac)

    def job():
        try:
            scanner.run_scan(progress=prog)
            status.update(msg="完成", frac=1.0)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            status.update(error=str(e), msg=f"失败: {e}")
        finally:
            status["running"] = False

    threading.Thread(target=job, daemon=True).start()
    return True


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):  # quieter
        if "/api/" in str(a[0] if a else ""):
            return
        super().log_message(fmt, *a)

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _local(self) -> bool:
        """只接受本机页面发来的请求 — 否则你打开的任何网页都能偷偷触发 Moomoo 同步."""
        ok = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in ok and (not origin or urlparse(origin).netloc in ok)

    def do_POST(self):
        if not self._local():
            return self._send(403, {"ok": False, "error": "forbidden"})
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/rescan":
                return self._send(200, {"started": start_scan(), "status": status})
            if u.path == "/api/moomoo/add":
                syms = [x.strip().upper() for x in q.get("syms", "").split(",") if x.strip()]
                return self._send(200, moomoo_sync.add(syms))
            if u.path == "/api/moomoo/sync":
                return self._send(200, moomoo_sync.sync())
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._send(200, {"ok": False, "error": str(e)})
        self._send(404, {"error": "not found"})

    def do_GET(self):
        if not self._local():
            return self._send(403, {"error": "forbidden"})
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        sym = q.get("sym", "").upper().strip()
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, (ROOT / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/scan":
                if not scanner.SCAN_FILE.exists():
                    return self._send(200, {"empty": True, "status": status})
                return self._send(200, scanner.SCAN_FILE.read_bytes())
            if u.path == "/api/moomoo/status":
                return self._send(200, moomoo_sync.status())
            if u.path == "/api/status":
                return self._send(200, status)
            if u.path == "/api/chart":
                return self._send(200, chart(sym, q.get("tf", "d")))
            if u.path == "/api/intraday":
                return self._send(200, intraday(sym))
            if u.path == "/api/quotes":
                return self._send(200, quotes(q.get("syms", "").upper().split(",")))
            self._send(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._send(500, {"error": str(e)})


if __name__ == "__main__":
    # 扫描结果超过 12 小时就自动重扫
    if not scanner.SCAN_FILE.exists() or time.time() - scanner.SCAN_FILE.stat().st_mtime > 12 * 3600:
        start_scan()
    print(f"强势股 Scanner → http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
