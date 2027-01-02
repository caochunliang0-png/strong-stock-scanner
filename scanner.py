"""
强势股 Scanner — 趋势模板筛选 + 相对强度排名
==========================================

筛选 (全部满足才进观察名单):
  1. 收盘 > 50 日线
  2. 50 日线 > 200 日线
  3. 200 日线向上 (今天的 200MA > 一个月前的 200MA)
  4. 距 52 周低点 >= +30%
  5. 距 52 周高点 <= 25%
  6. 6 个月涨幅跑赢 SPY
  (+ 流动性: 股价 >= $10, 50 日平均成交额 >= $20M)

相对强度 (每项都在全市场里转成 1-99 百分位, 再加权):
  RS1 超额收益 50%  — 个股 3/6/9/12 个月涨幅减 SPY 同期, 近 3 个月权重加倍
  RS2 回调抗跌 25%  — 最近一次 SPY 回调 (峰值->谷底) 期间, 个股涨跌 - SPY 涨跌
  RS3 新高领先 25%  — SPY 谷底之后谁先创 52 周新高; SPY 还没回前高就创新高 = 领先

阶段判定 (stages.py, 用 EMA): 每只股票标日线 / 周线第几阶段, 找 1→2 转折、VCP、缩量回踩. 不影响上面的筛选和排名.

名单维护:
  - 每次扫描取综合 RS 前 20 (优先板块龙头 / 新兴成长)
  - 旧成员: 排名掉出前 20 且 收盘 < 50 日线 -> 移出; 只满足其一则保留观察
  - 大盘回调结束后重新扫描, 回调窗口会自动更新为最新一次, 排名随之重排
  - 只用已收盘的日线 (盘中运行时丢掉当天没走完的那根), 因为"跌破 50 日线"看的是收盘

数据源: Yahoo Finance (行情 / 筛选器 / 基本面) + Wikipedia S&P 500/400/600 成分股 (GICS 板块/细分行业)
任何一个源失败: 沿用上次的数据 + 在页面上显示警告, 绝不把残缺数据当成正常结果存下来
"""
from __future__ import annotations

import io
import json
import math
import os
import pickle
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import stages
import themes

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
# data/ 里进 git 的 4 个文件归云端写; 本机运行写到 data/local/ (不进 git), 这样 git pull 永远不冲突.
IN_CI = os.environ.get("GITHUB_ACTIONS") == "true"
OUT = DATA if IN_CI else DATA / "local"
OUT.mkdir(exist_ok=True)
PRICES_FILE = DATA / "prices.pkl"
SCAN_FILE = DATA / "latest_scan.json"
NY = ZoneInfo("America/New_York")
_io_lock = threading.RLock()
YF_LOCK = threading.Lock()  # yf.download 内部用全局变量存结果, 两个线程同时调用会互相清空数据 — 必须排队

UA = {"User-Agent": "Mozilla/5.0 (stock-scanner research script)"}
BENCH = "SPY"
TOP_N = 20
MIN_PRICE = 10.0
MIN_DOLLAR_VOL = 20e6
MIN_MCAP = 2e9  # 非标普成分股的最低市值
# 过度延伸: 离 50 日线 > 25% 或 离 10 日线 > 8% -> 止损距离远, 别追
EXT50_MAX = 0.25
EXT10_MAX = 0.08
PULLBACK_MIN = 0.05  # SPY 回撤 >= 5% 才算一次"大盘回调"

SECTOR_ETF = {
    "Information Technology": "XLK",
    "Communication Services": "XLC",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Financials": "XLF",
    "Health Care": "XLV",
    "Industrials": "XLI",
    "Materials": "XLB",
    "Real Estate": "XLRE",
    "Utilities": "XLU",
}
SECTOR_CN = {
    "Information Technology": "信息技术",
    "Communication Services": "通讯服务",
    "Consumer Discretionary": "可选消费",
    "Consumer Staples": "必需消费",
    "Energy": "能源",
    "Financials": "金融",
    "Health Care": "医疗保健",
    "Industrials": "工业",
    "Materials": "原材料",
    "Real Estate": "房地产",
    "Utilities": "公用事业",
}
# 细分行业 ETF (有就显示, 没有就只看板块 ETF)
INDUSTRY_ETF = {
    "Semiconductors": "SMH",
    "Semiconductor Materials & Equipment": "SMH",
    "Semiconductor Equipment & Materials": "SMH",
    "Application Software": "IGV",
    "Systems Software": "IGV",
    "Software - Application": "IGV",
    "Software - Infrastructure": "IGV",
    "Biotechnology": "XBI",
    "Regional Banks": "KRE",
    "Banks - Regional": "KRE",
    "Aerospace & Defense": "ITA",
    "Homebuilding": "XHB",
    "Residential Construction": "XHB",
    "Gold": "GDX",
    "Oil & Gas Exploration & Production": "XOP",
    "Oil & Gas E&P": "XOP",
    "Broadline Retail": "XRT",
    "Internet & Direct Marketing Retail": "XRT",
    "Internet Retail": "XRT",
}
EXTRA_ETFS = sorted(set(INDUSTRY_ETF.values()))
ETF_NAME = {
    "XLK": "科技", "XLC": "通讯", "XLY": "可选消费", "XLP": "必需消费", "XLE": "能源",
    "XLF": "金融", "XLV": "医疗", "XLI": "工业", "XLB": "原材料", "XLRE": "地产",
    "XLU": "公用事业", "SMH": "半导体", "IGV": "软件", "XBI": "生物科技", "KRE": "地区银行",
    "ITA": "航空国防", "XHB": "住宅建筑", "GDX": "金矿", "XOP": "油气开采", "XRT": "零售",
}
YAHOO_SECTOR_MAP = {
    "Technology": "Information Technology",
    "Communication Services": "Communication Services",
    "Consumer Cyclical": "Consumer Discretionary",
    "Consumer Defensive": "Consumer Staples",
    "Energy": "Energy",
    "Financial Services": "Financials",
    "Healthcare": "Health Care",
    "Industrials": "Industrials",
    "Basic Materials": "Materials",
    "Real Estate": "Real Estate",
    "Utilities": "Utilities",
}

# 不在 S&P 1500 里、但值得盯的新兴成长股 / 大型外国龙头 (板块信息从 Yahoo 补)
EXTRA_GROWTH = """
ASML TSM ARM SHOP MELI SE NU SPOT RDDT HOOD SOFI AFRM UPST TOST DUOL CAVA ONON BIRK CELH HIMS
TEM RKLB ASTS LUNR IONQ RGTI QBTS QUBT OKLO SMR NNE LEU BE EOSE CRDO ALAB CRWV NBIS IREN CIFR
WULF CLSK MARA RIOT CORZ APLD NET SNOW MDB ZS OKTA S CFLT GTLB ESTC PATH U DOCN TWLO BILL
SNAP PINS ROKU DKNG RBLX TTWO APP AXON PLTR CLS VRT POWL STRL KTOS AVAV RCAT JOBY ACHR SYM
TMDX NVMI ONTO CAMT VIK RYAAY GRAB CPNG BABA PDD JD BIDU FUTU TME NTES XPEV LI NIO RIVN LCID
SN WRBY ELF CROX DECK LULU GLBE MNDY WIX CYBR CHKP FROG TEAM HUBS WDAY ADSK VEEV IOT DDOG
CRCL FIGR KLAR BLSH CHYM ETOR MNTN SAIL NUVL MRNA BNTX ARGX INSM VKTX SRPT ALNY ARWR RVMD
""".split()


# ---------------------------------------------------------------- 读写缓存
def write_json(path: Path, obj, **kw) -> None:
    """先写临时文件再替换, 中途断掉也不会留下半个文件."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, **kw))
    os.replace(tmp, path)


def _read(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None


def load_symbol_cache(name: str) -> dict:
    """{sym: {_ts, ...}} 类缓存: 云端和本机两份里, 每只股票取较新的."""
    out = _read(DATA / name) or {}
    if OUT != DATA:
        for s, v in (_read(OUT / name) or {}).items():
            if v.get("_ts", 0) >= out.get(s, {}).get("_ts", 0):
                out[s] = v
    return out


def _state_ts(st: dict) -> float:
    return st.get("updated") or pd.Timestamp(st.get("last_scan") or "2000-01-01").timestamp()


def load_state() -> dict:
    """名单状态: 云端和本机两份里取较新的."""
    cand = [x for x in (_read(DATA / "watchlist_state.json"), _read(OUT / "watchlist_state.json")) if x]
    return max(cand, key=_state_ts) if cand else {"members": {}, "removed": []}


# ---------------------------------------------------------------- universe
def _wiki_table(url: str) -> pd.DataFrame:
    html = requests.get(url, headers=UA, timeout=30).text
    for t in pd.read_html(io.StringIO(html)):
        cols = [str(c) for c in t.columns]
        if "Symbol" in cols and "GICS Sector" in cols:
            return t
    raise RuntimeError(f"no constituents table at {url}")


WIKI = [  # 名称, 网址, 少于这个数量就当作失败
    ("SP500", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", 480),
    ("SP400", "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", 380),
    ("SP600", "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies", 570),
]
UNI_VERSION = 3  # 改了股票池的构建方法就加 1, 强制重建
_PREFERRED = re.compile(r"-(P[A-Z]?|WT[A-Z]?|UN?|R)$")  # 优先股 / 权证 / unit / 认购权


def _screen(query) -> list[dict]:
    """Yahoo 筛选器, 翻页取全部; 每页失败重试 3 次."""
    out, off = [], 0
    while True:
        for attempt in range(3):
            try:
                r = yf.screen(query, size=250, offset=off, sortField="intradaymarketcap", sortAsc=False)
                break
            except Exception:  # noqa: BLE001
                if attempt == 2:
                    raise
                time.sleep(3 * (attempt + 1))
        out += r["quotes"]
        off += 250
        if off >= (r.get("total") or 0) or not r["quotes"]:
            return out


def _yahoo_universe() -> tuple[list[dict], dict[str, tuple[str, str]], int]:
    """(市值 >= $20 亿的美股, {sym: (Yahoo 板块, Yahoo 行业)}, 失败的行业数)."""
    from yfinance import EquityQuery as Q
    us = [Q("eq", ["region", "us"]), Q("is-in", ["exchange", "NMS", "NYQ", "NGM", "NCM", "ASE", "BTS"])]
    big = {x["symbol"]: x for x in _screen(Q("and", us + [Q("gte", ["intradaymarketcap", MIN_MCAP])]))}
    cls, bad = {}, 0
    for sec, inds in us[0].valid_values["industry"].items():
        for ind in inds:
            try:
                for x in _screen(Q("and", us + [Q("gte", ["intradaymarketcap", 3e8]), Q("eq", ["industry", ind])])):
                    cls[x["symbol"]] = (sec, ind.replace("—", " - "))  # 和 .info / INDUSTRY_ETF 的写法统一
                    if (x.get("marketCap") or 0) >= MIN_MCAP:  # 大列表翻页时偶尔漏几只, 用分行业的结果补上
                        big.setdefault(x["symbol"], x)
            except Exception:  # noqa: BLE001
                bad += 1
    return list(big.values()), cls, bad


def build_universe(force: bool = False, warnings: list | None = None) -> dict:
    """{symbol: {name, co, sector, sub, yind, index}} — 一周刷新一次.

    某个源失败时沿用上次那部分, 记进 stale, 下次运行会再试 (而不是把残缺的池子存 7 天).
    """
    warnings = warnings if warnings is not None else []
    old = max((x for x in (_read(DATA / "universe.json"), _read(OUT / "universe.json")) if x),
              key=lambda x: (x.get("_v", 1), x.get("_ts", 0)), default={})
    fresh = old.get("_v") == UNI_VERSION and not old.get("stale") and time.time() - old.get("_ts", 0) < 7 * 86400
    if fresh and not force:
        return old["symbols"]
    prev = old.get("symbols", {})
    syms: dict[str, dict] = {}
    stale = []
    for idx, url, least in WIKI:
        part = {}
        try:
            t = _wiki_table(url)
            name_col = "Security" if "Security" in t.columns else t.columns[1]
            for _, r in t.iterrows():
                s = str(r["Symbol"]).strip().replace(".", "-")
                part[s] = {"name": str(r[name_col]), "sector": str(r["GICS Sector"]), "sub": str(r["GICS Sub-Industry"]), "index": idx}
            if len(part) < least:
                raise RuntimeError(f"只有 {len(part)} 只")
        except Exception as e:  # noqa: BLE001
            print(f"[universe] {idx} failed: {e}")
            stale.append(idx)
            part = {s: v for s, v in prev.items() if v.get("index") == idx}
        for s, v in part.items():
            syms.setdefault(s, v)
    # 全美上市、市值 >= $20 亿的 (覆盖次新股 / 不在标普里的成长股, 比如 NTSK)
    cls = {}
    try:
        big, cls, bad = _yahoo_universe()
        if len(big) < 1500 or bad > 15:
            raise RuntimeError(f"只有 {len(big)} 只, {bad} 个行业失败")
        for x in big:
            s = x["symbol"]
            sec, ind = cls.get(s, (None, None))
            if _PREFERRED.search(s) or ind == "Shell Companies":
                continue
            if ind is None:  # 这个行业的查询失败了: 沿用上次的分类; 从没分类过的是债券之类, 不要
                if s in prev:
                    syms.setdefault(s, prev[s])
                continue
            nm = x.get("longName") or x.get("shortName") or s
            syms.setdefault(s, {"name": nm, "sector": YAHOO_SECTOR_MAP.get(sec), "sub": ind, "index": "ALLUS"})
            syms[s]["co"] = nm
    except Exception as e:  # noqa: BLE001
        print(f"[universe] yahoo screener failed: {e!r}")
        stale.append("全美 ≥$20 亿")
        for s, v in prev.items():
            if not str(v.get("index", "")).startswith("SP"):
                syms.setdefault(s, v)
    for s in EXTRA_GROWTH:
        sec, ind = cls.get(s, (None, None))
        syms.setdefault(s, {"name": s, "sector": YAHOO_SECTOR_MAP.get(sec), "sub": ind, "index": "GROWTH"})
    for s, v in syms.items():  # 统一的行业分类 (Yahoo), 龙头 / 行业第一都按它分组
        v["yind"] = cls[s][1] if s in cls else prev.get(s, {}).get("yind")
    if stale:
        warnings.append(f"股票池来源失败: {', '.join(stale)} — 已沿用上次名单, 下次扫描会重试")
    if len(syms) < 1500:
        raise RuntimeError(f"股票池只有 {len(syms)} 只, 放弃本次扫描")
    write_json(OUT / "universe.json", {"_v": UNI_VERSION, "_ts": time.time(), "stale": stale, "symbols": syms})
    return syms


# ---------------------------------------------------------------- prices
def _split(df, batch: list[str], cols=("Open", "High", "Low", "Close", "Volume")) -> dict[str, pd.DataFrame]:
    out = {}
    for s in batch:
        try:
            d = df[s] if isinstance(df.columns, pd.MultiIndex) else df
            d = d[list(cols)].dropna(subset=["Close"])
            if len(d):
                out[s] = d
        except Exception:  # noqa: BLE001
            pass
    return out


def _dl(batch: list[str], **kw) -> dict[str, pd.DataFrame]:
    for attempt in range(3):
        try:
            with YF_LOCK:
                df = yf.download(batch, group_by="ticker", threads=True, progress=False, auto_adjust=True, **kw)
            return _split(df, batch)
        except Exception as e:  # noqa: BLE001
            print(f"[prices] attempt {attempt}: {e}")
            time.sleep(3 * (attempt + 1))
    return {}


def _naive_day(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return (ts.tz_localize(None) if ts.tzinfo is not None else ts).normalize()


def session_closed(day, now: datetime | None = None) -> bool:
    """这个交易日收盘了没有 (纽约 16:15 之后才算, 留出收盘价确认时间)."""
    now = now or datetime.now(NY)
    day = pd.Timestamp(day).date()
    return day < now.date() or (day == now.date() and (now.hour, now.minute) >= (16, 15))


def hourly_days(h: pd.DataFrame) -> pd.DataFrame:
    """1 小时 K 线 (常规时段) 合成日线."""
    idx = h.index.tz_convert(NY) if h.index.tz is not None else h.index
    return h.groupby(pd.DatetimeIndex(idx.date)).agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})


def last_session(daily_spy: pd.DataFrame | None = None) -> pd.Timestamp:
    """最近一个已收盘的交易日. 用 SPY 小时线判断, 因为日线最新一天偶尔是空的."""
    days = []
    h = _dl([BENCH], period="5d", interval="1h", prepost=False).get(BENCH)
    if h is not None:
        days += list(hourly_days(h).index)
    if daily_spy is not None:
        days += [_naive_day(x) for x in daily_spy.index[-5:]]
    days = [d for d in days if session_closed(d)]
    if not days:
        raise RuntimeError("无法确定最近交易日 (SPY 数据下载失败)")
    return max(days)


def finalize_days(out: dict[str, pd.DataFrame], session: pd.Timestamp) -> int:
    """丢掉没收盘的当天 K 线; 日线缺最新一天的, 用小时线拼出来补上. 返回补了几只."""
    for s in list(out):
        d = out[s]
        n_drop = sum(_naive_day(x) > session for x in d.index[-5:])
        if n_drop:
            out[s] = d.iloc[:-n_drop]
    lag = [s for s, d in out.items() if len(d) and _naive_day(d.index[-1]) < session]
    n_fixed = 0
    for i in range(0, len(lag), 200):
        for s, h in _dl(lag[i:i + 200], period="5d", interval="1h", prepost=False).items():
            d, agg = out[s], hourly_days(h)
            last = _naive_day(d.index[-1])
            new = agg[(agg.index > last) & (agg.index <= session)].copy()
            if new.empty:
                continue
            # 小时线不含集合竞价, 成交量偏低: 用前几天 日线量/小时线量 的比例还原
            daily_v = pd.Series(d["Volume"].values[-8:], index=[_naive_day(x) for x in d.index[-8:]])
            ratio = (daily_v / agg["Volume"].replace(0, np.nan)).dropna()
            if len(ratio):
                new["Volume"] = new["Volume"] * float(np.clip(ratio.median(), 1, 3))
            if d.index.tz is not None:
                new.index = new.index.tz_localize(d.index.tz)
            out[s] = pd.concat([d, new[d.columns]])
            n_fixed += 1
    if n_fixed:
        print(f"[patch] 用小时线补齐了 {n_fixed} 只股票的最新交易日")
    return n_fixed


def sync_week(w: pd.DataFrame | None, d: pd.DataFrame | None) -> pd.DataFrame | None:
    """用日线重算周 K 最后两周: Yahoo 周线常缺最新一天, 或把本周拆成两根."""
    if d is None or len(d) < 15:
        return w
    day = pd.DatetimeIndex([_naive_day(x) for x in d.index])
    mon = day - pd.to_timedelta(day.weekday, unit="D")
    wk = d.groupby(mon).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    if w is None or w.empty:
        return wk
    wk = wk.iloc[-2:]
    w = w[list(wk.columns)].copy()
    day = pd.DatetimeIndex([_naive_day(x) for x in w.index])
    # Yahoo 有时把一周标成周日 (= 下一个周一那周): 统一成周一, 不然会和下面重算的两周重复
    w.index = day + pd.to_timedelta([(7 - x) if x >= 5 else -x for x in day.weekday], unit="D")
    w = w[~w.index.duplicated(keep="last")]
    return pd.concat([w[w.index < wk.index[0]], wk])


def download_prices(symbols: list[str], progress=None, warnings: list | None = None) -> tuple[dict[str, pd.DataFrame], pd.Timestamp]:
    """三年日线 OHLCV (前复权), 只含已收盘的交易日. 覆盖率太低就报错, 不用残缺数据更新名单."""
    warnings = warnings if warnings is not None else []
    out: dict[str, pd.DataFrame] = {}
    batches = [symbols[i:i + 150] for i in range(0, len(symbols), 150)]
    for bi, batch in enumerate(batches):
        if progress:
            progress(f"下载行情 {bi + 1}/{len(batches)}", 0.05 + 0.55 * bi / len(batches))
        out.update(_dl(batch, period="3y", interval="1d"))
    missing = [s for s in symbols if s not in out]
    if missing:  # 限流时会漏一批, 再试一次
        if progress:
            progress(f"重试 {len(missing)} 只漏下的", 0.62)
        for i in range(0, len(missing), 100):
            out.update(_dl(missing[i:i + 100], period="3y", interval="1d"))
    cover = len(out) / max(1, len(symbols))
    print(f"[prices] {len(out)}/{len(symbols)} ({cover:.0%}), 没有数据: {[s for s in symbols if s not in out][:30]}")
    if cover < 0.85 or BENCH not in out:
        raise RuntimeError(f"行情只下载到 {len(out)}/{len(symbols)} 只, 放弃本次扫描 (名单不变)")
    if cover < 0.95:
        warnings.append(f"行情缺 {len(symbols) - len(out)} 只 ({1 - cover:.0%}), 排名可能不完整")
    if progress:
        progress("核对最近交易日", 0.66)
    session = last_session(out[BENCH])
    finalize_days(out, session)
    if _naive_day(out[BENCH].index[-1]) != session:
        raise RuntimeError(f"SPY 缺 {session:%Y-%m-%d} 的数据, 放弃本次扫描")
    late = sum(_naive_day(d.index[-1]) < session for d in out.values())
    if late > 0.05 * len(out):
        warnings.append(f"{late} 只股票缺最新交易日 {session:%m-%d} 的数据")
    with open(PRICES_FILE, "wb") as f:
        pickle.dump({"ts": time.time(), "session": session, "data": out}, f)
    return out, session


# ---------------------------------------------------------------- info (market cap / growth / earnings)
def _info_due(c: dict, now: float) -> bool:
    """财报临近 (21 天内) 或刚过的每天更新, 其余 3 天一次 — 请求少了就不容易被限流."""
    if c.get("kwv") != themes.KW_VER:  # 还没从公司简介里提取过主题
        return True
    et = c.get("earn_ts")
    soon = et is None or et - now < 21 * 86400
    return now - c.get("_ts", 0) > (20 if soon else 72) * 3600


def fetch_info(symbols: list[str], warnings: list | None = None) -> dict:
    cache = load_symbol_cache("info_cache.json")
    now = time.time()
    todo = [s for s in symbols if _info_due(cache.get(s, {}), now)]

    def one(s):
        try:
            inf = yf.Ticker(s).info or {}
        except Exception:  # noqa: BLE001
            inf = {}
        if not (inf.get("marketCap") or inf.get("sector")):  # 被限流时返回空壳
            return s, None
        return s, {
            "_ts": now,
            "name": inf.get("shortName") or inf.get("longName"),
            "mcap": inf.get("marketCap"),
            "rev_g": inf.get("revenueGrowth"),
            "eps_g": inf.get("earningsGrowth"),
            "ysector": inf.get("sector"),
            "yindustry": inf.get("industry"),
            "earn_ts": inf.get("earningsTimestampStart") or inf.get("earningsTimestamp"),
            "earn_est": inf.get("isEarningsDateEstimate"),
            "first_trade_ms": inf.get("firstTradeDateMilliseconds"),
            "kw": themes.from_text(inf.get("longBusinessSummary")),
            "kwv": themes.KW_VER,
        }

    got = {}
    for workers, wait in ((8, 0), (3, 15)):  # 第二轮: 慢一点重试失败的
        left = [s for s in todo if s not in got]
        if not left:
            break
        time.sleep(wait)
        with ThreadPoolExecutor(workers) as ex:
            got.update({s: d for s, d in ex.map(one, left) if d})
    if got:
        with _io_lock:  # 重新读一遍再合并, 避免覆盖别的线程刚写的
            cache = load_symbol_cache("info_cache.json")
            cache.update(got)
            write_json(OUT / "info_cache.json", cache)
    # 失败的保留旧数据 (不更新时间戳, 下次继续试); 从没拿到过的才算缺
    blank = [s for s in symbols if not (cache.get(s, {}).get("mcap") or cache.get(s, {}).get("ysector"))]
    print(f"[info] 需更新 {len(todo)}, 成功 {len(got)}, 完全没有基本面 {len(blank)}: {blank[:10]}")
    if len(blank) > max(5, 0.05 * len(symbols)) and warnings is not None:
        warnings.append(f"{len(blank)} 只股票拿不到市值/增速 (Yahoo 限流), 龙头/成长标签可能不全")
    return {s: cache.get(s, {}) for s in symbols}


def past_earnings(syms: list[str]) -> dict[str, list[str]]:
    """过去的财报公布日 (约 3 年). 一季才多一次, 所以上次财报满 75 天后才重新查, 平时不发请求."""
    cache = load_symbol_cache("earnings_cache.json")
    now = time.time()

    def due(s):
        c = cache.get(s, {})
        if not c.get("past"):
            return now - c.get("_ts", 0) > 86400
        age = (pd.Timestamp.now() - pd.Timestamp(c["past"][-1])).days
        return age >= 75 and now - c.get("_ts", 0) > 20 * 3600

    def one(s):
        try:
            ed = yf.Ticker(s).get_earnings_dates(limit=14)
            nowts = pd.Timestamp.now(tz=ed.index.tz)
            return s, sorted({t.strftime("%Y-%m-%d") for t in ed.index if t <= nowts})
        except Exception:  # noqa: BLE001
            return s, None

    todo = [s for s in dict.fromkeys(syms) if due(s)]
    if todo:
        got = {}
        with ThreadPoolExecutor(5) as ex:
            for s, past in ex.map(one, todo):
                if past:  # 失败的保留旧数据, 下次再试
                    got[s] = {"_ts": now, "past": past}
        print(f"[earnings] 需更新 {len(todo)}, 成功 {len(got)}")
        if got:
            with _io_lock:
                cache = load_symbol_cache("earnings_cache.json")
                cache.update(got)
                write_json(OUT / "earnings_cache.json", cache)
    return {s: cache.get(s, {}).get("past", []) for s in syms}


# ---------------------------------------------------------------- market pullback detection
def find_pullback(spy: pd.Series, min_dd: float = PULLBACK_MIN, lookback: int = 252) -> dict:
    """最近一次 SPY 回调: 峰值 -> 谷底 (回撤 >= min_dd). 返回日期和是否已收复前高."""
    s = spy.iloc[-lookback:]
    peak_val, peak_i = s.iloc[0], 0
    episodes = []
    cur = None
    for i in range(1, len(s)):
        v = s.iloc[i]
        if v >= peak_val:
            if cur is not None:
                cur["recover_i"] = i
                episodes.append(cur)
                cur = None
            peak_val, peak_i = v, i
            continue
        dd = v / peak_val - 1
        if dd <= -min_dd:
            if cur is None:
                cur = {"peak_i": peak_i, "trough_i": i, "dd": dd, "recover_i": None}
            elif dd < cur["dd"]:
                cur["trough_i"], cur["dd"] = i, dd
    if cur is not None:
        episodes.append(cur)
    if not episodes:  # 没有 >=5% 的回调: 用近 6 个月最大回撤
        s6 = s.iloc[-126:]
        roll = s6.cummax()
        dd = s6 / roll - 1
        ti = int(np.argmin(dd.values))
        pi = int(np.argmax(s6.values[: ti + 1])) if ti > 0 else 0
        off = len(s) - len(s6)
        rec = None
        for j in range(ti + 1, len(s6)):
            if s6.iloc[j] >= s6.iloc[pi]:
                rec = j + off
                break
        ep = {"peak_i": pi + off, "trough_i": ti + off, "dd": float(dd.iloc[ti]), "recover_i": rec, "minor": True}
    else:
        ep = episodes[-1]
        ep["minor"] = False
    idx = s.index
    return {
        "peak_date": idx[ep["peak_i"]],
        "trough_date": idx[ep["trough_i"]],
        "recover_date": idx[ep["recover_i"]] if ep["recover_i"] is not None else None,
        "dd": float(ep["dd"]),
        "minor": ep["minor"],
        "peak_close": float(s.iloc[ep["peak_i"]]),
        "trough_close": float(s.iloc[ep["trough_i"]]),
    }


# ---------------------------------------------------------------- helpers
def pct_rank(x: pd.Series) -> pd.Series:
    """1-99 百分位 (NaN 保持 NaN)."""
    r = x.rank(pct=True, method="average")
    return (r * 98 + 1).round(0)


def _ret(c: pd.Series, n: int) -> float:
    if len(c) <= n:
        return float("nan")
    return float(c.iloc[-1] / c.iloc[-1 - n] - 1)


def _sf(x, nd=4):
    """safe float for JSON."""
    if x is None:
        return None
    try:
        f = float(x)
    except Exception:  # noqa: BLE001
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, nd)


def _d(ts):
    return None if ts is None else pd.Timestamp(ts).strftime("%Y-%m-%d")


# ---------------------------------------------------------------- buy signals
# 依据 backtest_signals.py 的 5 年回测 (2022–2026; 次日开盘买, 止损含跳空, 含成本):
#   顺风 (SPY 在 50MA 和 200MA 上方): 20/50 金叉 + 放量突破 最好 (期望 +3.75%/笔, 获利因子 1.77, 340 次)
#   逆风: 突破类期望 +0.3% ~ -1.0%; 首次回踩 50 日线 +5.8% (只有 62 次);
#         回踩 20 日线 +0.65%、强势跳空 +0.6% — 很薄, 去掉最好的一年就转负
#   10/20 金叉、pocket pivot: 之后 40 日 5 个年份都跑输全股票池平均 → 不用
# 改了信号定义或重跑回测, dashboard.html 里的 BT 数字要一起改
SIGNAL_DEFS = [
    # key, 名称, 回看天数
    ("combo", "20/50金叉+放量突破", 5),
    ("gap", "强势跳空", 5),
    ("pb50", "首次回踩50日线", 3),
    ("pb20", "回踩20日线", 3),
    ("nh", "52周新高突破", 5),
    ("brk", "放量突破20日高", 5),
    ("x2050", "20/50金叉", 5),
]
BULL_HOT = {"combo"}
BEAR_HOT = {"pb20", "pb50", "gap"}
BREAKOUTS = {"combo", "nh", "brk"}


def _first(m: pd.Series, n: int = 5) -> pd.Series:
    """前 n 天没出现过才算 (和回测一致: 同一段行情只算第一次)."""
    m = m.fillna(False).astype(bool)
    return m & ~m.shift(1, fill_value=False).rolling(n, min_periods=1).max().astype(bool)


def trend_mask(d: pd.DataFrame, spy: pd.Series) -> pd.Series:
    """逐日: 当天是否满足全部 6 条趋势条件 + 流动性 (和回测一致)."""
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    m50, m200 = c.rolling(50).mean(), c.rolling(200).mean()
    hi, lo = h.rolling(252, min_periods=200).max(), l.rolling(252, min_periods=200).min()
    return ((c > m50) & (m50 > m200) & (m200 > m200.shift(21)) & (c >= 1.3 * lo) & (c >= 0.75 * hi)
            & (c / c.shift(126) > spy / spy.shift(126)) & (c >= MIN_PRICE) & ((c * v).rolling(50).mean() >= MIN_DOLLAR_VOL))


def detect_signals(d: pd.DataFrame, spy: pd.Series) -> list[dict]:
    """近几天出现的信号. trend = 信号当天是否满足趋势模板 (回测只统计了满足的)."""
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    m20, m50 = c.rolling(20).mean(), c.rolling(50).mean()
    vol50 = v.rolling(50).mean().shift(1)
    up = c > c.shift(1)
    x2050 = (m20 > m50) & (m20.shift(1) <= m50.shift(1))
    x2050_10 = x2050.rolling(10, min_periods=1).max().fillna(0).astype(bool)
    brk = _first((c > h.shift(1).rolling(20).max()) & (v > 1.5 * vol50))
    p52 = h.shift(1).rolling(252, min_periods=200).max()
    masks = {
        "combo": x2050_10 & brk,
        "gap": (l > h.shift(1)) & (c / c.shift(1) - 1 >= 0.04) & (v > 2 * vol50),
        "pb50": _first((l <= m50 * 1.01) & (c > m50) & up & ((l.shift(1).rolling(10).min() / m50.shift(1)) > 1.02)),
        "pb20": _first(((h.rolling(10).max().shift(1) / m20.shift(1) - 1) >= 0.05) & (l <= m20 * 1.01) & (c > m20) & up),
        "nh": (c > p52) & (c.shift(1) <= p52.shift(1)) & (v > 1.5 * vol50),
        "brk": brk,
        "x2050": x2050,
    }
    trend = trend_mask(d, spy)
    out = []
    for key, label, win in SIGNAL_DEFS:
        m = masks[key].iloc[-win:].fillna(False).astype(bool)
        if m.any():
            pos = int(np.where(m.values)[0][-1])
            day = m.index[pos]
            out.append({"k": key, "label": label, "date": day.strftime("%Y-%m-%d"), "ago": win - 1 - pos,
                        "px": round(float(c.loc[day]), 2), "trend": bool(trend.loc[day])})
    keys = {x["k"] for x in out}
    drop = set()
    if "combo" in keys:
        drop |= {"brk", "x2050"}  # 已包含在组合里
    if "nh" in keys:
        drop.add("brk")  # 新高突破本身就是更强的突破
    return [x for x in out if x["k"] not in drop]


# ---------------------------------------------------------------- 四阶段 / 1→2 / VCP / 缩量回踩
# backtest_stages.py 的 5 年回测 (周线第二阶段 + 大盘绿灯, 次日开盘买, 规则同上):
#   第二阶段里随便哪天买 +0.71%/笔; 1→2 转折 +0.56% (2,017 次); 缩量回踩 +0.41% (5,343 次); VCP +0.07% (只有 56 次)
#   黄灯和红灯时四样全是亏的. 结论: 有用的是"第二阶段 + 绿灯", 这三种买点本身没有额外加分 -> 不做"回测支持"的高亮
# 改了 stages.py 的定义或重跑回测, dashboard.html 里的 RT 数字要一起改
RULE_SIGNALS = [("s12", "1→2 转折", stages.RECENT), ("vcp", "VCP 突破", 5), ("dpb", "缩量回踩", 3)]


def deal_pinned(d: pd.DataFrame) -> bool:
    """疑似正在被收购: 一年内某天大涨 >=7%, 之后股价几乎不动 (近 15 天日均振幅 <0.72%) — 价格被收购价钉住, 没有波段空间.
    这种"很窄 + 缩量"看着像 VCP 最后一次收缩, 其实不是. 只看价格推断的, 不是公告."""
    t = d.iloc[-15:]
    rng = float(((t["High"] - t["Low"]) / t["Close"]).mean())
    return rng < 0.005 or (rng < 0.0072 and float(d["Close"].pct_change().iloc[-250:].max()) >= 0.07)


def stage_info(d: pd.DataFrame, earn=(), week_done: bool = True) -> dict | None:
    """日线 / 周线现在第几阶段 + 按准则的买点."""
    r = stages.analyze(d, earn, hist=25)
    if r is None:
        return None
    w = stages.analyze_weekly(stages.to_weekly(d), week_done)
    idx, n, f = d.index, len(d), r["f"]
    day = lambda t: idx[t].strftime("%Y-%m-%d")  # noqa: E731
    lows, close = f["l"], f["c"]

    t0 = r["events"][-1]["t"] if r["events"] else None
    out = {"d": int(r["st"][-1]), "d_since": day(t0) if t0 is not None else None, "d_n": n - t0 if t0 is not None else None,
           "pend": bool(r["pend"][-1]), "below50": int(r["below"][-1]), "dist50": int(f["dist50"][-1]),
           "s50": _sf(f["s50"][-1]), "s200": _sf(f["s200"][-1]), "rvol": _sf(f["rvol"][-1]),
           "e50": _sf(f["e50"][-1], 2), "e200": _sf(f["e200"][-1], 2), "w": None, "w_since": None, "w_n": None}
    if w is not None:
        out["w"] = int(w["st"][-1])
        t1 = w["events"][-1]["t"] if w["events"] else None
        if t1 is not None:
            out["w_since"], out["w_n"] = w["f"]["idx"][t1].strftime("%Y-%m-%d"), len(w["st"]) - t1
    out["pin"] = pinned = deal_pinned(d)
    sig = []

    def add(k, t, stop, **kw):
        label, win = next((a, b) for key, a, b in RULE_SIGNALS if key == k)
        if n - 1 - t < win:
            sig.append({"k": k, "label": label, "date": day(t), "ago": n - 1 - t, "px": round(float(close[t]), 2),
                        "stop": round(float(stop), 2), "risk": _sf(1 - stop / close[t]), **kw})

    ev = [e for e in r["events"] if e["k"] == "s12"]
    if ev and out["d"] == 2 and not pinned:
        e = ev[-1]
        t = e["t"]
        add("s12", t, lows[max(0, t - 9):t + 1].min() * 0.99, base=bool(e["base"]), via=e["via"], brk=day(e["brk"]),
            pivot=_sf(e["top"], 2))
    if r["vcps"] and not pinned:
        v = r["vcps"][-1]
        add("vcp", v["t"], v["stop"], pivot=round(v["pivot"], 2), legs=len(v["legs"]))
    if r["dry"] and not pinned:
        v = r["dry"][-1]
        add("dpb", v["t"], v["stop"], ma=v["ma"], rv=_sf(v["rv"], 2))
    out["sig"] = sig
    v = None if pinned else r["setup"]
    out["setup"] = {"pivot": round(v["pivot"], 2), "stop": round(v["stop"], 2), "risk": _sf(v["risk"]), "gap": _sf(v["gap"]),
                    "legs": [{"dep": _sf(x["dep"]), "rv": _sf(x["rv"], 2)} for x in v["legs"]]} if v else None
    return out


# ---------------------------------------------------------------- core metrics
def atr14(d: pd.DataFrame) -> float:
    """14 日平均真实波幅 (简单平均, 和图上的 ATR14 一样)."""
    pc = d["Close"].shift()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    return float(tr.iloc[-14:].mean())


def compute_metrics(sym: str, d: pd.DataFrame, spy_c: pd.Series, pb: dict, earn=(), week_done: bool = True) -> dict | None:
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    if len(c) < 230:
        return None
    close = float(c.iloc[-1])
    ma50 = c.rolling(50).mean()
    ma200 = c.rolling(200).mean()
    m50, m200 = float(ma50.iloc[-1]), float(ma200.iloc[-1])
    m200_1m = float(ma200.iloc[-22]) if not math.isnan(ma200.iloc[-22]) else float("nan")
    hi52 = float(h.iloc[-252:].max())
    lo52 = float(l.iloc[-252:].min())
    dollar_vol = float((c.iloc[-50:] * v.iloc[-50:]).mean())

    spy = spy_c.reindex(c.index).ffill()
    r63, r126, r189, r252 = (_ret(c, n) for n in (63, 126, 189, 252))
    s63, s126, s189, s252 = (_ret(spy, n) for n in (63, 126, 189, 252))
    if math.isnan(r252):
        r252, s252 = r189, s189

    # RS1: 加权超额收益 (近 3 个月加倍)
    ex = 0.4 * (r63 - s63) + 0.2 * (r126 - s126) + 0.2 * (r189 - s189) + 0.2 * (r252 - s252)

    # RS2: 最近一次大盘回调期间表现
    pk, tr = pb["peak_date"], pb["trough_date"]
    try:
        cp = float(c.loc[:pk].iloc[-1])
        ct = float(c.loc[:tr].iloc[-1])
        win = c.loc[pk:tr]
        pb_ret = ct / cp - 1
        pb_maxdd = float((win / win.cummax() - 1).min()) if len(win) else float("nan")
    except Exception:  # noqa: BLE001
        pb_ret, pb_maxdd = float("nan"), float("nan")
    pb_excess = pb_ret - pb["dd"] if not math.isnan(pb_ret) else float("nan")

    # RS3: 谷底之后谁先创 52 周新高 (高点 > 前 252 日最高价)
    prior_hi = h.shift(1).rolling(252, min_periods=200).max()
    after = d.loc[d.index > tr]
    nh_date = None
    if len(after):
        mask = after["High"] > prior_hi.reindex(after.index)
        if mask.any():
            nh_date = mask.idxmax()
    rec = pb["recover_date"]
    if nh_date is not None:
        days_from_trough = int(((c.index > tr) & (c.index <= nh_date)).sum())
        led = rec is None or nh_date < rec
        nh_score = 1000 - days_from_trough  # 越早越好
    else:
        days_from_trough = None
        led = False
        nh_score = -(1 - close / hi52) * 100  # 没新高: 离高点越近越好
    # 最近 10 个交易日内是否创新高
    recent_nh = bool((h.iloc[-10:] > prior_hi.iloc[-10:]).any())

    chg = float(c.iloc[-1] / c.iloc[-2] - 1) if len(c) > 1 else 0.0
    return {
        "sym": sym,
        "close": close,
        "chg": chg,
        "ma50": m50,
        "ma200": m200,
        "ma200_1m": m200_1m,
        "hi52": hi52,
        "lo52": lo52,
        "from_hi": close / hi52 - 1,
        "from_lo": close / lo52 - 1,
        "r6m": r126,
        "s6m": s126,
        "ex6m": r126 - s126,
        "ex3m": r63 - s63,
        "ex12m": r252 - s252,
        "rs1_raw": ex,
        "pb_ret": pb_ret,
        "pb_maxdd": pb_maxdd,
        "pb_excess": pb_excess,
        "nh_date": nh_date,
        "nh_days": days_from_trough,
        "nh_led": led,
        "nh_score": nh_score,
        "recent_nh": recent_nh,
        "dollar_vol": dollar_vol,
        "c1": close > m50,
        "c2": m50 > m200,
        "c3": m200 > m200_1m,
        "c4": close >= lo52 * 1.30,
        "c5": close >= hi52 * 0.75,
        "c6": r126 > s126,
        "liquid": close >= MIN_PRICE and dollar_vol >= MIN_DOLLAR_VOL,
        "signals": detect_signals(d, spy),
        "stg": stage_info(d, earn, week_done),
        "ext10": close / float(c.rolling(10).mean().iloc[-1]) - 1,
        "ext50": close / m50 - 1,
        "atr": atr14(d),
    }


def etf_strength(prices: dict, spy_c: pd.Series) -> list[dict]:
    rows = []
    for etf in list(SECTOR_ETF.values()) + EXTRA_ETFS:
        d = prices.get(etf)
        if d is None or len(d) < 210:
            continue
        c = d["Close"]
        spy = spy_c.reindex(c.index).ffill()
        e1 = _ret(c, 21) - _ret(spy, 21)
        e3 = _ret(c, 63) - _ret(spy, 63)
        e6 = _ret(c, 126) - _ret(spy, 126)
        e12 = _ret(c, 252) - _ret(spy, 252) if len(c) > 252 else e6
        m50 = float(c.rolling(50).mean().iloc[-1])
        m200 = float(c.rolling(200).mean().iloc[-1])
        rows.append({
            "etf": etf,
            "name": ETF_NAME.get(etf, etf),
            "kind": "sector" if etf in SECTOR_ETF.values() else "industry",
            "close": float(c.iloc[-1]),
            "chg": float(c.iloc[-1] / c.iloc[-2] - 1),
            "ex1m": e1, "ex3m": e3, "ex6m": e6,
            "score": 0.2 * e1 + 0.4 * e3 + 0.25 * e6 + 0.15 * e12,
            "above50": float(c.iloc[-1]) > m50,
            "trend_up": m50 > m200,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return []
    df["rank_all"] = df["score"].rank(ascending=False).astype(int)
    sec = df[df.kind == "sector"]
    df.loc[sec.index, "rank"] = sec["score"].rank(ascending=False).astype(int)
    df["rs"] = pct_rank(df["score"])
    df = df.sort_values("score", ascending=False)
    out = []
    for r in df.to_dict("records"):
        out.append({k: (_sf(v) if isinstance(v, float) else v) for k, v in r.items()})
    return out


# ---------------------------------------------------------------- scan
def run_scan(progress=None, refresh_prices: bool = True) -> dict:
    t0 = time.time()
    warnings: list[str] = []

    def p(msg, frac):
        print(f"[scan] {msg}")
        if progress:
            progress(msg, frac)

    p("加载股票池", 0.01)
    uni = build_universe(warnings=warnings)
    state = load_state()
    members = state.get("members", {})
    etfs = [BENCH] + list(SECTOR_ETF.values()) + EXTRA_ETFS
    # 名单里的旧成员一定要下载: 就算它不在股票池里了, 也得按规则跟踪到移出为止
    symbols = sorted(set(uni) | set(etfs) | set(members))

    if not refresh_prices and PRICES_FILE.exists():
        with open(PRICES_FILE, "rb") as f:
            blob = pickle.load(f)
        prices = blob["data"]
        session = blob.get("session") or _naive_day(prices[BENCH].index[-1])
    else:
        prices, session = download_prices(symbols, progress=p, warnings=warnings)
    spy_c = prices[BENCH]["Close"]
    pb = find_pullback(spy_c)

    p("计算趋势模板、相对强度和阶段", 0.68)
    week_done = stages.week_complete(session)
    known = {s: c.get("past", []) for s, c in load_symbol_cache("earnings_cache.json").items()}
    rows, failed = [], []
    for s, d in prices.items():
        if s in etfs or (session - _naive_day(d.index[-1])).days > 5:  # 停牌/退市: 价格是旧的, 不参与排名
            continue
        try:
            m = compute_metrics(s, d, spy_c, pb, known.get(s, ()), week_done)
        except Exception as e:  # noqa: BLE001
            failed.append(f"{s}: {e!r}"[:120])
            m = None
        if m:
            rows.append(m)
    if failed:
        print(f"[scan] {len(failed)} 只计算出错 (已跳过): {failed[:5]}")
    df = pd.DataFrame(rows).set_index("sym")
    # 全市场百分位 (像 IBD RS Rating 一样和整个股票池比)
    df["rs1"] = pct_rank(df["rs1_raw"])
    df["rs2"] = pct_rank(df["pb_excess"])
    df["rs3"] = pct_rank(df["nh_score"])
    df["rs"] = (0.5 * df["rs1"] + 0.25 * df["rs2"].fillna(50) + 0.25 * df["rs3"]).round(1)
    df["pass"] = df[["c1", "c2", "c3", "c4", "c5", "c6", "liquid"]].all(axis=1)

    # 信号能不能高亮: 信号当天满足趋势模板 + 3M/6M 超额排名前 20% (回测用的就是这两个条件)
    rs_bt = 0.6 * df["ex3m"].rank(pct=True) + 0.4 * df["ex6m"].rank(pct=True)
    for s, sig in df["signals"].items():
        for x in sig:
            x["ok"] = bool(x.pop("trend") and rs_bt[s] >= 0.8)

    # 准则要求财报后第一天的量不算: 要显示的股票都补齐财报日期, 再判一遍阶段和买点
    def has_rule(s):
        g = df.at[s, "stg"]
        return bool(df.at[s, "liquid"] and g and (g["setup"] or any(x["k"] in ("s12", "vcp") for x in g["sig"])))

    shown = [s for s in df.index if df.at[s, "pass"] or s in members or has_rule(s)]
    p(f"核对 {len(shown)} 只的财报日期", 0.72)
    earn = past_earnings(shown)
    for s in shown:
        if earn[s] != known.get(s, []):
            df.at[s, "stg"] = stage_info(prices[s], earn[s], week_done)
    for s in df.index:
        g = df.at[s, "stg"]
        wk2 = bool(g and g["w"] == 2)
        for x in df.at[s, "signals"]:
            x["wk"] = wk2  # 准则: 周线不在第二阶段, 日线再好看也不买
        if g:
            df.at[s, "signals"] = [{**x, "wk": wk2} for x in g.pop("sig")] + df.at[s, "signals"]

    # 板块 / 细分行业 (宇宙表)
    df["sector"] = [uni.get(s, {}).get("sector") for s in df.index]
    df["sub"] = [uni.get(s, {}).get("sub") for s in df.index]
    df["name"] = [uni.get(s, {}).get("name") for s in df.index]
    df["yind"] = [uni.get(s, {}).get("yind") for s in df.index]
    df["co"] = [uni.get(s, {}).get("co") or s for s in df.index]

    def setup_syms(keep):
        """全市场里符合条件的 (不要求通过 6 项筛选, 刚转强的股票往往还过不了): 周线第二阶段的排前面, 再按 RS."""
        L = [s for s in df.index if df.at[s, "liquid"] and df.at[s, "stg"] and keep(df.at[s, "stg"], {x["k"] for x in df.at[s, "signals"]})]
        L.sort(key=lambda s: (df.at[s, "stg"]["w"] != 2, -df.at[s, "rs"]))
        seen, out = set(), []
        for s in L:  # 同一家公司两类股票只留一个
            if df.at[s, "co"] not in seen:
                seen.add(df.at[s, "co"])
                out.append(s)
        return out

    su_s12 = setup_syms(lambda g, k: "s12" in k)
    su_vcp = setup_syms(lambda g, k: "vcp" in k or g["setup"])

    passers = df[df["pass"]].sort_values("rs", ascending=False)
    p(f"{len(passers)} 只通过趋势模板, 拉取基本面", 0.75)
    # 全部通过者 + 名单旧成员都要基本面
    pool = list(dict.fromkeys(list(passers.index) + [s for s in members if s in df.index] + su_s12 + su_vcp))
    info = fetch_info(pool, warnings)
    for s in pool:
        inf = info.get(s, {})
        if not df.at[s, "sector"] or df.at[s, "sector"] in ("None", "nan"):
            df.at[s, "sector"] = YAHOO_SECTOR_MAP.get(inf.get("ysector"), inf.get("ysector"))
            df.at[s, "sub"] = inf.get("yindustry")
        if (not df.at[s, "name"] or df.at[s, "name"] == s) and inf.get("name"):
            df.at[s, "name"] = inf.get("name")
        if not df.at[s, "yind"]:
            df.at[s, "yind"] = inf.get("yindustry")

    # 龙头: 同一行业 (统一用 Yahoo 分类, 和全市场比) 里 50 日成交额排前 2 且市值 >= 100 亿, 或者市值 >= 1000 亿
    df["sub_dv_rank"] = df.groupby("yind")["dollar_vol"].rank(ascending=False)
    # 同行业通过者里 RS 第一
    passers = df[df["pass"]].copy()
    passers["sub_rs_rank"] = passers.groupby("yind")["rs"].rank(ascending=False, method="min")
    now_ms = time.time() * 1000

    th_map = themes.load()
    if not th_map:
        warnings.append("主题分类表 data/themes.json 读不到, 主题标签只剩公司简介里提取的")

    sectors = etf_strength(prices, spy_c)
    sec_by_etf = {r["etf"]: r for r in sectors}

    def tags_for(s):
        inf = info.get(s, {})
        tags = []
        mcap = inf.get("mcap") or 0
        if (df.at[s, "sub_dv_rank"] <= 2 and mcap >= 10e9) or mcap >= 100e9:
            tags.append("龙头")
        elif s in passers.index and passers.at[s, "sub_rs_rank"] == 1 and mcap >= 10e9:
            tags.append("行业RS第一")
        rg = inf.get("rev_g")
        ft = inf.get("first_trade_ms")
        young = ft is not None and (now_ms - ft) < 6 * 365 * 86400e3
        if rg is not None and (rg >= 0.25 or (young and rg >= 0.15)):
            tags.append("成长")
        if young:
            tags.append("次新")
        return tags

    def make_row(s):
        r = df.loc[s]
        inf = info.get(s, {})
        tags = tags_for(s)
        sec = r["sector"]
        sec_etf = SECTOR_ETF.get(sec)
        ind_etf = INDUSTRY_ETF.get(r["sub"])
        et = inf.get("earn_ts")
        days_to_earn = None
        if et:
            days_to_earn = (et - time.time()) / 86400
            if days_to_earn < -1:
                et, days_to_earn = None, None
        return {
            "sym": s,
            "name": r["name"],
            "sector": sec,
            "sector_cn": SECTOR_CN.get(sec, sec),
            "sub": r["sub"],
            "ind_cn": themes.INDUSTRY_CN.get(r["yind"]) or r["yind"] or r["sub"],
            "themes": themes.themes_for(th_map.get(s), inf.get("kw"), r["yind"], inf.get("ysector")),
            "stage": r["stg"],
            "pass": bool(r["pass"]),
            "sector_etf": sec_etf,
            "sector_rank": sec_by_etf.get(sec_etf, {}).get("rank"),
            "sector_rs": sec_by_etf.get(sec_etf, {}).get("rs"),
            "industry_etf": ind_etf,
            "industry_rs": sec_by_etf.get(ind_etf, {}).get("rs"),
            "tags": tags,
            "preferred": bool({"龙头", "成长", "行业RS第一"} & set(tags)),
            "mcap": inf.get("mcap"),
            "rev_g": _sf(inf.get("rev_g")),
            "eps_g": _sf(inf.get("eps_g")),
            "close": _sf(r["close"], 2),
            "chg": _sf(r["chg"]),
            "ma50": _sf(r["ma50"], 2),
            "ma200": _sf(r["ma200"], 2),
            "hi52": _sf(r["hi52"], 2),
            "lo52": _sf(r["lo52"], 2),
            "from_hi": _sf(r["from_hi"]),
            "from_lo": _sf(r["from_lo"]),
            "r6m": _sf(r["r6m"]),
            "ex6m": _sf(r["ex6m"]),
            "ex3m": _sf(r["ex3m"]),
            "ex12m": _sf(r["ex12m"]),
            "pb_ret": _sf(r["pb_ret"]),
            "pb_maxdd": _sf(r["pb_maxdd"]),
            "nh_date": _d(r["nh_date"]) if r["nh_date"] is not None and not pd.isna(r["nh_date"]) else None,
            "nh_led": bool(r["nh_led"]),
            "recent_nh": bool(r["recent_nh"]),
            "rs": _sf(r["rs"], 1),
            "rs1": _sf(r["rs1"], 0),
            "rs2": _sf(r["rs2"], 0),
            "rs3": _sf(r["rs3"], 0),
            "dollar_vol": _sf(r["dollar_vol"], 0),
            "earn_date": datetime.fromtimestamp(et, tz=NY).strftime("%Y-%m-%d") if et else None,
            "earn_days": _sf(days_to_earn, 1),
            "earn_est": inf.get("earn_est"),
            "signals": r["signals"],
            "ext10": _sf(r["ext10"]),
            "ext50": _sf(r["ext50"]),
            "atr": _sf(r["atr"], 2),
            "atr_pct": _sf(r["atr"] / r["close"]),
            "extended": bool(r["ext50"] > EXT50_MAX or r["ext10"] > EXT10_MAX),
        }

    # 同一家公司有两类股票 (GOOG/GOOGL) 只留成交额大的, 不占两个名额
    ranked = passers.sort_values(["rs", "rs1_raw"], ascending=False)
    main_class = set(ranked.sort_values("dollar_vol", ascending=False).drop_duplicates("co").index)
    cands = [make_row(s) for s in ranked.index if s in main_class]

    # 选前 20: 先放龙头/成长, 不够再按 RS 补
    pref = [c for c in cands[:80] if c["preferred"]]
    rest = [c for c in cands[:80] if not c["preferred"]]
    top = (pref + rest)[:TOP_N]
    top.sort(key=lambda c: -c["rs"])
    for i, c in enumerate(top, 1):
        c["rank"] = i
    # 全体通过者 RS 排名 (用于判断"排名掉下来")
    rs_rank_all = {c["sym"]: i for i, c in enumerate(cands, 1)}

    # ---- 名单维护 (日期一律用行情日期, 和在哪个时区跑、跑几次无关)
    today = _d(session)
    top_syms = {c["sym"] for c in top}
    retained, removed_now, no_data = [], [], []
    for s in list(members):
        mem = members[s]
        if s in top_syms:
            mem.pop("nodata_since", None)
            continue
        if s not in df.index:  # 没有行情: 明确显示出来, 两周都没有才移出
            since = mem.setdefault("nodata_since", today)
            if (session - pd.Timestamp(since)).days >= 14:
                removed_now.append({"sym": s, "date": today, "name": uni.get(s, {}).get("name") or s,
                                    "reason": f"{since} 起没有行情 (可能退市/被收购/改代码)",
                                    "close": None, "ma50": None, "rs": None, "added": mem.get("added")})
                members.pop(s)
            else:
                no_data.append(s)
            continue
        mem.pop("nodata_since", None)
        r = df.loc[s]
        if r["close"] < r["ma50"]:
            removed_now.append({
                "sym": s, "date": today, "name": r["name"],
                "reason": "排名跌出前 20 + 收盘跌破 50 日线",
                "close": _sf(r["close"], 2), "ma50": _sf(r["ma50"], 2),
                "rs": _sf(r["rs"], 1), "added": mem.get("added"),
            })
            members.pop(s)
            continue
        row = make_row(s)
        rk = rs_rank_all.get(s)
        if not r["pass"]:
            note = "已不满足趋势模板, 仍在 50 日线上方 — 盯紧"
        elif rk and rk <= TOP_N:
            note = f"RS 仍排第 {rk}, 但没有龙头/成长标签, 名额让给了优先股"
        else:
            note = "排名下滑, 仍在 50 日线上方 — 继续观察"
        row.update({"rs_rank": rk, "pass": bool(r["pass"]), "added": mem.get("added"),
                    "dist50": _sf(r["close"] / r["ma50"] - 1), "note": note})
        retained.append(row)
    for c in top:
        members.setdefault(c["sym"], {"added": today})
    for c in cands:
        c["added"] = members.get(c["sym"], {}).get("added")
        c["is_new"] = c["sym"] in top_syms and c["added"] == today
    added_now = [c["sym"] for c in top if c["is_new"]]
    if no_data:
        warnings.append(f"名单里 {len(no_data)} 只今天没有行情, 无法判断去留: {', '.join(no_data)}")
    state = {"members": members, "removed": (removed_now + state.get("removed", []))[:60],
             "last_scan": today, "updated": time.time()}

    # ---- 分板块前 20 (只放通过 6 项条件的, 不够 20 不凑数)
    by_group, group_counts = {}, {}
    for field, keys in (("sector_etf", SECTOR_ETF.values()), ("industry_etf", EXTRA_ETFS)):
        for key in keys:
            rows = [c for c in cands if c[field] == key]
            group_counts[key] = len(rows)
            by_group[key] = [{**c, "rank": i, "in_top": c["sym"] in top_syms} for i, c in enumerate(rows[:TOP_N], 1)]

    # ---- 按主题 (一只股票可以出现在多个主题里) + 全市场各阶段有多少只
    rows_by = {c["sym"]: c for c in cands}
    by_theme: dict[str, list[str]] = {}
    for c in cands:
        for k in c["themes"]:
            by_theme.setdefault(k, []).append(c["sym"])
    liq = df[df["liquid"]]
    stage_counts = {k: {str(i): int(sum(1 for g in liq["stg"] if g and g[k] == i)) for i in range(5)} for k in ("d", "w")}
    stage_counts["both2"] = int(sum(1 for g in liq["stg"] if g and g["d"] == 2 and g["w"] == 2))
    setups = {}
    for key, L in (("s12", su_s12), ("vcp", su_vcp)):
        setups[key] = L
        for s in L:
            if s not in rows_by:
                rows_by[s] = make_row(s)

    spy = spy_c
    spy_m50 = float(spy.rolling(50).mean().iloc[-1])
    spy_m200 = float(spy.rolling(200).mean().iloc[-1])
    spy_hi = float(prices[BENCH]["High"].iloc[-252:].max())
    result = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "generated_ts": int(time.time()),
        "data_date": today,
        "warnings": warnings,
        "elapsed_s": round(time.time() - t0, 1),
        "universe": len(df),
        "failed": len(failed),
        "passed": int(df["pass"].sum()),
        "criteria_counts": {k: int(df[k].sum()) for k in ["c1", "c2", "c3", "c4", "c5", "c6", "liquid"]},
        "market": {
            "spy": _sf(float(spy.iloc[-1]), 2),
            "spy_chg": _sf(float(spy.iloc[-1] / spy.iloc[-2] - 1)),
            "spy_ma50": _sf(spy_m50, 2),
            "spy_ma200": _sf(spy_m200, 2),
            "spy_from_hi": _sf(float(spy.iloc[-1]) / spy_hi - 1),
            "spy_6m": _sf(_ret(spy, 126)),
            "bull": bool(float(spy.iloc[-1]) > spy_m50 and float(spy.iloc[-1]) > spy_m200),
            "hot": sorted(BULL_HOT) if (float(spy.iloc[-1]) > spy_m50 and float(spy.iloc[-1]) > spy_m200) else sorted(BEAR_HOT),
            "breakouts": sorted(BREAKOUTS),
            # 准则里的红黄绿灯没给定义, 这里的口径: 站上 50 和 200 日线 = 绿, 只站上一条 = 黄, 都没站上 = 红
            "light": ["red", "yellow", "green"][int(float(spy.iloc[-1]) > spy_m50) + int(float(spy.iloc[-1]) > spy_m200)],
            "pullback": {
                "peak": _d(pb["peak_date"]), "trough": _d(pb["trough_date"]),
                "recover": _d(pb["recover_date"]), "dd": _sf(pb["dd"]), "minor": pb["minor"],
            },
        },
        "sectors": sectors,
        "watchlist": top,
        "candidates_more": [c for c in cands if c["sym"] not in members][:30],
        "by_group": by_group,
        "group_counts": group_counts,
        "rows": rows_by,
        "by_theme": {k: v for k, v in sorted(by_theme.items(), key=lambda x: -len(x[1]))},
        "setups": setups,
        "stage_counts": stage_counts,
        "retained": sorted(retained, key=lambda x: -(x["rs"] or 0)),
        "removed": state["removed"],
        "added_today": added_now,
    }
    write_json(SCAN_FILE, result, indent=1)
    write_json(OUT / "watchlist_state.json", state, indent=1)  # 最后才存名单: 前面任何一步出错都不会改动它
    p(f"完成: {len(df)} 只股票, {result['passed']} 通过, 用时 {result['elapsed_s']}s", 1.0)
    return result


if __name__ == "__main__":
    import sys
    try:
        r = run_scan(refresh_prices="--cached" not in sys.argv)
        print(json.dumps({k: r[k] for k in ["generated", "universe", "passed", "criteria_counts", "market"]}, indent=1, ensure_ascii=False))
        for c in r["watchlist"]:
            print(f'{c["rank"]:>2} {c["sym"]:<6} RS{c["rs"]:>5} ({c["rs1"]:.0f}/{c["rs2"]:.0f}/{c["rs3"]:.0f}) '
                  f'{c["sector_cn"]:<6} {str(c["sub"])[:28]:<28} {",".join(c["tags"]):<12} '
                  f'6m超额{c["ex6m"]*100:+.0f}% 离高{c["from_hi"]*100:.0f}% E:{c["earn_date"]}')
        print("retained:", [x["sym"] for x in r["retained"]], "removed:", [x["sym"] for x in r["removed"][:5]])
    except Exception:
        traceback.print_exc()
        sys.exit(1)
