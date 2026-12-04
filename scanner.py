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

名单维护:
  - 每次扫描取综合 RS 前 20 (优先板块龙头 / 新兴成长)
  - 旧成员: 排名掉出前 20 且 收盘 < 50 日线 -> 移出; 只满足其一则保留观察
  - 大盘回调结束后重新扫描, 回调窗口会自动更新为最新一次, 排名随之重排

数据源: Yahoo Finance (yfinance) + Wikipedia S&P 500/400/600 成分股 (GICS 板块/细分行业)
"""
from __future__ import annotations

import io
import json
import math
import pickle
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
UNIVERSE_FILE = DATA / "universe.json"
PRICES_FILE = DATA / "prices.pkl"
INFO_FILE = DATA / "info_cache.json"
SCAN_FILE = DATA / "latest_scan.json"
STATE_FILE = DATA / "watchlist_state.json"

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


# ---------------------------------------------------------------- universe
def _wiki_table(url: str) -> pd.DataFrame:
    html = requests.get(url, headers=UA, timeout=30).text
    for t in pd.read_html(io.StringIO(html)):
        cols = [str(c) for c in t.columns]
        if "Symbol" in cols and "GICS Sector" in cols:
            return t
    raise RuntimeError(f"no constituents table at {url}")


def build_universe(force: bool = False) -> dict:
    """{symbol: {name, sector, sub, index}} — 一周刷新一次."""
    if UNIVERSE_FILE.exists() and not force:
        u = json.loads(UNIVERSE_FILE.read_text())
        if time.time() - u.get("_ts", 0) < 7 * 86400:
            return u["symbols"]
    syms: dict[str, dict] = {}
    for idx, url in [
        ("SP500", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"),
        ("SP400", "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"),
        ("SP600", "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"),
    ]:
        try:
            t = _wiki_table(url)
        except Exception as e:  # noqa: BLE001
            print(f"[universe] {idx} failed: {e}")
            continue
        name_col = "Security" if "Security" in t.columns else t.columns[1]
        for _, r in t.iterrows():
            s = str(r["Symbol"]).strip().replace(".", "-")
            if s in syms:
                continue
            syms[s] = {
                "name": str(r[name_col]),
                "sector": str(r["GICS Sector"]),
                "sub": str(r["GICS Sub-Industry"]),
                "index": idx,
            }
    # 全美上市股票里市值 >= $20 亿的 (覆盖次新股 / 不在标普里的成长股, 比如 NTSK)
    try:
        r = requests.get("https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=10000&download=true",
                         headers={**UA, "Accept": "application/json"}, timeout=40)
        for x in r.json()["data"]["rows"]:
            s = str(x.get("symbol", "")).strip().replace("/", "-")
            try:
                mc = float(x.get("marketCap") or 0)
            except ValueError:
                mc = 0
            if not s or "^" in s or mc < MIN_MCAP or s in syms:
                continue
            nm = str(x.get("name", s))
            if any(k in nm for k in ("Warrant", "Preferred", "Depositary Shares Each", " Units", " Notes", " Rights")):
                continue
            syms[s] = {"name": nm.replace(" Common Stock", "").replace(" Class A", ""), "sector": None, "sub": None,
                       "index": f"IPO{x['ipoyear']}" if str(x.get("ipoyear", "")) >= "2020" else "ALLUS"}
    except Exception as e:  # noqa: BLE001
        print(f"[universe] nasdaq screener failed: {e}")
    for s in EXTRA_GROWTH:
        if s not in syms:
            syms[s] = {"name": s, "sector": None, "sub": None, "index": "GROWTH"}
    if syms:
        UNIVERSE_FILE.write_text(json.dumps({"_ts": time.time(), "symbols": syms}, ensure_ascii=False))
    elif UNIVERSE_FILE.exists():
        return json.loads(UNIVERSE_FILE.read_text())["symbols"]
    return syms


# ---------------------------------------------------------------- prices
def download_prices(symbols: list[str], progress=None) -> dict[str, pd.DataFrame]:
    """两年日线 OHLCV (前复权). 分批下载, 返回 {sym: df}."""
    out: dict[str, pd.DataFrame] = {}
    chunk = 150
    batches = [symbols[i:i + chunk] for i in range(0, len(symbols), chunk)]
    for bi, batch in enumerate(batches):
        if progress:
            progress(f"下载行情 {bi + 1}/{len(batches)}", 0.05 + 0.6 * bi / len(batches))
        for attempt in range(2):
            try:
                df = yf.download(batch, period="2y", interval="1d", auto_adjust=True,
                                 group_by="ticker", threads=True, progress=False)
                break
            except Exception as e:  # noqa: BLE001
                print(f"[prices] batch {bi} attempt {attempt}: {e}")
                time.sleep(2)
        else:
            continue
        for s in batch:
            try:
                d = df[s] if isinstance(df.columns, pd.MultiIndex) else df
                d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                if len(d) > 60:
                    out[s] = d
            except Exception:  # noqa: BLE001
                pass
    if progress:
        progress("补齐最近交易日", 0.66)
    patch_recent_days(out, symbols)
    with open(PRICES_FILE, "wb") as f:
        pickle.dump({"ts": time.time(), "data": out}, f)
    return out


def patch_recent_days(out: dict[str, pd.DataFrame], symbols: list[str]) -> None:
    """Yahoo 日线偶尔缺最新一天 (行在但收盘是空的). 用 1 小时 K 线 (常规时段) 拼出日线补上."""
    n_fixed = 0
    for i in range(0, len(symbols), 200):
        batch = symbols[i:i + 200]
        try:
            hb = yf.download(batch, period="5d", interval="1h", auto_adjust=True, prepost=False,
                             group_by="ticker", threads=True, progress=False)
        except Exception as e:  # noqa: BLE001
            print(f"[patch] batch {i}: {e}")
            continue
        for s in batch:
            try:
                h = hb[s] if isinstance(hb.columns, pd.MultiIndex) else hb
                h = h.dropna(subset=["Close"])
                if h.empty:
                    continue
                idx = h.index.tz_convert("America/New_York") if h.index.tz is not None else h.index
                day = pd.DatetimeIndex(idx.date)
                agg = h.groupby(day).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
                d = out.get(s)
                if d is None:
                    continue
                last = d.index[-1].normalize().tz_localize(None) if d.index.tz is not None else d.index[-1].normalize()
                new = agg[agg.index > last]
                if new.empty:
                    continue
                if d.index.tz is not None:
                    new.index = new.index.tz_localize(d.index.tz)
                out[s] = pd.concat([d, new[d.columns]])
                n_fixed += 1
            except Exception:  # noqa: BLE001
                pass
    if n_fixed:
        print(f"[patch] 用小时线补齐了 {n_fixed} 只股票的最新交易日")


# ---------------------------------------------------------------- info (market cap / growth / earnings)
def _load_info_cache() -> dict:
    if INFO_FILE.exists():
        try:
            return json.loads(INFO_FILE.read_text())
        except Exception:  # noqa: BLE001
            return {}
    return {}


def fetch_info(symbols: list[str], max_age_h: float = 20) -> dict:
    cache = _load_info_cache()
    now = time.time()
    todo = [s for s in symbols if now - cache.get(s, {}).get("_ts", 0) > max_age_h * 3600]

    def one(s):
        try:
            inf = yf.Ticker(s).info or {}
        except Exception:  # noqa: BLE001
            inf = {}
        ed = inf.get("earningsTimestampStart") or inf.get("earningsTimestamp")
        return s, {
            "_ts": now,
            "name": inf.get("shortName") or inf.get("longName"),
            "mcap": inf.get("marketCap"),
            "rev_g": inf.get("revenueGrowth"),
            "eps_g": inf.get("earningsGrowth"),
            "ysector": inf.get("sector"),
            "yindustry": inf.get("industry"),
            "earn_ts": ed,
            "earn_est": inf.get("isEarningsDateEstimate"),
            "first_trade_ms": inf.get("firstTradeDateMilliseconds"),
        }

    if todo:
        with ThreadPoolExecutor(12) as ex:
            for s, d in ex.map(one, todo):
                cache[s] = d
        INFO_FILE.write_text(json.dumps(cache, ensure_ascii=False))
    return {s: cache.get(s, {}) for s in symbols}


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
# 依据 backtest_signals.py 的 5 年回测 (2021/12–2026/09):
#   顺风 (SPY 在 50MA 和 200MA 上方): 20/50 金叉 + 放量突破 最好 (期望 +3.9%/笔, 盈亏比 1.85)
#   逆风: 突破类期望 ≈ 0 或为负; 回踩均线 / 强势跳空 仍为正
#   10/20 金叉、pocket pivot 6 年 0 个正收益年份 → 不用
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


def detect_signals(d: pd.DataFrame) -> list[dict]:
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    m20, m50 = c.rolling(20).mean(), c.rolling(50).mean()
    vol50 = v.rolling(50).mean().shift(1)
    up = c > c.shift(1)
    x2050 = (m20 > m50) & (m20.shift(1) <= m50.shift(1))
    x2050_10 = x2050.rolling(10, min_periods=1).max().fillna(0).astype(bool)
    brk = (c > h.shift(1).rolling(20).max()) & (v > 1.5 * vol50)
    p52 = h.shift(1).rolling(252, min_periods=200).max()
    masks = {
        "combo": x2050_10 & brk,
        "gap": (l > h.shift(1)) & (c / c.shift(1) - 1 >= 0.04) & (v > 2 * vol50),
        "pb50": (l <= m50 * 1.01) & (c > m50) & up & ((l.shift(1).rolling(10).min() / m50.shift(1)) > 1.02),
        "pb20": ((h.rolling(10).max().shift(1) / m20.shift(1) - 1) >= 0.05) & (l <= m20 * 1.01) & (c > m20) & up,
        "nh": (c > p52) & (c.shift(1) <= p52.shift(1)) & (v > 1.5 * vol50),
        "brk": brk,
        "x2050": x2050,
    }
    out = []
    for key, label, win in SIGNAL_DEFS:
        m = masks[key].iloc[-win:].fillna(False).astype(bool)
        if m.any():
            pos = int(np.where(m.values)[0][-1])
            out.append({"k": key, "label": label, "date": m.index[pos].strftime("%Y-%m-%d"), "ago": win - 1 - pos})
    keys = {x["k"] for x in out}
    drop = set()
    if "combo" in keys:
        drop |= {"brk", "x2050"}  # 已包含在组合里
    if "nh" in keys:
        drop.add("brk")  # 新高突破本身就是更强的突破
    return [x for x in out if x["k"] not in drop]


# ---------------------------------------------------------------- core metrics
def compute_metrics(sym: str, d: pd.DataFrame, spy_c: pd.Series, pb: dict) -> dict | None:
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
        "signals": detect_signals(d),
        "ext10": close / float(c.rolling(10).mean().iloc[-1]) - 1,
        "ext50": close / m50 - 1,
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

    def p(msg, frac):
        print(f"[scan] {msg}")
        if progress:
            progress(msg, frac)

    p("加载股票池", 0.01)
    uni = build_universe()
    etfs = [BENCH] + list(SECTOR_ETF.values()) + EXTRA_ETFS
    symbols = sorted(set(uni) | set(etfs))

    if not refresh_prices and PRICES_FILE.exists():
        prices = pickle.load(open(PRICES_FILE, "rb"))["data"]
    else:
        prices = download_prices(symbols, progress=p)
    if BENCH not in prices:
        raise RuntimeError("SPY 数据下载失败")
    spy_c = prices[BENCH]["Close"]
    pb = find_pullback(spy_c)

    p("计算趋势模板与相对强度", 0.7)
    rows, failed = [], []
    for s, d in prices.items():
        if s in etfs:
            continue
        try:
            m = compute_metrics(s, d, spy_c, pb)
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

    # 板块 / 细分行业 (宇宙表) + 行业内龙头 (成交额前 2 = 资金最集中的)
    df["sector"] = [uni.get(s, {}).get("sector") for s in df.index]
    df["sub"] = [uni.get(s, {}).get("sub") for s in df.index]
    df["name"] = [uni.get(s, {}).get("name") for s in df.index]
    df["index"] = [uni.get(s, {}).get("index") for s in df.index]

    passers = df[df["pass"]].sort_values("rs", ascending=False)
    p(f"{len(passers)} 只通过趋势模板, 拉取基本面", 0.75)
    pool = list(passers.index)  # 全部通过者都要板块信息 (分板块排名用)
    info = fetch_info(pool)
    for s in pool:
        inf = info.get(s, {})
        if not df.at[s, "sector"] or df.at[s, "sector"] in ("None", "nan"):
            df.at[s, "sector"] = YAHOO_SECTOR_MAP.get(inf.get("ysector"), inf.get("ysector"))
            df.at[s, "sub"] = inf.get("yindustry")
        if (not df.at[s, "name"] or df.at[s, "name"] == s) and inf.get("name"):
            df.at[s, "name"] = inf.get("name")

    # 龙头: 同一细分行业里 50 日成交额排前 2, 或者市值 >= 1000 亿
    df["sub_dv_rank"] = df.groupby("sub")["dollar_vol"].rank(ascending=False)
    # 同细分行业通过者里 RS 第一
    passers = df[df["pass"]].copy()
    passers["sub_rs_rank"] = passers.groupby("sub")["rs"].rank(ascending=False)
    now_ms = time.time() * 1000

    sectors = etf_strength(prices, spy_c)
    sec_by_etf = {r["etf"]: r for r in sectors}

    def tags_for(s):
        inf = info.get(s, {})
        tags = []
        mcap = inf.get("mcap") or 0
        if (df.at[s, "sub_dv_rank"] <= 2 and mcap >= 10e9) or mcap >= 100e9:
            tags.append("龙头")
        elif passers.at[s, "sub_rs_rank"] == 1 and mcap >= 10e9:
            tags.append("行业RS第一")
        rg = inf.get("rev_g")
        ft = inf.get("first_trade_ms")
        young = ft is not None and (now_ms - ft) < 6 * 365 * 86400e3
        if rg is not None and (rg >= 0.25 or (young and rg >= 0.15)):
            tags.append("成长")
        if young:
            tags.append("次新")
        return tags

    cands = []
    for s in passers.sort_values("rs", ascending=False).index:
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
        cands.append({
            "sym": s,
            "name": r["name"],
            "sector": sec,
            "sector_cn": SECTOR_CN.get(sec, sec),
            "sub": r["sub"],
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
            "earn_date": datetime.fromtimestamp(et, tz=timezone.utc).strftime("%Y-%m-%d") if et else None,
            "earn_days": _sf(days_to_earn, 1),
            "earn_est": inf.get("earn_est"),
            "signals": r["signals"],
            "ext10": _sf(r["ext10"]),
            "ext50": _sf(r["ext50"]),
            "extended": bool(r["ext50"] > EXT50_MAX or r["ext10"] > EXT10_MAX),
        })

    # 选前 20: 先放龙头/成长, 不够再按 RS 补
    pref = [c for c in cands[:80] if c["preferred"]]
    rest = [c for c in cands[:80] if not c["preferred"]]
    top = (pref + rest)[:TOP_N]
    top.sort(key=lambda c: -c["rs"])
    for i, c in enumerate(top, 1):
        c["rank"] = i
    # 全体通过者 RS 排名 (用于判断"排名掉下来")
    rs_rank_all = {s: i + 1 for i, s in enumerate(passers.sort_values("rs", ascending=False).index)}

    # ---- 分板块前 20 (只放通过 6 项条件的, 不够 20 不凑数)
    top_set = {c["sym"] for c in top}
    by_group, group_counts = {}, {}
    for key, fn in [(e, lambda c, e=e: c["sector_etf"] == e) for e in SECTOR_ETF.values()] + \
                    [(e, lambda c, e=e: c["industry_etf"] == e) for e in EXTRA_ETFS]:
        members = [c for c in cands if fn(c)]
        group_counts[key] = len(members)
        rows = []
        for i, c in enumerate(members[:TOP_N], 1):
            r = dict(c)
            r["rank"] = i
            r["in_top"] = c["sym"] in top_set
            rows.append(r)
        by_group[key] = rows

    # ---- 名单维护
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {"members": {}, "removed": []}
    today = datetime.now().strftime("%Y-%m-%d")
    top_syms = {c["sym"] for c in top}
    members = state.get("members", {})
    retained, removed_now, added_now = [], [], []
    for s in list(members):
        if s in top_syms:
            continue
        if s not in df.index:
            continue
        r = df.loc[s]
        below50 = bool(r["close"] < r["ma50"])
        if below50:
            removed_now.append({
                "sym": s, "date": today, "name": r["name"],
                "reason": "排名跌出前 20 + 收盘跌破 50 日线",
                "close": _sf(r["close"], 2), "ma50": _sf(r["ma50"], 2),
                "rs": _sf(r["rs"], 1), "added": members[s].get("added"),
            })
            members.pop(s)
        else:
            retained.append({
                "sym": s, "name": r["name"], "sector": r["sector"],
                "sector_cn": SECTOR_CN.get(r["sector"], r["sector"]), "sub": r["sub"],
                "close": _sf(r["close"], 2), "chg": _sf(r["chg"]), "ma50": _sf(r["ma50"], 2),
                "rs": _sf(r["rs"], 1), "rs_rank": rs_rank_all.get(s),
                "pass": bool(r["pass"]), "from_hi": _sf(r["from_hi"]),
                "ex6m": _sf(r["ex6m"]), "added": members[s].get("added"),
                "dist50": _sf(r["close"] / r["ma50"] - 1),
                "signals": r["signals"],
                "ext10": _sf(r["ext10"]), "ext50": _sf(r["ext50"]),
                "extended": bool(r["ext50"] > EXT50_MAX or r["ext10"] > EXT10_MAX),
                "note": "排名下滑, 仍在 50 日线上方 — 继续观察" if r["pass"] else "已不满足趋势模板, 仍在 50 日线上方 — 盯紧",
            })
    for c in top:
        if c["sym"] not in members:
            members[c["sym"]] = {"added": today}
            added_now.append(c["sym"])
            c["is_new"] = True
        else:
            c["is_new"] = False
        c["added"] = members[c["sym"]]["added"]
    state["members"] = members
    state["removed"] = (removed_now + state.get("removed", []))[:60]
    state["last_scan"] = today
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=1))

    spy = spy_c
    spy_m50 = float(spy.rolling(50).mean().iloc[-1])
    spy_m200 = float(spy.rolling(200).mean().iloc[-1])
    spy_hi = float(prices[BENCH]["High"].iloc[-252:].max())
    result = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data_date": _d(spy.index[-1]),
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
            "pullback": {
                "peak": _d(pb["peak_date"]), "trough": _d(pb["trough_date"]),
                "recover": _d(pb["recover_date"]), "dd": _sf(pb["dd"]), "minor": pb["minor"],
            },
        },
        "sectors": sectors,
        "watchlist": top,
        "candidates_more": [c for c in cands if c["sym"] not in top_syms][:30],
        "by_group": by_group,
        "group_counts": group_counts,
        "retained": sorted(retained, key=lambda x: -(x["rs"] or 0)),
        "removed": state["removed"],
        "added_today": added_now,
    }
    SCAN_FILE.write_text(json.dumps(result, ensure_ascii=False, indent=1))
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
