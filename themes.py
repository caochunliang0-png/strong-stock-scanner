"""
细分行业 + 投资主题标签 (一只股票可以有多个)
==========================================
三个来源合并:
  1. Moomoo 的"投资主题"(概念板块) — 要开着 OpenD, 在 Mac 上跑 `python3 themes.py` 更新, 存到 data/themes.json 给云端用
  2. 公司业务简介里的关键词 (Yahoo) — 扫描时自动更新; 补 Moomoo 没收录的公司
  3. Yahoo 细分行业 (144 类, 比 GICS 细) — 每只都有, 翻成中文当作第一个标签
Moomoo 里和业务无关的概念 (名人持仓、节日、券商定投、昨日涨幅榜、某某生态…) 不用.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILE = ROOT / "data" / "themes.json"
KW_VER = 2  # 改了下面的关键词就加 1, 扫描时会重新读公司简介

# 主题: (Moomoo 概念名, 简介关键词). 关键词宁可漏, 不要错: 顺带一提的词不收
THEMES: dict[str, tuple[tuple[str, ...], str]] = {
    "网络安全": (("Cyber Security",), r"cyber ?-?security|network security|zero[- ]trust|endpoint (security|protection)|cloud security|identity security|security service edge|cyber (threat|attack|risk|defen)"),
    "人工智能": (("Artificial Intelligence", "AI application software", "AI medical concept stocks"), r"artificial intelligence|\bAI[- ](powered|driven|native|based|platform|infrastructure|cloud|workload|model|application|solution)|generative AI|machine learning|large language model"),
    "AI 芯片": (("AI Chip", "AI semiconductor", "CPU Concept"), r"AI (chips?|accelerators?|processors?)|graphics processing units?|\bGPUs?\b"),
    "存储": (("Data storage stock",), r"\bDRAM\b|\bNAND\b|flash memory|hard disk drives?|solid[- ]state drives?|data storage (products|devices|solutions|systems)|memory (products|semiconductor)"),
    "光通信": (("Optical Communication",), r"optical (transceiver|network|communication|component|module|interconnect|amplif|fiber|cable|and photonic)|photonic|fiber[- ]optic|optoelectronic"),
    "功率半导体": (("Power semiconductor",), r"power (semiconductor|management integrated|discrete)|silicon carbide|gallium nitride"),
    "数据中心": (("Data Center",), r"data ?cent(er|re)s?\b"),
    "云计算": (("Cloud Computing",), r"cloud (computing|infrastructure|platform|data|network)"),
    "SaaS": (("SaaS",), r"software[- ]as[- ]a[- ]service|\bSaaS\b"),
    "量子计算": (("Quantum Computing",), r"quantum (comput|process|technolog|system)"),
    "机器人/自动化": (("Robotics", "Physical AI"), r"\brobot(s|ic|ics)?\b|industrial automation|factory automation|warehouse automation"),
    "太空": (("Space",), r"\bsatellites?\b|spacecraft|space (launch|systems|exploration|infrastructure|vehicle)|launch (vehicle|services)|\brockets\b|rocket (engine|motor|launch)"),
    "国防": (("Defense",), r"department of defense|defen[sc]e (industr|market|contractor|system|electronic|sector|and|customers|technolog)|\bmilitary\b|missile|munitions?"),
    "无人机": (("Drone concept stocks",), r"\bdrones?\b|unmanned (aerial|aircraft|systems)|\beVTOL\b"),
    "核能": (("Nuclear Power",), r"\bnuclear (power|energy|fuel|reactor|generation|plant|facilit|component|service|propulsion)|uranium|small modular reactor"),
    "电网/电力设备": ((), r"switchgear|transformers?\b|power (grid|transmission|distribution)|electric(al)? (grid|transmission|utility infrastructure|power infrastructure)|transmission and distribution (line|system|infrastructure)|gas turbines?|uninterruptible power"),
    "储能/电池": (("Energy Storage Concept", "Lithium Battery", "Solid State Battery"), r"energy storage|lithium[- ]ion|battery (storage|cell|system|material|technolog)"),
    "太阳能": (("Solar Power",), r"\bsolar\b"),
    "氢能/燃料电池": (("Hydrogen Energy",), r"\bhydrogen (energy|fuel|product)|fuel cells?"),
    "电动车": (("Electric Vehicles", "EV Charging"), r"electric vehicles?|\bEVs?\b"),
    "自动驾驶": (("Autonomous Driving", "Intelligent driving concept stocks", "Lidar Technology"), r"autonomous (driving|vehicle|truck)|self[- ]driving|advanced driver[- ]assistance|\blidar\b|robotaxi"),
    "天然气/LNG": (("Natural Gas",), r"liquefied natural gas|\bLNG\b"),
    "页岩油气": (("Shale Oil",), r"\bshale\b|permian|marcellus|eagle ford|bakken|haynesville|hydraulic fracturing"),
    "加密货币": (("Crypto", "Crypto Mining", "Crypto Treasury", "ETH-Holding Companies", "SOL reserve concept", "Stablecoin concept"), r"crypto ?-?(currenc|asset|econom|mining)?|bitcoin|digital assets?|blockchain|stablecoin"),
    "数字支付/金融科技": (("Digital Payment", "Credit Card Payment"), r"(digital|mobile|electronic|online|card|merchant|integrated) payments?|payment (processing|solution|platform|technolog|network)|fintech|buy now,? pay later|digital (bank|financial|lending)"),
    "体育博彩": (("Sports Betting", "Prediction Market"), r"sports? ?betting|sportsbook|iGaming|online (casino|gaming)"),
    "减肥药": (("Weight Loss Drugs",), r"\bobesity\b|weight (loss|management)|GLP-1"),
    "肿瘤": (("Cancer Research", "CAR-T Therapy"), r"\bcancers?\b|oncolog|tumou?rs?|lymphoma|leukemia|myeloma|carcinoma"),
    "基因/RNA": (("Gene Editing",), r"gene (therap|editing)|genetic medicine|\bm?RNAi?\b|CRISPR|genom(e|ic)"),
    "罕见病": ((), r"rare (disease|genetic|endocrine|neuro|and)|orphan (drug|disease)|ultra-?rare"),
    "心血管": ((), r"cardiovascular|heart (failure|valve|disease|pump)|atrial fibrillation|hypertension|cardiomyopath"),
    "神经/精神": ((), r"schizophreni|alzheimer|parkinson|epilep|depressi(on|ve disorder)|central nervous system|neuromuscular|neurodegenerat"),
    "眼科": ((), r"ophthalm|glaucoma|corneal|retinal|macular"),
    "糖尿病/代谢": ((), r"\bdiabetes\b|insulin|glucose monitor"),
    "医疗外包": (("CRO",), r"contract (research|development|manufactur)[^.]{0,60}(pharma|biotech|clinical|drug)|clinical research organi[sz]ation|\bCDMO\b"),
    "流媒体/音乐": (("Streaming Services", "Digital Music", "Live Streaming"), r"streaming (service|video|content|music)|music streaming|podcast"),
    "社交媒体": (("Social Media",), r"social (media platform|network)|online communit"),
    "数字广告": ((), r"(digital|online|programmatic|mobile|performance) advertising|advertis(ing|ement) (platform|technolog|solution)"),
    "电商": ((), r"e-?commerce (platform|market|business|compan)|online (marketplace|retail)"),
    "在线旅游/邮轮": (("Cruise Lines",), r"online travel|\bcruise (line|ship|vacation|brand|operat|compan)"),
    "外卖/网约车": (("Food Delivery",), r"food delivery|ride-?(sharing|hailing)|on-demand delivery"),
    "在线教育": (("Online Education",), r"online (education|learning|course)|language learning"),
    "物联网": (("Internet of Things", "Smart Home"), r"internet of things|\bIoT\b|smart home"),
    "5G/无线": (("5G",), r"\b5G\b|wireless (infrastructure|network|communication)"),
    "VR/元宇宙": (("Virtual Reality", "Metaverse", "AI glasses concept stocks"), r"virtual reality|augmented reality|metaverse"),
    "铜": (("Copper",), r"\bcopper (mine|mining|product|deposit|concentrate|project)|explor[^.]{0,80}copper"),
    "白银": (("Silver Concept",), r"\bsilver (mine|mining|product|deposit)|explor[^.]{0,80}silver"),
    "黄金": ((), r"\bgold (mine|mining|product|deposit|project|bullion)|explor[^.]{0,80}gold"),
    "稀土/锂": (("Rare Earth Stocks", "Lithium mining stocks"), r"rare earth|lithium (carbonate|hydroxide|mine|mining|deposit|project|compound)"),
    "基建": (("Infrastructure",), r"(infrastructure|heavy civil) (construction|project|service)|highway|construction aggregates"),
    "3D 打印": (("3D Printing",), r"3D print|additive manufactur"),
    "中概股": (("China Concept Stocks", "China Mainland Education", "Alibaba Ecosystem"), r"(?!)"),
}
_RX = {k: re.compile(rx, re.I) for k, (_, rx) in THEMES.items()}
_PLATE = {p: k for k, (ps, _) in THEMES.items() for p in ps}
# 简介里出现一次就算的 (词本身够专一); 其余至少两次 (很多公司会顺带提一句)
_ONCE = {"AI 芯片", "存储", "功率半导体", "量子计算", "电网/电力设备", "氢能/燃料电池", "体育博彩", "社交媒体", "流媒体/音乐", "外卖/网约车",
         "在线教育", "VR/元宇宙", "稀土/锂", "3D 打印"}
# 医药类主题只给医药公司 (药品分销商、检测机构等只是提到病名的, 要两次以上)
_MED = {"减肥药", "肿瘤", "基因/RNA", "罕见病", "心血管", "神经/精神", "眼科", "糖尿病/代谢", "医疗外包"}
_DRUG = {"Biotechnology", "Drug Manufacturers - General", "Drug Manufacturers - Specialty & Generic"}
_SOFT = {"Software - Infrastructure", "Software - Application"}

INDUSTRY_CN = {
    "Advertising Agencies": "广告", "Aerospace & Defense": "航空航天与国防", "Agricultural Inputs": "化肥农资", "Airlines": "航空公司",
    "Airports & Air Services": "机场与航空服务", "Aluminum": "铝", "Apparel Manufacturing": "服装制造", "Apparel Retail": "服装零售",
    "Asset Management": "资产管理", "Auto & Truck Dealerships": "汽车经销", "Auto Manufacturers": "整车", "Auto Parts": "汽车零部件",
    "Banks - Diversified": "大型银行", "Banks - Regional": "地区银行", "Beverages - Brewers": "啤酒", "Beverages - Non-Alcoholic": "软饮料",
    "Beverages - Wineries & Distilleries": "烈酒葡萄酒", "Biotechnology": "生物科技", "Broadcasting": "广播电视", "Building Materials": "建材",
    "Building Products & Equipment": "建筑产品", "Business Equipment & Supplies": "办公用品", "Capital Markets": "投行券商", "Chemicals": "化工",
    "Coking Coal": "焦煤", "Communication Equipment": "通信设备", "Computer Hardware": "计算机硬件", "Confectioners": "糖果零食",
    "Conglomerates": "综合企业", "Consulting Services": "咨询", "Consumer Electronics": "消费电子", "Copper": "铜", "Credit Services": "信贷与支付",
    "Department Stores": "百货", "Diagnostics & Research": "诊断与研究", "Discount Stores": "折扣零售", "Drug Manufacturers - General": "大型制药",
    "Drug Manufacturers - Specialty & Generic": "专科与仿制药", "Education & Training Services": "教育培训", "Electrical Equipment & Parts": "电气设备",
    "Electronic Components": "电子元件", "Electronic Gaming & Multimedia": "游戏", "Electronics & Computer Distribution": "电子分销",
    "Engineering & Construction": "工程建筑", "Entertainment": "影视娱乐", "Farm & Heavy Construction Machinery": "农机与工程机械", "Farm Products": "农产品",
    "Financial Conglomerates": "金融集团", "Financial Data & Stock Exchanges": "交易所与金融数据", "Food Distribution": "食品分销",
    "Footwear & Accessories": "鞋履配饰", "Furnishings, Fixtures & Appliances": "家居家电", "Gambling": "博彩", "Gold": "黄金", "Grocery Stores": "超市",
    "Health Information Services": "医疗信息化", "Healthcare Plans": "医疗保险", "Home Improvement Retail": "家装零售",
    "Household & Personal Products": "日化个护", "Industrial Distribution": "工业分销", "Information Technology Services": "IT 服务",
    "Insurance - Diversified": "综合保险", "Insurance - Life": "寿险", "Insurance - Property & Casualty": "财险", "Insurance - Reinsurance": "再保险",
    "Insurance - Specialty": "专业保险", "Insurance Brokers": "保险经纪", "Integrated Freight & Logistics": "物流", "Internet Content & Information": "互联网内容",
    "Internet Retail": "电商", "Leisure": "休闲用品", "Lodging": "酒店", "Lumber & Wood Production": "木材", "Luxury Goods": "奢侈品", "Marine Shipping": "海运",
    "Medical Care Facilities": "医院与护理", "Medical Devices": "医疗器械", "Medical Distribution": "医药分销", "Medical Instruments & Supplies": "医疗耗材仪器",
    "Metal Fabrication": "金属加工", "Mortgage Finance": "房贷", "Oil & Gas Drilling": "油气钻井", "Oil & Gas E&P": "油气开采",
    "Oil & Gas Equipment & Services": "油服", "Oil & Gas Integrated": "综合油气", "Oil & Gas Midstream": "油气管道", "Oil & Gas Refining & Marketing": "炼油",
    "Other Industrial Metals & Mining": "工业金属采矿", "Other Precious Metals & Mining": "贵金属采矿", "Packaged Foods": "包装食品",
    "Packaging & Containers": "包装", "Paper & Paper Products": "造纸", "Personal Services": "个人服务", "Pharmaceutical Retailers": "药店",
    "Pollution & Treatment Controls": "污染治理", "Publishing": "出版", "REIT - Diversified": "综合 REIT", "REIT - Healthcare Facilities": "医疗地产 REIT",
    "REIT - Hotel & Motel": "酒店 REIT", "REIT - Industrial": "工业物流 REIT", "REIT - Mortgage": "抵押 REIT", "REIT - Office": "写字楼 REIT",
    "REIT - Residential": "住宅 REIT", "REIT - Retail": "零售地产 REIT", "REIT - Specialty": "专业 REIT (铁塔/数据中心)", "Railroads": "铁路",
    "Real Estate - Development": "房地产开发", "Real Estate - Diversified": "综合地产", "Real Estate Services": "地产服务", "Recreational Vehicles": "房车游艇",
    "Rental & Leasing Services": "设备租赁", "Residential Construction": "住宅建筑", "Resorts & Casinos": "度假村与赌场", "Restaurants": "餐饮",
    "Scientific & Technical Instruments": "科学仪器", "Security & Protection Services": "安防", "Semiconductor Equipment & Materials": "半导体设备与材料",
    "Semiconductors": "半导体", "Shell Companies": "空壳公司", "Silver": "白银", "Software - Application": "应用软件", "Software - Infrastructure": "基础软件",
    "Solar": "太阳能", "Specialty Business Services": "商业服务", "Specialty Chemicals": "特种化工", "Specialty Industrial Machinery": "工业机械",
    "Specialty Retail": "专业零售", "Staffing & Employment Services": "人力资源", "Steel": "钢铁", "Telecom Services": "电信运营", "Textile Manufacturing": "纺织",
    "Thermal Coal": "动力煤", "Tobacco": "烟草", "Tools & Accessories": "工具五金", "Travel Services": "旅游服务", "Trucking": "卡车运输", "Uranium": "铀",
    "Utilities - Diversified": "综合公用事业", "Utilities - Independent Power Producers": "独立发电商", "Utilities - Regulated Electric": "电力公用事业",
    "Utilities - Regulated Gas": "燃气公用事业", "Utilities - Regulated Water": "水务", "Utilities - Renewable": "可再生能源发电", "Waste Management": "废物处理",
}
# 细分行业本身就等于某个主题的, 直接归进去
_IND_THEME = {"Gold": "黄金", "Silver": "白银", "Copper": "铜", "Uranium": "核能", "Solar": "太阳能", "Internet Retail": "电商",
              "Aerospace & Defense": "国防", "Utilities - Renewable": None}


def from_text(text: str | None) -> dict[str, int]:
    """公司简介 -> 每个主题的关键词出现几次 (存次数, 以后调门槛不用重新下载)."""
    n = {k: sum(1 for _ in rx.finditer(text or "")) for k, rx in _RX.items()}
    return {k: v for k, v in n.items() if v}


def _enough(k: str, n: int, yind: str, ysec: str) -> bool:
    if k in _MED:
        if ysec != "Healthcare" or yind == "Medical Distribution":
            return False
        return n >= (1 if yind in _DRUG else 2)
    if k in ("网络安全", "SaaS"):
        return n >= (1 if yind in _SOFT else 2)
    return n >= (1 if k in _ONCE else 2)


def load() -> dict[str, list[str]]:
    try:
        return json.loads(FILE.read_text())["map"]
    except Exception:  # noqa: BLE001
        return {}


def themes_for(moomoo: list[str] | None, kw: dict[str, int] | None, yind: str | None, ysec: str | None = None) -> list[str]:
    """Moomoo 的排前面 (人工归类, 更准), 再补简介关键词 (出现次数多的在前)."""
    out = list(moomoo or [])
    kw = kw if isinstance(kw, dict) else {}  # 旧缓存是列表, 当作没有
    L = [k for k, n in sorted(kw.items(), key=lambda x: -x[1]) if _enough(k, n, yind or "", ysec or "")]
    for k in [_IND_THEME.get(yind or "")] + L:
        if k and k not in out:
            out.append(k)
    return out


def refresh() -> None:
    """从本机 Moomoo OpenD 读取概念板块归属 (只读)."""
    from moomoo import RET_OK, Market, OpenQuoteContext, SecurityType

    import moomoo_sync
    import scanner
    if not moomoo_sync._port_open():
        raise SystemExit("OpenD 没在运行 — 先打开 Moomoo OpenD 并登录")
    uni = scanner.build_universe()
    q = OpenQuoteContext(host=moomoo_sync.HOST, port=moomoo_sync.PORT)
    got: dict[str, list[str]] = {}
    try:
        ret, b = q.get_stock_basicinfo(Market.US, SecurityType.STOCK)
        if ret != RET_OK:
            raise SystemExit(f"读取代码表失败: {b}")
        known = set(b["code"])  # 一批里有一个不认识的代码就整批失败, 先滤掉
        codes = [c for c in map(moomoo_sync.to_code, uni) if c in known]
        for i in range(0, len(codes), 200):
            ret, d = q.get_owner_plate(codes[i:i + 200])
            if ret != RET_OK:
                raise SystemExit(f"读取板块归属失败: {d}")
            for code, plate in zip(d["code"], d["plate_name"]):
                k = _PLATE.get(plate)
                L = got.setdefault(moomoo_sync.from_code(code), [])
                if k and k not in L:
                    L.append(k)
            time.sleep(3.1)  # 接口限制: 30 秒 10 次
    finally:
        q.close()
    order = list(THEMES)
    m = {s: sorted(v, key=order.index) for s, v in sorted(got.items()) if v}
    scanner.write_json(FILE, {"updated": time.strftime("%Y-%m-%d"), "source": "Moomoo 投资主题", "map": m}, indent=None)
    print(f"{len(m)} 只有主题 (共查 {len(codes)} 只)")


if __name__ == "__main__":
    refresh()
