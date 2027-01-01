"""
Moomoo 自选同步 (通过本机 OpenD)
- 只操作一个自定义分组 (默认 "Scanner"), 其他分组不碰
- 分组要先在 Moomoo App 里手动建好 (OpenAPI 不能新建分组)
- 移出用 MOVE_OUT: 只从这个分组移出, 不影响其他分组
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "data" / "moomoo_sync.json"
SCAN = ROOT / "data" / "latest_scan.json"
GROUP = "Scanner"
HOST, PORT = "127.0.0.1", 11111


def to_code(sym: str) -> str:
    return "US." + sym.replace("-", ".")


def from_code(code: str) -> str:
    return code.split(".", 1)[1].replace(".", "-") if code.startswith("US.") else code


def _ctx():
    from moomoo import OpenQuoteContext  # noqa: WPS433
    return OpenQuoteContext(host=HOST, port=PORT)


def _port_open() -> bool:
    import socket
    s = socket.socket()
    s.settimeout(1.5)
    try:
        s.connect((HOST, PORT))
        return True
    except OSError:
        return False
    finally:
        s.close()


def status() -> dict:
    if not _port_open():
        return {"ok": False, "error": "OpenD 没在运行 (127.0.0.1:11111 连不上) — 先打开 Moomoo OpenD 并登录"}
    from moomoo import RET_OK
    ctx = _ctx()
    try:
        ret, g = ctx.get_user_security_group()
        if ret != RET_OK:
            return {"ok": False, "error": f"读取分组失败: {g}"}
        custom = g[g.group_type == "CUSTOM"].group_name.tolist()
        if GROUP not in custom:
            return {"ok": False, "group": GROUP, "error": f'Moomoo 里还没有 "{GROUP}" 自定义分组 — 请先在 App 里新建', "custom_groups": custom}
        ret, d = ctx.get_user_security(GROUP)
        if ret != RET_OK:  # 读不到就停: 当成空分组会把股票重复加回去
            return {"ok": False, "error": f"读取 {GROUP} 分组内容失败: {d}"}
        members = [] if d is None or d.empty else [from_code(c) for c in d["code"]]
        return {"ok": True, "group": GROUP, "members": members, "last_sync": _load().get("last_sync")}
    finally:
        ctx.close()


def _load() -> dict:
    if STATE.exists():
        try:
            return json.loads(STATE.read_text())
        except Exception:  # noqa: BLE001
            pass
    return {"handled_removed": [], "log": []}


def _modify(op_name: str, syms: list[str]) -> tuple[bool, str]:
    if not syms:
        return True, ""
    from moomoo import RET_OK, ModifyUserSecurityOp
    op = getattr(ModifyUserSecurityOp, op_name)
    ctx = _ctx()
    try:
        ret, msg = ctx.modify_user_security(GROUP, op, [to_code(s) for s in syms])
        return ret == RET_OK, str(msg)
    finally:
        ctx.close()


def add(syms: list[str]) -> dict:
    st = status()
    if not st["ok"]:
        return st
    new = [s for s in syms if s not in st["members"]]
    ok, msg = _modify("ADD", new)
    if not ok:
        return {"ok": False, "error": f"加入失败: {msg}"}
    _log({"op": "add", "added": new, "already": [s for s in syms if s in st["members"]]})
    return {"ok": True, "added": new, "already": [s for s in syms if s in st["members"]]}


def sync() -> dict:
    """新进前 20 的加入分组; 按移出规则被移出名单的, 从分组移出 (每条移出记录只处理一次)."""
    st = status()
    if not st["ok"]:
        return st
    if not SCAN.exists():
        return {"ok": False, "error": "还没有扫描结果, 先点重新扫描"}
    scan = json.loads(SCAN.read_text())
    members = set(st["members"])
    keep = {w["sym"] for w in scan["watchlist"]} | {w["sym"] for w in scan.get("retained", [])}
    to_add = [w["sym"] for w in scan["watchlist"] if w["sym"] not in members]
    state = _load()
    handled = set(state.get("handled_removed", []))
    to_remove, newly_handled = [], []
    for r in scan.get("removed", []):
        key = f'{r["sym"]}|{r["date"]}'
        if key in handled:
            continue
        newly_handled.append(key)
        if r["sym"] in members and r["sym"] not in keep:
            to_remove.append(r["sym"])
    ok, msg = _modify("ADD", to_add)
    if not ok:
        return {"ok": False, "error": f"加入失败: {msg}"}
    time.sleep(0.5)
    ok, msg = _modify("MOVE_OUT", to_remove)
    if not ok:
        return {"ok": False, "error": f"移出失败: {msg}", "added": to_add}
    state["handled_removed"] = sorted(handled | set(newly_handled))
    state["last_sync"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1))
    _log({"op": "sync", "added": to_add, "removed": to_remove})
    return {"ok": True, "added": to_add, "removed": to_remove, "last_sync": state["last_sync"]}


def _log(entry: dict):
    state = _load()
    entry["time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    state["log"] = ([entry] + state.get("log", []))[:100]
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    print(json.dumps(status(), ensure_ascii=False, indent=1))
