# -*- coding: utf-8 -*-
"""設定 (網頁可改,存 data/settings.json) 與記憶 (校正、下筆高度修正、筆跡回饋,存 data/memory.json)。"""
import copy
import json
import os
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CUBESTITCH_DATA") or os.path.join(ROOT, "data")
RUNS = os.path.join(DATA, "runs")
ASSETS = os.path.join(PKG, "assets")
LAYOUT = os.path.join(ASSETS, "lab_sheet_layout.json")

DEFAULTS = {
    "mode": "sim",                  # sim = 模擬手臂 + 模擬相機;real = 實機
    "robot_ip": "192.168.1.1",
    "robot_port": 502,
    "home": [364.477, -83.009, 809.429, -179.198, 0.559, -107.773],
    "motion": "continuous",         # continuous = 控制器連續 (RL MovL+PASS / 直線一段 MovL);stepwise = 逐點
    "step_mm": 2.0,                 # 逐點的間距
    "speed_travel": 20,             # 空中移動速度 (%)
    "speed_draw": 8,                # 描繪速度 (%)
    "speed_continuous": 5,          # RL 連續速度 (%)
    "press_mm": 0.5,                # 接觸後再往下壓
    "approach_mm": 3.0,             # 先降到估計高度上方多少 (mm)
    "touch": "first",               # auto = 完全相信深度;first = 第一條人工確認、其餘套用;each = 每條都確認
    "clear_mm": 40.0,               # 空中移動高度 = 最高頂面 + clear
    "end_trim_mm": 1.5,
    "wall_clear_mm": 9.0,           # 筆畫離比它高的方塊 (牆) 至少這麼遠 (白板筆筆身半徑 + 餘裕)             # 接到外緣的端點內縮 (筆不要掉出頂面)
    "look_close": True,             # 找完縫後垂直下降 look_dz 近拍,重量每個頂面的高度 (遠距離深度有固定偏差)
    "look_dz": 150.0,
    "use_feedback": True,           # 套用筆跡回饋學到的偏移
    "draw_style": "line",           # line = 畫線;dots = 只點關鍵點 (測試:筆垂直點下去,不拖,方塊沒黏也不會被推動)
    "dot_spacing_mm": 20.0,         # 點關鍵點:直線上最多每隔多少 mm 一點
    "dot_press_mm": 0.3,            # 點關鍵點:碰到後再壓多少 (比畫線輕)
    "dot_hop_mm": 4.0,              # 點關鍵點:兩點之間抬多高 (以兩點中較高的面為準)
    "draw_steps": False,            # 高低差邊也畫 (畫在較低那面)
    "calib_grid": [3, 3],
    "calib_press_mm": 0.3,
    "calib_shape": "x",             # x = 叉叉;plus = 十字
    "calib_reuse_height": True,     # 校正沿用記憶的紙面接觸高度 (不用人工找高度)
    "board": "sheet",               # sheet = 護貝紙 (四角 AprilTag);aruco = 最早的工作台 (四角 ArUco 5x5,灰綠板面)
    "aruco_tag_mm": 50.0,           # ArUco 黑框外邊長 (名目值;掃描校正會用手臂位移量出真正比例)
    "scan_dxy": 30.0,               # 掃描校正:水平移動範圍 (mm)
    "scan_dz": 70.0,                # 掃描校正:往下移動範圍 (mm)
    "scan_reuse_pen": False,        # 掃描校正沿用上次碰點的筆尖偏移 (板子移動過、筆和相機沒動過時,不必再碰點)
    "sim_scene": "photo_l",
    "sim_seed": 0,
    "sim_time_scale": 0.15,         # 模擬手臂時間倍率 (1 = 真實速度,0 = 瞬間)
}

_lock = threading.RLock()


def _path(name):
    os.makedirs(DATA, exist_ok=True)
    return os.path.join(DATA, name)


def _load(name, default):
    p = _path(name)
    if os.path.isfile(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    return copy.deepcopy(default)


def _save(name, obj):
    p = _path(name)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def settings():
    with _lock:
        s = copy.deepcopy(DEFAULTS)
        s.update(_load("settings.json", {}))
        return s


def update_settings(patch):
    with _lock:
        cur = _load("settings.json", {})
        for k, v in patch.items():
            if k not in DEFAULTS:
                raise KeyError(f"未知設定 {k}")
            d = DEFAULTS[k]
            if isinstance(d, bool):
                v = bool(v)
            elif isinstance(d, (int, float)) and not isinstance(d, bool):
                v = type(d)(float(v)) if isinstance(d, float) else int(float(v))
            cur[k] = v
        _save("settings.json", cur)
        return settings()


# ---------------------------------------------------------------- 記憶
def memory():
    """校正分工作台存:護貝紙 = "calibration",ArUco 工作台 = "calibration_aruco"。
    回傳的 m["calibration"] 永遠是「目前工作台」的那一份。"""
    with _lock:
        m = _load("memory.json", {"calibration": None, "calib_history": [], "height_bias": [], "xy_offset": []})
        if settings().get("board") == "aruco":
            m["_sheet_cal"] = m.get("calibration")
            m["calibration"] = m.get("calibration_aruco")
        return m


def save_memory(m):
    with _lock:
        m = dict(m)
        if "_sheet_cal" in m:
            m["calibration_aruco"] = m.get("calibration")
            m["calibration"] = m.pop("_sheet_cal")
        _save("memory.json", m)


def set_calibration(cal):
    with _lock:
        m = memory()
        if m.get("calibration"):
            m.setdefault("calib_history", []).append(m["calibration"])
            m["calib_history"] = m["calib_history"][-20:]
        cal = dict(cal, created=time.strftime("%Y-%m-%dT%H:%M:%S"))
        m["calibration"] = cal
        # 新校正 -> 舊的高度 / 偏移回饋都不適用了
        m["height_bias"], m["xy_offset"] = [], []
        # 這個工作台已經用現在夾的筆重做校正了
        m["pen_stale"] = [b for b in (m.get("pen_stale") or []) if b != settings().get("board", "sheet")]
        save_memory(m)
        return cal


# ---------------------------------------------------------------- 夾筆
BOARDS = ("sheet", "aruco")


def mark_pen_regripped():
    """重新夾筆:筆尖伸出多長、偏哪邊都和校正時不同了 -> 兩種工作台的校正都要重做。"""
    with _lock:
        m = memory()
        m["pen"] = "gripped"
        m["pen_stale"] = list(BOARDS)
        m["pen_gripped_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        save_memory(m)


def mark_pen_released():
    """夾爪張開了 (放開筆 / 夾筆到一半):夾爪上沒有夾住的筆,校正和縫合都不能做。"""
    with _lock:
        m = memory()
        m["pen"] = "released"
        m["pen_released_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        save_memory(m)


def pen_state():
    """"gripped" (夾好了) / "released" (張開,沒有筆) / None (還沒用過夾筆功能,不知道)。"""
    return memory().get("pen")


def pen_regripped():
    """目前工作台的校正是在最近一次夾筆之前做的 (還沒用現在這支筆重做)。"""
    return settings().get("board", "sheet") in (memory().get("pen_stale") or [])


def add_feedback(kind, rec):
    with _lock:
        m = memory()
        lst = m.setdefault(kind, [])
        lst.append(dict(rec, t=time.strftime("%Y-%m-%dT%H:%M:%S")))
        m[kind] = lst[-30:]
        save_memory(m)


def learned_board_path():
    return os.path.join(DATA, "aruco_board_learned.json")


def default_calibration():
    """還沒自己校正過時的起點:Delta_Arm 最後一次護貝紙校正 (assets/home_camera.json 內)。只當粗略換算。"""
    with open(os.path.join(ASSETS, "home_camera.json"), encoding="utf-8") as f:
        t = json.load(f)["true_paper_to_robot"]
    return {"A": t["A"], "t": t["t"], "z_touch": t["z_touch"], "source": "Delta_Arm 2026-12-09 護貝紙校正 (匯入)",
            "rms_mm": None, "imported": True}
