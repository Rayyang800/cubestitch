# -*- coding: utf-8 -*-
"""
快照 = 一張彩色 + 對齊的深度 + 相機內參。存成資料夾:
    color.png   彩色 (BGR)
    depth.png   uint16,單位 depth_scale_m (預設 0.0001 m = 0.1 mm),0 = 無效
    cam.json    {"K": {"fx","fy","ppx","ppy"}, "depth_scale_m": ...}
也能直接讀 Delta_Arm 的紀錄 (runs/<id>,images/<name>.png + depth/<name>.png/json),唯讀。
"""
import json
import os

import cv2
import numpy as np


class Snapshot:
    def __init__(self, color, depth_mm=None, K=None, meta=None):
        self.color = color
        self.depth_mm = depth_mm          # float32 mm,NaN = 無效
        self.K = K                        # dict fx fy ppx ppy
        self.meta = meta or {}

    def save(self, folder, scale_m=0.0001):
        os.makedirs(folder, exist_ok=True)
        imwrite(os.path.join(folder, "color.png"), self.color)
        info = {"K": self.K, "depth_scale_m": scale_m, "meta": self.meta}
        if self.depth_mm is not None:
            raw = np.nan_to_num(self.depth_mm / (scale_m * 1000.0), nan=0).round().clip(0, 65535).astype(np.uint16)
            imwrite(os.path.join(folder, "depth.png"), raw)
        with open(os.path.join(folder, "cam.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=1, default=_json_default)
        return folder


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def imread(path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(path, np.uint8)
    return cv2.imdecode(data, flags)


def imwrite(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError("影像編碼失敗: " + path)
    buf.tofile(path)


def load(folder, name=None):
    """讀本專案的快照資料夾,或 Delta_Arm 紀錄 (name = 快照名稱,例如 home_before)。"""
    if os.path.isfile(os.path.join(folder, "cam.json")):
        with open(os.path.join(folder, "cam.json"), encoding="utf-8") as f:
            info = json.load(f)
        color = imread(os.path.join(folder, "color.png"))
        dp = os.path.join(folder, "depth.png")
        depth = None
        if os.path.isfile(dp):
            raw = imread(dp, cv2.IMREAD_UNCHANGED)
            depth = raw.astype(np.float32) * float(info.get("depth_scale_m", 0.0001)) * 1000.0
            depth[raw == 0] = np.nan
        return Snapshot(color, depth, info.get("K"), info.get("meta"))
    # Delta_Arm 紀錄格式
    meta_p = os.path.join(folder, "meta.json")
    if not os.path.isfile(meta_p):
        raise FileNotFoundError("不是快照資料夾: " + folder)
    with open(meta_p, encoding="utf-8") as f:
        meta = json.load(f)
    snaps = meta.get("snapshots", [])
    rec = next((s for s in snaps if s["name"] == name), None) if name else (snaps[0] if snaps else None)
    if rec is None:
        raise FileNotFoundError(f"紀錄裡沒有快照 {name}")
    color = imread(os.path.join(folder, rec["color"]))
    depth, K = None, None
    if rec.get("depth"):
        raw = imread(os.path.join(folder, rec["depth"]), cv2.IMREAD_UNCHANGED)
        with open(os.path.join(folder, "depth", rec["name"] + ".json"), encoding="utf-8") as f:
            dm = json.load(f)
        depth = raw.astype(np.float32) * float(dm.get("depth_scale_m") or 0.001) * 1000.0
        depth[raw == 0] = np.nan
        K = dm.get("intrinsics")
    if K is None:
        K = ((meta.get("camera") or {}).get("color_intrinsics"))
    return Snapshot(color, depth, K, {"source": folder, "name": rec["name"]})
