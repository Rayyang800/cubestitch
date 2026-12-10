# -*- coding: utf-8 -*-
"""
近拍重量高度:home (相機離紙 ~520 mm) 找縫,再垂直下降 look_dz (150 mm,~370 mm) 重新量每個頂面平台的高度。

為什麼 (Delta_Arm PROJECT_SPEC #20 與 depth_closeup 紀錄):同一塊 5 mm 板,home 量 3.20 ± 0.08 mm,
下降 150 mm 量 4.89 ± 0.05 mm。遠距離是「固定偏差」(重拍很穩,多幀平均不掉),靠近才準。
接縫的位置仍用 home 的照片 (視野完整);近拍只改高度 = 下筆高度。

  pf_close = frame_for_close(pf_home, close_snapshot, d_paper)
  summ2, rep = remeasure(summ, close_snapshot, pf_close)
"""
import copy

import cv2
import numpy as np

from .height import height_map
from .paper import PaperFrame


def translated(pf, d):
    """相機純平移 d (紙面座標,mm;z 朝紙面) 之後的座標系:姿態不變,只換位置。"""
    q = copy.copy(pf)
    d = np.asarray(d, float)
    q.tvec = pf.tvec - pf.R @ d
    q.cam_center = pf.cam_center + d
    q.cam_xy = q.cam_center[:2]
    q.cam_h = float(-q.cam_center[2])
    Hp = pf.K @ np.column_stack([pf.R[:, 0], pf.R[:, 1], q.tvec])       # 紙面 (z = 0) -> 像素
    q.H0inv = Hp / Hp[2, 2]
    q.H0 = np.linalg.inv(q.H0inv)
    q.source = "translated"
    return q


def frame_for_close(pf_home, snap, d):
    """近拍的座標系:四個 tag 都看得到就直接用 (量到的);否則用 home 的姿態 + 手臂下降量推。"""
    pf = PaperFrame(layout=pf_home.layout_path, K=pf_home.K)
    if pf.detect(snap.color):
        pf.source = "detected"
        return pf
    return translated(pf_home, d)


def remeasure(summ, snap, pf, erode_mm=4.0, max_change=8.0):
    """每個頂面平台:輪廓 (內縮 erode_mm,避開糊掉的邊) 內的近拍高度中位數 -> 新的平台高度。
    接縫 / 高低差邊的高度跟著所在平台一起改。回傳 (新的 summary, 報告)。"""
    H, st = height_map(snap.depth_mm, pf.K, pf)
    out = copy.deepcopy(summ)
    rep = {"paper_rms_mm": round(st["paper_rms_mm"], 3), "cam_to_plane_mm": round(st["cam_to_plane_mm"], 1),
           "frame": getattr(pf, "source", "detected"), "groups": []}
    delta = {}
    hh, ww = H.shape
    for g in out["groups"]:
        lv = float(g["level"])
        mask = np.zeros((hh, ww), np.uint8)
        for poly in g.get("outline", []):
            px = pf.paper_to_pix(np.asarray(poly, float), lv)
            cv2.fillPoly(mask, [np.int32(np.round(px))], 1)
        r = max(1, int(round(erode_mm / max(pf.mm_per_pixel(lv), 1e-3))))
        mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        v = H[(mask > 0) & np.isfinite(H)]
        rec = {"id": g["id"], "home_mm": round(lv, 2), "n_px": int(v.size)}
        if v.size >= 150:
            new = float(np.median(v))
            rec["close_mm"] = round(new, 2)
            if abs(new - lv) <= max_change:
                delta[g["id"]] = new - lv
                g["level"] = round(new, 2)
                rec["used"] = True
            else:
                rec["used"] = False
                rec["why"] = f"和 home 差 {new - lv:+.1f} mm,太多,不採用"
        else:
            rec["used"] = False
            rec["why"] = "近拍看不到夠多這個平台的點"
        rep["groups"].append(rec)
    for s in out.get("seams", []):
        if s.get("group") in delta:
            s["h"] = round(float(s["h"]) + delta[s["group"]], 2)
    for s in out.get("steps", []):
        if s.get("low_group") in delta:
            s["h_low"] = round(float(s["h_low"]) + delta[s["low_group"]], 2)
        if s.get("high_group") in delta:
            s["h_high"] = round(float(s["h_high"]) + delta[s["high_group"]], 2)
    return out, rep
