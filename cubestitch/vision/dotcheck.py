# -*- coding: utf-8 -*-
"""
「只點關鍵點」之後的檢查:每個點在它自己的高度正射,比較前後照片,找筆尖點下去的墨點。
每點量「實際落點 − 目標」(紙面 mm),拆成垂直接縫 (側向,最重要) 和沿接縫兩個方向。

  check(before, after, strokes, K) -> {"found", "n", "coverage", "offset_paper", "lateral_mm", "dots": [...]}

任何顏色的筆都可以 (Lab 色差);墨點旁邊兩塊方塊的顏色不同也沒關係 (找的是「變了」的地方)。
"""
import cv2
import numpy as np

from .paper import PaperFrame

PPM = 8.0           # 正射解析度 (px/mm):墨點只有 1.5~3 mm,要細一點
R_SEARCH = 6.0      # 在目標附近多大範圍找 (mm)


def _dot_in(before, after, pf_b, pf_a, xy, h):
    x, y = xy
    box = (x - R_SEARCH - 1, y - R_SEARCH - 1, x + R_SEARCH + 1, y + R_SEARCH + 1)
    rb, grid = pf_b.rectify(before, box, PPM, h)
    ra, _ = pf_a.rectify(after, box, PPM, h)
    lb = cv2.cvtColor(cv2.GaussianBlur(rb, (0, 0), 0.8), cv2.COLOR_BGR2LAB).astype(np.float32)
    la = cv2.cvtColor(cv2.GaussianBlur(ra, (0, 0), 0.8), cv2.COLOR_BGR2LAB).astype(np.float32)
    la[..., 0] -= np.median(la[..., 0] - lb[..., 0])               # 整體亮度變化 (曝光) 不算
    dE = np.linalg.norm(la - lb, axis=2)
    med = float(np.median(dE))
    thr = max(10.0, med + 5.0 * float(np.median(np.abs(dE - med))) + 2.0)
    m = (dE > thr).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    c0 = grid.to_grid([xy])[0]
    best = None
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        if area < 0.6 * PPM * PPM * 0.5:                           # < 0.3 mm^2:雜訊
            continue
        w = np.clip(dE[lab == i] - thr, 0, None)
        ys, xs = np.nonzero(lab == i)
        c = np.array([np.sum(xs * w), np.sum(ys * w)]) / max(w.sum(), 1e-6)
        d = float(np.linalg.norm(c - c0)) / PPM
        if d > R_SEARCH:
            continue
        score = w.sum() / (1.0 + d)                                  # 夠明顯、離目標近
        if best is None or score > best[0]:
            best = (score, c, area / PPM ** 2)
    if best is None:
        return None
    p = grid.to_paper([best[1]])[0]
    return {"paper": p, "area_mm2": float(best[2])}


def check(before, after, strokes, K):
    pf_b, pf_a = PaperFrame(K=K), PaperFrame(K=K)
    if not pf_b.detect(before) or not pf_a.detect(after):
        raise RuntimeError("檢查照片看不到完整的 tag")
    rows, E, lat = [], [], []
    for st in strokes:
        P = np.asarray(st["paper"], float)
        for d in st.get("dots", []):
            q = np.asarray(d["paper"], float)
            # 這點所在的接縫方向 (最近的一段)
            u = None
            for a, b in zip(P, P[1:]):
                L = float(np.linalg.norm(b - a))
                if L < 1e-6:
                    continue
                t = float(np.clip((q - a) @ (b - a) / L ** 2, 0, 1))
                dist = float(np.linalg.norm(a + t * (b - a) - q))
                if u is None or dist < u[0]:
                    u = (dist, (b - a) / L)
            f = _dot_in(before, after, pf_b, pf_a, q, float(d["h"]))
            r = {"stroke": st["id"], "kind": d["kind"], "target": q.round(2).tolist(), "h": d["h"], "found": f is not None}
            if f is not None:
                e = f["paper"] - q
                r.update({"paper": f["paper"].round(2).tolist(), "err": e.round(2).tolist(),
                          "err_mm": round(float(np.linalg.norm(e)), 2), "area_mm2": round(f["area_mm2"], 2)})
                E.append(e)
                if u is not None:
                    n = np.array([-u[1][1], u[1][0]])
                    r["lateral_mm"] = round(float(e @ n), 2)
                    r["along_mm"] = round(float(e @ u[1]), 2)
                    lat.append(abs(float(e @ n)))
            rows.append(r)
    n = len(rows)
    found = sum(r["found"] for r in rows)
    out = {"n": n, "found": found, "coverage": (found / n) if n else 0.0, "dots": rows, "offset_paper": None,
           "strokes": [], "kind": "dots"}
    if E:
        E = np.asarray(E)
        out["offset_paper"] = np.median(E, 0).round(2).tolist()           # 系統偏移 (給回饋)
        out["err_mean_mm"] = round(float(np.linalg.norm(E, axis=1).mean()), 2)
        out["err_max_mm"] = round(float(np.linalg.norm(E, axis=1).max()), 2)
        out["spread_mm"] = round(float(np.linalg.norm(E - np.median(E, 0), axis=1).mean()), 2)
    if lat:
        out["lateral_mean_mm"] = round(float(np.mean(lat)), 2)
        out["lateral_max_mm"] = round(float(np.max(lat)), 2)
    for st in strokes:                      # 和畫線檢查同樣的欄位 (網頁、回饋共用)
        rs = [r for r in rows if r["stroke"] == st["id"]]
        out["strokes"].append({"id": st["id"], "coverage": (sum(r["found"] for r in rs) / len(rs)) if rs else 0.0})
    return out
