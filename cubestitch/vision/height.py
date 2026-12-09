# -*- coding: utf-8 -*-
"""
深度 -> 「高出紙面多少 mm」的高度圖 (每個彩色像素一個值,NaN = 沒有深度)。

做法 (和 Delta_Arm 的 depth_height 同一套想法,重寫):4 個 tag 定出紙面範圍 -> 紙上深度點反投影成 3D
-> 穩健擬合平面 (排除工件) -> 每個像素到平面的距離。不需要事先知道立方體多高,每次當場量。
"""
import cv2
import numpy as np


def backproject(depth_mm, K):
    v, u = np.nonzero(np.isfinite(depth_mm) & (depth_mm > 0))
    z = depth_mm[v, u]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return u, v, np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], 1)


def fit_plane(P):
    c = P.mean(0)
    Q = P - c
    _, V = np.linalg.eigh(Q.T @ Q)
    n = V[:, 0]
    return c, n * (-1 if n[2] > 0 else 1)          # 法向量朝相機 -> 高出紙面為正


def height_map(depth_mm, K, pf, shrink=5.0):
    """depth_mm: 對齊彩色的深度 (mm,NaN/0 = 無效);pf: 已 detect 的 PaperFrame。
    回傳 (H, stats)。"""
    x0, y0, x1, y1 = pf.drawable_box(-pf.layout["tag_mm"] + shrink)   # tag 外框以內 (含 tag 之間的紙)
    poly = pf.paper_to_pix([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    mask = np.zeros(depth_mm.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.round(poly)), 1)
    inside = np.where(mask > 0, depth_mm, np.nan)
    u, v, P = backproject(inside, K)
    if len(P) < 500:
        raise RuntimeError(f"紙上有效深度點太少 ({len(P)}),請確認相機深度串流")
    c, n = fit_plane(P)
    keep = np.ones(len(P), bool)
    for _ in range(5):
        d = (P - c) @ n
        med = np.median(d[keep])
        mad = np.median(np.abs(d[keep] - med))
        keep = np.abs(d - med) < max(1.5, 3.0 * mad)
        c, n = fit_plane(P[keep])
    ua, va, Pa = backproject(depth_mm, K)
    H = np.full(depth_mm.shape, np.nan, np.float32)
    H[va, ua] = (Pa - c) @ n
    d = (P[keep] - c) @ n
    stats = {"paper_rms_mm": float(np.sqrt(np.mean(d ** 2))), "paper_points": int(keep.sum()),
             "cam_to_plane_mm": float(abs(c @ n)), "pnp_cam_h_mm": float(pf.cam_h)}
    return H, stats


def fill_nan(img, k=5):
    """NaN 用附近有效值補 (給形態學 / 梯度用;原值不變)。"""
    out = img.copy()
    bad = ~np.isfinite(out)
    if not bad.any():
        return out
    valid = (~bad).astype(np.float32)
    v = np.where(bad, 0, out).astype(np.float32)
    for r in (k, 3 * k, 9 * k):
        num = cv2.blur(v, (r, r))
        den = cv2.blur(valid, (r, r))
        fill = bad & (den > 0.05)
        out[fill] = (num / np.maximum(den, 1e-6))[fill]
        bad = ~np.isfinite(out)
        if not bad.any():
            break
    out[~np.isfinite(out)] = 0
    return out
