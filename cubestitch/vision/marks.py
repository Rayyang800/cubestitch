# -*- coding: utf-8 -*-
"""
找筆畫的校正記號 (叉叉 X 或十字 +),任何顏色的白板筆都可以。

前後兩張照片各自用 AprilTag 正射到同一個紙面格點 -> Lab 色差 (ΔE) 大的像素 = 新筆跡
(黃色、淺藍這種不太變暗的筆也抓得到)。記號中心:沿已知的兩個筆畫方向擬合兩條直線取交點
(墨水在筆畫頭尾比較濃也不會偏);擬合不好就退回加權重心。
"""
import cv2
import numpy as np

from .paper import PaperFrame


def ink_map(before, after, pf_b, pf_a, box, ppm, h=0.0):
    """回傳 (ΔE 圖, 變暗量圖, OrthoGrid)。"""
    rb, grid = pf_b.rectify(before, box, ppm, h)
    ra, _ = pf_a.rectify(after, box, ppm, h)
    lb = cv2.cvtColor(cv2.GaussianBlur(rb, (0, 0), 0.6), cv2.COLOR_BGR2LAB).astype(np.float32)
    la = cv2.cvtColor(cv2.GaussianBlur(ra, (0, 0), 0.6), cv2.COLOR_BGR2LAB).astype(np.float32)
    # 整體亮度可能變 (曝光):用中位數校正 L
    dl = np.median(la[..., 0] - lb[..., 0])
    la[..., 0] -= dl
    dE = np.linalg.norm(la - lb, axis=2)
    dark = lb[..., 0] - la[..., 0]
    return dE, dark, grid


def _center_two_lines(P, w, dirs, iters=4):
    """P (N,2) 加權點、dirs 兩個單位向量 (預期筆畫方向) -> 兩條線交點。"""
    c = (P * w[:, None]).sum(0) / w.sum()
    lines = [(c, d) for d in dirs]
    for _ in range(iters):
        dist = np.stack([np.abs((P - p0) @ np.array([-d[1], d[0]])) for p0, d in lines], 1)
        lab = np.argmin(dist, 1)
        new = []
        for k, (p0, d) in enumerate(lines):
            sel = lab == k
            if sel.sum() < 6:
                return None
            Q, ww = P[sel], w[sel]
            m = (Q * ww[:, None]).sum(0) / ww.sum()
            C = ((Q - m) * ww[:, None]).T @ (Q - m)
            _, V = np.linalg.eigh(C)
            dd = V[:, 1]
            if abs(dd @ d) < np.cos(np.radians(25)):
                dd = d
            new.append((m, dd / np.linalg.norm(dd)))
        lines = new
    (p1, d1), (p2, d2) = lines
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 0.2:
        return None
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def find_marks(before, after, predicted, K=None, layout=None, radius=14.0, dirs=None, h=0.0, ppm=6.0,
               min_area_mm2=3.0):
    """predicted: 預測的記號中心 (紙面 mm) 清單;dirs: 兩個筆畫方向 (紙面單位向量;None = 只用重心)。
    回傳 [{"ok", "paper_mm", "area_mm2", "method", "pred_err_mm"}]。"""
    kw = {"K": K} if K is not None else {}
    if layout:
        kw["layout"] = layout
    pf_b, pf_a = PaperFrame(**kw), PaperFrame(**kw)
    if not pf_b.detect(before):
        raise RuntimeError("之前的照片:" + pf_b.describe())
    if not pf_a.detect(after):
        raise RuntimeError("之後的照片:" + pf_a.describe())
    out = []
    for q in predicted:
        q = np.asarray(q, float)
        box = (q[0] - radius, q[1] - radius, q[0] + radius, q[1] + radius)
        dE, dark, grid = ink_map(before, after, pf_b, pf_a, box, ppm, h)
        noise = np.median(dE) + 3 * np.median(np.abs(dE - np.median(dE))) + 1e-3
        thr = max(10.0, 3.0 * noise)
        m = (dE > thr).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            out.append({"ok": False, "reason": "附近沒有新筆跡"})
            continue
        # 取離預測點最近、夠大的那些區塊 (一個叉叉可能斷成兩段)
        comps = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area_mm2 * ppm * ppm / 4]
        if not comps:
            out.append({"ok": False, "reason": "筆跡太小"})
            continue
        qg = grid.to_grid([q])[0]
        dists = {i: np.hypot(*(cen[i] - qg)) for i in comps}
        near = min(dists, key=dists.get)
        sel = [i for i in comps if np.hypot(*(cen[i] - cen[near])) < 9 * ppm]
        mask = np.isin(lab, sel)
        ys, xs = np.nonzero(mask)
        w = np.clip(dE[ys, xs] - thr, 1, None)
        P = np.stack([xs, ys], 1).astype(float)
        c, method = None, "centroid"
        if dirs is not None and len(P) > 20:
            c = _center_two_lines(P, w, [np.asarray(d, float) / np.linalg.norm(d) for d in dirs])
            if c is not None and np.hypot(*(c - (P * w[:, None]).sum(0) / w.sum())) < 3 * ppm:
                method = "two_lines"
            else:
                c = None
        if c is None:
            c = (P * w[:, None]).sum(0) / w.sum()
        cp = grid.to_paper([c])[0]
        area = float(mask.sum() / ppm ** 2)
        out.append({"ok": area >= min_area_mm2, "paper_mm": cp.tolist(), "area_mm2": area, "method": method,
                    "pred_err_mm": float(np.hypot(*(cp - q))), "threshold": float(thr)})
    return out


# ---------------------------------------------------------------- 擬合
def fit_affine(P, C):
    """C ≈ A·P + t (最小平方)。回傳 (A, t, 殘差 (N,2))。"""
    P, C = np.asarray(P, float), np.asarray(C, float)
    X = np.hstack([P, np.ones((len(P), 1))])
    M, *_ = np.linalg.lstsq(X, C, rcond=None)
    A, t = M[:2].T, M[2]
    return A, t, C - (P @ A.T + t)


def fit_rigid(P, C):
    """旋轉 + 平移 (比例 1)。"""
    P, C = np.asarray(P, float), np.asarray(C, float)
    mp, mc = P.mean(0), C.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (C - mc))
    D = np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))])
    A = Vt.T @ D @ U.T
    t = mc - A @ mp
    return A, t, C - (P @ A.T + t)


def loo(P, C, fit=fit_affine):
    P, C = np.asarray(P, float), np.asarray(C, float)
    errs = []
    for i in range(len(P)):
        k = np.arange(len(P)) != i
        A, t, _ = fit(P[k], C[k])
        errs.append(float(np.linalg.norm(C[i] - (A @ P[i] + t))))
    return errs
