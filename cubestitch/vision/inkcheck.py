# -*- coding: utf-8 -*-
"""
畫完後檢查:每條筆畫在它自己的高度正射,比較前後照片 -> 覆蓋率、側向偏移。
側向偏移 (多條不同方向) 用最小平方解成一個 xy 偏移 -> 回饋給下一次 (記憶)。
"""
import cv2
import numpy as np

from .paper import PaperFrame

PPM = 6.0


def check(before, after, strokes, K, band=5.0):
    pf_b, pf_a = PaperFrame(K=K), PaperFrame(K=K)
    if not pf_b.detect(before) or not pf_a.detect(after):
        raise RuntimeError("檢查照片看不到完整校正紙")
    out = []
    for st in strokes:
        P = np.asarray(st["paper"], float)
        h = float(np.mean(st["h"]))
        x0, y0 = P.min(0) - band - 2
        x1, y1 = P.max(0) + band + 2
        rb, grid = pf_b.rectify(before, (x0, y0, x1, y1), PPM, h)
        ra, _ = pf_a.rectify(after, (x0, y0, x1, y1), PPM, h)
        lb = cv2.cvtColor(cv2.GaussianBlur(rb, (0, 0), 0.7), cv2.COLOR_BGR2LAB).astype(np.float32)
        la = cv2.cvtColor(cv2.GaussianBlur(ra, (0, 0), 0.7), cv2.COLOR_BGR2LAB).astype(np.float32)
        la[..., 0] -= np.median(la[..., 0] - lb[..., 0])
        dE = np.linalg.norm(la - lb, axis=2)
        thr = max(9.0, float(np.median(dE) + 4 * np.median(np.abs(dE - np.median(dE)))))
        offs, hit, normals = [], 0, []
        n_s = 0
        for a, b in zip(P, P[1:]):
            L = float(np.linalg.norm(b - a))
            if L < 1:
                continue
            u = (b - a) / L
            n = np.array([-u[1], u[0]])
            ts = np.arange(1.0, L - 1.0, 1.0)
            ks = np.arange(-band, band + 0.01, 1.0 / PPM)
            # 兩側顏色差很多 (藍|橘) 時,同色那側的筆跡看不太出來 -> 重心會偏向另一側:這種線不拿來估偏移
            side = []
            for sg in (-3.5, 3.5):
                q = a + u * ts[:, None] + n * sg if len(ts) else np.zeros((0, 2))
                g = grid.to_grid(q) if len(q) else np.zeros((0, 2))
                if len(g):
                    side.append(cv2.remap(lb, np.float32(g[:, 0]).reshape(1, -1), np.float32(g[:, 1]).reshape(1, -1),
                                          cv2.INTER_LINEAR).reshape(-1, 3).mean(0))
            sym = len(side) == 2 and float(np.linalg.norm(side[0] - side[1])) < 15.0
            for t in ts:
                q = a + u * t + ks[:, None] * n
                g = grid.to_grid(q)
                vals = cv2.remap(dE, np.float32(g[:, 0]).reshape(1, -1), np.float32(g[:, 1]).reshape(1, -1),
                                 cv2.INTER_LINEAR).ravel()
                n_s += 1
                if vals.max() < thr:
                    continue
                hit += 1
                if sym:
                    w = np.clip(vals - thr, 0, None)
                    offs.append(float((ks * w).sum() / w.sum()))
                    normals.append(n)
        cov = hit / max(1, n_s)
        o = float(np.median(offs)) if offs else None
        out.append({"id": st["id"], "coverage": round(cov, 3), "offset_mm": None if o is None else round(o, 2),
                    "_n": normals, "_o": offs})
    # 整體 xy 偏移 (紙面):每個樣本 n·e = o
    N = np.array([n for r in out for n in r["_n"]]) if out else np.zeros((0, 2))
    O = np.array([o for r in out for o in r["_o"]]) if out else np.zeros(0)
    e, rank = None, 0
    if len(N) >= 10:
        M = N.T @ N
        ev = np.linalg.eigvalsh(M)
        rank = int((ev > 0.1 * len(N) * 0.05).sum())
        if rank == 2:
            e = np.linalg.solve(M, N.T @ O)
        else:                         # 只有一個方向:只修那個方向
            w, V = np.linalg.eigh(M)
            v = V[:, 1]
            e = v * float((N @ v) @ O / max(1e-9, (N @ v) @ (N @ v)))
    for r in out:
        r.pop("_n")
        r.pop("_o")
    return {"strokes": out, "offset_paper": None if e is None else [round(float(v), 3) for v in e], "rank": rank,
            "coverage": round(float(np.mean([r["coverage"] for r in out])) if out else 0.0, 3)}
