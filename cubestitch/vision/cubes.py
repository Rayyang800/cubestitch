# -*- coding: utf-8 -*-
"""
找立方體頂面的接縫 (任意擺放、任意顏色、頂面可以有圖案)。

1. 深度 -> 高度圖 (高出紙面多少 mm,當場量,不用事先知道方塊多高)
2. 平坦且高出紙面的像素 -> 依高度分層 -> 同一高度、互相接觸的頂面合成一個「平台」
   (一群並排的方塊 = 一個平台;疊高的方塊只有最上面那層露出來)
3. 每個平台在「它自己的高度」上正射成俯視圖 (消掉視差),算接縫證據:
     色度變化 (不同顏色的方塊)、細暗線 (木頭方塊圓角形成的暗溝)、深度小凹陷、兩側顏色差
4. 候選直線 (Hough + 平台邊緣方向的投影剖面) -> 沿線取樣:
     只在「線的兩側都是頂面」的範圍內、證據連續的那一段才算接縫;
     接縫兩端必須碰到平台外緣或另一條接縫 (所以頂面上的字、星星、條紋不會被當成縫)
5. 不同高度的方塊相鄰 = 高低差邊 (另外列出,預設不畫)

輸出全部是紙面 mm + 該接縫的高度。
"""
import math

import cv2
import numpy as np

from .height import fill_nan, height_map
from .paper import PaperFrame


class Params:
    min_h = 8.0            # 高出紙面多少才算方塊 (mm)
    level_tol = 3.0        # 同一層高度的容許差 (mm)
    flat_slope = 0.6       # 平坦:相鄰像素高度差 < 這個 (mm/px)
    min_area = 120.0       # 頂面碎片最小面積 (mm²)
    ppm = 4.0              # 正射圖解析度 (px/mm)
    side_d = 2.5           # 線兩側各多遠要是頂面才算「兩側都是頂面」(mm)
    ev_thr = 0.45          # 接縫證據門檻 (0~1)
    de_thr = 22.0          # 兩側 Lab 色差多少直接算證據
    min_len = 6.0          # 最短接縫 (mm)
    anchor_tol = 2.6       # 接縫端點離平台外緣 / 其他接縫多近算「接上」(mm)
    gap_close = 3.0        # 證據中斷多短可以接起來 (mm)
    min_frac = 0.8         # 接縫段內有證據的比例
    step_touch = 4.0       # 高低差:兩頂面外緣在 XY 上多近算相鄰 (mm)
    dir_tol = 4.0          # 接縫方向和方塊外緣方向最多差幾度
    min_face = 12.0        # 最小方塊邊長 (mm):接縫兩側各至少這麼寬、平行接縫至少相距這麼遠
    gap_close = 2.0
    side_band = False      # 用視差幾何去掉側面 (實驗性)
    grow_mm = 9.0          # 頂面用顏色從深度核心往外長多遠 (mm)

    def __init__(self, **kw):
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)


# ============================================================== 主函式
def detect(color, depth_mm, K, pf=None, params=None):
    p = params or Params()
    if pf is None:
        pf = PaperFrame(K=K)
        if not pf.detect(color):
            raise RuntimeError(pf.describe())
    H, hstats = height_map(depth_mm, pf.K, pf)
    pieces, Hs = _top_pieces(H, pf, p)
    groups = _group(pieces, pf, p, Hs)
    tops = [_build_top(color, Hs, g, pf, p) for g in groups]
    cube_mm = _cube_size(tops)
    min_face = max(p.min_face, 0.7 * min(cube_mm, 32.0)) if cube_mm else p.min_face
    out_groups, seams, sid = [], [], 0
    for gi, t in enumerate(tops):
        res = _seams_of_top(t, p, min_face)
        res["id"] = gi
        for s in res.pop("seams"):
            s["id"] = sid
            s["group"] = gi
            sid += 1
            seams.append(s)
        out_groups.append(res)
    steps = _steps(out_groups, p)
    return {"ok": True, "paper": pf.describe(), "height_stats": hstats, "groups": out_groups, "seams": seams,
            "steps": steps, "pf": pf, "H": H, "cube_mm": cube_mm, "min_face_mm": min_face}


def _cube_size(tops):
    """估計方塊邊長 = 各平台最小外接矩形短邊的最小值 (單顆或一排方塊的短邊就是邊長)。"""
    sides = []
    for t in tops:
        for poly in t["outline"]:
            P = np.asarray(poly, np.float32)
            if len(P) >= 3 and cv2.contourArea(P) > 100:
                (_, _), (w, h), _ = cv2.minAreaRect(P)
                sides.append(min(w, h))
    return float(min(sides)) if sides else None


# ============================================================== 1-2 頂面 -> 平台
def _paper_mask(shape, pf, margin=0.0):
    x0, y0, x1, y1 = pf.drawable_box(margin - pf.layout["tag_mm"])
    poly = pf.paper_to_pix([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, np.int32(np.round(poly)), 1)
    return m > 0


def _top_pieces(H, pf, p):
    valid = np.isfinite(H)
    Hf = fill_nan(H)
    Hs = cv2.medianBlur(Hf.astype(np.float32), 5)
    gx = cv2.Sobel(Hs, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(Hs, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    slope = np.hypot(gx, gy)
    cand = (Hs > p.min_h) & (slope < p.flat_slope) & _paper_mask(H.shape, pf, 2.0)
    cand &= cv2.dilate(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mmpp = pf.mm_per_pixel(30.0)
    min_px = p.min_area / mmpp ** 2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=4)
    pieces = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_px:
            continue
        m = lab == i
        for sub in _split_levels(m, Hs, p):
            if sub.sum() >= min_px:
                pieces.append({"mask": sub, "level": float(np.median(Hs[sub]))})
    return pieces, Hs


def _split_levels(m, Hs, p):
    v = Hs[m]
    lo, hi = np.percentile(v, [3, 97])
    if hi - lo <= 2 * p.level_tol:
        return [m]
    bins = np.arange(lo - 2, hi + 2.5, 0.5)
    hist, edges = np.histogram(v, bins)
    hist = np.convolve(hist, np.ones(5) / 5, mode="same")
    peaks = [i for i in range(1, len(hist) - 1) if hist[i] >= hist[i - 1] and hist[i] > hist[i + 1]
             and hist[i] > 0.05 * hist.max()]
    centers = []
    for i in sorted(peaks, key=lambda i: -hist[i]):
        c = (edges[i] + edges[i + 1]) / 2
        if all(abs(c - d) > 2 * p.level_tol for d in centers):
            centers.append(c)
    if len(centers) < 2:
        return [m]
    centers = np.array(sorted(centers))
    lab = np.argmin(np.abs(Hs[..., None] - centers[None, None]), axis=-1)
    out = []
    for k in range(len(centers)):
        sub = (m & (lab == k) & (np.abs(Hs - centers[k]) < p.level_tol)).astype(np.uint8)
        n, cc = cv2.connectedComponents(sub, connectivity=4)
        out += [cc == j for j in range(1, n)]
    return out


def _group(pieces, pf, p, Hs=None):
    """同一高度、互相接觸的碎片合成一個平台 (union-find)。"""
    if not pieces:
        return []
    r = max(2, int(round(3.0 / pf.mm_per_pixel(30.0))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    dil = [cv2.dilate(pc["mask"].astype(np.uint8), k) > 0 for pc in pieces]
    parent = list(range(len(pieces)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # 第二層:隔得比較開 (≤ 5 mm) 但中間不是紙 (深度仍高) 也合併 -> 貼齊的縫在深度上的尖刺被模糊放大時不會拆成兩組
    r2 = max(r + 1, int(round(5.0 / pf.mm_per_pixel(30.0))))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r2 + 1, 2 * r2 + 1))
    dil2 = [cv2.dilate(pc["mask"].astype(np.uint8), k2) > 0 for pc in pieces]
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            if abs(pieces[i]["level"] - pieces[j]["level"]) > p.level_tol:
                continue
            if (dil[i] & pieces[j]["mask"]).any():
                parent[find(i)] = find(j)
                continue
            if Hs is None:
                continue
            between = dil2[i] & dil2[j] & ~pieces[i]["mask"] & ~pieces[j]["mask"]
            if between.sum() >= 20:
                lev = 0.5 * (pieces[i]["level"] + pieces[j]["level"])
                if np.percentile(Hs[between], 10) > 0.6 * lev:
                    parent[find(i)] = find(j)
    groups = {}
    for i in range(len(pieces)):
        groups.setdefault(find(i), []).append(pieces[i])
    out = []
    for mem in groups.values():
        m = np.zeros_like(mem[0]["mask"])
        for pc in mem:
            m |= pc["mask"]
        w = np.array([pc["mask"].sum() for pc in mem], float)
        lev = float(np.sum(w * [pc["level"] for pc in mem]) / w.sum())
        out.append({"mask": m, "level": lev, "n_pieces": len(mem)})
    return out


# ============================================================== 3-4 單一平台找接縫
def _build_top(color, Hs, g, pf, p):
    """平台在自己的高度上正射 + 頂面遮罩 (深度核心 + 顏色長回 - 視差看到的側面)。"""
    h = g["level"]
    ys, xs = np.nonzero(g["mask"])
    pts = pf.pix_to_paper(np.stack([xs, ys], 1)[:: max(1, len(xs) // 4000)], h)
    x0, y0 = pts.min(0) - 16
    x1, y1 = pts.max(0) + 16
    ppm = p.ppm
    col, grid = pf.rectify(color, (x0, y0, x1, y1), ppm, h)
    Ho, _ = pf.rectify(Hs.astype(np.float32), (x0, y0, x1, y1), ppm, h, interp=cv2.INTER_LINEAR, border=np.nan)
    Mo, _ = pf.rectify(g["mask"].astype(np.uint8) * 255, (x0, y0, x1, y1), ppm, h, interp=cv2.INTER_NEAREST)
    M0 = _clean_mask(Mo > 127, ppm)
    M = _grow_by_color(col, Ho, M0, h, ppm, p)
    if p.side_band:
        M = _remove_side_band(M, M0, grid, pf, h)
    return {"level": h, "col": col, "grid": grid, "Ho": Ho, "M": M, "box": [x0, y0, x1, y1],
            "outline": _outline(M, grid)}


def _remove_side_band(M, M0, grid, pf, h, step=0.5):
    """相機從斜上方看,頂面外側 (遠離相機正下方那側) 會多看到一條側面 (寬 ≈ h·r/(cam_h-h))。
    頂面 = 遮罩沿「遠離正下方」方向平移 0~w 都還在遮罩裡的點 (方向性侵蝕)。深度核心一律保留。"""
    Hh, Ww = M.shape
    gx, gy = np.meshgrid(np.arange(Ww, dtype=np.float32), np.arange(Hh, dtype=np.float32))
    xy = grid.to_paper(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(Hh, Ww, 2)
    rv = xy - np.asarray(pf.cam_xy)[None, None]
    r = np.linalg.norm(rv, axis=2) + 1e-6
    d = rv / r[..., None]
    w = h * r / max(pf.cam_h - h, 1.0)
    keep = M.copy()
    Mf = M.astype(np.float32)
    for t in np.arange(step, float(w.max()) + step, step):
        sx = gx + (d[..., 0] * t * grid.ppm).astype(np.float32)
        sy = gy + (d[..., 1] * t * grid.ppm).astype(np.float32)
        inside = cv2.remap(Mf, sx, sy, cv2.INTER_NEAREST, borderValue=0) > 0.5
        keep &= inside | (t > w)
    keep |= M0
    return _clean_mask(keep, grid.ppm)


def _seams_of_top(t, p, min_face):
    h, ppm, M, grid, Ho = t["level"], p.ppm, t["M"], t["grid"], t["Ho"]
    E, lab = _evidence(t["col"], Ho, M, h, ppm)
    # 判斷「線兩側是不是頂面」用強一點閉合的遮罩:接縫兩端常有深度飛點造成的小缺口
    kb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(7 * ppm) | 1,) * 2)
    Mb = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_CLOSE, kb) > 0
    seams = _find_seams(E, lab, Mb, grid, t["outline"], p, min_face)
    for s in seams:
        s["h"] = _local_height(Ho, M, grid, s, h)
    area = float(M.sum() / ppm ** 2)
    return {"level": h, "area_mm2": area, "outline": t["outline"], "box": t["box"],
            "n_faces_est": max(1, int(round(area / 900.0))), "seams": seams,
            "_ortho": {"color": t["col"], "E": E, "M": M, "grid": grid}}


def _grow_by_color(col, Ho, M0, h, ppm, p):
    """實機深度在方塊邊緣會糊掉 ~10 mm,平坦核心比頂面小一圈:用顏色把頂面長回來。
    條件:靠近核心 (grow_mm 內)、不是紙的顏色、高度 > 0.3 x 平台高度。"""
    lab = cv2.cvtColor(col, cv2.COLOR_BGR2LAB).astype(np.float32)
    k = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * mm * ppm) | 1,) * 2)   # noqa: E731
    near = cv2.dilate(M0.astype(np.uint8), k(p.grow_mm)) > 0
    far = ~(cv2.dilate(M0.astype(np.uint8), k(p.grow_mm + 3)) > 0)
    paper = far & np.isfinite(Ho) & (np.abs(Ho) < 3.0)
    if paper.sum() < 200:
        return M0
    ref = np.median(lab[paper], 0)
    # 陰影 = 紙變暗但色度不變 -> 只看色度差,或非常暗 (黑色方塊);白色方塊只能靠深度核心
    dC = np.linalg.norm(lab[..., 1:] - ref[1:], axis=2)
    spread = np.median(np.linalg.norm(lab[paper][:, 1:] - ref[1:], axis=1))
    nonpaper = (dC > max(10.0, 4.0 * spread)) | (lab[..., 0] < 0.45 * ref[0])
    raised = np.nan_to_num(Ho, nan=0.0) > 0.45 * h
    M = M0 | (near & nonpaper & raised)
    M = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_OPEN, k(0.8))
    M = _clean_mask(M > 0, ppm)
    n, lab_, _, _ = cv2.connectedComponentsWithStats(M.astype(np.uint8), connectivity=4)
    keep = np.zeros_like(M)
    for i in range(1, n):
        comp = lab_ == i
        if (comp & M0).any():
            keep |= comp
    return keep


def _clean_mask(M, ppm):
    m = M.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(3 * ppm) | 1, int(3 * ppm) | 1))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.5 * ppm) | 1,) * 2))
    # 補小洞 (頂面上反光、深色圖案造成的深度缺洞)
    inv = (1 - m).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    H_, W_ = m.shape
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        touches = x == 0 or y == 0 or x + w >= W_ or y + hh >= H_
        if not touches and a < 250 * ppm * ppm:
            m[lab == i] = 1
    return m > 0


def _outline(M, grid):
    cs, _ = cv2.findContours(M.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if len(c) < 8:
            continue
        a = cv2.approxPolyDP(c, 0.6 * grid.ppm, True).reshape(-1, 2)
        out.append(grid.to_paper(a).tolist())
    return out


def _evidence(col, Ho, M, h, ppm):
    lab = cv2.cvtColor(col, cv2.COLOR_BGR2LAB).astype(np.float32)
    sig = 0.35 * ppm
    lb = cv2.GaussianBlur(lab, (0, 0), sig)
    g = []
    for k in range(3):
        gx = cv2.Sobel(lb[..., k], cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(lb[..., k], cv2.CV_32F, 0, 1, ksize=3) / 8.0
        g.append(gx * gx + gy * gy)
    g_ab = np.sqrt(g[1] + g[2]) * ppm          # 色度梯度 (每 mm)
    g_L = np.sqrt(g[0]) * ppm
    E_c = np.clip((g_ab - 6.0) / 14.0, 0, 1)
    E_L = np.clip((g_L - 30.0) / 30.0, 0, 1)
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(3.5 * ppm) | 1,) * 2)
    bh = cv2.morphologyEx(lb[..., 0], cv2.MORPH_BLACKHAT, kd)
    E_d = np.clip((bh - 8.0) / 18.0, 0, 1)
    Hf = np.where(np.isfinite(Ho) & M, Ho, h).astype(np.float32)
    kz = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(6 * ppm) | 1,) * 2)
    bz = cv2.morphologyEx(cv2.GaussianBlur(Hf, (0, 0), 0.5 * ppm), cv2.MORPH_BLACKHAT, kz)
    E_z = np.clip((bz - 0.35) / 0.9, 0, 1) * 0.45      # 深度凹陷:實機深度糊,只當輔助 (不決定位置)
    E = np.maximum.reduce([E_c, E_L, E_d, E_z])
    E[~M] = 0
    return E.astype(np.float32), lab


def _sample(img, pts, order=1, fill=0.0):
    """img[pts] 雙線性取樣 (pts: (...,2) 格點座標 x,y)。"""
    pts = np.asarray(pts, np.float32)
    shp = pts.shape[:-1]
    flat = pts.reshape(-1, 1, 2)
    out = cv2.remap(img, flat[..., 0], flat[..., 1], cv2.INTER_LINEAR if order else cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    return out.reshape(shp + img.shape[2:])


def _candidate_lines(E, M, outline_grid_dirs, ppm):
    """候選直線 (格點座標):Hough 線段 + 沿平台邊緣方向的投影剖面峰值。回傳 [(p0, u)]。"""
    cands = []
    edges = ((E > 0.5) & M).astype(np.uint8) * 255
    segs = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=int(4 * ppm), minLineLength=int(5 * ppm),
                           maxLineGap=int(2 * ppm))
    if segs is not None:
        for x1, y1, x2, y2 in segs.reshape(-1, 4)[:300]:
            d = np.array([x2 - x1, y2 - y1], float)
            L = np.linalg.norm(d)
            if L > 0:
                cands.append((np.array([x1, y1], float), d / L, L))
    # 投影剖面:沿著平台邊緣的主方向 (方塊的邊),整條平均證據的峰
    ys, xs = np.nonzero(M)
    if len(xs):
        P = np.stack([xs, ys], 1).astype(float)
        w = E[ys, xs]
        for th in outline_grid_dirs:
            for ang in (th, th + math.pi / 2):
                u = np.array([math.cos(ang), math.sin(ang)])
                n = np.array([-u[1], u[0]])
                r = P @ n
                r0 = r.min()
                idx = np.round((r - r0) * 2).astype(int)            # 0.5 px 一格
                cnt = np.bincount(idx)
                prof = np.bincount(idx, weights=w) / np.maximum(cnt, 1)
                prof[cnt < 4 * ppm] = 0
                prof = np.convolve(prof, np.ones(3) / 3, mode="same")
                for i in range(2, len(prof) - 2):
                    if prof[i] > 0.25 and prof[i] == prof[max(0, i - int(ppm)):i + int(ppm) + 1].max():
                        rr = r0 + i / 2.0
                        cands.append((n * rr, u, float(cnt[i]) / 2))
    # 合併 (方向 < 3 度、距離 < 1.5 mm)
    merged = []
    for p0, u, L in sorted(cands, key=lambda c: -c[2]):
        n = np.array([-u[1], u[0]])
        rho = float(p0 @ n)
        dup = False
        for m in merged:
            cs = float(m["n"] @ n)
            if abs(cs) > math.cos(math.radians(3)) and abs(m["rho"] - rho * np.sign(cs)) < 1.5 * ppm:
                dup = True
                break
        if not dup:
            merged.append({"u": u, "n": n, "rho": rho, "p0": p0, "L": L})
        if len(merged) >= 60:
            break
    return merged


def _refine(c, E, M, ppm):
    """用線附近 ±1.2 mm 的證據像素 (加權) 重擬直線。"""
    ys, xs = np.nonzero(M & (E > 0.3))
    if len(xs) < 10:
        return c
    P = np.stack([xs, ys], 1).astype(float)
    for _ in range(2):
        d = P @ c["n"] - c["rho"]
        sel = np.abs(d) < 1.2 * ppm
        if sel.sum() < 3 * ppm:
            return c
        w = E[ys[sel], xs[sel]]
        Q = P[sel]
        m = (Q * w[:, None]).sum(0) / w.sum()
        C = ((Q - m) * w[:, None]).T @ (Q - m)
        _, V = np.linalg.eigh(C)
        u = V[:, 1]
        if u @ c["u"] < 0:
            u = -u
        if abs(u @ c["u"]) < math.cos(math.radians(4)):
            return c
        n = np.array([-u[1], u[0]])
        c = dict(c, u=u, n=n, rho=float(m @ n), p0=m)
    return c


def _runs(flag):
    """布林陣列 -> [(start, end)] (end 不含)。"""
    f = np.r_[False, flag, False].astype(int)
    d = np.diff(f)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def _close_gaps(flag, n):
    out = flag.copy()
    rs = _runs(flag)
    for (a0, a1), (b0, b1) in zip(rs, rs[1:]):
        if b0 - a1 <= n:
            out[a1:b0] = True
    return out


def _eval_line(c, E, lab, M, p):
    ppm = p.ppm
    u, n = c["u"], c["n"]
    Hh, Ww = M.shape
    base = n * c["rho"]
    corners_ = np.array([[0, 0], [Ww, 0], [0, Hh], [Ww, Hh]], float)
    s_all = corners_ @ u
    ds = 0.25 * ppm
    s = np.arange(s_all.min(), s_all.max(), ds)
    P = base[None] + s[:, None] * u[None]
    Mf = M.astype(np.float32)
    d = p.side_d * ppm
    both = (_sample(Mf, P + d * n, 0) > 0.5) & (_sample(Mf, P - d * n, 0) > 0.5) & (_sample(Mf, P, 0) > 0.5)
    offs = np.arange(-0.75, 0.76, 0.25) * ppm
    ev = np.max(np.stack([_sample(E, P + o * n) for o in offs], 0), 0)
    side = []
    for sg in (1, -1):
        acc = 0
        for k in (1.5, 2.5, 3.5):
            acc = acc + _sample(lab, P + sg * k * ppm * n)
        side.append(acc / 3)
    dE = np.linalg.norm(side[0] - side[1], axis=1)
    ev2 = np.maximum(ev, np.clip((dE - p.de_thr * 0.5) / p.de_thr, 0, 1))
    both = _close_gaps(both, int(1.0 * ppm / ds))
    out = []
    for r0, r1 in _runs(both):
        if (r1 - r0) * ds < p.min_len * ppm:
            continue
        fl = ev2[r0:r1] > p.ev_thr
        fl = _close_gaps(fl, int(p.gap_close * ppm / ds))
        for a, b in _runs(fl):
            L = (b - a) * ds / ppm
            if L < p.min_len:
                continue
            seg = ev2[r0 + a:r0 + b]
            out.append({"s0": s[r0 + a], "s1": s[r0 + b - 1], "r0": s[r0], "r1": s[r1 - 1], "len": L,
                        "score": float(np.mean(seg)),
                        "frac": float(np.mean(seg > p.ev_thr)), "dE": float(np.median(dE[r0 + a:r0 + b])),
                        "anc0": (a * ds / ppm) <= p.anchor_tol, "anc1": ((r1 - r0 - b) * ds / ppm) <= p.anchor_tol,
                        "u": u, "base": base})
    return out


def _pt_seg_dist(q, a, b):
    ab = b - a
    t = np.clip(((q - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return float(np.linalg.norm(q - (a + t * ab)))


def _find_seams(E, lab, M, grid, outline, p, min_face):
    ppm = p.ppm
    dirs = _dominant_dirs(outline, grid)
    cands = [_refine(c, E, M, ppm) for c in _candidate_lines(E, M, dirs, ppm)]
    if dirs:
        # 接縫是兩個方塊的共同邊 -> 一定和方塊外緣平行或垂直 (斜的字母筆畫、星星直接排除)
        cands = [c for c in cands if _angle_ok(c["u"], dirs, p.dir_tol)]
    segs = []
    for c in cands:
        for sg in _eval_line(c, E, lab, M, p):
            if sg["frac"] >= p.min_frac:
                a = sg["base"] + sg["s0"] * sg["u"]
                b = sg["base"] + sg["s1"] * sg["u"]
                sg["a"], sg["b"] = a, b
                segs.append(sg)
    # 接縫兩側各至少要有一整個方塊面 (>= min_face) 才碰到外緣:頂面上的條紋、靠邊的字排除
    segs = [t for t in (_trim_by_room(s, M, ppm, min_face, p) for s in segs) if t is not None]
    # 去重:平行且太近 (< min_face) 又重疊的只留最好的
    segs.sort(key=lambda s: -(s["score"] * s["len"]))
    kept = []
    for s in segs:
        dup = False
        for k in kept:
            if abs(s["u"] @ k["u"]) > math.cos(math.radians(5)):
                mid = (s["a"] + s["b"]) / 2
                off = abs((mid - k["a"]) @ np.array([-k["u"][1], k["u"][0]]))
                ta = sorted([(s["a"] - k["a"]) @ k["u"], (s["b"] - k["a"]) @ k["u"]])
                tk = (k["b"] - k["a"]) @ k["u"]
                overlap = min(ta[1], tk) - max(ta[0], 0)
                if off < min_face * ppm and overlap > 0.3 * min(ta[1] - ta[0], tk):
                    dup = True
                    break
        if not dup:
            kept.append(s)
    kept = [_recenter(s, E, ppm) for s in kept]
    # 第一層:證據從平台外緣一路連到外緣 (整段兩側都是頂面的範圍)
    # 第二層:一端 (或兩端) 接在第一層接縫上的 T 字 / 十字 (只往下接一層,圖案筆畫互相接不算)
    acc = [s for s in kept if s["anc0"] and s["anc1"]]
    tier1 = list(acc)
    for s in kept:
        if s["anc0"] and s["anc1"]:
            continue
        ok = []
        for end, anc in ((s["a"], s["anc0"]), (s["b"], s["anc1"])):
            ok.append(anc or any(_pt_seg_dist(end, t["a"], t["b"]) <= p.anchor_tol * ppm and
                                 abs(s["u"] @ t["u"]) < math.cos(math.radians(60)) for t in tier1))
        if all(ok):
            acc.append(s)
    out = []
    Mf = M.astype(np.float32)
    for s in acc:
        # 接到外緣的那一端:延伸到頂面真正的邊 (之後由規劃決定要內縮多少)
        for key, anc, r_end, sgn in (("a", "anc0", "r0", -1), ("b", "anc1", "r1", 1)):
            if not s[anc] or s.get("trim0" if key == "a" else "trim1"):
                continue
            q = s["base"] + s[r_end] * s["u"]
            ks = np.arange(0, 4.0 * ppm + 1e-6, 0.25 * ppm)
            pts = q[None] + sgn * ks[:, None] * s["u"][None]
            inside = _sample(Mf, pts, 0) > 0.5
            k = np.nonzero(~inside)[0]
            s[key] = pts[k[0] - 1] if len(k) and k[0] > 0 else pts[-1] if not len(k) else q
        pa, pb = grid.to_paper([s["a"], s["b"]])
        out.append({"p0": pa.tolist(), "p1": pb.tolist(), "length_mm": float(np.linalg.norm(pb - pa)),
                    "score": round(s["score"], 3), "color_diff": round(s["dE"], 1),
                    "ends": ["edge" if s["anc0"] else "junction", "edge" if s["anc1"] else "junction"]})
    return out


def _recenter(s, E, ppm, reach=3.0, step=0.25):
    """把線往側向移到證據最強的位置 (評分用的是帶狀窗,偏 2 mm 的平行候選也可能勝出)。
    兩半各自找,所以也能修一點角度。"""
    u = s["u"]
    n = np.array([-u[1], u[0]])
    L = float(np.linalg.norm(s["b"] - s["a"]))
    if L < 2 * ppm:
        return s
    ds = np.arange(-reach, reach + 1e-9, step) * ppm
    best = []
    for f0, f1 in ((0.08, 0.5), (0.5, 0.92)):
        ts = np.linspace(f0, f1, 12) * L
        Q = s["a"][None] + ts[:, None] * u[None]
        pts = Q[None] + ds[:, None, None] * n[None, None]
        prof = _sample(E, pts).mean(1)
        prof = np.convolve(prof, np.ones(3) / 3, mode="same")
        k = int(np.argmax(prof))
        if prof[k] < 0.3:
            return s
        # 次像素:拋物線
        if 0 < k < len(prof) - 1:
            den = prof[k - 1] - 2 * prof[k] + prof[k + 1]
            dk = 0.5 * (prof[k - 1] - prof[k + 1]) / den if abs(den) > 1e-9 else 0.0
        else:
            dk = 0.0
        best.append((ts.mean(), ds[k] + float(np.clip(dk, -1, 1)) * step * ppm))
    (t0, d0), (t1, d1) = best
    a = s["a"] + n * (d0 + (d1 - d0) * (0 - t0) / (t1 - t0))
    b = s["a"] + L * u + n * (d0 + (d1 - d0) * (L - t0) / (t1 - t0))
    nu = (b - a) / np.linalg.norm(b - a)
    if abs(nu @ u) < math.cos(math.radians(3)):
        return s
    out = dict(s, a=a, b=b, u=nu)
    t_a = float((s["a"] - s["base"]) @ u)          # 原本 a 在參數線上的位置:延伸端點用 base + r * u
    out["base"] = a - t_a * nu
    return out


def _trim_by_room(s, M, ppm, min_face, p, reach=40.0):
    """只保留「每一點兩側都至少有 0.85 x min_face 的頂面」的最長一段 (去掉延伸到側面 / 陰影細條的部分)。"""
    n = np.array([-s["u"][1], s["u"][0]])
    L = float(np.linalg.norm(s["b"] - s["a"]))
    if L < 1e-6:
        return None
    ts = np.arange(0, L + 1e-6, 0.5 * ppm)
    Q = s["a"][None] + ts[:, None] * s["u"][None]
    ks = np.arange(0.5, reach, 0.5) * ppm
    Mf = M.astype(np.float32)
    room = np.full(len(ts), np.inf)
    for sg in (1, -1):
        pts = Q[:, None] + sg * ks[None, :, None] * n[None, None]
        inside = _sample(Mf, pts, 0) > 0.5
        first_out = np.where((~inside).any(1), np.argmax(~inside, 1), len(ks) - 1)
        room = np.minimum(room, ks[first_out] / ppm)
    ok = room >= 0.85 * min_face
    best = None
    for a, b in _runs(ok):
        if best is None or b - a > best[1] - best[0]:
            best = (a, b)
    if best is None or (best[1] - best[0]) * 0.5 < p.min_len:
        return None
    a, b = best
    out = dict(s)
    if a > 0:
        out["anc0"] = out["trim0"] = True       # 修掉的那端 = 一個面在那裡結束
    if b < len(ts):
        out["anc1"] = out["trim1"] = True
    out["a"] = s["a"] + ts[a] * s["u"]
    out["b"] = s["a"] + ts[b - 1] * s["u"]
    out["len"] = float(ts[b - 1] - ts[a]) / ppm
    return out


def _side_room(s, M, ppm, reach=40.0):
    """沿接縫取 7 點,往兩側法向走到離開頂面的距離 (mm),回傳中位數的兩側最小值。"""
    n = np.array([-s["u"][1], s["u"][0]])
    ks = np.arange(0.5, reach, 0.5) * ppm
    Mf = M.astype(np.float32)
    vals = []
    for f in np.linspace(0.15, 0.85, 7):
        q = s["a"] + f * (s["b"] - s["a"])
        d = []
        for sg in (1, -1):
            inside = _sample(Mf, q[None] + sg * ks[:, None] * n[None], 0) > 0.5
            out = np.nonzero(~inside)[0]
            d.append((ks[out[0]] if len(out) else ks[-1]) / ppm)
        vals.append(min(d))
    return float(np.median(vals))


def _dominant_dirs(outline, grid, min_len=8.0):
    """平台外緣長邊的主方向 (mod 90 度,弧度)。"""
    acc = []
    for poly in outline:
        g = np.asarray(poly)
        for a, b in zip(g, np.roll(g, -1, 0)):
            L = float(np.linalg.norm(b - a))
            if L >= min_len:
                acc.append((math.atan2(b[1] - a[1], b[0] - a[0]) % (math.pi / 2), L))
    if not acc:
        return []
    bins = np.zeros(90)
    for th, L in acc:
        k = int(round(math.degrees(th))) % 90
        for dk in (-2, -1, 0, 1, 2):
            bins[(k + dk) % 90] += L * (1.0 - abs(dk) / 3)
    out = []
    for k in np.argsort(-bins):
        if bins[k] < 0.25 * bins.max():
            break
        th = math.radians(k)
        if all(min(abs(th - d) % (math.pi / 2), math.pi / 2 - abs(th - d) % (math.pi / 2)) > math.radians(6) for d in out):
            # 用該方向附近的邊長加權平均,讓角度更準
            near = [(t, L) for t, L in acc if min(abs(t - th), math.pi / 2 - abs(t - th)) < math.radians(4)]
            if near:
                ang = np.array([t for t, _ in near])
                ang = np.where(ang - th > math.pi / 4, ang - math.pi / 2, np.where(th - ang > math.pi / 4, ang + math.pi / 2, ang))
                th = float(np.average(ang, weights=[L for _, L in near])) % (math.pi / 2)
            out.append(th)
        if len(out) >= 4:
            break
    return out


def _angle_ok(u, dirs, tol_deg):
    th = math.atan2(u[1], u[0]) % (math.pi / 2)
    return any(min(abs(th - d), math.pi / 2 - abs(th - d)) <= math.radians(tol_deg) for d in dirs)


def _local_height(Ho, M, grid, s, h):
    a, b = grid.to_grid([s["p0"], s["p1"]])
    u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    n = np.array([-u[1], u[0]])
    ppm = grid.ppm
    vals = []
    for t in np.linspace(0.1, 0.9, 9):
        q = a + t * (b - a)
        for sg in (1, -1):
            for k in (2.5, 4.0, 5.5):
                pt = q + sg * k * ppm * n
                i, j = int(round(pt[1])), int(round(pt[0]))
                if 0 <= i < M.shape[0] and 0 <= j < M.shape[1] and M[i, j] and np.isfinite(Ho[i, j]):
                    vals.append(Ho[i, j])
    return float(np.median(vals)) if vals else float(h)


# ============================================================== 5 高低差邊
def _steps(groups, p):
    out = []
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            if abs(a["level"] - b["level"]) <= p.level_tol:
                continue
            lo, hi = (a, b) if a["level"] < b["level"] else (b, a)
            P = np.concatenate([_densify(np.asarray(o)) for o in lo["outline"]]) if lo["outline"] else np.zeros((0, 2))
            Q = np.concatenate([_densify(np.asarray(o)) for o in hi["outline"]]) if hi["outline"] else np.zeros((0, 2))
            if not len(P) or not len(Q):
                continue
            d = np.min(np.linalg.norm(P[:, None] - Q[None], axis=2), 1)
            near = P[d < p.step_touch]
            if len(near) < 2:
                continue
            m = near.mean(0)
            _, V = np.linalg.eigh((near - m).T @ (near - m))
            u = V[:, 1]
            t = (near - m) @ u
            if t.max() - t.min() < p.min_len:
                continue
            out.append({"low_group": lo["id"], "high_group": hi["id"], "p0": (m + t.min() * u).tolist(),
                        "p1": (m + t.max() * u).tolist(), "h_low": lo["level"], "h_high": hi["level"],
                        "length_mm": float(t.max() - t.min())})
    return out


def _densify(poly, step=1.0):
    pts = []
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        n = max(1, int(np.linalg.norm(b - a) / step))
        pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.concatenate(pts) if pts else np.zeros((0, 2))


# ============================================================== 疊圖
PALETTE = [(255, 170, 60), (90, 220, 120), (60, 160, 255), (230, 110, 230), (80, 230, 230), (200, 200, 90)]


def overlay(color, res, show_steps=True):
    img = color.copy()
    pf = res["pf"]
    for g in res["groups"]:
        col = PALETTE[g["id"] % len(PALETTE)]
        for poly in g["outline"]:
            px = pf.paper_to_pix(poly, g["level"])
            cv2.polylines(img, [np.int32(np.round(px))], True, col, 1, cv2.LINE_AA)
        if g["outline"]:
            c = pf.paper_to_pix([np.mean(g["outline"][0], 0)], g["level"])[0]
            cv2.putText(img, f"{g['level']:.1f}mm", (int(c[0]) - 30, int(c[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(img, f"{g['level']:.1f}mm", (int(c[0]) - 30, int(c[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        col, 1, cv2.LINE_AA)
    for s in res["seams"]:
        px = pf.paper_to_pix([s["p0"], s["p1"]], s["h"])
        a, b = tuple(np.int32(np.round(px[0]))), tuple(np.int32(np.round(px[1])))
        cv2.line(img, a, b, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.line(img, a, b, (40, 120, 255), 2, cv2.LINE_AA)
        for q in (a, b):
            cv2.circle(img, q, 3, (255, 255, 255), -1, cv2.LINE_AA)
        m = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        cv2.putText(img, str(s["id"] + 1), (m[0] + 4, m[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, str(s["id"] + 1), (m[0] + 4, m[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if show_steps:
        for s in res["steps"]:
            px = pf.paper_to_pix([s["p0"], s["p1"]], s["h_low"])
            cv2.line(img, tuple(np.int32(px[0])), tuple(np.int32(px[1])), (180, 180, 180), 1, cv2.LINE_4)
    return img


def summary(res):
    """可 JSON 的結果 (去掉影像)。"""
    gs = [{k: v for k, v in g.items() if not k.startswith("_")} for g in res["groups"]]
    return {"paper": res["paper"], "height_stats": res["height_stats"], "groups": gs, "seams": res["seams"],
            "steps": res["steps"]}
