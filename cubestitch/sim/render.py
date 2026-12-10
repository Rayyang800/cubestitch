# -*- coding: utf-8 -*-
"""
不需要 GPU 的模擬相機:對每個像素做光線追蹤 (紙面 + 方塊),輸出彩色 + 對齊深度,
外觀仿 RealSense D435i 在 home 的畫面 (相機姿態取自實機快照)。

  img, depth_mm = render(scene)                       # home 姿態
  img, depth_mm = render(scene, cam_offset=[dx,dy,dz]) # 相機平移 (紙面 mm,dz>0 = 往下靠近紙)

木頭方塊的邊有小圓角 (縫在影像上是一條暗線、深度上是小凹陷),深度加 RealSense 等級的雜訊。
"""
import json
import math
import os

import cv2
import numpy as np

from ..vision.paper import DEFAULT_LAYOUT, marker_image
from . import scene as S

HERE = os.path.dirname(os.path.abspath(__file__))
CAM_FILE = os.path.join(os.path.dirname(HERE), "assets", "home_camera.json")
TEX_PPM = 6.0                       # 紙面貼圖解析度 (px/mm)
BEVEL = 1.0                         # 方塊邊緣圓角半徑 (mm)
DEPTH_BLUR_PX = 5.0                 # 深度邊緣模糊 (像素,仿實機)


def far_bias(dist_mm):
    """遠距離把「高出紙面的東西」量矮的固定偏差 (mm)。依 Delta_Arm 實測 (PROJECT_SPEC #20、depth_closeup):
    5 mm 板在 ~520 mm 量成 3.2 (少 1.8)、在 ~370 mm 量成 4.89 (少 0.1)。重拍很穩 (±0.05~0.08),是偏差不是雜訊。
    這裡假設偏差隨距離線性增加、高於 5 mm 的東西少一樣多 (實機只量過 5 mm 板,這是推測)。"""
    return 1.8 * float(np.clip((dist_mm - 365.0) / 155.0, 0.0, 1.6))


def load_camera(path=CAM_FILE):
    with open(path, encoding="utf-8") as f:
        c = json.load(f)
    K = c["K"]
    return {"K": K, "R": np.array(c["R_cam_from_paper"], float), "t": np.array(c["t_cam_from_paper_mm"], float),
            "true": c.get("true_paper_to_robot")}


_PAPER_CACHE = {}


def paper_texture(layout=DEFAULT_LAYOUT, ppm=TEX_PPM):
    key = (layout, ppm)
    if key in _PAPER_CACHE:
        return _PAPER_CACHE[key].copy()
    with open(layout, encoding="utf-8") as f:
        lay = json.load(f)
    W, H = lay["paper_mm"]
    tex = np.full((int(H * ppm), int(W * ppm), 3), 236, np.uint8)
    tex[...] = lay.get("board_bgr", (232, 236, 238))
    if lay.get("stains"):                                       # 舊工作台:板面上有洗不掉的筆跡、污點
        rng = np.random.default_rng(3)
        for _ in range(int(lay["stains"])):
            c = (int(rng.uniform(0, W * ppm)), int(rng.uniform(0, H * ppm)))
            col = [int(v) for v in rng.choice([[60, 60, 60], [150, 110, 80], [120, 150, 110], [70, 70, 170]])]
            r = int(rng.uniform(0.6, 3.0) * ppm)
            cv2.circle(tex, c, r, col, -1 if rng.random() < 0.6 else max(1, r // 3), cv2.LINE_AA)
    pad = float(lay.get("pad_mm", 0.0))
    for t in lay["tags"]:                                       # tag 印在白紙上再貼到板子上
        if pad <= 0:
            break
        cs = np.float32(t["corners_mm"])
        x0, y0 = cs.min(0) - pad
        x1, y1 = cs.max(0) + pad
        cv2.rectangle(tex, (int(x0 * ppm), int(y0 * ppm)), (int(x1 * ppm), int(y1 * ppm)), (236, 240, 242), -1)
    for t in lay["tags"]:
        n = 8 if lay["family"] == "36h11" else 7                # 36h11:6x6 + 黑框 = 8 格
        S_ = 400
        m = cv2.resize(marker_image(lay["family"], t["id"], 200), (S_, S_), interpolation=cv2.INTER_NEAREST)
        src = np.float32([[0, 0], [S_, 0], [S_, S_], [0, S_]])
        dst = np.float32(t["corners_mm"]) * ppm
        Hm = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(m, Hm, (tex.shape[1], tex.shape[0]), flags=cv2.INTER_LINEAR, borderValue=255)
        mask = cv2.warpPerspective(np.full((S_, S_), 255, np.uint8), Hm, (tex.shape[1], tex.shape[0]))
        sel = mask > 128
        tex[sel] = np.repeat(warped[sel][:, None], 3, 1)
        del n
    _PAPER_CACHE[key] = tex
    return tex.copy()


def face_texture(c, ppm=TEX_PPM, seed=0):
    """方塊頂面貼圖 (邊長 size mm)。"""
    n = int(round(c["size"] * ppm))
    base = np.array(c["color"], float)
    rng = np.random.default_rng(seed)
    img = np.empty((n, n, 3), np.float32)
    img[:] = base
    yy, xx = np.mgrid[0:n, 0:n] / ppm
    # 木紋 / 漆面的細微明暗
    img *= (1.0 + 0.05 * np.sin(xx * 0.9 + 3 * np.sin(yy * 0.13)) + rng.normal(0, 0.02, (n, n)))[..., None]
    pat = c.get("pattern", "plain")
    ink = tuple(int(v) for v in (40, 210, 240)) if np.mean(base) < 140 else (60, 40, 180)
    if pat == "star":
        r1, r2, cx = 0.33 * n, 0.14 * n, n / 2
        pts = [(cx + (r1 if k % 2 == 0 else r2) * math.sin(k * math.pi / 5),
                cx - (r1 if k % 2 == 0 else r2) * math.cos(k * math.pi / 5)) for k in range(10)]
        cv2.fillPoly(img, [np.int32(pts)], ink)
    elif pat.startswith("letter:"):
        txt = pat.split(":", 1)[1]
        fs = n / 34.0
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, fs, max(2, int(n / 25)))
        cv2.putText(img, txt, (int((n - tw) / 2), int((n + th) / 2)), cv2.FONT_HERSHEY_DUPLEX, fs, ink,
                    max(2, int(n / 25)), cv2.LINE_AA)
    elif pat == "stripes":
        for k in range(1, 4):
            y = int(k * n / 4)
            cv2.line(img, (int(0.15 * n), y), (int(0.85 * n), y), ink, max(2, int(n / 30)))
    elif pat == "dots":
        for i in (0.25, 0.5, 0.75):
            for j in (0.25, 0.75):
                cv2.circle(img, (int(i * n), int(j * n)), max(2, int(n / 18)), ink, -1)
    elif pat == "grain":
        for k in range(12):
            y = rng.uniform(0, n)
            cv2.line(img, (0, int(y)), (n, int(y + rng.uniform(-8, 8))), tuple(base * 0.85), 1)
    return np.clip(img, 0, 255)


def _ink_canvases(scene, box, ppm):
    """把每條筆跡畫進「高度 -> 正射畫布」(紙面 mm)。"""
    x0, y0, x1, y1 = box
    out = {}
    for st in scene.get("ink", []):
        h = round(float(st.get("h", 0.0)) * 2) / 2
        cv = out.get(h)
        if cv is None:
            cv = out[h] = (np.zeros((int((y1 - y0) * ppm), int((x1 - x0) * ppm)), np.uint8),
                           np.zeros((int((y1 - y0) * ppm), int((x1 - x0) * ppm), 3), np.uint8))
        pts = (np.asarray(st["pts"], float) - [x0, y0]) * ppm
        col = st.get("color", [140, 40, 30])
        w = max(1, int(round(st.get("width", 1.8) * ppm)))
        cv2.polylines(cv[0], [np.int32(np.round(pts * 16))], False, 255, w, cv2.LINE_AA, shift=4)
        cv2.polylines(cv[1], [np.int32(np.round(pts * 16))], False, tuple(int(v) for v in col), w, cv2.LINE_AA, shift=4)
    return out


def render(scene, cam=None, cam_offset=(0.0, 0.0, 0.0), layout=DEFAULT_LAYOUT, noise=True, seed=0, scale=1.0,
           bias=True):
    cam = cam or load_camera()
    K = cam["K"]
    W, H = int(K["width"] * scale), int(K["height"] * scale)
    fx, fy, cx, cy = K["fx"] * scale, K["fy"] * scale, K["ppx"] * scale, K["ppy"] * scale
    R, t = cam["R"], cam["t"]
    C = -R.T @ t + np.asarray(cam_offset, float)                      # 相機中心 (紙面座標,z<0 在紙上方)
    u, v = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    rays_c = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1)   # 相機座標,z = 1
    D = rays_c @ R                                                     # = R^T d (紙面座標)
    # 紙面 / 桌面 z = 0
    tbest = np.where(D[..., 2] > 1e-9, -C[2] / D[..., 2], np.inf)
    hit_cube = np.full((H, W), -1, np.int32)
    hit_face = np.zeros((H, W), np.int8)                               # 0 紙 1 頂 2 側 x 3 側 y
    lx = np.zeros((H, W))
    ly = np.zeros((H, W))
    cubes = scene["cubes"]
    for i, c in enumerate(cubes):
        th = math.radians(c["yaw"])
        ct, st_ = math.cos(th), math.sin(th)
        ox, oy = C[0] - c["x"], C[1] - c["y"]
        o = np.array([ct * ox + st_ * oy, -st_ * ox + ct * oy, C[2]])
        dx = ct * D[..., 0] + st_ * D[..., 1]
        dy = -st_ * D[..., 0] + ct * D[..., 1]
        dz = D[..., 2]
        a = c["size"] / 2
        lo = np.array([-a, -a, -(c["z0"] + c["h"])])
        hi = np.array([a, a, -c["z0"]])
        with np.errstate(divide="ignore", invalid="ignore"):
            tmins, tmaxs = [], []
            for k, dk in enumerate((dx, dy, dz)):
                t1 = (lo[k] - o[k]) / dk
                t2 = (hi[k] - o[k]) / dk
                tmins.append(np.minimum(t1, t2))
                tmaxs.append(np.maximum(t1, t2))
        tm = np.stack(tmins, 0)
        tn = np.nanmax(tm, 0)
        tf = np.nanmin(np.stack(tmaxs, 0), 0)
        hit = (tn < tf) & (tn > 0) & (tn < tbest)
        if not hit.any():
            continue
        which = np.nanargmax(tm, 0)
        tbest = np.where(hit, tn, tbest)
        hit_cube[hit] = i
        hit_face[hit] = np.where(which == 2, 1, np.where(which == 0, 2, 3))[hit]
        lx[hit] = (o[0] + tn * dx)[hit]
        ly[hit] = (o[1] + tn * dy)[hit]
    P = C + D * tbest[..., None]
    img = np.zeros((H, W, 3), np.float32)
    depth = tbest.copy()

    # 紙 + 桌面
    tex = paper_texture(layout).astype(np.float32)
    with open(layout, encoding="utf-8") as f:
        pw, ph = json.load(f)["paper_mm"]
    sel = hit_face == 0
    px, py = P[..., 0] * TEX_PPM, P[..., 1] * TEX_PPM
    on_paper = sel & (P[..., 0] >= 0) & (P[..., 0] < pw) & (P[..., 1] >= 0) & (P[..., 1] < ph)
    img[sel] = (190, 195, 198)
    if on_paper.any():
        mx = px.astype(np.float32)
        my = py.astype(np.float32)
        samp = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img[on_paper] = samp[on_paper]
    ink_box = (-10.0, -10.0, pw + 10.0, ph + 10.0)
    canv = _ink_canvases(scene, ink_box, TEX_PPM)

    def apply_ink(mask, h):
        cvs = [cv for lev, cv in canv.items() if abs(lev - h) < 1.5]
        if not cvs or not mask.any():
            return
        mx = ((P[..., 0] - ink_box[0]) * TEX_PPM).astype(np.float32)
        my = ((P[..., 1] - ink_box[1]) * TEX_PPM).astype(np.float32)
        for m_, col in cvs:
            a = cv2.remap(m_, mx, my, cv2.INTER_LINEAR, borderValue=0).astype(np.float32) / 255.0
            colr = cv2.remap(col, mx, my, cv2.INTER_LINEAR, borderValue=0).astype(np.float32)
            a = np.where(mask, a * 0.92, 0)[..., None]
            img[:] = img * (1 - a) + colr * a

    # 方塊落在紙上的接觸陰影 (讓縫的底部比較暗)
    if cubes:
        occ = np.zeros((H, W), np.float32)
        for c in cubes:
            if c["z0"] > 0.5:
                continue
            fp = S.corners(c)
            d = _dist_to_poly(P[..., :2], fp)
            occ = np.maximum(occ, np.clip(1 - d / 6.0, 0, 1) * 0.35)
        img[sel] *= (1 - occ[sel])[:, None]
    apply_ink(sel, 0.0)

    rng = np.random.default_rng(seed)
    for i, c in enumerate(cubes):
        m_top = (hit_cube == i) & (hit_face == 1)
        m_side = (hit_cube == i) & (hit_face >= 2)
        if m_top.any():
            ft = face_texture(c, seed=seed + i)
            n = ft.shape[0]
            a = c["size"] / 2
            mx = ((lx + a) * n / c["size"]).astype(np.float32)
            my = ((ly + a) * n / c["size"]).astype(np.float32)
            samp = cv2.remap(ft, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            e = a - np.maximum(np.abs(lx), np.abs(ly))                 # 離頂面邊緣的距離
            bev = np.clip(1 - e / BEVEL, 0, 1)
            shade = 1.0 - 0.55 * bev ** 1.5
            img[m_top] = samp[m_top] * shade[m_top][:, None]
            drop = BEVEL - np.sqrt(np.clip(BEVEL ** 2 - (BEVEL * bev) ** 2, 0, None))
            depth[m_top] = depth[m_top] + drop[m_top]
            apply_ink(m_top, S.top(c))
        if m_side.any():
            base = np.array(c["color"], np.float32)
            f = np.where(hit_face == 2, 0.62, 0.78)
            zfrac = np.clip((-P[..., 2] - c["z0"]) / max(c["h"], 1e-6), 0, 1)   # 越靠底越暗 (縫裡的陰影)
            img[m_side] = base * (f[m_side] * (0.55 + 0.45 * zfrac[m_side]))[:, None]

    if noise and bias:
        hgt = np.clip(-P[..., 2], 0, None)
        raised = np.isfinite(depth) & (hgt > 0.3)
        depth = np.where(raised, depth + far_bias(-C[2]) * np.minimum(1.0, hgt / 5.0), depth)
    img = np.clip(img, 0, 255)
    if noise:
        img = cv2.GaussianBlur(img, (0, 0), 0.7)
        img = img + rng.normal(0, 2.0, img.shape)
        # RealSense 深度:雜訊、邊緣飛點、0.1 mm 量化
        # 實機 (848x480 對齊到 1280x720) 邊緣會糊成 ~10 mm 的斜坡:先模糊再加雜訊
        d0 = np.where(np.isfinite(depth), depth, np.nanmax(depth[np.isfinite(depth)]))
        depth = cv2.GaussianBlur(d0.astype(np.float32), (0, 0), DEPTH_BLUR_PX * scale)
        dn = depth + rng.normal(0, 0.35, depth.shape)
        gx = cv2.Sobel(np.nan_to_num(depth, posinf=0).astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(np.nan_to_num(depth, posinf=0).astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        edge = np.hypot(gx, gy) > 25
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        drop = edge & (rng.random(depth.shape) < 0.45)
        dn[drop] = np.nan
        depth = np.round(dn * 10) / 10
    depth[~np.isfinite(depth)] = np.nan
    img = np.clip(img, 0, 255).astype(np.uint8)
    Kd = {"fx": fx, "fy": fy, "ppx": cx, "ppy": cy, "width": W, "height": H}
    return img, depth.astype(np.float32), Kd


def _dist_to_poly(Q, poly):
    """點到凸多邊形外部的距離 (內部 = 0)。Q: (...,2)。"""
    d = np.full(Q.shape[:-1], np.inf)
    inside = np.ones(Q.shape[:-1], bool)
    n = len(poly)
    cen = poly.mean(0)
    for k in range(n):
        a, b = poly[k], poly[(k + 1) % n]
        ab = b - a
        tt = np.clip(((Q - a) @ ab) / (ab @ ab), 0, 1)
        proj = a + tt[..., None] * ab
        d = np.minimum(d, np.linalg.norm(Q - proj, axis=-1))
        nrm = np.array([ab[1], -ab[0]])
        if nrm @ (cen - a) > 0:
            nrm = -nrm
        inside &= ((Q - a) @ nrm) <= 0
    return np.where(inside, 0.0, d)
