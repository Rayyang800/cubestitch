# -*- coding: utf-8 -*-
"""
叉叉校正 (取代護貝紙 + 十字):手臂在紙上畫 3x3 個 X,拍照找記號,擬合 紙面 -> 手臂 的仿射換算。

- 任何顏色的白板筆都行 (前後照片的 Lab 色差)
- 「背高度」:記憶裡有紙面接觸高度 z_touch 就直接用,不必每次人工找高度;沒有才在第一點讓使用者用按鈕降到剛好碰到
- 紙上有方塊也可以:先量高度圖,方塊上方的格點自動略過
- 兩階段:先畫中心一點 -> 拍照修正粗略換算 -> 再畫其餘點 (粗略換算差幾 mm 也不會畫到 tag 上)
"""
import math

import numpy as np

from . import config
from .motion import lift_home, touch, _with_z
from .vision.height import height_map
from .vision.marks import find_marks, fit_affine, loo
from .vision.paper import PaperFrame
from .planner import Mapping

ARM_MM = 5.0            # 叉叉每一臂長 (中心到端點)


def _shape_dirs(shape):
    if shape == "plus":
        return [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    r = math.sqrt(0.5)
    return [np.array([r, r]), np.array([r, -r])]


def _draw_mark(ctx, center, z_draw, z_up, z_hop, shape):
    """z_up:到記號上方的高度 (高過所有方塊);z_hop:同一記號兩筆之間只抬一點。"""
    s, arm = ctx.settings, ctx.arm
    rot = list(s["home"][3:6])
    p = arm.pose()
    if p[2] < z_up - 0.5:
        arm.move(p[:2] + [z_up] + p[3:], speed=s["speed_travel"], linear=True, poll=ctx.stopped)
    dirs = _shape_dirs(shape)
    a0 = center[:2] - dirs[0] * ARM_MM
    arm.move(list(a0) + [z_up] + rot, speed=s["speed_travel"], linear=False, poll=ctx.stopped)
    for d in dirs:                          # 手臂座標的方向
        a = center[:2] - d * ARM_MM
        b = center[:2] + d * ARM_MM
        arm.move(list(a) + [z_hop] + rot, speed=s["speed_travel"], linear=True, poll=ctx.stopped)
        arm.move(list(a) + [z_draw] + rot, speed=s["speed_draw"], linear=True, poll=ctx.stopped)
        arm.move(list(b) + [z_draw] + rot, speed=s["speed_draw"], linear=True, poll=ctx.stopped)
        arm.move(list(b) + [z_hop] + rot, speed=s["speed_travel"], linear=True, poll=ctx.stopped)
    arm.move(list(b) + [z_up] + rot, speed=s["speed_travel"], linear=True, poll=ctx.stopped)


def _grid(box, n):
    nx, ny = n
    x0, y0, x1, y1 = box
    return [np.array([x0 + (x1 - x0) * i / (nx - 1), y0 + (y1 - y0) * j / (ny - 1)]) for j in range(ny) for i in range(nx)]


def run(ctx):
    s = ctx.settings
    mem = config.memory()
    cal = mem.get("calibration") or config.default_calibration()
    mp = Mapping(cal)
    shape = s.get("calib_shape", "x")
    press = float(s.get("calib_press_mm", 0.3))

    ctx.stage("photo")
    lift_home(ctx)
    before = ctx.grab("calib_before")
    pf = PaperFrame(K=before.K)
    if not pf.detect(before.color):
        raise RuntimeError(pf.describe())
    ctx.log("校正紙:" + pf.describe())
    if hasattr(ctx, "app"):
        ctx.app.set_paper_view(pf, before.color.shape)
    H, _ = height_map(before.depth_mm, pf.K, pf)
    box = pf.drawable_box(margin=18.0)
    pts = _grid(box, s.get("calib_grid", [3, 3]))
    # 略過方塊上方
    keep = []
    for p in pts:
        uv = pf.paper_to_pix([p])[0]
        u, v = int(round(uv[0])), int(round(uv[1]))
        r = 12
        win = H[max(0, v - r):v + r, max(0, u - r):u + r]
        hmax = float(np.nanmax(win)) if win.size and np.isfinite(win).any() else 0.0
        if hmax > 3.0:
            ctx.log(f"格點 ({p[0]:.0f}, {p[1]:.0f}) 上面有東西 (高 {hmax:.0f} mm),略過", "warn")
        else:
            keep.append(p)
    if len(keep) < 4:
        raise RuntimeError("可以畫記號的格點不到 4 個:請把紙中間的方塊移開再校正")
    center = min(keep, key=lambda p: np.linalg.norm(p - np.mean(pts, 0)))
    order = [center] + [p for p in keep if p is not center]

    # ---- 高度 ----
    ctx.stage("touch")
    with np.errstate(all="ignore"):
        h_obj = float(np.nanmax(H)) if np.isfinite(H).any() else 0.0
    h_obj = max(0.0, min(h_obj, 200.0))
    z_up = mp.z_touch + h_obj + 15.0              # 記號之間空中移動要高過紙上的方塊
    z_hop = mp.z_touch + 8.0                      # 同一個記號兩筆之間
    reuse = s.get("calib_reuse_height", True) and mem.get("calibration") and mem["calibration"].get("z_touch")
    rot = list(s["home"][3:6])
    c_robot = mp.to_robot(center)
    if reuse or ctx.settings["touch"] == "auto":
        z_touch = mp.z_touch
        ctx.log(f"沿用記憶的紙面接觸高度 z = {z_touch:.2f} mm (背高度)")
    else:
        ctx.arm.move(list(c_robot) + [z_up] + rot, speed=s["speed_travel"], linear=False, poll=ctx.stopped)
        dz = touch(ctx, list(c_robot) + [mp.z_touch] + rot, "校正:把筆降到剛好碰到紙", allow_skip=False)
        z_touch = mp.z_touch + dz
        ctx.log(f"紙面接觸高度 z = {z_touch:.2f} mm (修正 {dz:+.2f})")
    z_draw = z_touch - press
    ctx.arm.limits.z_min = min(ctx.arm.limits.z_min or 1e9, z_draw - 1.0)

    # ---- 第一點 -> 修正粗略換算 ----
    ctx.stage("draw")
    targets = []                     # 手臂座標
    t0 = c_robot.copy()
    _draw_mark(ctx, t0, z_draw, z_up, z_hop, shape)
    targets.append(t0)
    lift_home(ctx)
    mid = ctx.grab("calib_first")
    dirs_p = [np.linalg.solve(mp.A, d) for d in _shape_dirs(shape)]
    dirs_p = [d / np.linalg.norm(d) for d in dirs_p]
    f = find_marks(before.color, mid.color, [center], K=before.K, dirs=dirs_p, radius=20.0)[0]
    if not f.get("ok"):
        raise RuntimeError(f"找不到第一個記號 ({f.get('reason', '')}):筆有碰到紙嗎?")
    shift = np.asarray(f["paper_mm"]) - center
    ctx.log(f"第一點偏差 {np.linalg.norm(shift):.2f} mm,修正換算後畫其餘 {len(order) - 1} 點")
    mp.t = mp.t - mp.A @ shift          # 讓 found 對到 t0
    for k, p in enumerate(order[1:]):
        ctx.progress(k + 1, len(order), f"記號 {k + 2}/{len(order)}")
        tr = mp.to_robot(p)
        _draw_mark(ctx, tr, z_draw, z_up, z_hop, shape)
        targets.append(tr)

    # ---- 拍照、擬合 ----
    ctx.stage("measure")
    lift_home(ctx)
    after = ctx.grab("calib_after")
    pred = [mp.to_paper(t) for t in targets]
    found = find_marks(before.color, after.color, pred, K=before.K, dirs=dirs_p, radius=12.0)
    P, C, bad = [], [], []
    for q, t, fm in zip(pred, targets, found):
        if fm.get("ok"):
            P.append(fm["paper_mm"])
            C.append(t)
        else:
            bad.append(q.tolist())
    if len(P) < 4:
        raise RuntimeError(f"只找到 {len(P)} 個記號,不夠擬合")
    A, t, res = fit_affine(P, C)
    rms = float(np.sqrt((res ** 2).sum(1).mean()))
    errs = loo(P, C)
    sx, sy = np.linalg.svd(A)[1]
    new = {"A": A.tolist(), "t": t.tolist(), "z_touch": float(z_touch), "rms_mm": round(rms, 3),
           "loo_max_mm": round(max(errs), 3), "n": len(P), "missing": bad, "shape": shape,
           "scale": [round(float(sx), 4), round(float(sy), 4)], "source": "叉叉校正",
           "marks_paper": np.asarray(P).round(3).tolist(), "targets_robot": np.asarray(C).round(3).tolist(),
           "tags_px": pf.tag_corner_pixels(), "height_reused": bool(reuse)}
    ctx.log(f"校正完成:{len(P)} 點,rms {rms:.2f} mm,LOO 最大 {max(errs):.2f} mm,比例 {sx:.3f}/{sy:.3f}")
    if rms > 1.5 or max(errs) > 3.0:
        ctx.log("誤差偏大:檢查筆有沒有晃、紙有沒有在畫的時候移動", "warn")
    ctx.image("calib", _overlay(after.color, pf, P, pred))
    return new


def _overlay(img, pf, P, pred):
    import cv2
    out = img.copy()
    for q in pred:
        u, v = pf.paper_to_pix([q])[0]
        cv2.circle(out, (int(u), int(v)), 9, (0, 200, 255), 1, cv2.LINE_AA)
    for p in P:
        u, v = pf.paper_to_pix([p])[0]
        cv2.drawMarker(out, (int(u), int(v)), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
    return out
