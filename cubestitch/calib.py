# -*- coding: utf-8 -*-
"""
叉叉校正 (取代護貝紙 + 十字):手臂在紙上畫 3x3 個 X,拍照找記號,擬合 紙面 -> 手臂 的仿射換算。

- 任何顏色的白板筆都行 (前後照片的 Lab 色差)
- 「背高度」:記憶裡有紙面接觸高度 z_touch 就直接用,不必每次人工找高度;沒有才在第一點讓使用者用按鈕降到剛好碰到
- 紙上有方塊也可以:先量高度圖,方塊上方的格點自動略過
- 三階段 (粗略換算差很多也不會畫到 tag 上):
    1. 畫中心一點 -> 拍照 -> 修正平移
    2. 在第一點旁邊畫第二點 -> 拍照 -> 修正方向。第二點離第一點 d mm,換算不管轉了幾度都落在以第一點為圓心、
       半徑 d 的圓上,這個圓整個在可畫範圍內、避開方塊。旁邊放不下 (方塊太近):第一點偏差小就照舊,偏差大就停下來。12-10 實機:紙和 Delta_Arm 校正時相比轉了 180°,
       以前只修平移,其餘點以第一點為中心整個轉過來,畫到 tag 上
    3. 畫其餘格點 -> 拍照 -> 擬合仿射換算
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
SECOND_MM = 35.0        # 第二點離第一點的距離 (上限)
SECOND_MIN_MM = 12.0    # 第一點太靠邊、第二點放不下這麼遠 -> 換算差太多,停下來
SAFE_MARGIN = 10.0      # 第二點的圓要離 tag 內緣這麼遠 (記號臂長 5 mm,tag 外要留白)
MIN_SEP = 18.0          # 格點離前兩個記號太近就略過 (記號重疊會找錯)
CUBE_PAD = 10.0         # 方塊 (高 > 3 mm) 周圍這麼寬也不畫
H_OBJ_MAX = 100.0       # 紙上物體高度上限 (疊 3 層方塊 90 mm);更高的多半是線材 / 手擋在鏡頭前
SKIP_OK_MM = 8.0        # 第一點旁邊放不下第二點時:第一點偏差這麼小以內才照舊 (只修平移)


def clearance_map(H, pf, safe_box, h_lim=3.0, pad=CUBE_PAD):
    """紙面每 1 mm 一格:到最近「不能畫」的地方 (方塊 + pad、safe_box 外) 的距離 (mm)。
    回傳 (dist[y, x], 查表函式, 紙上物體最高高度 mm)。"""
    import cv2
    W, Hp = int(math.ceil(pf.W)), int(math.ceil(pf.H))
    gx, gy = np.meshgrid(np.arange(W) + 0.5, np.arange(Hp) + 0.5)
    uv = pf.paper_to_pix(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(Hp, W, 2)
    u = np.clip(np.round(uv[..., 0]).astype(int), 0, H.shape[1] - 1)
    v = np.clip(np.round(uv[..., 1]).astype(int), 0, H.shape[0] - 1)
    h = np.nan_to_num(H[v, u], nan=0.0)
    x0, y0, x1, y1 = safe_box
    cube = (h > h_lim).astype(np.uint8)
    k = 2 * int(pad) + 1
    cube = cv2.dilate(cube, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    blocked = (cube > 0) | (gx < x0) | (gx > x1) | (gy < y0) | (gy > y1)
    dist = cv2.distanceTransform((~blocked).astype(np.uint8), cv2.DIST_L2, 5)

    def at(p):
        x, y = int(np.clip(p[0], 0, W - 1)), int(np.clip(p[1], 0, Hp - 1))
        return float(dist[y, x])
    # 紙上最高的東西:只看紙面範圍 (整張照片的最高點是紙外的線材、手臂支架,12-10 實機 266 mm);
    # 先侵蝕 5 mm 去掉零星雜點,方塊有幾公分寬會留下來
    h_top = float(cv2.erode(h.astype(np.float32), np.ones((5, 5), np.uint8)).max())
    return dist, at, max(0.0, h_top)


def _paper_dirs(mp, shape):
    d = [np.linalg.solve(mp.A, v) for v in _shape_dirs(shape)]
    return [v / np.linalg.norm(v) for v in d]


def _rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def second_point(f0, box, toward, clear=None):
    """第二點 (紙面) 和它離第一點的距離 d:方向朝可畫範圍中央,以 f0 為圓心半徑 d 的圓整個在 box 內
    (clear = f0 的空地半徑,有給的話也不超過,避開方塊)。"""
    f0 = np.asarray(f0, float)
    x0, y0, x1, y1 = box
    room = min(f0[0] - x0, x1 - f0[0], f0[1] - y0, y1 - f0[1])
    if clear is not None:
        room = min(room, clear)
    d = min(SECOND_MM, room)
    if d < SECOND_MIN_MM:
        raise RuntimeError(f"第一個記號畫在紙面 ({f0[0]:.0f}, {f0[1]:.0f}),太靠近 tag / 紙邊 / 方塊,第二點放不下:"
                           "粗略換算差太多。確認紙有沒有被移動、紙中間的方塊先移開,再校正")
    v = np.asarray(toward, float) - f0
    n = float(np.linalg.norm(v))
    u = v / n if n > 1.0 else np.array([1.0, 0.0])
    return f0 + d * u, d


def fix_rotation(mp, f0, p2, f2):
    """第一點畫在 f0 (換算已修過平移,to_robot(f0) = 第一點的手臂位置);第二點想畫在 p2、實際畫在 f2。
    把換算繞 f0 轉回來 (只修方向,比例留給最後的擬合)。回傳 (轉了幾度, 實際 / 預期距離比)。"""
    v, w = np.asarray(p2, float) - f0, np.asarray(f2, float) - f0
    ang = math.atan2(v[0] * w[1] - v[1] * w[0], v @ w)
    ratio = float(np.linalg.norm(w) / np.linalg.norm(v))
    r0 = mp.A @ f0 + mp.t
    mp.A = mp.A @ _rot(-ang)
    mp.t = r0 - mp.A @ f0
    return math.degrees(ang), ratio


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
    # 第一點用最靠近中央的格點:換算轉錯方向時,離旋轉中心 (多半在紙中央附近) 越遠的點偏越多
    center = min(keep, key=lambda p: np.linalg.norm(p - np.mean(pts, 0)))
    order = [center] + [p for p in keep if p is not center]
    safe = pf.drawable_box(margin=SAFE_MARGIN)
    _, clear_at, h_paper = clearance_map(H, pf, safe)

    # ---- 高度 ----
    ctx.stage("touch")
    # 記號之間空中移動要高過紙上的方塊。以前用整張照片的最高點 (紙外的線材 266 mm -> 上限 200),
    # 記號之間抬到紙面上方 215 mm,紙的遠角手臂抬不到那麼高 -> 停住、警報 (12-10 實機)
    h_obj = min(h_paper, H_OBJ_MAX)
    if h_paper > H_OBJ_MAX:
        ctx.log(f"紙上方有 {h_paper:.0f} mm 高的東西:多半是線材或手擋在鏡頭前 (不是方塊),只當 {H_OBJ_MAX:.0f} mm 處理。"
                "看一下照片,有東西擋到就移開", "warn")
    z_up = mp.z_touch + h_obj + 15.0
    ctx.log(f"紙上最高的東西 {h_obj:.0f} mm:記號之間抬到紙面上方 {h_obj + 15:.0f} mm")
    z_hop = mp.z_touch + 8.0                      # 同一個記號兩筆之間
    reuse = s.get("calib_reuse_height", True) and mem.get("calibration") and mem["calibration"].get("z_touch")
    regrip = config.pen_regripped()               # 換過筆:筆尖伸出的長度變了,記憶的高度不能用
    rot = list(s["home"][3:6])
    c_robot = mp.to_robot(center)
    if (reuse or ctx.settings["touch"] == "auto") and not regrip:
        z_touch = mp.z_touch
        ctx.log(f"沿用記憶的紙面接觸高度 z = {z_touch:.2f} mm (背高度)")
    else:
        if regrip:
            ctx.log("換過筆:這次重新找紙面接觸高度 (不沿用記憶的高度)")
        ctx.arm.move(list(c_robot) + [z_up] + rot, speed=s["speed_travel"], linear=False, poll=ctx.stopped)
        # 換過筆:筆可能比記憶的長 (從預測高度上方 3 mm 開始會直接撞到) 也可能比較短 -> 從高一點開始、往下範圍大一點
        dz = touch(ctx, list(c_robot) + [mp.z_touch] + rot, "校正:把筆降到剛好碰到紙", allow_skip=False,
                   approach=15.0 if regrip else None, down_max=20.0 if regrip else 8.0)
        z_touch = mp.z_touch + dz
        ctx.log(f"紙面接觸高度 z = {z_touch:.2f} mm (修正 {dz:+.2f})")
    z_draw = z_touch - press
    ctx.arm.limits.z_min = min(ctx.arm.limits.z_min or 1e9, z_draw - 1.0)

    # ---- 第一點 -> 修正平移 ----
    ctx.stage("draw")
    note = lambda m: ctx.log(m, "warn")    # noqa: E731
    targets = []                     # 手臂座標
    t0 = c_robot.copy()
    _draw_mark(ctx, t0, z_draw, z_up, z_hop, shape)
    targets.append(t0)
    lift_home(ctx)
    mid = ctx.grab("calib_first")
    # 找第一個記號:整張紙都找 (這兩張照片之間只多了這一個記號;粗略換算轉錯方向時可能差好幾公分)
    f = find_marks(before.color, mid.color, [center], K=before.K, dirs=_paper_dirs(mp, shape),
                   radius=max(pf.W, pf.H), on_note=note)[0]
    if not f.get("ok"):
        raise RuntimeError(f"找不到第一個記號 ({f.get('reason', '')}):筆有碰到紙嗎?")
    f0 = np.asarray(f["paper_mm"], float)
    shift = f0 - center
    ctx.log(f"第一點偏差 {np.linalg.norm(shift):.2f} mm (紙面 {f0[0]:.0f}, {f0[1]:.0f}),修正平移")
    mp.t = mp.t - mp.A @ shift          # 讓 f0 對到 t0

    # ---- 第二點 -> 修正方向 ----
    try:
        p2, d = second_point(f0, safe, np.mean(pts, 0), clear=clear_at(f0))
    except RuntimeError:
        if np.linalg.norm(shift) > SKIP_OK_MM:
            raise RuntimeError(f"第一點偏差 {np.linalg.norm(shift):.0f} mm (換算可能轉錯方向),但第一點旁邊有方塊 / tag,"
                               "沒地方畫第二點量方向:請把紙中間的方塊移開再校正") from None
        p2 = None
        ctx.log(f"第一點旁邊沒地方畫第二點;第一點偏差只有 {np.linalg.norm(shift):.1f} mm,換算方向沒問題,照舊只修平移")
    if p2 is not None:
        t1 = mp.to_robot(p2)
        ctx.progress(1, len(order) + 1, f"記號 2/{len(order) + 1}:量方向")
        _draw_mark(ctx, t1, z_draw, z_up, z_hop, shape)
        targets.append(t1)
        lift_home(ctx)
        mid2 = ctx.grab("calib_second")
        g = find_marks(mid.color, mid2.color, [f0], K=before.K, radius=d + 12.0, on_note=note)[0]   # 方向未知:只用重心
        if not g.get("ok"):
            raise RuntimeError(f"找不到第二個記號 ({g.get('reason', '')}):筆有碰到紙嗎?")
        deg, ratio = fix_rotation(mp, f0, p2, g["paper_mm"])
        if not 0.6 < ratio < 1.6:
            raise RuntimeError(f"第二個記號離第一個 {ratio * d:.0f} mm,預期 {d:.0f} mm:筆畫的時候有沒有滑?紙有沒有動?")
        msg = f"第二點:換算方向差 {deg:+.1f}°,已修正"
        if abs(deg) > 90:
            msg += " (紙和上次校正時的方向相反:紙被轉過)"
        ctx.log(msg, "warn" if abs(deg) > 10 else "info")
    dirs_p = _paper_dirs(mp, shape)
    near = [f0] if p2 is None else [f0, p2]
    rest = [p for p in order[1:] if min(np.linalg.norm(p - q) for q in near) >= MIN_SEP]
    if len(rest) < len(order) - 1:
        ctx.log(f"略過 {len(order) - 1 - len(rest)} 個太靠近前面記號的格點")
    ctx.log(f"畫其餘 {len(rest)} 點")
    for k, p in enumerate(rest):
        ctx.progress(k + 2, len(rest) + 2, f"記號 {k + 3}/{len(rest) + 2}")
        tr = mp.to_robot(p)
        _draw_mark(ctx, tr, z_draw, z_up, z_hop, shape)
        targets.append(tr)

    # ---- 拍照、擬合 ----
    ctx.stage("measure")
    lift_home(ctx)
    after = ctx.grab("calib_after")
    pred = [mp.to_paper(t) for t in targets]
    found = find_marks(before.color, after.color, pred, K=before.K, dirs=dirs_p, radius=12.0, on_note=note)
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
