# -*- coding: utf-8 -*-
"""
掃描校正 (不畫記號):用最早的工作台 (四角 ArUco 5x5 ID 1~4、灰綠板面),不必事先知道 tag 貼在板上哪裡。

前提:筆垂直夾著、相機朝下。手臂在掃描時只平移,不轉 (姿態固定 = home),所以不需要歐拉角慣例。

1. 掃描:在安全高度做約 9 個純平移姿態。每個姿態記錄:
   - 法蘭位置 f_i
   - 每個 tag 各自的 PnP (tag 角點在相機座標 X_ik)
   - 深度 (tag 中心的距離)
   - IMU 加速度 (相機座標的「往上」)
2. 板子不動,所以每個 tag 角點的手臂座標 Y = M X_ik + f_i 是常數 (少一個相機偏移的常數,之後和筆尖偏移一起由碰點補)。
   - 用所有姿態的位移解相機 -> 手臂的旋轉 R 和比例 s:M = s R。IMU 重力也加進去當一組方向對應。
   - s ≠ 1 代表 tag 實際邊長和名目值不同:手臂位移是準的,比例會自己修正。
3. 學版面:每個 tag 角點的 Y (多姿態平均) -> 板面座標 (手臂 x、−y,z 朝下) -> data/aruco_board_learned.json。
   之後拍照就用這份版面找板面座標 (PaperFrame)。
4. 人校正一點:筆移到某個 tag 外角上方,人用按鈕把筆尖水平對準那個角、往下到剛好碰到。
   這一點同時決定筆尖相對相機的偏移 e (x, y, z)。
5. 板面傾斜:角點的 Y_z 擬合平面 -> z_plane (Mapping 已支援)。
6. 檢查:擬合殘差、深度量的比例和手臂量的比例是否一致、IMU 和手臂 z 軸的夾角。
"""
import json
import os

import numpy as np

from . import config
from .motion import lift_home, touch
from .vision.paper import PaperFrame, single_tag_poses, K_from, square_obj, ARUCO_LAYOUT

FAMILY = "5x5_100"
MARGIN = 12.0                    # 學到的版面:tag 外框再往外多少當板面座標原點


def scan_offsets(dxy, dz):
    """純平移的掃描姿態 (相對 home,手臂座標 mm)。z 只往下 (home 已經是最高),低的時候水平範圍小一點。"""
    h = dxy / 2.0
    return [(0, 0, 0), (dxy, 0, 0), (-dxy, 0, 0), (0, dxy, 0), (0, -dxy, 0),
            (0, 0, -dz), (h, h, -dz), (-h, -h, -dz), (h, -h, -dz / 2), (-h, h, -dz / 2)]


def _depth_at(depth, uv, r=4):
    if depth is None:
        return None
    u, v = int(round(uv[0])), int(round(uv[1]))
    w = depth[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1]
    w = w[np.isfinite(w) & (w > 0)]
    return float(np.median(w)) if w.size > 5 else None


def kabsch(U, V, w=None):
    """找旋轉 R 讓 R u ≈ v (U、V 每列一組)。"""
    w = np.ones(len(U)) if w is None else np.asarray(w, float)
    H = (U * w[:, None]).T @ V
    a, _, bt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(bt.T @ a.T))
    return bt.T @ np.diag([1.0, 1.0, d]) @ a.T


def fit_scan(obs, imu=None, imu_weight=0.2):
    """obs:[{"f": 法蘭 xyz, "tags": {id: 4x3 角點 (相機座標)}}...]。
    回傳 {"R", "s", "Y": {id: 4x3 角點手臂座標 (少一個常數)}, "res": 每次觀測的殘差 (mm), ...}。"""
    ids = sorted({k for o in obs for k in o["tags"]})
    U, V = [], []
    for k in ids:
        seen = [(np.asarray(o["tags"][k], float).mean(0), np.asarray(o["f"], float)) for o in obs if k in o["tags"]]
        if len(seen) < 3:
            continue
        C = np.array([c for c, _ in seen])
        F = np.array([f for _, f in seen])
        U.extend(C - C.mean(0))
        V.extend(-(F - F.mean(0)))                  # 相機往 +x 走,板子在相機裡往 −x
    U, V = np.asarray(U), np.asarray(V)
    if len(U) < 3 or np.linalg.matrix_rank(U, tol=5.0) < 2:
        raise RuntimeError("掃描姿態太少或都在一條線上,解不出相機方向")
    w = np.ones(len(U))
    if imu is not None:                              # 重力:相機量到的「往上」經 R 應該是手臂 +z
        g = np.asarray(imu, float)
        L = float(np.mean(np.linalg.norm(V, axis=1)))
        U = np.vstack([U, g / np.linalg.norm(g) * L])
        V = np.vstack([V, [0.0, 0.0, L]])
        w = np.append(w, imu_weight * len(w) / 3.0)
    R = kabsch(U, V, w)
    n = len(w) - (imu is not None)
    RU = U[:n] @ R.T
    s = float(np.sum(RU * V[:n]) / np.sum(U[:n] * U[:n]))
    Y, res = {}, []
    for k in ids:
        pts = [s * (np.asarray(o["tags"][k], float) @ R.T) + np.asarray(o["f"], float) for o in obs if k in o["tags"]]
        if not pts:
            continue
        P = np.asarray(pts)
        Y[k] = P.mean(0)
        res.extend(np.linalg.norm(P - Y[k], axis=2).ravel().tolist())
    out = {"R": R, "s": s, "Y": Y, "res": np.asarray(res)}
    if imu is not None:
        g = R @ (np.asarray(imu, float) / np.linalg.norm(imu))
        out["imu_deg"] = float(np.degrees(np.arccos(np.clip(g[2], -1, 1))))
    # 只用位移、不用 IMU 的旋轉 (給 IMU 檢查用)
    R0 = kabsch(U[:n], V[:n])
    if imu is not None:
        g0 = R0 @ (np.asarray(imu, float) / np.linalg.norm(imu))
        out["imu_deg_free"] = float(np.degrees(np.arccos(np.clip(g0[2], -1, 1))))
    return out


def refine(obs, K, fit, L, iters=15):
    """光束法微調:直接最小化 tag 角點的「像素」重投影誤差 (單一 tag PnP 的深度方向很吵,像素才是量到的東西)。
    未知數:相機 -> 手臂的旋轉 R、tag 真正的比例 s、每個 tag 的位置與方向 (正方形,邊長 s·L)。
    法蘭位置 f_i 已知 (手臂很準):純平移的基線給出公制尺度,所以 s 量得出來。obs[i]["px"][id] = 4x2 像素。"""
    import cv2
    K = K_from(K)
    ids = sorted(fit["Y"])
    rows = [(i, k) for i, o in enumerate(obs) for k in ids if k in o.get("px", {})]
    F = np.array([np.asarray(o["f"], float) for o in obs])
    Uv = np.array([np.asarray(obs[i]["px"][k], float) for i, k in rows])          # n x 4 x 2
    kidx = {k: n for n, k in enumerate(ids)}
    sq = square_obj(L).astype(float)
    R0 = fit["R"]
    x0 = [np.zeros(3), [np.log(fit["s"])]]
    Rk0 = []
    for k in ids:                                      # 每個 tag:中心 + 方向 (初值:正方形對到 PnP 角點)
        Yk = fit["Y"][k]
        c = Yk.mean(0)
        Rk0.append(kabsch(sq * fit["s"], Yk - c))
        x0 += [c, np.zeros(3)]
    x = np.concatenate([np.ravel(v) for v in x0])

    def corners(x):
        s_ = np.exp(x[3])
        out = []
        for n in range(len(ids)):
            c = x[4 + 6 * n:7 + 6 * n]
            Rk = Rk0[n] @ cv2.Rodrigues(x[7 + 6 * n:10 + 6 * n])[0]
            out.append(c + s_ * sq @ Rk.T)
        return out

    def resid(x):
        R = R0 @ cv2.Rodrigues(x[:3])[0]
        Y = corners(x)
        out = []
        for (i, k), uv in zip(rows, Uv):
            X = (Y[kidx[k]] - F[i]) @ R                  # 相機座標 (mm)
            p = X @ K.T
            out.append((p[:, :2] / p[:, 2:3] - uv).ravel())
        return np.concatenate(out)

    r = resid(x)
    lam = 1e-3
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for j in range(len(x)):
            h = 1e-6 if (j < 4 or (j - 4) % 6 >= 3) else 1e-3
            xp = x.copy()
            xp[j] += h
            J[:, j] = (resid(xp) - r) / h
        A = J.T @ J
        g = J.T @ r
        dx = np.zeros_like(x)
        while lam <= 1e6:
            dx = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
            rn = resid(x + dx)
            if np.all(np.isfinite(rn)) and rn @ rn < r @ r:
                x, r, lam = x + dx, rn, lam * 0.3
                break
            lam *= 10
        if lam > 1e6 or np.abs(dx).max() < 1e-7:
            break
    R = R0 @ cv2.Rodrigues(x[:3])[0]
    s_ = float(np.exp(x[3]))
    Yn = corners(x)
    out = dict(fit, R=R, s=s_, Y={k: Yn[kidx[k]] for k in ids}, reproj_px=float(np.sqrt(np.mean(r ** 2))))
    res = []                                            # 像素誤差換成板面上的 mm
    for (i, k), rr in zip(rows, np.abs(r).reshape(-1, 4, 2)):
        z = float(((Yn[kidx[k]] - F[i]) @ R)[:, 2].mean())
        res.extend((np.linalg.norm(rr, axis=1) * z / K[0, 0]).tolist())
    out["res"] = np.asarray(res)
    return out


def learned_layout(Y, tag_mm):
    """角點手臂座標 Y (少一個常數) -> 板面座標版面。板面座標 = (Yx − ox, oy − Yy),z 朝下 (右手系)。"""
    allp = np.vstack(list(Y.values()))
    ox = float(allp[:, 0].min() - MARGIN)
    oy = float(allp[:, 1].max() + MARGIN)
    W = float(allp[:, 0].max() + MARGIN - ox)
    H = float(oy - (allp[:, 1].min() - MARGIN))
    tags = [{"id": int(k), "corners_mm": [[round(float(p[0] - ox), 3), round(float(oy - p[1]), 3)] for p in Y[k]]}
            for k in sorted(Y)]
    # 板面平面 (手臂座標):z = a x + b y + c
    A = np.c_[allp[:, 0], allp[:, 1], np.ones(len(allp))]
    abc, *_ = np.linalg.lstsq(A, allp[:, 2], rcond=None)
    lay = {"family": FAMILY, "paper_mm": [round(W, 2), round(H, 2)], "tag_mm": round(float(tag_mm), 3),
           "tags": tags, "learned": True, "origin_robot": [ox, oy], "plane_robot": abc.tolist(),
           "note": "掃描校正學到的 ArUco 工作台版面 (板面座標 = 手臂 x、−y,原點在 tag 外框再外 12 mm)"}
    return lay


def _e_guess(M, f_home):
    """筆尖相對相機的粗估 (第一次碰點前用):借用 home 照片的相機姿態 + 匯入的護貝紙校正。"""
    with open(os.path.join(config.ASSETS, "home_camera.json"), encoding="utf-8") as f:
        hc = json.load(f)
    t = hc["true_paper_to_robot"]
    R = np.asarray(hc["R_cam_from_paper"], float)
    tc = np.asarray(hc["t_cam_from_paper_mm"], float)
    A = np.asarray(t["A"], float)
    k = float(np.sqrt(abs(np.linalg.det(A))))           # 護貝紙單位 -> mm
    C = -R.T @ tc
    Q = np.array([C[0], C[1], 0.0])                      # 相機正下方的紙面點
    tip = np.r_[A @ Q[:2] + np.asarray(t["t"], float), t["z_touch"]]
    return tip - (M @ ((R @ Q + tc) * k) + np.asarray(f_home, float))


def _prev_pen_offset():
    """最近一次掃描校正碰點量到的筆尖偏移 (目前的校正優先,再找歷史)。換過筆也差不到幾 mm,當起點比 Delta_Arm 的估計準很多。"""
    m = config.memory()
    for c in [m.get("calibration")] + list(reversed(m.get("calib_history") or [])):
        if c and c.get("method") == "scan" and c.get("pen_offset"):
            return np.asarray(c["pen_offset"], float)
    return None


def _target_image(snap, first, R, k, j):
    """碰點提示圖:home 照片上圈出筆尖要去的 tag 角,畫出手臂 +X / +Y 在畫面上的方向 (= 網頁 X / Y 微調鈕)。
    R:相機 -> 手臂的旋轉 (fit_scan),所以手臂方向 e 在相機座標是 R.T @ e。"""
    import cv2
    img = snap.color.copy()
    K = K_from(snap.K)

    def pix(X):
        q = K @ np.asarray(X, float)
        return q[:2] / q[2]

    # 網頁對話框裡大約縮成 1/2.5,線和字要粗一點才看得清楚
    for i, t in first.items():
        pts = np.round(t["px"]).astype(np.int32)
        cv2.polylines(img, [pts], True, (0, 220, 255) if i == k else (90, 200, 90), 7 if i == k else 3)
        c = t["px"].mean(0)
        cv2.putText(img, f"ID {i}", (int(c[0]) - 40, int(c[1]) + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 9)
        cv2.putText(img, f"ID {i}", (int(c[0]) - 40, int(c[1]) + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
    p = first[k]["px"][j]
    X = first[k]["X"][j]
    for axis, name, col in ((0, "+X", (40, 40, 255)), (1, "+Y", (255, 140, 30))):
        e = np.zeros(3)
        e[axis] = 1.0
        q = pix(X + 110.0 * (R.T @ e))                     # 往手臂 +X / +Y 走 110 mm 在畫面上的位置
        cv2.arrowedLine(img, tuple(np.int32(p)), tuple(np.int32(q)), col, 7, tipLength=0.22)
        o = tuple(np.int32(q + (q - p) * 0.18 + [-22, 14]))
        cv2.putText(img, name, o, cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 10)
        cv2.putText(img, name, o, cv2.FONT_HERSHEY_SIMPLEX, 1.8, col, 4)
    c = tuple(np.int32(np.round(p)))
    cv2.circle(img, c, 38, (255, 255, 255), 11)
    cv2.circle(img, c, 38, (0, 0, 255), 6)
    cv2.drawMarker(img, c, (0, 0, 255), cv2.MARKER_CROSS, 100, 3)
    return img


def _outer_corner(Y, k):
    cen = np.vstack(list(Y.values()))[:, :2].mean(0)
    c = Y[k]
    j = int(np.argmax(np.linalg.norm(c[:, :2] - cen, axis=1)))
    return j, c[j]


def run(ctx):
    s = ctx.settings
    arm = ctx.arm
    L = float(s.get("aruco_tag_mm", 50.0))
    home = list(s["home"])
    rot = home[3:6]

    ctx.stage("photo")
    lift_home(ctx)
    snap = ctx.grab("scan_home")
    first = single_tag_poses(snap.color, FAMILY, L, snap.K)
    if len(first) < 3:
        raise RuntimeError(f"home 只看到 ArUco {sorted(first)}:四角的 tag 至少要看到 3 個 (DICT_5X5_100 ID 1~4)")
    ctx.log(f"home 看到 ArUco {sorted(first)}")

    # ---- 1. 掃描 ----
    ctx.stage("scan")
    offs = scan_offsets(float(s.get("scan_dxy", 30.0)), float(s.get("scan_dz", 70.0)))
    obs, imus, dratio = [], [], []
    for i, d in enumerate(offs):
        if ctx.stopped():
            raise RuntimeError("使用者停止")
        ctx.progress(i + 1, len(offs), f"掃描姿態 {i + 1}/{len(offs)}")
        tgt = [home[0] + d[0], home[1] + d[1], home[2] + d[2]] + rot
        arm.move(tgt, speed=s["speed_travel"], linear=True, poll=ctx.stopped)
        sn = snap if i == 0 else ctx.grab(f"scan_{i:02d}")
        tags = first if i == 0 else single_tag_poses(sn.color, FAMILY, L, sn.K)
        bad = [k for k, v in tags.items() if v["reproj_px"] > 1.5]
        for k in bad:
            tags.pop(k)
        f = arm.pose()[:3]
        obs.append({"f": f, "tags": {k: v["X"] for k, v in tags.items()}, "px": {k: v["px"] for k, v in tags.items()},
                    "offset": list(d)})
        for k, v in tags.items():                    # 深度 vs PnP 距離:第二種量 tag 比例的方法
            dd = _depth_at(sn.depth_mm, v["px"].mean(0))
            if dd:
                dratio.append((d[2], dd / float(v["X"].mean(0)[2])))
        a = sn.meta.get("imu_accel") if isinstance(sn.meta, dict) else None
        if a is not None:
            imus.append(a)
    lift_home(ctx)
    imu = np.median(np.asarray(imus), 0) if imus else None
    fit0 = fit_scan(obs, imu)
    fit = refine(obs, snap.K, fit0, L)
    if "imu_deg_free" in fit0 and imu is not None:
        g = fit["R"] @ (np.asarray(imu, float) / np.linalg.norm(imu))
        fit["imu_deg_free"] = float(np.degrees(np.arccos(np.clip(g[2], -1, 1))))
    ctx.log(f"光束法微調:重投影 {fit['reproj_px']:.3f} px (PnP 初值殘差 rms "
            f"{float(np.sqrt(np.mean(fit0['res'] ** 2))):.2f} mm)")
    R, sc = fit["R"], fit["s"]
    M = sc * R
    res = fit["res"]
    rms = float(np.sqrt(np.mean(res ** 2)))
    # 深度只拿最低 (最近) 的那幾個姿態:Delta_Arm 實測遠距離深度有固定偏差,近一點才準。
    # 高度不靠深度 (碰點 + 光束法的幾何),深度在掃描校正裡只是交叉檢查,所以不必像縫合那樣再下降 150 mm。
    zmin = min((z for z, _ in dratio), default=0.0)
    near = [r for z, r in dratio if z <= zmin + 1.0]
    d_scale = float(np.median(near)) if near else None
    ctx.log(f"掃描 {len(obs)} 個姿態:擬合殘差 rms {rms:.2f} mm (最大 {res.max():.2f});"
            f"tag 實際比例 (手臂位移) {sc:.4f}" + (f"、(深度) {d_scale:.4f}" if d_scale else "")
            + (f";IMU 和手臂 z 軸夾角 {fit['imu_deg_free']:.2f}°" if "imu_deg_free" in fit else ""))
    if d_scale and abs(d_scale - sc) > 0.02:
        ctx.log("深度量到的比例和手臂位移量到的差超過 2%:檢查深度單位 / 相機內參", "warn")
    if fit.get("imu_deg_free", 0) > 3.0:
        ctx.log("IMU 重力方向和手臂 z 軸差超過 3°:相機可能沒有朝正下方,或 IMU 沒校正", "warn")

    lay = learned_layout(fit["Y"], L * sc)
    ox, oy = lay["origin_robot"]
    al, be, ga = lay["plane_robot"]
    tilt = float(np.degrees(np.arctan(np.hypot(al, be))))

    # ---- 2. 人校正一點 ----
    ctx.stage("touch")
    ids = sorted(fit["Y"])
    seen = [i for i in ids if i in first]                  # home 照片看得到的 tag 才畫得出提示圖
    k = 1 if 1 in seen else (seen[0] if seen else ids[0])
    j, Ystar = _outer_corner(fit["Y"], k)
    e_prev = _prev_pen_offset()
    e0 = e_prev if e_prev is not None else _e_guess(M, home[:3])
    prev = (config.memory().get("calibration") or {})
    if s.get("scan_reuse_pen") and config.pen_regripped():
        ctx.log("換過筆:不沿用上次的筆尖偏移,這次要碰點")
    elif s.get("scan_reuse_pen") and prev.get("method") == "scan" and prev.get("pen_offset"):
        e = np.asarray(prev["pen_offset"], float)
        ctx.log(f"沿用上次的筆尖偏移 e = ({e[0]:.2f}, {e[1]:.2f}, {e[2]:.2f}),不碰點 (筆或相機動過就要關掉這個選項)")
        return _finish(ctx, snap, fit, lay, obs, res, rms, d_scale, tilt, e, e0, Ystar + e, k, j, reused=True)
    target = Ystar + e0
    ctx.log(f"碰點:ArUco {k} 的外角;預測法蘭位置 ({target[0]:.1f}, {target[1]:.1f}, {target[2]:.1f})")
    if e_prev is not None:
        approach = 10.0
        ctx.log("起點用上次碰點量到的筆尖偏移 (換過筆可能差幾 mm)")
    else:                            # 第一次:只有 Delta_Arm 的相機 / 筆資料,可能差好幾公分 -> 從高一點開始
        approach = 25.0
        ctx.log("第一次碰點:位置是用 Delta_Arm 的資料估的,可能差好幾公分。先在空中對準圖上的紅圈,再往下", "warn")
    img = None
    if k in first:
        img = "touch_target"
        ti = _target_image(snap, first, fit["R"], k, j)
        ctx.image(img, ti)
        if getattr(ctx.app, "run_dir", None):
            from .snapshot import imwrite
            imwrite(os.path.join(ctx.app.run_dir, "touch_target.jpg"), ti)
    z_up = target[2] + 40.0
    arm.limits.z_min = min(arm.limits.z_min if arm.limits.z_min is not None else 1e9, target[2] - 22.0)
    arm.move([target[0], target[1], min(z_up, home[2])] + rot, speed=s["speed_travel"], linear=False, poll=ctx.stopped)
    aim = None                       # 模擬:學到的角點順序 = 標記影像 TL TR BR BL = 模擬版面的順序
    if ctx.world is not None and getattr(ctx.world, "board_layout", None):
        aim = lambda: ctx.world.board_point_robot(k, j)    # noqa: E731
    dx, dy, dz = touch(ctx, list(target) + rot, f"把筆尖對準 ArUco {k} 的外角 (圖上紅圈),往下到剛好碰到",
                       allow_skip=False, xy=True, approach=approach, sim_aim=aim,
                       down_max=20.0, img=img)
    f_touch = np.asarray(arm.pose()[:3], float)
    e = f_touch - Ystar
    ctx.log(f"碰點修正 ({dx:+.2f}, {dy:+.2f}, {dz:+.2f}) mm → 筆尖偏移 e = ({e[0]:.2f}, {e[1]:.2f}, {e[2]:.2f})")
    arm.move(list(f_touch[:2]) + [f_touch[2] + 15.0] + rot, speed=s["speed_draw"], linear=True)
    lift_home(ctx)
    return _finish(ctx, snap, fit, lay, obs, res, rms, d_scale, tilt, e, e0, f_touch, k, j)


def _finish(ctx, snap, fit, lay, obs, res, rms, d_scale, tilt, e, e0, f_touch, k, j, reused=False):
    R, sc = fit["R"], fit["s"]
    ox, oy = lay["origin_robot"]
    al, be, ga = lay["plane_robot"]
    # ---- 3. 輸出 ----
    ctx.stage("measure")
    os.makedirs(config.DATA, exist_ok=True)
    with open(config.learned_board_path(), "w", encoding="utf-8") as f_:
        json.dump(lay, f_, ensure_ascii=False, indent=1)
    plane = [float(al), float(-be), float(al * ox + be * oy + ga + e[2])]
    z_touch = float(f_touch[2])
    cal = {"A": [[1.0, 0.0], [0.0, -1.0]], "t": [float(ox + e[0]), float(oy + e[1])], "z_touch": z_touch,
           "z_plane": plane, "rms_mm": round(rms, 3), "loo_max_mm": round(float(res.max()), 3), "n": len(obs),
           "source": "掃描校正 (不畫)", "method": "scan", "board": "aruco",
           "tag_scale": round(sc, 5), "depth_scale": round(d_scale, 5) if d_scale else None,
           "imu_deg": round(fit["imu_deg_free"], 3) if "imu_deg_free" in fit else None,
           "board_tilt_deg": round(tilt, 3), "pen_offset": e.round(3).tolist(),
           "guess_err_mm": round(float(np.linalg.norm(e - e0)), 2), "touch_tag": [int(k), int(j)], "pen_reused": bool(reused),
           "R_cam_to_robot": R.round(6).tolist()}
    pf = PaperFrame(layout=config.learned_board_path(), K=K_from(snap.K))
    if pf.detect(snap.color):
        ctx.log("學到的版面:" + pf.describe())
        if hasattr(ctx, "app"):
            ctx.app.pf = pf
            ctx.app.set_paper_view(pf, snap.color.shape)
        ctx.image("calib", _overlay(snap.color, pf, lay))
    else:
        ctx.log("學到的版面在 home 照片上對不起來:" + pf.describe(), "warn")
    ctx.log(f"掃描校正完成:板面傾斜 {tilt:.2f}°,接觸高度 z = {z_touch:.2f} mm (碰點)")
    return cal


def _overlay(img, pf, lay):
    import cv2
    out = img.copy()
    for t in lay["tags"]:
        px = pf.paper_to_pix(t["corners_mm"])
        cv2.polylines(out, [np.int32(np.round(px))], True, (0, 220, 120), 2, cv2.LINE_AA)
    x0, y0, x1, y1 = pf.drawable_box(margin=0.0)
    for gx in np.arange(np.ceil(x0 / 50) * 50, x1, 50):
        a = pf.paper_to_pix([[gx, y0], [gx, y1]])
        cv2.line(out, tuple(np.int32(a[0])), tuple(np.int32(a[1])), (255, 200, 0), 1, cv2.LINE_AA)
    for gy in np.arange(np.ceil(y0 / 50) * 50, y1, 50):
        a = pf.paper_to_pix([[x0, gy], [x1, gy]])
        cv2.line(out, tuple(np.int32(a[0])), tuple(np.int32(a[1])), (255, 200, 0), 1, cv2.LINE_AA)
    return out


__all__ = ["run", "fit_scan", "learned_layout", "scan_offsets", "ARUCO_LAYOUT"]
