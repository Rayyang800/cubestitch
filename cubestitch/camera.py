# -*- coding: utf-8 -*-
"""
相機:RealSense D435(i) (裝在手臂上,eye-in-hand) / 重播資料夾 / 模擬相機。
三者都回傳 Snapshot(color BGR, depth_mm float32, K dict)。

因為每張照片都重新用紙上的 AprilTag 算相機位姿,拍照位置不必和校正時一模一樣
(和 Delta_Arm 必須回到 home 才能拍不同)。
"""
import json
import math
import os
import time

import numpy as np

from . import config
from .snapshot import Snapshot, load as load_snapshot


class RealSenseCamera:
    def __init__(self, width=1280, height=720, fps=30):
        self.size = (width, height, fps)
        self.pipe = None
        self.align = None
        self.K = None
        self.scale_mm = 1.0

    def open(self):
        if self.pipe is not None:
            return
        import pyrealsense2 as rs
        w, h, fps = self.size
        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        prof = pipe.start(cfg)
        dev = prof.get_device()
        ds = dev.first_depth_sensor()
        try:                                  # 深度單位 0.1 mm (Delta_Arm 實測比預設 1 mm 穩)
            ds.set_option(rs.option.depth_units, 0.0001)
        except Exception:      # noqa: BLE001
            pass
        self.scale_mm = ds.get_depth_scale() * 1000.0
        self.align = rs.align(rs.stream.color)
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = {"fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy, "width": intr.width,
                  "height": intr.height, "coeffs": list(intr.coeffs)}
        self.pipe = pipe
        for _ in range(20):                   # 自動曝光穩定
            pipe.wait_for_frames()

    def close(self):
        if self.pipe is not None:
            self.pipe.stop()
            self.pipe = None

    def grab(self, n_depth=15):
        """彩色取最後一張,深度取 n_depth 張的中位數 (0 = 無效)。"""
        self.open()
        color, stack = None, []
        for _ in range(n_depth):
            fr = self.align.process(self.pipe.wait_for_frames())
            c, d = fr.get_color_frame(), fr.get_depth_frame()
            if not c or not d:
                continue
            color = np.asanyarray(c.get_data()).copy()
            stack.append(np.asanyarray(d.get_data()).astype(np.float32) * self.scale_mm)
        if color is None:
            raise RuntimeError("RealSense 沒有影像")
        S = np.stack(stack)
        S[S <= 0] = np.nan
        with np.errstate(all="ignore"):
            depth = np.nanmedian(S, axis=0)
        depth = np.nan_to_num(depth, nan=0.0).astype(np.float32)
        return Snapshot(color, depth, self.K, {"source": "realsense", "n_depth": len(stack),
                                               "time": time.strftime("%Y-%m-%dT%H:%M:%S")})


class ReplayCamera:
    """沒有相機時重播存下來的照片 (資料夾:本專案格式或 Delta_Arm 的 run 資料夾)。"""

    def __init__(self, folder, name=None):
        self.folder, self.name = folder, name

    def open(self):
        pass

    def close(self):
        pass

    def grab(self, n_depth=1):
        return load_snapshot(self.folder, self.name)


# ================================================================= 模擬世界
def _rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def sim_truth(seed=7):
    """模擬世界「真正的」紙→手臂換算:Delta_Arm 最後校正值再加一點偏差 (平移 ~1.5 mm、轉 0.4°、高度 +0.8 mm),
    這樣在模擬裡也看得出校正有沒有用。"""
    with open(os.path.join(config.ASSETS, "home_camera.json"), encoding="utf-8") as f:
        t = json.load(f)["true_paper_to_robot"]
    rng = np.random.default_rng(seed)
    A = np.asarray(t["A"], float) @ _rot(0.4)
    tt = np.asarray(t["t"], float) + rng.normal(0, 1.0, 2) + [1.0, -0.6]
    return {"A": A.tolist(), "t": tt.tolist(), "z_touch": float(t["z_touch"]) + 0.8, "home": t["home"]}


class CollisionError(RuntimeError):
    pass


class SimWorld:
    """模擬場景 + 手臂軌跡 -> 紙上 / 方塊上的筆跡。"""

    PEN_COLOR = [150, 60, 25]          # BGR (藍色白板筆);校正可用任何顏色

    def __init__(self, scene, truth=None, pen_color=None):
        self.scene = scene
        self.truth = truth or sim_truth()
        self.A = np.asarray(self.truth["A"], float)
        self.t = np.asarray(self.truth["t"], float)
        self.z0 = float(self.truth["z_touch"])
        self.pen_color = pen_color or self.PEN_COLOR
        self.ink = list(scene.get("ink", []))
        self._run = []                 # 目前正在畫的一筆 (紙面點)
        self._run_h = None
        self.crash = []                # 壓太深的位置
        self._crashed = False

    def to_paper(self, rxy):
        return np.linalg.solve(self.A, np.asarray(rxy, float) - self.t)

    TIP_R = 0.9                        # 白板筆筆尖半徑:方塊間的小縫 (< 1.8 mm) 會被筆尖跨過去

    def surface(self, xy, r=None):
        """紙面座標 xy 處筆尖碰到的表面高度 (mm):筆尖圓內最高的面。"""
        from .sim.scene import top
        r = self.TIP_R if r is None else r
        best = 0.0
        for c in self.scene["cubes"]:
            th = math.radians(c["yaw"])
            dx, dy = xy[0] - c["x"], xy[1] - c["y"]
            lx = math.cos(th) * dx + math.sin(th) * dy          # 方塊自己的座標
            ly = -math.sin(th) * dx + math.cos(th) * dy
            a = c["size"] / 2
            ex, ey = max(0.0, abs(lx) - a), max(0.0, abs(ly) - a)
            if ex * ex + ey * ey <= r * r:
                best = max(best, top(c))
        return best

    def gap(self, xyz):
        """筆尖到表面的距離 (mm,負 = 壓進去)。"""
        p = self.to_paper(xyz[:2])
        return float(xyz[2] - self.z0 - self.surface(p))

    def sample(self, xyz):
        p = self.to_paper(xyz[:2])
        s = self.surface(p)
        g = float(xyz[2] - self.z0 - s)
        if g <= 0.15:
            if g < -4.0 and not self._crashed:
                self._crashed = True
                self.crash.append(p.tolist())
                raise CollisionError(f"模擬:筆尖壓進表面 {-g:.1f} mm (紙面 {p[0]:.0f}, {p[1]:.0f}),撞到東西了")
            if self._run and self._run_h is not None and abs(self._run_h - s) > 1.0:
                self._flush()
            self._run_h = s
            if not self._run or np.linalg.norm(np.asarray(self._run[-1]) - p) >= 0.25:
                self._run.append(p.tolist())
        else:
            self._crashed = False
            self._flush()

    def _flush(self):
        if self._run:
            pts = self._run if len(self._run) > 1 else [self._run[0], (np.asarray(self._run[0]) + 0.3).tolist()]
            self.ink.append({"pts": pts, "h": self._run_h, "color": self.pen_color, "width": 1.8})
        self._run, self._run_h = [], None

    def snapshot_scene(self):
        self._flush()
        return dict(self.scene, ink=list(self.ink))


class SimCamera:
    """用 sim/render.py 畫出 RealSense 會看到的彩色 + 深度 (含深度模糊與雜訊)。
    arm_pose_fn() 回傳目前手臂位姿 -> 相機跟著手臂動 (eye-in-hand)。"""

    def __init__(self, world, arm_pose_fn=None, home=None, seed=0):
        self.world, self.arm_pose_fn, self.home, self.seed = world, arm_pose_fn, home, seed
        self.n = 0

    def open(self):
        pass

    def close(self):
        pass

    def grab(self, n_depth=1):
        from .sim.render import render
        off = np.zeros(3)
        if self.arm_pose_fn is not None and self.home is not None:
            p = np.asarray(self.arm_pose_fn()[:3], float)
            d = p - np.asarray(self.home[:3], float)
            dxy = np.linalg.solve(self.world.A, d[:2])          # 手臂位移 -> 紙面位移
            off = np.array([dxy[0], dxy[1], -d[2]])              # 紙面 z 朝下 (相機在 z<0)
        self.n += 1
        img, depth, K = render(self.world.snapshot_scene(), cam_offset=off, seed=self.seed + self.n)
        return Snapshot(img, depth, K, {"source": "sim", "scene": self.world.scene.get("name"),
                                        "cam_offset_mm": off.tolist()})
