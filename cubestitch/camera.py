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
        self.note = None          # callable(訊息):斷線重連時通知 (網頁紀錄)

    def open(self):
        if self.pipe is not None:
            return
        import pyrealsense2 as rs
        w, h, fps = self.size
        pipe = rs.pipeline()
        prof, err = None, None
        # 接在 USB 2 時 1280x720 深度最高只有 6 fps,30 fps 會 "Couldn't resolve requests" -> 自動降到 6 fps。
        # 只是拍照慢一點 (每張約 2.5 秒);最好還是接 USB 3 (藍色孔 + 支援 USB 3 的線)。
        for f in dict.fromkeys((fps, 6)):
            for imu in (True, False):         # D435i 有 IMU:加速度計 = 重力方向 (掃描校正用來檢查相機姿態)
                cfg = rs.config()
                cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, f)
                cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, f)
                if imu:
                    cfg.enable_stream(rs.stream.accel)
                try:
                    prof = pipe.start(cfg)
                except RuntimeError as e:
                    err = e
                    continue
                self.has_imu, self.fps = imu, f
                break
            if prof is not None:
                break
        if prof is None:
            raise RuntimeError(f"RealSense 開不起來 ({w}x{h}): {err}")
        dev = prof.get_device()
        self.usb = dev.get_info(rs.camera_info.usb_type_descriptor) \
            if dev.supports(rs.camera_info.usb_type_descriptor) else "?"
        if self.fps != fps:
            print(f"[camera] RealSense 接在 USB {self.usb}:{w}x{h} 只能 {self.fps} fps (要 {fps} fps 請接 USB 3)")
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

    GRAB_TRIES = 3

    def _drop(self):
        """丟掉壞掉的連線 (stop 失敗也不管),下次 open() 重新連。"""
        p, self.pipe = self.pipe, None
        if p is not None:
            try:
                p.stop()
            except Exception:      # noqa: BLE001
                pass

    def _wait_device(self, timeout=15.0):
        """等相機重新出現在 USB 上。"""
        import pyrealsense2 as rs
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if len(rs.context().query_devices()) > 0:
                return True
            time.sleep(0.5)
        return False

    def _hardware_reset(self):
        import pyrealsense2 as rs
        try:
            for d in rs.context().query_devices():
                d.hardware_reset()
            time.sleep(3.0)                   # 重置後要重新列舉
        except Exception:      # noqa: BLE001
            pass

    def _say(self, msg):
        print("[camera] " + msg)
        if self.note:
            try:
                self.note(msg)
            except Exception:      # noqa: BLE001
                pass

    def grab(self, n_depth=15):
        """彩色取最後一張,深度取 n_depth 張的中位數 (0 = 無效)。
        USB 斷線 (12-10 實機:Device disconnected,之後 wait_for_frames cannot be called before start())
        -> 丟掉連線、等相機重新出現、重新連線再拍;最後一次先硬體重置相機。GRAB_TRIES 次都不行才報錯。"""
        last = None
        for i in range(self.GRAB_TRIES):
            try:
                self.open()
                snap = self._grab(n_depth)
                if i:
                    self._say("相機重新連線成功")
                return snap
            except RuntimeError as e:
                last = e
                self._drop()
                if i == self.GRAB_TRIES - 1:
                    break
                self._say(f"相機拍照失敗 ({e}),重新連線 {i + 1}/{self.GRAB_TRIES - 1}")
                if i == self.GRAB_TRIES - 2:
                    self._hardware_reset()
                self._wait_device()
                time.sleep(1.0)
        raise RuntimeError(f"RealSense 斷線,重新連線也失敗:{last}。檢查 USB 線 (手臂移動時有沒有被拉扯、接頭鬆了)、"
                           "換一個 USB 3 孔或拔掉重插,再按一次")

    def _grab(self, n_depth):
        import pyrealsense2 as rs
        color, stack, acc = None, [], []
        for _ in range(n_depth):
            raw = self.pipe.wait_for_frames()
            if self.has_imu:
                m = raw.first_or_default(rs.stream.accel)
                if m:
                    a = m.as_motion_frame().get_motion_data()
                    acc.append([a.x, a.y, a.z])
            fr = self.align.process(raw)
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
        meta = {"source": "realsense", "n_depth": len(stack), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "fps": self.fps, "usb": self.usb}
        if acc:
            meta["imu_accel"] = np.median(np.asarray(acc), 0).tolist()     # m/s^2,相機座標 (靜止時 = 往上的方向)
        return Snapshot(color, depth, self.K, meta)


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


def _polar(A):
    u, _, vt = np.linalg.svd(np.asarray(A, float))
    return u @ vt


def aruco_board():
    from .vision.paper import ARUCO_LAYOUT
    with open(ARUCO_LAYOUT, encoding="utf-8") as f:
        return ARUCO_LAYOUT, json.load(f)


def sim_truth_aruco(seed=7):
    """模擬「最早的 ArUco 工作台」:板面座標 (真實 mm) -> 手臂的真值,以及 home 相機相對板面的姿態。
    板子相對護貝紙的位置 (board_to_sheet) 借用實機 home 相機姿態;換算是純旋轉 (板面 mm = 手臂 mm)。"""
    with open(os.path.join(config.ASSETS, "home_camera.json"), encoding="utf-8") as f:
        hc = json.load(f)
    t = hc["true_paper_to_robot"]
    _, lay = aruco_board()
    bs = lay["board_to_sheet"]
    Rz = _rot(bs["deg"])
    sv = np.asarray(bs["s"], float)
    U = _polar(t["A"])
    k = float(np.sqrt(abs(np.linalg.det(np.asarray(t["A"], float)))))   # 護貝紙單位 -> mm (印刷比例)
    rng = np.random.default_rng(seed)
    A = U @ Rz
    tt = k * (U @ sv) + np.asarray(t["t"], float) + rng.normal(0, 1.0, 2) + [1.5, -2.0]
    Rz3 = np.eye(3)
    Rz3[:2, :2] = Rz
    Rc = np.asarray(hc["R_cam_from_paper"], float)
    tc = np.asarray(hc["t_cam_from_paper_mm"], float)
    cam = {"K": hc["K"], "R": Rc @ Rz3, "t": k * (Rc @ np.array([sv[0], sv[1], 0.0]) + tc)}
    return {"A": A.tolist(), "t": tt.tolist(), "z_touch": float(t["z_touch"]) + 0.8, "home": t["home"], "cam": cam}


class CollisionError(RuntimeError):
    pass


class SimWorld:
    """模擬場景 + 手臂軌跡 -> 紙上 / 方塊上的筆跡。"""

    PEN_COLOR = [150, 60, 25]          # BGR (藍色白板筆);校正可用任何顏色

    def __init__(self, scene, truth=None, pen_color=None, board="sheet"):
        self.board = board
        self.layout, self.cam, self.board_layout = None, None, None
        if board == "aruco":
            self.layout, self.board_layout = aruco_board()
            truth = truth or sim_truth_aruco()
            self.cam = truth["cam"]
            scene = _shift_scene(scene, self.board_layout.get("scene_shift_mm", (0, 0)))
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

    def board_point_robot(self, tag_id, corner=None):
        """ArUco 工作台:tag 的某個角 (或中心) 的真實手臂座標 (筆尖要去的地方)。"""
        t = next(t for t in self.board_layout["tags"] if t["id"] == tag_id)
        c = np.asarray(t["corners_mm"], float)
        b = c.mean(0) if corner is None else c[corner]
        return self.A @ b + self.t

    def imu(self, rng=None):
        """模擬 D435i 加速度計 (m/s^2,相机座標):靜止時量到的是「往上」的方向。"""
        R = np.asarray(self.cam["R"] if self.cam else _cam_R(), float)
        a = R @ np.array([0.0, 0.0, -9.81])                       # 紙面 / 板面 z 朝下 -> 往上 = -z
        rng = rng or np.random.default_rng()
        return (a + rng.normal(0, 0.03, 3) + np.array([0.04, -0.03, 0.02])).tolist()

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
            k = float(np.sqrt(abs(np.linalg.det(self.world.A))))   # 紙面單位 -> mm (護貝紙印刷比例)
            off = np.array([dxy[0], dxy[1], -d[2] / k])          # 紙面 z 朝下 (相機在 z<0)
        self.n += 1
        kw = {}
        if self.world.cam is not None:
            kw = {"cam": self.world.cam, "layout": self.world.layout}
        img, depth, K = render(self.world.snapshot_scene(), cam_offset=off, seed=self.seed + self.n, **kw)
        return Snapshot(img, depth, K, {"source": "sim", "scene": self.world.scene.get("name"),
                                        "cam_offset_mm": off.tolist(),
                                        "imu_accel": self.world.imu(np.random.default_rng(self.seed + self.n))})


def _cam_R():
    with open(os.path.join(config.ASSETS, "home_camera.json"), encoding="utf-8") as f:
        return json.load(f)["R_cam_from_paper"]


def _shift_scene(scene, d):
    import copy
    sc = copy.deepcopy(scene)
    for c in sc.get("cubes", []):
        c["x"] += d[0]
        c["y"] += d[1]
    for k in sc.get("ink", []):
        k["pts"] = [[p[0] + d[0], p[1] + d[1]] for p in k["pts"]]
    return sc
