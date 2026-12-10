# -*- coding: utf-8 -*-
"""
校正紙 (四角 AprilTag 36h11) 的座標系:影像像素 <-> 紙面 mm,含高度視差修正。

紙面座標:原點在紙的一角,x / y 依版面檔 (assets/lab_sheet_layout.json),z 軸指向桌面
(所以高出紙面 h mm 的點 z = -h)。相機在紙的上方 (z < 0)。

  pf = PaperFrame()
  pf.detect(bgr)                     # 找 4 個 tag,擬合單應 + PnP 估相機位置
  pf.pix_to_paper(uv, h)             # 像素 -> 紙面 mm (該點高出紙面 h mm)
  pf.paper_to_pix(xy, h)             # 紙面 mm -> 像素

同時支援 OpenCV 4.6 (舊 aruco API) 與 4.7+ (ArucoDetector)。
"""
import itertools
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LAYOUT = os.path.join(os.path.dirname(HERE), "assets", "lab_sheet_layout.json")
# D435i 彩色內參 @1280x720 (實驗室那台,沒有快照內參時才用)
DEFAULT_K = np.array([[911.49, 0.0, 638.875], [0.0, 911.71, 364.43], [0.0, 0.0, 1.0]])
FAMILIES = {"36h11": cv2.aruco.DICT_APRILTAG_36h11, "25h9": cv2.aruco.DICT_APRILTAG_25h9,
            "16h5": cv2.aruco.DICT_APRILTAG_16h5, "5x5_100": cv2.aruco.DICT_5X5_100,
            "4x4_50": cv2.aruco.DICT_4X4_50}
ARUCO_LAYOUT = os.path.join(os.path.dirname(HERE), "assets", "aruco_board_layout.json")


def active_layout():
    """目前工作台的版面檔:設定 board = sheet (護貝紙 AprilTag) 或 aruco (最早的四角 ArUco 工作台)。
    ArUco 工作台用掃描校正「學到」的版面 (data/aruco_board_learned.json);還沒學過就用名目版面。"""
    from .. import config
    if config.settings().get("board") == "aruco":
        learned = config.learned_board_path()
        return learned if os.path.isfile(learned) else ARUCO_LAYOUT
    return DEFAULT_LAYOUT


def square_obj(L):
    """單一 tag 的角點 (tag 自己的座標,mm),順序 = OpenCV 偵測到的角點順序 (SOLVEPNP_IPPE_SQUARE 規定)。"""
    h = L / 2.0
    return np.float32([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])


def single_tag_poses(bgr, family, tag_mm, K, dist=None, ids=None):
    """每個 tag 各自 PnP (不需要知道 tag 在板上的位置)。
    回傳 {id: {"px": 4x2 像素, "X": 4x3 角點在相機座標 (mm), "R", "t", "reproj_px"}}。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    K = K_from(K)
    dist = np.zeros(5) if dist is None else np.asarray(dist, float)
    corners, found, _ = make_detector(family)(gray)
    out = {}
    obj = square_obj(tag_mm)
    for c, i in zip(corners, found if found is not None else []):
        i = int(np.ravel(i)[0])
        if (ids is not None and i not in ids) or i in out:
            continue
        img = np.asarray(c, np.float64).reshape(4, 2)
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        X = (R @ obj.T.astype(float)).T + tvec.ravel()
        pr, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        out[i] = {"px": img, "X": X, "R": R, "t": tvec.ravel(), "reproj_px": float(np.abs(pr.reshape(4, 2) - img).max())}
    return out


def make_detector(family):
    d = cv2.aruco.getPredefinedDictionary(FAMILIES[family])
    if hasattr(cv2.aruco, "ArucoDetector"):
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(d, p)
        return lambda g: det.detectMarkers(g)
    p = cv2.aruco.DetectorParameters_create()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return lambda g: cv2.aruco.detectMarkers(g, d, parameters=p)


def marker_image(family, tag_id, px):
    d = cv2.aruco.getPredefinedDictionary(FAMILIES[family])
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(d, int(tag_id), int(px))
    return cv2.aruco.drawMarker(d, int(tag_id), int(px))


def K_from(intr):
    """快照的內參 dict (fx, fy, ppx, ppy) 或 3x3 -> 3x3 矩陣。"""
    if intr is None:
        return DEFAULT_K.copy()
    if isinstance(intr, dict):
        return np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1]], float)
    return np.asarray(intr, float).reshape(3, 3)


class PaperFrame:
    def __init__(self, layout=None, K=None, dist=None):
        layout = layout or active_layout()
        self.layout_path = layout
        with open(layout, encoding="utf-8") as f:
            self.layout = json.load(f)
        self.K = K_from(K)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, float)
        self._detect = make_detector(self.layout["family"])
        self.W, self.H = self.layout["paper_mm"]
        self.ok = False
        self.missing, self.found = [], {}
        self.rms_mm = None

    # ---------------------------------------------------------------- 偵測
    def detect(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        corners, ids, _ = self._detect(gray)
        cands = {}
        for c, i in zip(corners, ids if ids is not None else []):
            cands.setdefault(int(np.ravel(i)[0]), []).append(np.asarray(c).reshape(4, 2))
        need = [t["id"] for t in self.layout["tags"]]
        self.found = {i: v[0] for i, v in cands.items()}
        self.missing = [i for i in need if i not in cands]
        self.ok = False
        if self.missing:
            return False
        obj = np.float32([p for t in self.layout["tags"] for p in t["corners_mm"]])
        best = None
        # 畫面裡可能有別張紙印著同 ID 的 tag:所有組合都試,取殘差最小的
        for combo in itertools.product(*[cands[i] for i in need]):
            img = np.float32([p for c in combo for p in c.tolist()])
            H, _ = cv2.findHomography(img, obj, 0)
            if H is None:
                continue
            proj = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H).reshape(-1, 2)
            rms = float(np.sqrt(np.mean(np.sum((proj - obj) ** 2, axis=1))))
            if best is None or rms < best[0]:
                best = (rms, H, img, combo)
        if best is None:
            return False
        self.rms_mm, self.H0, self.img_pts, combo = best
        self.found = dict(zip(need, combo))
        self.H0inv = np.linalg.inv(self.H0)
        if self.rms_mm > 3.0:
            return False
        obj3 = np.hstack([obj, np.zeros((len(obj), 1), np.float32)])
        ok, rvec, tvec = cv2.solvePnP(obj3, self.img_pts, self.K, self.dist, flags=cv2.SOLVEPNP_ITERATIVE)
        R, _ = cv2.Rodrigues(rvec)
        self.R, self.tvec = R, tvec.ravel()
        C = (-R.T @ tvec).ravel()
        self.cam_center = C
        self.cam_xy = C[:2]
        self.cam_h = float(-C[2])
        axis = R.T @ np.array([0.0, 0.0, 1.0])
        self.tilt_deg = float(np.degrees(np.arccos(np.clip(abs(axis[2]), 0, 1))))
        self.ok = bool(ok and self.cam_h > 50)
        return self.ok

    def describe(self):
        if not self.ok:
            return f"校正紙 tag 不完整 (缺 {self.missing},看到 {sorted(self.found)})"
        return f"tag 4/4,殘差 {self.rms_mm:.2f} mm,相機離紙 {self.cam_h:.0f} mm,傾斜 {self.tilt_deg:.1f}°"

    def tag_corner_pixels(self):
        return {int(k): np.asarray(v).tolist() for k, v in self.found.items()}

    # ---------------------------------------------------------------- 換算
    def _scale(self, h):
        return 1.0 - np.asarray(h, float) / self.cam_h

    def pix_to_paper(self, uv, h=0.0):
        uv = np.float32(uv).reshape(-1, 1, 2)
        q0 = cv2.perspectiveTransform(uv, self.H0).reshape(-1, 2).astype(float)
        s = self._scale(h)
        s = s.reshape(-1, 1) if np.ndim(s) else s
        return self.cam_xy + (q0 - self.cam_xy) * s

    def paper_to_pix(self, xy, h=0.0):
        xy = np.asarray(xy, float).reshape(-1, 2)
        s = self._scale(h)
        s = s.reshape(-1, 1) if np.ndim(s) else s
        q0 = self.cam_xy + (xy - self.cam_xy) / s
        return cv2.perspectiveTransform(np.float32(q0).reshape(-1, 1, 2), self.H0inv).reshape(-1, 2)

    def mm_per_pixel(self, h=0.0):
        c = np.array([[self.W / 2, self.H / 2], [self.W / 2 + 10, self.H / 2]])
        p = self.paper_to_pix(c, h)
        return 10.0 / float(np.linalg.norm(p[1] - p[0]))

    def drawable_box(self, margin=10.0):
        """tag 內緣再縮 margin 的紙面長方形 (x0, y0, x1, y1)。"""
        xs = [c[0] for t in self.layout["tags"] for c in t["corners_mm"]]
        ys = [c[1] for t in self.layout["tags"] for c in t["corners_mm"]]
        tag = self.layout["tag_mm"]
        return (min(xs) + tag + margin, min(ys) + tag + margin, max(xs) - tag - margin, max(ys) - tag - margin)

    def rectify(self, img, box, ppm, h=0.0, interp=cv2.INTER_LINEAR, border=0):
        """把影像在高度 h 的平面上正射成紙面格點 (box = x0, y0, x1, y1 mm;ppm = 每 mm 幾格)。
        回傳 (影像, 格點 -> 紙面的換算函式)。"""
        x0, y0, x1, y1 = box
        W, H = int(np.ceil((x1 - x0) * ppm)), int(np.ceil((y1 - y0) * ppm))
        gx, gy = np.meshgrid((np.arange(W) + 0.5) / ppm + x0, (np.arange(H) + 0.5) / ppm + y0)
        hh = h if np.ndim(h) == 0 else np.asarray(h, float).ravel()
        pix = self.paper_to_pix(np.stack([gx.ravel(), gy.ravel()], 1), hh).reshape(H, W, 2).astype(np.float32)
        out = cv2.remap(img, pix[..., 0], pix[..., 1], interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border)
        return out, OrthoGrid(x0, y0, ppm, W, H)


class OrthoGrid:
    """正射格點 <-> 紙面 mm。"""

    def __init__(self, x0, y0, ppm, W, H):
        self.x0, self.y0, self.ppm, self.W, self.H = float(x0), float(y0), float(ppm), int(W), int(H)

    def to_paper(self, ij):
        ij = np.asarray(ij, float).reshape(-1, 2)
        return np.stack([self.x0 + (ij[:, 0] + 0.5) / self.ppm, self.y0 + (ij[:, 1] + 0.5) / self.ppm], 1)

    def to_grid(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.stack([(xy[:, 0] - self.x0) * self.ppm - 0.5, (xy[:, 1] - self.y0) * self.ppm - 0.5], 1)

    def box(self):
        return (self.x0, self.y0, self.x0 + self.W / self.ppm, self.y0 + self.H / self.ppm)
