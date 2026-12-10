# -*- coding: utf-8 -*-
"""
模擬場景:校正紙上任意擺放的立方體 (可並排、錯位、旋轉、疊高、頂面有圖案)。座標一律是紙面 mm。

cube = {"x", "y": 中心, "size": 邊長, "h": 高 (預設 = size), "z0": 底面高度 (疊在別的方塊上),
        "yaw": 繞垂直軸轉角 (度), "color": [B, G, R], "pattern": plain / star / letter:X / stripes / dots / grain}
"""
import copy
import json
import math
import os

import numpy as np

COLORS = {
    "blue": [150, 70, 20], "orange": [30, 140, 235], "red": [40, 40, 200], "green": [60, 150, 40],
    "yellow": [40, 200, 235], "purple": [140, 50, 110], "wood": [120, 170, 210], "white": [225, 225, 225],
    "black": [40, 40, 40], "pink": [170, 120, 240], "teal": [140, 140, 20],
}


def cube(x, y, color="blue", size=30.0, h=None, z0=0.0, yaw=0.0, pattern="plain"):
    c = COLORS.get(color, color) if isinstance(color, str) else list(color)
    return {"x": float(x), "y": float(y), "size": float(size), "h": float(size if h is None else h), "z0": float(z0),
            "yaw": float(yaw), "color": [int(v) for v in c], "pattern": pattern}


def top(c):
    return c["z0"] + c["h"]


def corners(c):
    """頂面四角 (逆時針,紙面 mm)。"""
    a = c["size"] / 2
    th = math.radians(c["yaw"])
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    loc = np.array([[-a, -a], [a, -a], [a, a], [-a, a]])
    return loc @ R.T + [c["x"], c["y"]]


def exposed(scene):
    """頂面沒有被別的方塊壓住的方塊 index。"""
    cs = scene["cubes"]
    out = []
    for i, c in enumerate(cs):
        covered = any(j != i and abs(d["z0"] - top(c)) < 0.5 and
                      np.hypot(d["x"] - c["x"], d["y"] - c["y"]) < 0.6 * (c["size"] + d["size"]) / 2
                      for j, d in enumerate(cs))
        if not covered:
            out.append(i)
    return out


def _edges(c):
    p = corners(c)
    return [(p[k], p[(k + 1) % 4]) for k in range(4)]


def ground_truth(scene, gap_tol=1.5, level_tol=1.0, min_len=3.0):
    """理論上的頂面接縫 (同高) 與高低差邊 (不同高)。回傳 {"seams": [...], "steps": [...]}。"""
    cs = scene["cubes"]
    idx = exposed(scene)
    seams, steps = [], []
    for ii, i in enumerate(idx):
        for j in idx[ii + 1:]:
            a, b = cs[i], cs[j]
            for p0, p1 in _edges(a):
                ua = (p1 - p0) / np.linalg.norm(p1 - p0)
                na = np.array([ua[1], -ua[0]])                 # 往外的法向量 (逆時針頂點)
                if np.dot(na, p0 - [a["x"], a["y"]]) < 0:
                    na = -na
                for q0, q1 in _edges(b):
                    ub = (q1 - q0) / np.linalg.norm(q1 - q0)
                    if abs(ua[0] * ub[1] - ua[1] * ub[0]) > math.sin(math.radians(2)):
                        continue
                    d = float(np.dot(q0 - p0, na))
                    if not (-0.3 <= d <= gap_tol):
                        continue
                    s = sorted([0.0, float(np.dot(p1 - p0, ua))])
                    t = sorted([float(np.dot(q0 - p0, ua)), float(np.dot(q1 - p0, ua))])
                    lo, hi = max(s[0], t[0]), min(s[1], t[1])
                    if hi - lo < min_len:
                        continue
                    mid = p0 + na * d / 2
                    seg = [(mid + ua * lo).tolist(), (mid + ua * hi).tolist()]
                    rec = {"cubes": [i, j], "p0": seg[0], "p1": seg[1], "h": (top(a) + top(b)) / 2,
                           "h_pair": [top(a), top(b)]}
                    (seams if abs(top(a) - top(b)) <= level_tol else steps).append(rec)
    return {"seams": seams, "steps": steps}


# ---------------------------------------------------------------- 預設場景
def preset(name, seed=0):
    rng = np.random.default_rng(seed)
    g = 30.4                                                   # 方塊 30 mm + 約 0.4 mm 縫
    cx, cy = 150.0, 105.0
    if name == "photo_l":            # 使用者照片 3:兩藍上下 + 一橘錯位靠右
        cs = [cube(cx - 15, cy - 15, "blue", pattern="letter:V"), cube(cx - 15, cy + g - 15, "blue", pattern="grain"),
              cube(cx - 15 + g, cy - 15 + 8, "orange", pattern="letter:T")]
    elif name == "row3":             # 照片 2:一排三個
        cs = [cube(cx - g, cy, "blue", pattern="letter:V"), cube(cx, cy, "blue", pattern="letter:="),
              cube(cx + g, cy, "orange", pattern="letter:T")]
    elif name == "tower":            # 照片 1:疊三層 (頂面沒有接縫) + 旁邊兩個並排
        cs = [cube(cx - 50, cy, "blue"), cube(cx - 50, cy, "orange", z0=30), cube(cx - 50, cy, "blue", z0=60),
              cube(cx + 30, cy, "red", pattern="star"), cube(cx + 30 + g, cy, "green")]
    elif name == "grid2x2":
        cs = [cube(cx - g / 2, cy - g / 2, "red", pattern="star"), cube(cx + g / 2, cy - g / 2, "yellow"),
              cube(cx - g / 2, cy + g / 2, "blue", pattern="dots"), cube(cx + g / 2, cy + g / 2, "blue")]
    elif name == "rotated":          # 整組轉 23 度的 L 形 + 一個單獨的
        th = math.radians(23)
        u, v = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
        base = np.array([cx - 20, cy])
        cols = ["purple", "yellow", "teal"]
        cs = [cube(*(base + u * g * k), cols[k], yaw=23, pattern=["plain", "stripes", "letter:A"][k]) for k in range(3)]
        cs.append(cube(*(base + v * g * 1), "pink", yaw=23))
        cs.append(cube(cx + 85, cy + 40, "orange", yaw=-10))
    elif name == "steps":            # 高低差:一高一矮並排 (高低差邊不畫) + 兩個矮的並排 (要畫)
        cs = [cube(cx - 40, cy, "blue"), cube(cx - 40 + g, cy, "orange", size=30, h=30),
              cube(cx - 40 + g, cy, "red", z0=30), cube(cx - 40 + 2 * g, cy, "green"),
              cube(cx - 40, cy + g, "yellow", pattern="letter:B")]
    elif name == "empty":            # 桌上沒有方塊 (12-10 實機:看一看當掉過)
        cs = []
    elif name == "random":
        cs = random_scene(rng)
    else:
        raise KeyError(name)
    return {"name": name, "cubes": cs, "ink": []}


PRESETS = ["photo_l", "row3", "tower", "grid2x2", "rotated", "steps", "random"]


def random_scene(rng, n_groups=None):
    """1~3 群,每群在格子上隨機長出 1~5 個方塊 (同群同角度),偶爾疊一層。"""
    pats = ["plain", "plain", "star", "letter:A", "letter:7", "stripes", "dots", "grain"]
    names = [k for k in COLORS if k not in ("white", "black")]
    cs, occupied = [], []
    n_groups = n_groups or int(rng.integers(1, 4))
    for _ in range(n_groups):
        for _try in range(40):
            yaw = float(rng.choice([0.0, 0.0, rng.uniform(-40, 40)]))
            ox, oy = rng.uniform(95, 205), rng.uniform(75, 135)
            th = math.radians(yaw)
            u, v = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
            cells = [(0, 0)]
            for _k in range(int(rng.integers(0, 5))):
                a, b = cells[int(rng.integers(len(cells)))]
                d = [(1, 0), (-1, 0), (0, 1), (0, -1)][int(rng.integers(4))]
                if (a + d[0], b + d[1]) not in cells:
                    cells.append((a + d[0], b + d[1]))
            g = 30.0 + rng.uniform(0.1, 0.8)
            shift = rng.uniform(0, 15) if rng.random() < 0.3 else 0.0   # 錯位
            pts = [np.array([ox, oy]) + u * g * a + v * (g * b + (shift if a % 2 else 0)) for a, b in cells]
            ok = all(25 < p[0] < 270 and 55 < p[1] < 160 for p in pts) and \
                all(np.hypot(*(p - q)) > 48 for p in pts for q in occupied)
            if ok:
                break
        else:
            continue
        for p in pts:
            cs.append(cube(p[0], p[1], str(rng.choice(names)), yaw=yaw, pattern=str(rng.choice(pats))))
            occupied.append(p)
        if rng.random() < 0.35:
            b = cs[-1]
            cs.append(cube(b["x"], b["y"], str(rng.choice(names)), yaw=yaw, z0=top(b), pattern=str(rng.choice(pats))))
    return cs


def save(scene, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(scene, f, ensure_ascii=False, indent=1)


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def with_ink(scene, strokes):
    s = copy.deepcopy(scene)
    s["ink"] = list(s.get("ink", [])) + strokes
    return s
