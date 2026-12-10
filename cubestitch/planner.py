# -*- coding: utf-8 -*-
"""
接縫 (紙面 mm) -> 筆畫 (手臂座標)。

1. 共線、端點相接的接縫合併成一條直線 (例如 2x2 的十字縫:兩條長直線)
2. 端點相接、轉角的接縫串成折線 (L 形縫不用抬筆)
3. 接到外緣的端點內縮 end_trim_mm,筆不要掉出頂面
4. 最近鄰排序 (可反向走),減少空中移動
5. 換算:robot_xy = A·paper + t (+ 筆跡回饋的偏移);z = z_touch + h + 高度修正 − press
"""
import math

import cv2
import numpy as np

JOIN_MM = 2.5
COLLINEAR_DEG = 6.0
LEVEL_MM = 2.0


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def _segments(det, include_steps=False, step_offset=2.0):
    segs = []
    for s in det.get("seams", []):
        segs.append({"p0": np.array(s["p0"], float), "p1": np.array(s["p1"], float), "h": float(s["h"]),
                     "group": s.get("group"), "ids": [s.get("id")], "ends": list(s.get("ends", ["edge", "edge"])),
                     "kind": "seam"})
    if include_steps:
        groups = {g["id"]: g for g in det.get("groups", [])}
        for k, s in enumerate(det.get("steps", [])):
            lo = groups.get(s["low_group"])
            p0, p1 = np.array(s["p0"], float), np.array(s["p1"], float)
            n = _unit(np.array([-(p1 - p0)[1], (p1 - p0)[0]]))
            m = (p0 + p1) / 2
            if lo and lo["outline"]:
                poly = np.float32(lo["outline"][0])
                if cv2.pointPolygonTest(poly, tuple(map(float, m + n * 3)), False) < 0:
                    n = -n
            segs.append({"p0": p0 + n * step_offset, "p1": p1 + n * step_offset, "h": float(s["h_low"]),
                         "group": s["low_group"], "ids": [f"step{k}"], "ends": ["edge", "edge"], "kind": "step"})
    return segs


def _merge_collinear(segs):
    segs = [dict(s) for s in segs]
    changed = True
    while changed:
        changed = False
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                a, b = segs[i], segs[j]
                if abs(a["h"] - b["h"]) > LEVEL_MM:
                    continue
                ua, ub = _unit(a["p1"] - a["p0"]), _unit(b["p1"] - b["p0"])
                if abs(float(ua @ ub)) < math.cos(math.radians(COLLINEAR_DEG)):
                    continue
                # 側向距離
                if abs(_cross(ua, b["p0"] - a["p0"])) > JOIN_MM or abs(_cross(ua, b["p1"] - a["p0"])) > JOIN_MM:
                    continue
                ends_a = [(a["p0"], a["ends"][0]), (a["p1"], a["ends"][1])]
                ends_b = [(b["p0"], b["ends"][0]), (b["p1"], b["ends"][1])]
                ta = [float((p - a["p0"]) @ ua) for p, _ in ends_a]
                tb = [float((p - a["p0"]) @ ua) for p, _ in ends_b]
                if min(tb) > max(ta) + JOIN_MM or max(tb) < min(ta) - JOIN_MM:
                    continue            # 不相接 (中間有空隙)
                allp = ends_a + ends_b
                ts = ta + tb
                lo, hi = int(np.argmin(ts)), int(np.argmax(ts))
                h = (a["h"] * np.linalg.norm(a["p1"] - a["p0"]) + b["h"] * np.linalg.norm(b["p1"] - b["p0"])) / \
                    max(1e-6, np.linalg.norm(a["p1"] - a["p0"]) + np.linalg.norm(b["p1"] - b["p0"]))
                segs[i] = {"p0": allp[lo][0], "p1": allp[hi][0], "h": float(h), "group": a["group"],
                           "ids": a["ids"] + b["ids"], "ends": [allp[lo][1], allp[hi][1]],
                           "kind": a["kind"] if a["kind"] == b["kind"] else "seam"}
                del segs[j]
                changed = True
                break
            if changed:
                break
    return segs


def _chains(segs, chain_corners=True):
    """把端點相接的直線串成折線。只在「剛好兩條相接」的點串 (T / 十字交點不串,避免重複畫)。"""
    items = [{"pts": [s["p0"], s["p1"]], "h": [s["h"], s["h"]], "ends": list(s["ends"]), "ids": list(s["ids"]),
              "kind": s["kind"], "group": s["group"]} for s in segs]
    if not chain_corners:
        return items

    def endpoints():
        return [(k, e, it["pts"][0 if e == 0 else -1]) for k, it in enumerate(items) for e in (0, 1)]

    changed = True
    while changed:
        changed = False
        eps = endpoints()
        for k, e, p in eps:
            near = [(k2, e2) for k2, e2, q in eps if (k2, e2) != (k, e) and np.linalg.norm(q - p) <= JOIN_MM]
            # 交點附近還有別條線經過 (T 字) 就不串
            through = [it for k3, it in enumerate(items) if k3 != k and all(k3 != n[0] for n in near) and
                       _pt_seg(p, it["pts"]) <= JOIN_MM]
            if len(near) != 1 or through:
                continue
            k2, e2 = near[0]
            if k2 == k or abs(items[k]["h"][-1 if e else 0] - items[k2]["h"][-1 if e2 else 0]) > LEVEL_MM:
                continue
            a, b = items[k], items[k2]
            pa = a["pts"] if e == 1 else a["pts"][::-1]
            ha = a["h"] if e == 1 else a["h"][::-1]
            ea = a["ends"] if e == 1 else a["ends"][::-1]
            pb = b["pts"] if e2 == 0 else b["pts"][::-1]
            hb = b["h"] if e2 == 0 else b["h"][::-1]
            eb = b["ends"] if e2 == 0 else b["ends"][::-1]
            corner = (pa[-1] + pb[0]) / 2
            new = {"pts": pa[:-1] + [corner] + pb[1:], "h": ha[:-1] + [(ha[-1] + hb[0]) / 2] + hb[1:],
                   "ends": [ea[0], eb[1]], "ids": a["ids"] + b["ids"],
                   "kind": a["kind"] if a["kind"] == b["kind"] else "seam", "group": a["group"]}
            items = [it for i, it in enumerate(items) if i not in (k, k2)] + [new]
            changed = True
            break
    return items


def _pt_seg(p, pts):
    best = 1e9
    for a, b in zip(pts, pts[1:]):
        d = b - a
        t = np.clip(float((p - a) @ d) / max(1e-9, float(d @ d)), 0, 1)
        best = min(best, float(np.linalg.norm(a + t * d - p)))
    return best


def _trim(item, trim):
    pts = [np.array(p, float) for p in item["pts"]]
    for end in (0, 1):
        if item["ends"][end] != "edge" or trim <= 0:
            continue
        if end == 0:
            a, b = pts[0], pts[1]
        else:
            a, b = pts[-1], pts[-2]
        L = np.linalg.norm(b - a)
        new = a + (b - a) / max(L, 1e-9) * min(trim, 0.45 * L)
        if end == 0:
            pts[0] = new
        else:
            pts[-1] = new
    item["pts"] = pts
    return item


def _clear_walls(items, groups, clear, rise=3.0, step=0.5):
    """筆畫靠近比它高的平台 (牆) 的部分切掉:筆身比筆尖粗,太靠近高牆會撞到。回傳 (新 items, 被切掉的 mm)。"""
    out, cut = [], 0.0
    for it in items:
        h = float(np.mean(it["h"]))
        walls = [np.asarray(o, float) for g in groups if g["level"] > h + rise for o in g["outline"]]
        if not walls or clear <= 0:
            out.append(it)
            continue
        P = [np.asarray(p, float) for p in it["pts"]]
        dense, src = [], []
        for k, (a, b) in enumerate(zip(P, P[1:])):
            n = max(1, int(np.linalg.norm(b - a) / step))
            for i in range(n):
                dense.append(a + (b - a) * i / n)
                src.append(k)
        dense.append(P[-1])
        src.append(len(P) - 2)
        D = np.array(dense)
        safe = np.ones(len(D), bool)
        for W in walls:
            Wc = np.float32(W).reshape(-1, 1, 2)
            for i, q in enumerate(D):
                if safe[i] and cv2.pointPolygonTest(Wc, (float(q[0]), float(q[1])), True) > -clear:
                    safe[i] = False
        if safe.all():
            out.append(it)
            continue
        cut += float((~safe).sum() * step)
        i = 0
        while i < len(D):           # 每段連續安全的部分各成一筆
            if not safe[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(D) and safe[j + 1]:
                j += 1
            if (j - i) * step >= 3.0:
                pts = [D[i]] + [P[k + 1] for k in range(src[i], src[j]) if True] + [D[j]]
                ends = [it["ends"][0] if i == 0 else "wall", it["ends"][1] if j == len(D) - 1 else "wall"]
                out.append(dict(it, pts=pts, h=[h] * len(pts), ends=ends))
            i = j + 1
    return out, cut


def _order(items, start_xy):
    out, cur, left = [], np.asarray(start_xy, float), list(items)
    while left:
        best = None
        for k, it in enumerate(left):
            for rev in (False, True):
                p = it["pts"][-1] if rev else it["pts"][0]
                d = float(np.linalg.norm(p - cur))
                if best is None or d < best[0]:
                    best = (d, k, rev)
        _, k, rev = best
        it = left.pop(k)
        if rev:
            it = dict(it, pts=it["pts"][::-1], h=it["h"][::-1], ends=it["ends"][::-1])
        out.append(it)
        cur = it["pts"][-1]
    return out


def _median_vec(recs, key, n=8):
    vals = [r[key] for r in recs[-n:] if key in r]
    if not vals:
        return None
    return np.median(np.asarray(vals, float), axis=0)


class Mapping:
    """紙面 mm <-> 手臂 mm。"""

    def __init__(self, cal, xy_offset=(0.0, 0.0), z_bias=0.0):
        self.A = np.asarray(cal["A"], float)
        self.t = np.asarray(cal["t"], float)
        self.z_touch = float(cal["z_touch"])
        self.plane = cal.get("z_plane")             # 選用:[a, b, c] z = a*x + b*y + c (紙面座標)
        self.off = np.asarray(xy_offset, float)
        self.z_bias = float(z_bias)

    def to_robot(self, xy):
        return self.A @ np.asarray(xy, float) + self.t + self.off

    def to_paper(self, rxy):
        return np.linalg.solve(self.A, np.asarray(rxy, float) - self.t - self.off)

    def z_paper(self, xy):
        if self.plane:
            a, b, c = self.plane
            return float(a * xy[0] + b * xy[1] + c)
        return self.z_touch

    def z_contact(self, xy, h):
        return self.z_paper(xy) + float(h) + self.z_bias


def plan(det, cal, settings, mem=None):
    """det: cubes.detect / summary 的結果;cal: 校正 (A, t, z_touch);回傳可 JSON 的計畫。"""
    mem = mem or {}
    use_fb = settings.get("use_feedback", True)
    off = _median_vec(mem.get("xy_offset", []), "d") if use_fb else None
    # 下筆高度回饋只用「同一種量高度方式」記下的:home 直接量 vs 近拍重量差 ~1.7 mm (遠距離偏差)
    close = bool(det.get("close_look"))
    hb = [r for r in mem.get("height_bias", []) if bool(r.get("close", False)) == close]
    zb = _median_vec(hb, "dz") if use_fb else None
    mp = Mapping(cal, off if off is not None else (0, 0), float(zb) if zb is not None else 0.0)
    segs = _segments(det, settings.get("draw_steps", False))
    segs = _merge_collinear(segs)
    items = _chains(segs, chain_corners=True)
    items = [_trim(it, settings.get("end_trim_mm", 1.5)) for it in items]
    items, wall_cut = _clear_walls(items, det.get("groups", []), float(settings.get("wall_clear_mm", 9.0)))
    home = settings["home"]
    try:
        start = mp.to_paper(home[:2])
    except np.linalg.LinAlgError:
        start = np.zeros(2)
    items = _order(items, start)

    tops = [g["level"] for g in det.get("groups", [])] or [0.0]
    z_safe = mp.z_paper((0, 0)) + max(tops) + float(settings.get("clear_mm", 40.0))
    z_safe = min(z_safe, home[2])
    press = float(settings.get("press_mm", 0.5))
    rot = list(home[3:6])
    strokes = []
    for k, it in enumerate(items):
        P = [np.asarray(p, float) for p in it["pts"]]
        R = []
        for p, h in zip(P, it["h"]):
            rxy = mp.to_robot(p)
            zc = mp.z_contact(p, h)
            R.append([float(rxy[0]), float(rxy[1]), float(zc - press)] + rot)
        L = sum(float(np.linalg.norm(b - a)) for a, b in zip(P, P[1:]))
        dots = []
        for q, h, kind in key_points(P, it["h"], float(settings.get("dot_spacing_mm", 20.0))):
            rxy = mp.to_robot(q)
            zc = mp.z_contact(q, h)
            dots.append({"paper": q.round(2).tolist(), "h": round(h, 2), "kind": kind,
                         "robot": [round(float(rxy[0]), 3), round(float(rxy[1]), 3),
                                   round(float(zc - float(settings.get("dot_press_mm", 0.3))), 3)] + rot,
                         "z_contact": round(float(zc), 3)})
        strokes.append({"dots": dots, "id": k, "seams": it["ids"], "kind": it["kind"], "group": it["group"],
                        "paper": [p.round(2).tolist() for p in P], "h": [round(float(v), 2) for v in it["h"]],
                        "robot": [[round(v, 3) for v in r] for r in R], "length_mm": round(L, 1),
                        "z_contact": round(float(np.mean([r[2] for r in R]) + press), 3)})
    travel = 0.0
    cur = np.asarray(home[:2], float)
    for s in strokes:
        travel += float(np.linalg.norm(np.asarray(s["robot"][0][:2]) - cur))
        cur = np.asarray(s["robot"][-1][:2])
    return {"strokes": strokes, "z_safe": round(float(z_safe), 3), "home": list(home),
            "draw_mm": round(sum(s["length_mm"] for s in strokes), 1), "travel_mm": round(travel, 1),
            "style": settings.get("draw_style", "line"), "close_look": close, "n_dots": sum(len(s["dots"]) for s in strokes),
            "dot_hop_mm": float(settings.get("dot_hop_mm", 4.0)),
            "xy_offset": [round(float(v), 3) for v in mp.off], "z_bias": round(mp.z_bias, 3), "press_mm": press,
            "z_paper": round(mp.z_touch, 3), "calibration": cal.get("source", ""),
            "wall_cut_mm": round(wall_cut, 1)}


def key_points(P, H, spacing=20.0, merge=3.0):
    """「只點關鍵點」的規則 (一條筆畫,紙面座標 P、每點高度 H):
    1. 兩個端點 (已經過端點內縮、離高牆的處理,和畫線時下筆 / 抬筆的位置相同)
    2. 每個轉角 (串接起來的折點)
    3. 直線上平均插點,間距不超過 spacing mm (看得出整條線有沒有歪、有沒有轉一個角度)
    4. 太近 (< merge mm) 的點合併
    回傳 [(xy, h, kind)],kind = end / corner / mid。"""
    P = [np.asarray(p, float) for p in P]
    out = []
    for i, (a, b) in enumerate(zip(P, P[1:])):
        L = float(np.linalg.norm(b - a))
        if i == 0:
            out.append((a, float(H[0]), "end"))
        n = max(1, int(math.ceil(L / max(spacing, 1.0)))) if L > 2 * merge else 1
        for j in range(1, n):
            t = j / n
            out.append((a + (b - a) * t, float(H[i] + (H[i + 1] - H[i]) * t), "mid"))
        out.append((b, float(H[i + 1]), "end" if i == len(P) - 2 else "corner"))
    if len(P) == 1:
        out.append((P[0], float(H[0]), "end"))
    keep = []
    for q in out:
        if keep and np.linalg.norm(q[0] - keep[-1][0]) < merge:
            if q[2] == "end":
                keep[-1] = q
            continue
        keep.append(q)
    return keep


def densify(pts, step):
    """折線 -> 每 step mm 一點 (逐點模式)。保留轉角點。"""
    out = [list(pts[0])]
    for a, b in zip(pts, pts[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b[:3] - a[:3]))
        n = max(1, int(math.ceil(L / max(step, 0.2))))
        for i in range(1, n + 1):
            out.append((a + (b - a) * i / n).tolist())
    return out
