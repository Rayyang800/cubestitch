# -*- coding: utf-8 -*-
"""
用模擬場景 (有標準答案) 量接縫偵測的準確度。

  python -m cubestitch.sim.evaluate                    # 所有預設場景 + 20 個隨機場景
  python -m cubestitch.sim.evaluate --random 50 --save out_dir
"""
import argparse
import math
import os
import time

import numpy as np

from ..vision import cubes as V
from . import render as R
from . import scene as S


def seg_match(det, gt, ang_tol=6.0, off_tol=3.0):
    """接縫配對:方向差 < ang_tol、側向距離 < off_tol、沿線重疊 > 50%。回傳 (側向偏差, 端點誤差, 重疊比)。"""
    a0, a1 = np.asarray(det["p0"]), np.asarray(det["p1"])
    b0, b1 = np.asarray(gt["p0"]), np.asarray(gt["p1"])
    ua = (a1 - a0) / np.linalg.norm(a1 - a0)
    ub = (b1 - b0) / np.linalg.norm(b1 - b0)
    if abs(ua @ ub) < math.cos(math.radians(ang_tol)):
        return None
    n = np.array([-ub[1], ub[0]])
    off = max(abs((a0 - b0) @ n), abs((a1 - b0) @ n))
    if off > off_tol:
        return None
    ta = sorted([(a0 - b0) @ ub, (a1 - b0) @ ub])
    tb = [0.0, float(np.linalg.norm(b1 - b0))]
    ov = min(ta[1], tb[1]) - max(ta[0], tb[0])
    if ov < 0.5 * tb[1]:
        return None
    return {"offset": float(off), "end_err": float(max(abs(ta[0] - tb[0]), abs(ta[1] - tb[1]))),
            "overlap": float(ov / tb[1])}


def degrade_depth(dep, blur_px=5.0, noise_mm=0.6, seed=0):
    """把乾淨的深度 (Isaac) 變成像 RealSense:邊緣模糊 + 雜訊。"""
    import cv2
    rng = np.random.default_rng(seed)
    d = dep.astype(np.float32).copy()
    valid = d > 0
    d = cv2.GaussianBlur(np.where(valid, d, np.median(d[valid])), (0, 0), blur_px / 2)
    d += rng.normal(0, noise_mm, d.shape).astype(np.float32)
    d[~valid] = 0
    return d


def evaluate(scene, seed=0, params=None, snapshot=None):
    if snapshot is not None:
        img, dep, K = snapshot
    else:
        img, dep, K = R.render(scene, seed=seed)
    t0 = time.time()
    res = V.detect(img, dep, K, params=params)
    dt = time.time() - t0
    gt = S.ground_truth(scene)
    matches = []
    for g in gt["seams"]:
        m = coverage(res["seams"], g)
        if m["cover"] >= 0.75:
            matches.append(m)
    # 偵測到的接縫要落在某條標準答案上 (一條長線可以同時涵蓋兩條共線的標準答案)
    fp = 0
    for d in res["seams"]:
        if not _on_any(d, gt["seams"]):
            fp += 1
    return {"gt": len(gt["seams"]), "found": len(matches), "fp": fp, "matches": matches, "time": dt, "res": res,
            "img": img, "steps_gt": len(gt["steps"]), "steps_found": len(res["steps"])}


def coverage(dets, g, ang_tol=6.0, off_tol=3.0, step=0.5):
    """標準答案接縫 g 被偵測結果涵蓋的比例 + 側向偏差、端點誤差、高度誤差。"""
    b0, b1 = np.asarray(g["p0"], float), np.asarray(g["p1"], float)
    L = float(np.linalg.norm(b1 - b0))
    ub = (b1 - b0) / L
    nb = np.array([-ub[1], ub[0]])
    ts = np.arange(0, L + 1e-9, step)
    cov = np.zeros(len(ts), bool)
    offs, hs, lo, hi = [], [], np.inf, -np.inf
    for d in dets:
        a0, a1 = np.asarray(d["p0"], float), np.asarray(d["p1"], float)
        ua = (a1 - a0) / max(np.linalg.norm(a1 - a0), 1e-9)
        if abs(ua @ ub) < math.cos(math.radians(ang_tol)):
            continue
        o0, o1 = (a0 - b0) @ nb, (a1 - b0) @ nb
        ta = sorted([(a0 - b0) @ ub, (a1 - b0) @ ub])
        if max(abs(o0), abs(o1)) > off_tol or ta[1] < 0 or ta[0] > L:
            continue
        sel = (ts >= ta[0]) & (ts <= ta[1])
        if not sel.any():
            continue
        cov |= sel
        # 在 GT 範圍內的側向偏差 (線性內插)
        for t in (max(ta[0], 0), min(ta[1], L)):
            f = (t - ta[0]) / max(ta[1] - ta[0], 1e-9)
            offs.append(abs(o0 + (o1 - o0) * f) if (a0 - b0) @ ub <= (a1 - b0) @ ub else abs(o1 + (o0 - o1) * f))
        lo, hi = min(lo, ta[0]), max(hi, ta[1])
        hs.append(d["h"] - g["h"])
    end = max(abs(max(lo, 0) - 0), abs(min(hi, L) - L)) if np.isfinite(lo) else L
    # 端點:偵測如果超出 GT 範圍 (例如延伸到別的方塊上) 也要算誤差
    over = max(0.0, -lo) if np.isfinite(lo) else 0.0
    over = max(over, hi - L) if np.isfinite(hi) else over
    return {"cover": float(cov.mean()), "offset": float(max(offs)) if offs else 0.0,
            "end_err": float(max(end, 0.0)), "h_err": float(np.mean(hs)) if hs else 0.0, "overrun": float(over)}


def _on_any(d, gts, tol=3.0):
    a0, a1 = np.asarray(d["p0"], float), np.asarray(d["p1"], float)
    pts = [a0 + (a1 - a0) * f for f in np.linspace(0, 1, 9)]
    ok = 0
    for p in pts:
        for g in gts:
            b0, b1 = np.asarray(g["p0"], float), np.asarray(g["p1"], float)
            L = np.linalg.norm(b1 - b0)
            ub = (b1 - b0) / L
            nb = np.array([-ub[1], ub[0]])
            if abs((p - b0) @ nb) < tol and -tol <= (p - b0) @ ub <= L + tol:
                ok += 1
                break
    return ok >= 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=20)
    ap.add_argument("--save", default=None)
    ap.add_argument("--snapshots", default=None, help="資料夾:每個子資料夾 = 快照 + scene.json (例如 Isaac 渲染)")
    ap.add_argument("--blur", action="store_true", help="快照深度加 RealSense 等級的模糊與雜訊")
    a = ap.parse_args()
    import cv2
    rows = []
    if a.snapshots:
        from ..snapshot import load as load_snap
        scenes = []
        for d in sorted(os.listdir(a.snapshots)):
            f = os.path.join(a.snapshots, d)
            if os.path.isfile(os.path.join(f, "scene.json")):
                sn = load_snap(f)
                dep = degrade_depth(sn.depth_mm) if a.blur else sn.depth_mm
                scenes.append((d, S.load(os.path.join(f, "scene.json")), (sn.color, dep, sn.K)))
    else:
        scenes = [(n, S.preset(n), None) for n in S.PRESETS if n != "random"]
        scenes += [(f"random{i}", {"name": f"random{i}", "cubes": S.random_scene(np.random.default_rng(100 + i)),
                                   "ink": []}, None) for i in range(a.random)]
    for name, sc, snap in scenes:
        r = evaluate(sc, snapshot=snap)
        offs = [m["offset"] for m in r["matches"]]
        ends = [m["end_err"] for m in r["matches"]]
        hs = [m["h_err"] for m in r["matches"]]
        rows.append(r)
        print(f"{name:10s} 接縫 {r['found']}/{r['gt']}  誤報 {r['fp']}  側向 max {max(offs, default=0):.2f} mm  "
              f"端點 max {max(ends, default=0):.2f} mm  高度 {np.mean(hs) if hs else 0:+.2f} mm  "
              f"高低差 {r['steps_found']}/{r['steps_gt']}  {r['time']:.2f}s")
        if a.save:
            os.makedirs(a.save, exist_ok=True)
            cv2.imwrite(os.path.join(a.save, name + ".jpg"), V.overlay(r["img"], r["res"]))
    gt = sum(r["gt"] for r in rows)
    found = sum(r["found"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    offs = [m["offset"] for r in rows for m in r["matches"]]
    print(f"\n合計 召回 {found}/{gt} ({found / max(gt, 1) * 100:.1f}%)  誤報 {fp}  "
          f"側向偏差 平均 {np.mean(offs) if offs else 0:.2f} / 最大 {max(offs, default=0):.2f} mm")


if __name__ == "__main__":
    main()
