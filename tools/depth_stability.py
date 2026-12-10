# -*- coding: utf-8 -*-
"""
深度穩不穩?用同一個場景、同一個 home 位姿拍的好幾張 (每張已是 15 幀逐像素中位數) 比較:

  - 單張的空間雜訊:紙面平面擬合殘差 (rms)
  - 張與張之間的浮動:同一像素的高度差 (中位數、95%)、整張平均偏移
  - 方塊頂面高度在各張的差 (有方塊時)

資料:Delta_Arm 的 runs/<id> (唯讀),只用同一個 run 裡在 home 拍的快照 (手臂離開又回來,重複定位 ~0.02 mm)。

  python tools/depth_stability.py <Delta_Arm>/DRV-Modbus/runs/20261209-165321_pen_sheet
  python tools/depth_stability.py --all <Delta_Arm>/DRV-Modbus/runs       # 所有有 >=2 張 home 快照的 run
"""
import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cubestitch.snapshot import load  # noqa: E402
from cubestitch.vision.height import height_map  # noqa: E402
from cubestitch.vision.paper import PaperFrame, K_from, DEFAULT_LAYOUT  # noqa: E402


def home_names(run):
    with open(os.path.join(run, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return [s["name"] for s in meta.get("snapshots", []) if s.get("depth") and s["name"].startswith("home")]


def analyze(run):
    names = home_names(run)
    if len(names) < 2:
        return None
    snaps, Hs, stats, mask = {}, {}, {}, None
    for n in names:
        sn = load(run, n)
        pf = PaperFrame(layout=DEFAULT_LAYOUT, K=K_from(sn.K))
        if not pf.detect(sn.color):
            continue
        H, st = height_map(sn.depth_mm, pf.K, pf)
        x0, y0, x1, y1 = pf.drawable_box(margin=5.0)
        import cv2
        poly = pf.paper_to_pix([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        m = np.zeros(H.shape, np.uint8)
        cv2.fillConvexPoly(m, np.int32(np.round(poly)), 1)
        mask = m > 0 if mask is None else mask & (m > 0)
        snaps[n], Hs[n], stats[n] = sn, H, st
    if len(Hs) < 2:
        return None
    out = {"run": os.path.basename(run), "shots": {n: {"paper_rms_mm": round(stats[n]["paper_rms_mm"], 3),
                                                          "cam_to_plane_mm": round(stats[n]["cam_to_plane_mm"], 1)}
                                                      for n in Hs}, "pairs": []}
    for a, b in itertools.combinations(Hs, 2):
        d = (Hs[a] - Hs[b])[mask]
        d = d[np.isfinite(d)]
        flat = mask & np.isfinite(Hs[a]) & (np.abs(Hs[a]) < 2.0)          # 紙面 (不含方塊)
        raised = mask & np.isfinite(Hs[a]) & (Hs[a] > 5.0)                 # 方塊頂面 / 高出來的東西
        rec = {"a": a, "b": b, "n_px": int(d.size), "mean_mm": round(float(np.mean(d)), 3),
               "median_abs_mm": round(float(np.median(np.abs(d))), 3),
               "p95_abs_mm": round(float(np.percentile(np.abs(d), 95)), 3)}
        if raised.sum() > 500:
            rd = (Hs[a] - Hs[b])[raised]
            rd = rd[np.isfinite(rd)]
            rec["raised_median_diff_mm"] = round(float(np.median(rd)), 3)
            rec["raised_level_mm"] = [round(float(np.nanmedian(Hs[a][raised])), 2),
                                      round(float(np.nanmedian(Hs[b][raised])), 2)]
        fd = (Hs[a] - Hs[b])[flat]
        rec["paper_p95_abs_mm"] = round(float(np.percentile(np.abs(fd[np.isfinite(fd)]), 95)), 3)
        out["pairs"].append(rec)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    runs = sorted(glob.glob(os.path.join(a.path, "*"))) if a.all else [a.path]
    res = []
    for r in runs:
        try:
            o = analyze(r)
        except Exception as e:      # noqa: BLE001
            o = None
            print(f"{os.path.basename(r)}: 略過 ({e})")
        if o:
            res.append(o)
            print(json.dumps(o, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
