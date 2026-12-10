# -*- coding: utf-8 -*-
"""視覺:模擬場景的接縫、實機照片 (Delta_Arm 的資料) 的頂面與校正記號。"""
import json
import os

import numpy as np
import pytest

from cubestitch.sim import evaluate as E
from cubestitch.sim import scene as S
from cubestitch.sim.render import far_bias
from cubestitch.snapshot import load
from cubestitch.vision import cubes
from cubestitch.vision.marks import find_marks, fit_affine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(ROOT, "samples")


@pytest.mark.parametrize("name", ["photo_l", "row3", "grid2x2", "rotated", "steps", "tower"])
def test_sim_seams(name):
    r = E.evaluate(S.preset(name))
    assert r["fp"] == 0
    assert r["found"] == r["gt"]
    for m in r["matches"]:
        assert m["offset"] < 2.0
        # home (相機離紙 ~506 mm) 的高度含模擬的遠距離偏差 (依 Delta_Arm 實測會量矮);縫合時近拍重量 (test_closeup)
        assert abs(m["h_err"] + far_bias(506.0)) < 1.0


def test_real_cube_snapshot():
    """實機:一顆 ~29 mm 的方塊,頂面有星星圖案 -> 一個平台、沒有接縫。"""
    s = load(os.path.join(SAMPLES, "real_cube"))
    r = cubes.detect(s.color, s.depth_mm, s.K)
    assert len(r["groups"]) == 1
    assert 26 < r["groups"][0]["level"] < 32
    assert r["seams"] == []


def test_real_pen_marks_any_color():
    """實機:Delta_Arm 畫的 9 個記號,用 Lab 色差找 (不限顏色),和 X 的結果差 < 1.5 mm,仿射殘差小。"""
    b = load(os.path.join(SAMPLES, "pen_sheet", "before"))
    a = load(os.path.join(SAMPLES, "pen_sheet", "after"))
    with open(os.path.join(SAMPLES, "pen_sheet", "x_marks.json"), encoding="utf-8") as f:
        ref = np.array(json.load(f)["marks_paper_mm"])
    found = find_marks(b.color, a.color, ref, K=b.K, radius=12.0)
    got = np.array([f["paper_mm"] for f in found if f["ok"]])
    assert len(got) >= 8
    d = np.linalg.norm(got - ref[[i for i, f in enumerate(found) if f["ok"]]], axis=1)
    assert d.max() < 1.5
    # 自己和自己擬合 (旋轉 + 平移任意) 殘差應該 ~0:確認擬合本身
    A0 = np.array([[0.0, -1.03], [-1.03, 0.0]])
    C = got @ A0.T + [620, 66]
    A, t, res = fit_affine(got, C)
    assert np.abs(res).max() < 1e-6
