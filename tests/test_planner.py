# -*- coding: utf-8 -*-
import numpy as np

from cubestitch import config, planner


def _det(seams, groups=None):
    return {"seams": seams, "steps": [], "groups": groups or [{"id": 0, "level": 30.0, "outline": []}]}


def _seam(i, p0, p1, ends=("edge", "edge"), h=30.0):
    return {"id": i, "p0": list(p0), "p1": list(p1), "h": h, "group": 0, "ends": list(ends)}


CAL = {"A": [[0.0, -1.0], [-1.0, 0.0]], "t": [620.0, 66.0], "z_touch": 470.0}


def test_collinear_merge_cross():
    """2x2 的十字縫:四段 -> 兩條直線。"""
    s = [_seam(0, (100, 100), (130, 100), ("edge", "junction")), _seam(1, (130, 100), (160, 100), ("junction", "edge")),
         _seam(2, (130, 70), (130, 100), ("edge", "junction")), _seam(3, (130, 100), (130, 130), ("junction", "edge"))]
    pl = planner.plan(_det(s), CAL, config.DEFAULTS)
    assert len(pl["strokes"]) == 2
    assert all(len(st["paper"]) == 2 for st in pl["strokes"])
    assert sorted(round(st["length_mm"]) for st in pl["strokes"]) == [57, 57]    # 60 - 2 x 1.5 內縮


def test_corner_chain_and_z():
    """L 形縫 -> 一條折線 (不抬筆),高度 = z_touch + h − press。"""
    s = [_seam(0, (100, 100), (130, 100)), _seam(1, (130, 100.5), (130, 130))]
    pl = planner.plan(_det(s), CAL, dict(config.DEFAULTS, press_mm=0.5))
    assert len(pl["strokes"]) == 1
    st = pl["strokes"][0]
    assert len(st["robot"]) == 3
    for p in st["robot"]:
        assert abs(p[2] - (470.0 + 30.0 - 0.5)) < 1e-6
    r = np.array(st["robot"][1][:2])
    assert np.allclose(r, [620 - 100.25, 66 - 130], atol=0.5)
    assert pl["z_safe"] >= 470 + 30 + 39


def test_wall_clearance():
    """縫的一端接到更高的方塊 -> 那一端留 wall_clear_mm。"""
    tall = {"id": 1, "level": 60.0, "outline": [[[130, 80], [160, 80], [160, 120], [130, 120]]]}
    s = [_seam(0, (100, 100), (130, 100))]
    pl = planner.plan(_det(s, [{"id": 0, "level": 30.0, "outline": []}, tall]), CAL,
                      dict(config.DEFAULTS, wall_clear_mm=9.0))
    xs = [p[0] for p in pl["strokes"][0]["paper"]]
    assert max(xs) <= 121.5
    assert pl["wall_cut_mm"] > 7    # 9 mm − 已經內縮的 1.5 mm


def test_feedback_applied():
    s = [_seam(0, (100, 100), (130, 100))]
    mem = {"xy_offset": [{"d": [1.0, -2.0]}], "height_bias": [{"dz": 0.7}]}
    pl = planner.plan(_det(s), CAL, dict(config.DEFAULTS, press_mm=0.0), mem)
    assert pl["xy_offset"] == [1.0, -2.0]
    assert abs(pl["strokes"][0]["robot"][0][2] - 500.7) < 1e-6


def test_densify_keeps_corners():
    pts = [[0, 0, 0], [10, 0, 0], [10, 5, 0]]
    d = planner.densify(pts, 2.0)
    assert [10, 0, 0] in [list(map(float, p)) for p in d]
    assert d[-1] == [10.0, 5.0, 0.0]
