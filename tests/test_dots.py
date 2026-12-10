# -*- coding: utf-8 -*-
"""只點關鍵點 (測試模式):規則、筆不在表面上拖、檢查量得出故意加的偏移。"""
import numpy as np

from test_flow import app, _run, _errors   # noqa: F401  (共用 fixture:模擬操作員)


def test_key_point_rules():
    from cubestitch.planner import key_points
    P = [[0, 0], [50, 0], [50, 30]]                     # L 形:50 + 30 mm
    kp = key_points(P, [10, 10, 10], spacing=20)
    kinds = [k for _, _, k in kp]
    assert kinds[0] == "end" and kinds[-1] == "end" and kinds.count("corner") == 1
    xy = np.array([q for q, _, _ in kp])
    gaps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    assert gaps.max() <= 20.0 + 1e-6 and gaps.min() >= 3.0
    assert len(kp) == 1 + 2 + 1 + 1 + 1                 # 起點、2 中間點、轉角、1 中間點、終點
    assert len(key_points([[0, 0], [4, 0]], [5, 5], spacing=20)) == 2     # 4 mm:兩端各一點
    assert len(key_points([[0, 0], [2, 0]], [5, 5], spacing=20)) == 1     # < 3 mm:合成一點


def test_dots_no_drag_and_measures_offset(app):
    from cubestitch import config
    _run(app, "calibrate")
    assert not _errors(app)
    m = config.memory()
    cal = m["calibration"]
    cal["t"] = [cal["t"][0] + 1.5, cal["t"][1]]       # 故意偏 1.5 mm (手臂 x),看檢查量不量得出來
    m["calibration"] = cal
    config.save_memory(m)
    config.update_settings({"draw_style": "dots", "sim_scene": "grid2x2", "use_feedback": False})
    app.reset_hardware()
    _run(app, "stitch")
    assert not _errors(app), _errors(app)
    pl = app.result["plan"]
    assert pl["style"] == "dots" and app.result["report"]["mode_used"] == "dots"
    ck = app.result["check"]
    assert ck["found"] == ck["n"] == pl["n_dots"] >= 5
    A = np.asarray(cal["A"], float)
    e_robot = A @ np.asarray(ck["offset_paper"], float)
    assert abs(np.linalg.norm(e_robot) - 1.5) < 0.5, e_robot
    assert ck["spread_mm"] < 0.5
    # 筆只垂直點下去:每個墨跡都只是一個點 (沒有拖出線)
    for k in app.world.ink:
        P = np.asarray(k["pts"], float)
        assert np.linalg.norm(P.max(0) - P.min(0)) < 0.8
    assert not app.world.crash
