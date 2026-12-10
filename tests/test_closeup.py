# -*- coding: utf-8 -*-
"""近拍重量高度:模擬裡 home 會把頂面量矮 ~1.7 mm (依 Delta_Arm 實測的遠距離偏差),下降 150 mm 後要回到真值。"""
import time

import pytest


def _scan(app):
    app.start("scan")
    t0 = time.time()
    while app.job and time.time() - t0 < 120:
        time.sleep(0.05)
    assert app.job is None
    assert not [l["msg"] for l in app.logs if l["level"] == "error"]
    return app.result["detect"]


@pytest.fixture()
def plain_app(tmp_path, monkeypatch):
    monkeypatch.setattr("cubestitch.config.DATA", str(tmp_path))
    monkeypatch.setattr("cubestitch.config.RUNS", str(tmp_path / "runs"))
    from cubestitch import config, jobs
    config.update_settings({"mode": "sim", "sim_time_scale": 0.0, "touch": "auto", "sim_scene": "steps"})
    return jobs.App()


def _truth_levels(app):
    from cubestitch.sim import scene as S
    return sorted({S.top(c) for c in app.world.scene["cubes"]})


def _closest(v, xs):
    return min(xs, key=lambda x: abs(x - v))


def test_close_look_fixes_far_bias(plain_app):
    det = _scan(plain_app)
    cl = det["close_look"]
    assert cl["frame"] == "detected"                          # 護貝紙在近拍也看得到 4 個 tag
    truth = _truth_levels(plain_app)
    for g in cl["groups"]:
        t = _closest(g["close_mm"], truth)
        assert g["used"] and abs(g["close_mm"] - t) < 0.5
        assert t - g["home_mm"] > 1.0                          # home 量矮了
    for s in det["seams"]:                                    # 接縫高度跟著改
        assert abs(s["h"] - _closest(s["h"], truth)) < 0.5


def test_close_look_off(plain_app):
    from cubestitch import config
    config.update_settings({"look_close": False})
    det = _scan(plain_app)
    assert "close_look" not in det


def test_close_look_aruco_board(tmp_path, monkeypatch):
    """ArUco 工作台 (先掃描校正) 也要能近拍重量,高度一樣要準。"""
    from test_scan_calib import _run
    monkeypatch.setattr("cubestitch.config.DATA", str(tmp_path))
    monkeypatch.setattr("cubestitch.config.RUNS", str(tmp_path / "runs"))
    from cubestitch import config, jobs
    config.update_settings({"mode": "sim", "sim_time_scale": 0.0, "touch": "auto", "board": "aruco",
                            "sim_scene": "tower", "scan_reuse_pen": False})
    app = jobs.App()
    import threading
    q = app.subscribe()
    stop = threading.Event()

    def answer():
        while not stop.is_set():
            try:
                m = q.get(timeout=0.1)
            except Exception:   # noqa: BLE001
                continue
            if m["type"] == "prompt" and m["data"]:
                i = m["data"]["info"]
                g, xy = i.get("sim_gap"), i.get("sim_xy")
                if xy is not None and max(abs(v) for v in xy) > 0.1:
                    app.answer({"id": m["data"]["id"], "action": "nudge", "dx": xy[0], "dy": xy[1], "dz": 0})
                elif g is not None and abs(g) > 0.1:
                    app.answer({"id": m["data"]["id"], "action": "nudge", "dz": -g})
                else:
                    app.answer({"id": m["data"]["id"], "action": "ok"})
    threading.Thread(target=answer, daemon=True).start()
    try:
        _run(app, "calibrate_scan")
        det = _scan(app)
    finally:
        stop.set()
    cl = det["close_look"]
    truth = _truth_levels(app)
    for g in cl["groups"]:
        assert g["used"] and abs(g["close_mm"] - _closest(g["close_mm"], truth)) < 0.6, cl


def test_translated_frame_matches_detected():
    """近拍看不到 4 個 tag 時用 home 姿態 + 下降量推算座標:和真的偵測到的座標系比,像素差要很小。"""
    import numpy as np
    from cubestitch.camera import SimCamera, SimWorld
    from cubestitch.sim import scene as S
    from cubestitch.vision.closeup import translated
    from cubestitch.vision.paper import PaperFrame, K_from
    w = SimWorld(S.preset("grid2x2"))
    home = [364.477, -83.009, 809.429, -179.198, 0.559, -107.773]
    pose = {"p": list(home)}
    cam = SimCamera(w, lambda: pose["p"], home)
    a = cam.grab()
    pose["p"] = home[:2] + [home[2] - 150.0] + home[3:]
    b = cam.grab()
    pa, pb = PaperFrame(K=K_from(a.K)), PaperFrame(K=K_from(b.K))
    assert pa.detect(a.color) and pb.detect(b.color)
    k = float(np.sqrt(abs(np.linalg.det(w.A))))
    pt = translated(pa, [0, 0, 150.0 / k])
    q = np.array([[100.0, 80.0], [200.0, 130.0], [150.0, 105.0]])
    for h in (0.0, 30.0, 60.0):          # 換成紙面 mm:home PnP 的相機位置有 ~2 mm 不確定,落在 4 mm 內縮之內
        d = np.linalg.norm(pt.pix_to_paper(pb.paper_to_pix(q, h), h) - q, axis=1).max()
        assert d < 1.5, (h, d)
    assert abs(pt.cam_h - pb.cam_h) < 3.0


def test_height_feedback_matches_measuring_method():
    """home 直接量時記的下筆修正 (補遠距離偏差),近拍重量時不能再套用 (會補兩次)。"""
    from cubestitch.planner import plan
    det = {"seams": [{"p0": [100, 100], "p1": [140, 100], "h": 30.0, "group": 0, "id": 0}],
           "groups": [{"id": 0, "level": 30.0, "outline": [[[90, 90], [150, 90], [150, 110], [90, 110]]]}],
           "steps": []}
    from cubestitch.config import DEFAULTS, default_calibration
    mem = {"height_bias": [{"dz": 1.7}, {"dz": 1.7, "close": False}]}
    assert plan(det, default_calibration(), DEFAULTS, mem)["z_bias"] == 1.7
    assert plan(dict(det, close_look={"groups": []}), default_calibration(), DEFAULTS, mem)["z_bias"] == 0.0
    mem["height_bias"].append({"dz": 0.2, "close": True})
    assert plan(dict(det, close_look={"groups": []}), default_calibration(), DEFAULTS, mem)["z_bias"] == 0.2
