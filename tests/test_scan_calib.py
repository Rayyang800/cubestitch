# -*- coding: utf-8 -*-
"""掃描校正 (不畫記號) 在模擬的 ArUco 工作台上:tag 實際 51 mm (名目 50)、板子轉 1.2°,
只碰一點 -> 換算要和真值差 < 1 mm,接著直接縫合。"""
import os
import threading
import time

import numpy as np
import pytest


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setattr("cubestitch.config.DATA", str(tmp_path))
    monkeypatch.setattr("cubestitch.config.RUNS", str(tmp_path / "runs"))
    from cubestitch import config, jobs
    config.update_settings({"mode": "sim", "sim_time_scale": 0.0, "touch": "first", "sim_scene": "photo_l",
                            "board": "aruco"})
    a = jobs.App()
    q = a.subscribe()
    stop = threading.Event()

    def answer():               # 模擬操作員:先把筆尖水平對準,再往下到剛好碰到
        while not stop.is_set():
            try:
                m = q.get(timeout=0.1)
            except Exception:   # noqa: BLE001
                continue
            if m["type"] == "prompt" and m["data"]:
                i = m["data"]["info"]
                g, xy = i.get("sim_gap"), i.get("sim_xy")
                if xy is not None and max(abs(v) for v in xy) > 0.1:
                    a.answer({"id": m["data"]["id"], "action": "nudge", "dx": xy[0], "dy": xy[1], "dz": 0})
                elif g is not None and abs(g) > 0.1:
                    a.answer({"id": m["data"]["id"], "action": "nudge", "dz": -g})
                else:
                    a.answer({"id": m["data"]["id"], "action": "ok"})
    th = threading.Thread(target=answer, daemon=True)
    th.start()
    yield a
    stop.set()


def _run(app, job, timeout=300):
    app.start(job)
    t0 = time.time()
    while app.job and time.time() - t0 < timeout:
        time.sleep(0.05)
    assert app.job is None


def _errors(app):
    return [l["msg"] for l in app.logs if l["level"] == "error"]


def test_fit_scan_synthetic():
    """純幾何:隨機相機旋轉 + 比例,fit_scan 要找回來;IMU 夾角 ~0。"""
    from cubestitch.calib_scan import fit_scan, scan_offsets
    rng = np.random.default_rng(1)
    a = np.radians(37)
    Rt = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.diag([1, -1, -1])
    k = 1.02
    corners = {i: rng.uniform(-150, 150, (4, 3)) * [1, 1, 0] + [0, 0, 300] for i in range(1, 5)}
    obs = []
    for d in scan_offsets(30, 70):
        f = np.array([400, -80, 800.0]) + d
        tags = {i: (Rt.T @ (P - f).T).T / k + rng.normal(0, 0.05, (4, 3)) for i, P in corners.items()}
        obs.append({"f": f, "tags": tags})
    up = Rt.T @ [0, 0, 1.0] * 9.8
    fit = fit_scan(obs, up)
    assert abs(fit["s"] - k) < 0.003
    assert np.abs(fit["R"] - Rt).max() < 0.003
    assert fit["imu_deg_free"] < 0.3
    assert np.sqrt(np.mean(fit["res"] ** 2)) < 0.3


def test_scan_calibrate_then_stitch(app):
    from cubestitch import config
    from cubestitch.planner import Mapping
    _run(app, "calibrate_scan")
    assert not _errors(app), _errors(app)
    cal = config.memory()["calibration"]
    assert cal["method"] == "scan"
    assert abs(cal["tag_scale"] - 1.02) < 0.01            # 51 mm / 名目 50 mm
    assert cal["depth_scale"] is not None and abs(cal["depth_scale"] - 1.02) < 0.02
    assert cal["imu_deg"] < 1.5
    w = app.world
    # 學到的板面座標 -> 手臂,和真值比:每個 tag 角
    import json
    lay = json.load(open(config.learned_board_path(), encoding="utf-8"))
    mp = Mapping(cal)
    errs = []
    for t in lay["tags"]:
        for j, p in enumerate(t["corners_mm"]):
            pred = mp.to_robot(p)
            true = w.board_point_robot(t["id"], j)
            errs.append(np.linalg.norm(pred - true))
            assert abs(mp.z_paper(p) - w.z0) < 0.5
    assert max(errs) < 1.0, errs
    _run(app, "stitch")
    assert not _errors(app), _errors(app)
    rep = app.result["report"]
    assert len(rep["done"]) == len(app.result["plan"]["strokes"]) >= 2
    assert app.result["check"]["coverage"] > 0.8
    assert not w.crash


def test_scan_requires_aruco_board(app):
    from cubestitch import config
    config.update_settings({"board": "sheet"})
    app.reset_hardware()
    _run(app, "calibrate_scan")
    assert any("ArUco" in e for e in _errors(app))


def test_scan_reuse_pen_offset(app):
    """第二次掃描沿用碰點的筆尖偏移:不問人,結果和第一次一樣。"""
    from cubestitch import config
    from cubestitch.planner import Mapping
    _run(app, "calibrate_scan")
    c1 = config.memory()["calibration"]
    config.update_settings({"scan_reuse_pen": True})
    n_prompts = []
    q = app.subscribe()
    _run(app, "calibrate_scan")
    while not q.empty():
        m = q.get_nowait()
        if m["type"] == "prompt" and m["data"]:
            n_prompts.append(m)
    assert not _errors(app), _errors(app)
    c2 = config.memory()["calibration"]
    assert c2["pen_reused"] and not n_prompts
    m1, m2 = Mapping(c1), Mapping(c2)
    for p in ([50, 50], [300, 250], [150, 120]):
        assert np.linalg.norm(m1.to_robot(p) - m2.to_robot(p)) < 0.3
        assert abs(m1.z_paper(p) - m2.z_paper(p)) < 0.3


def test_scan_touch_hint_and_start_from_last_offset(app):
    """碰點對話框附提示圖 (紅圈 + 手臂 +X / +Y 箭頭);第一次從高一點開始,第二次用上次量到的筆尖偏移當起點。"""
    from cubestitch import config
    seen, stop = [], threading.Event()
    q = app.subscribe()

    def collect():                   # 邊跑邊收 (佇列有上限,跑完才讀會漏)
        while not stop.is_set():
            try:
                m = q.get(timeout=0.1)
            except Exception:   # noqa: BLE001
                continue
            if m["type"] == "prompt" and m["data"] and m["data"]["kind"] == "touch":
                seen.append(m["data"]["info"])
    th = threading.Thread(target=collect, daemon=True)
    th.start()
    try:
        _run(app, "calibrate_scan")
        assert not _errors(app), _errors(app)
        assert "touch_target" in app.images
        assert os.path.isfile(os.path.join(app.run_dir, "touch_target.jpg"))
        assert any("第一次碰點" in l["msg"] for l in app.logs)
        time.sleep(0.3)
        assert seen and seen[0]["img"] == "touch_target"
        assert seen[0]["dz"] == pytest.approx(25.0, abs=0.01)    # 第一次:預測上方 25 mm
        e1 = np.asarray(config.memory()["calibration"]["pen_offset"])
        n = len(app.logs)
        seen.clear()
        _run(app, "calibrate_scan")
        assert not _errors(app), _errors(app)
        assert any("起點用上次碰點量到的筆尖偏移" in l["msg"] for l in app.logs[n:])
        time.sleep(0.3)
        assert seen[0]["dz"] == pytest.approx(10.0, abs=0.01)
        e2 = np.asarray(config.memory()["calibration"]["pen_offset"])
        # xy 幾乎一樣;z 隨每次掃描的雜訊差幾 mm (接觸高度本來就以這次碰點為準),當起點夠用
        assert np.abs(e2[:2] - e1[:2]).max() < 1.0 and abs(e2[2] - e1[2]) < 5.0
    finally:
        stop.set()
