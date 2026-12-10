# -*- coding: utf-8 -*-
"""整個流程在模擬裡跑:叉叉校正 -> 一鍵縫合 (連續 / 逐點 / 連續失敗退回逐點) -> 停止。"""
import threading
import time

import numpy as np
import pytest


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setattr("cubestitch.config.DATA", str(tmp_path))
    monkeypatch.setattr("cubestitch.config.RUNS", str(tmp_path / "runs"))
    from cubestitch import config, jobs
    config.update_settings({"mode": "sim", "sim_time_scale": 0.0, "touch": "first", "sim_scene": "photo_l"})
    a = jobs.App()
    q = a.subscribe()
    stop = threading.Event()

    def answer():               # 模擬操作員:看模擬的間隙把筆降到剛好碰到
        while not stop.is_set():
            try:
                m = q.get(timeout=0.1)
            except Exception:   # noqa: BLE001
                continue
            if m["type"] == "prompt" and m["data"]:
                g = m["data"]["info"].get("sim_gap")
                if g is not None and abs(g) > 0.1:
                    a.answer({"id": m["data"]["id"], "action": "nudge", "dz": -g})
                else:
                    a.answer({"id": m["data"]["id"], "action": "ok"})
    th = threading.Thread(target=answer, daemon=True)
    th.start()
    yield a
    stop.set()


def _run(app, job, timeout=240):
    app.start(job)
    t0 = time.time()
    while app.job and time.time() - t0 < timeout:
        time.sleep(0.05)
    assert app.job is None


def _errors(app):
    return [l["msg"] for l in app.logs if l["level"] == "error"]


def test_calibrate_then_stitch(app):
    from cubestitch import config
    from cubestitch.camera import sim_truth
    _run(app, "calibrate")
    assert not _errors(app)
    cal = config.memory()["calibration"]
    tr = sim_truth()
    assert np.abs(np.array(cal["A"]) - tr["A"]).max() < 0.01
    assert np.abs(np.array(cal["t"]) - tr["t"]).max() < 1.0
    assert abs(cal["z_touch"] - tr["z_touch"]) < 0.3
    _run(app, "stitch")
    assert not _errors(app)
    rep = app.result["report"]
    assert len(rep["done"]) == len(app.result["plan"]["strokes"]) >= 2
    assert app.result["check"]["coverage"] > 0.8
    assert not app.world.crash


@pytest.mark.parametrize("motion", ["stepwise", "continuous"])
def test_stitch_modes(app, motion):
    from cubestitch import config
    config.update_settings({"motion": motion, "sim_scene": "grid2x2", "touch": "first"})
    app.reset_hardware()
    _run(app, "stitch")
    assert not _errors(app)
    assert app.result["report"]["mode_used"] == motion
    assert app.result["check"]["coverage"] > 0.5


def test_continuous_fallback(app):
    from cubestitch import config
    from cubestitch.hw.smooth import SimSmooth
    # L 形 (photo_l) 有折線 -> 需要 RL;模擬 RL 不能用 -> 自動改逐點
    config.update_settings({"motion": "continuous", "sim_scene": "rotated"})
    app.reset_hardware()
    app._smooth = SimSmooth(app.arm, fail=True)
    _run(app, "stitch")
    assert not _errors(app)


def test_stop_lifts_and_homes(app):
    from cubestitch import config
    config.update_settings({"sim_time_scale": 1.0, "touch": "auto"})
    app.reset_hardware()
    app.start("stitch")
    t0 = time.time()
    while time.time() - t0 < 60 and not (app.job and app.job.get("stage") == "draw"):
        time.sleep(0.05)
    time.sleep(1.0)
    app.stop()
    t0 = time.time()
    while app.job and time.time() - t0 < 120:
        time.sleep(0.05)
    home = config.settings()["home"]
    assert np.allclose(app.arm.pose()[:3], home[:3], atol=1.0)



def test_scan_empty_table(tmp_path, monkeypatch):
    """12-10 實機:桌上沒有方塊時「看一看」在紀錄那行 TypeError (方塊邊長是 None)。"""
    import time
    monkeypatch.setattr("cubestitch.config.DATA", str(tmp_path))
    monkeypatch.setattr("cubestitch.config.RUNS", str(tmp_path / "runs"))
    from cubestitch import config, jobs
    config.update_settings({"mode": "sim", "sim_time_scale": 0.0, "touch": "auto", "sim_scene": "empty"})
    a = jobs.App()
    a.start("scan")
    while a.job:
        time.sleep(0.05)
    assert not [l["msg"] for l in a.logs if l["level"] == "error"]
    assert any("沒看到方塊" in l["msg"] for l in a.logs)
