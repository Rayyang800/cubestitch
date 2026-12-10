# -*- coding: utf-8 -*-
"""夾筆 / 放開筆 (模擬):夾筆 -> 校正 -> 縫合 -> 放開 整條流程;沒有筆時擋住;取消 / 倒數時停止;
換過筆後校正不沿用記憶的高度;實機 DO 數字 (張開 128、夾緊 64)。"""
import json
import os
import threading
import time

import pytest


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr("cubestitch.config.DATA", str(tmp_path))
    monkeypatch.setattr("cubestitch.config.RUNS", str(tmp_path / "runs"))
    from cubestitch import config, jobs
    monkeypatch.setattr(jobs, "PEN_COUNTDOWN", 0)
    config.update_settings({"mode": "sim", "sim_time_scale": 0.0, "touch": "first", "sim_scene": "photo_l"})
    a = jobs.App()
    q = a.subscribe()
    stop = threading.Event()
    replies = {"要張開": "ok", "要放開": "ok"}   # 對話框標題開頭 -> 按哪個鈕;其他都按 ok
    seen = []

    def answer():
        while not stop.is_set():
            try:
                m = q.get(timeout=0.1)
            except Exception:   # noqa: BLE001
                continue
            if m["type"] != "prompt" or not m["data"]:
                continue
            p = m["data"]
            info = p["info"]
            if p["kind"] == "pen":
                seen.append(info.get("title"))
                if not info.get("buttons"):        # 倒數:沒有按鈕
                    continue
                act = next((v for k, v in replies.items() if info["title"].startswith(k)), "ok")
                a.answer({"id": p["id"], "action": act})
            else:                                   # 下筆對話框:照模擬的間隙降到剛好碰到
                g = info.get("sim_gap")
                if g is not None and abs(g) > 0.1:
                    a.answer({"id": p["id"], "action": "nudge", "dz": -g})
                else:
                    a.answer({"id": p["id"], "action": "ok"})
    th = threading.Thread(target=answer, daemon=True)
    th.start()
    yield a, replies, seen
    stop.set()


def _run(app, job, timeout=240):
    app.start(job)
    t0 = time.time()
    while app.job and time.time() - t0 < timeout:
        time.sleep(0.05)
    assert app.job is None


def _grips(app):
    p = os.path.join(app.run_dir, "arm_events.jsonl")
    if not os.path.isfile(p):                # 手臂完全沒有動作 (已經在 home、也沒動夾爪)
        return []
    with open(p, encoding="utf-8") as f:
        ev = [json.loads(line) for line in f]
    return [e["state"] for e in ev if e["type"] == "cmd_gripper"]


def _errors(app):
    return [l["msg"] for l in app.logs if l["level"] == "error"]


def test_modbus_gripper_values(monkeypatch):
    """實機 12-10:寫 128 = 張開、64 = 夾緊 (和 PBL-path-planning 的註解相反)。"""
    from cubestitch.hw import arm as armmod
    a = armmod.ModbusArm()
    wrote = []
    monkeypatch.setattr(a, "refresh", lambda: None)
    monkeypatch.setattr(a, "_write", lambda addr, v: wrote.append((addr, v)))
    monkeypatch.setattr(armmod.time, "sleep", lambda s: None)
    a.gripper(close=False)
    a.gripper(close=True)
    assert wrote == [(0x02FE, 128), (0x02FE, 64)]
    monkeypatch.setattr(a, "_read", lambda addr, n: [128])
    assert a.gripper_state() == "open"


def test_pen_open_insert_close(env):
    from cubestitch import config
    from cubestitch.hw.arm import GRIP_CLOSE
    app, _, seen = env
    assert config.pen_state() is None and not config.pen_regripped()
    _run(app, "pen")
    assert not _errors(app)
    assert _grips(app) == ["open", "close"]
    assert app.arm.do == GRIP_CLOSE
    assert seen[0].startswith("要張開") and seen[-1].startswith("筆夾好了")
    assert config.pen_state() == "gripped" and config.pen_regripped()
    st = app.state()
    assert st["pen"] == "gripped" and st["pen_stale"]
    assert app.prompt is None


def test_pen_skip_keeps_gripper(env):
    from cubestitch import config
    app, replies, _ = env
    replies["要張開"] = "skip"
    _run(app, "pen")
    assert not _errors(app)
    assert _grips(app) == []
    assert config.pen_state() is None and not config.pen_regripped()


def test_pen_stop_during_countdown_stays_open(env, monkeypatch):
    from cubestitch import config, jobs
    from cubestitch.hw.arm import GRIP_OPEN
    monkeypatch.setattr(jobs, "PEN_COUNTDOWN", 5)
    app, _, seen = env
    app.start("pen")
    t0 = time.time()
    while "手離開夾爪" not in seen and time.time() - t0 < 30:
        time.sleep(0.05)
    app.stop()
    while app.job and time.time() - t0 < 30:
        time.sleep(0.05)
    assert app.job is None
    assert _grips(app) == ["open"]          # 沒有夾:手可能還在夾爪裡
    assert app.arm.do == GRIP_OPEN
    assert config.pen_state() == "released"  # 夾爪張開 = 沒有夾住的筆
    assert any("夾爪還張開著" in l["msg"] for l in app.logs)
    with pytest.raises(RuntimeError, match="沒有筆"):
        app.start("calibrate")


def test_release_skip_keeps_pen(env):
    from cubestitch import config
    from cubestitch.hw.arm import GRIP_CLOSE
    app, replies, _ = env
    _run(app, "pen")
    replies["要放開"] = "skip"
    _run(app, "release")
    assert _grips(app) == []
    assert app.arm.do == GRIP_CLOSE
    assert config.pen_state() == "gripped"


def test_full_flow_pen_calibrate_stitch_release(env):
    """實機的一輪:夾筆 -> 叉叉校正 -> 縫合 -> 放開筆;放開後校正 / 縫合會擋住,再夾筆就可以。"""
    from cubestitch import config
    from cubestitch.hw.arm import GRIP_OPEN
    app, _, seen = env
    _run(app, "pen")
    assert _grips(app) == ["open", "close"]
    _run(app, "calibrate")
    assert not _errors(app)
    assert not config.pen_regripped()                 # 用現在這支筆校正過了
    n = len(app.logs)
    _run(app, "stitch")
    assert not _errors(app)
    assert app.result["report"]["done"]               # 真的有畫
    assert not any("換過筆" in l["msg"] for l in app.logs[n:])   # 校正過了,縫合不再警告
    p = app.arm.pose()
    home = config.settings()["home"]
    assert max(abs(a - b) for a, b in zip(p[:3], home[:3])) < 1.0   # 縫合完回到 home

    _run(app, "release")
    assert not _errors(app)
    assert _grips(app) == ["open"]
    assert app.arm.do == GRIP_OPEN
    assert seen[-2].startswith("要放開") and seen[-1].startswith("筆可以拿走了")
    assert config.pen_state() == "released" and app.state()["pen"] == "released"
    for job in ("stitch", "draw", "calibrate"):
        with pytest.raises(RuntimeError, match="沒有筆"):
            app.start(job)
    assert app.job is None
    app.start("scan")                                 # 只拍照規劃,不需要筆
    while app.job:
        time.sleep(0.05)

    _run(app, "pen")                                  # 下一輪:再夾筆 -> 要重做校正
    assert config.pen_state() == "gripped" and config.pen_regripped()


def test_regrip_makes_calibration_find_height_again(env):
    from cubestitch import config
    app, _, _ = env
    _run(app, "calibrate")                   # 第一次:沒有記憶,人工找高度
    assert not _errors(app)
    _run(app, "pen")
    z_floor = app.arm.limits.z_min
    cal = config.memory()["calibration"]
    assert z_floor <= cal["z_touch"] - 1.5 - 8.0 + 1e-6   # 換過筆:下限放寬,筆比較短也碰得到
    n = len(app.logs)
    _run(app, "calibrate")                   # 有記憶 + calib_reuse_height,但換過筆 -> 不能沿用
    assert not _errors(app)
    msgs = [l["msg"] for l in app.logs[n:]]
    assert any("換過筆:這次重新找紙面接觸高度" in m for m in msgs)
    assert not any("沿用記憶的紙面接觸高度" in m for m in msgs)
    assert not config.pen_regripped()        # 護貝紙重做了
    config.update_settings({"board": "aruco"})
    assert config.pen_regripped()            # ArUco 板子的校正還是舊筆的
    config.update_settings({"board": "sheet"})


def test_regrip_auto_touch_becomes_first(env):
    from cubestitch import config, jobs
    app, _, _ = env
    config.update_settings({"touch": "auto"})
    config.mark_pen_regripped()
    ctx = jobs.Ctx(app)
    app._pen_warn(ctx)
    assert ctx.settings["touch"] == "first"
    assert config.settings()["touch"] == "auto"      # 只改這次工作,不改設定檔
