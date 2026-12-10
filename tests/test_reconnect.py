# -*- coding: utf-8 -*-
"""12-10 實機:RealSense USB 斷線 (Device disconnected,之後 wait_for_frames cannot be called before start()),
以前要重開伺服器;手臂寫入偶爾 No response received。現在都自動重連再試。不需要實機。"""
import pytest

from cubestitch import camera as cammod
from cubestitch.camera import RealSenseCamera
from cubestitch.hw import arm as armmod
from cubestitch.hw.arm import ArmError, ModbusArm


@pytest.fixture
def cam(monkeypatch):
    c = RealSenseCamera()
    calls = {"open": 0, "drop": 0, "reset": 0, "wait": 0}
    monkeypatch.setattr(cammod.time, "sleep", lambda s: None)

    def fake_open():
        calls["open"] += 1
        c.pipe = c.pipe or object()
    monkeypatch.setattr(c, "open", fake_open)
    monkeypatch.setattr(c, "_drop", lambda: (calls.__setitem__("drop", calls["drop"] + 1), setattr(c, "pipe", None)))
    monkeypatch.setattr(c, "_hardware_reset", lambda: calls.__setitem__("reset", calls["reset"] + 1))
    monkeypatch.setattr(c, "_wait_device", lambda timeout=15.0: calls.__setitem__("wait", calls["wait"] + 1) or True)
    notes = []
    c.note = notes.append
    return c, calls, notes


def test_camera_reconnects_after_usb_drop(cam, monkeypatch):
    c, calls, notes = cam
    results = [RuntimeError("Device disconnected. Failed to reconnect"), "snap"]

    def fake_grab(n):
        r = results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(c, "_grab", fake_grab)
    assert c.grab() == "snap"
    assert calls["drop"] == 1 and calls["wait"] == 1 and calls["open"] == 2
    assert any("重新連線" in n for n in notes) and "相機重新連線成功" in notes


def test_camera_gives_up_with_clear_message(cam, monkeypatch):
    c, calls, notes = cam

    def fake_grab(n):
        raise RuntimeError("wait_for_frames cannot be called before start()")
    monkeypatch.setattr(c, "_grab", fake_grab)
    with pytest.raises(RuntimeError, match="USB 線"):
        c.grab()
    assert calls["reset"] == 1                       # 最後一次之前先硬體重置
    assert calls["open"] == RealSenseCamera.GRAB_TRIES


class _Resp:
    def __init__(self, err):
        self.err = err

    def isError(self):
        return self.err

    def __str__(self):
        return "Modbus Error: No response received" if self.err else "ok"


def test_modbus_write_retries(monkeypatch):
    a = ModbusArm()
    replies = [_Resp(True), _Resp(False)]
    sent = []
    monkeypatch.setattr(a, "refresh", lambda: sent.append("refresh"))
    monkeypatch.setattr(a.client, "write_register", lambda addr, v, unit: (sent.append((addr, v)), replies.pop(0))[1])
    monkeypatch.setattr(armmod.time, "sleep", lambda s: None)
    a._write(0x02FE, 128)
    assert sent == [(0x02FE, 128), "refresh", (0x02FE, 128)]


def test_modbus_write_gives_up(monkeypatch):
    a = ModbusArm()
    monkeypatch.setattr(a, "refresh", lambda: None)
    monkeypatch.setattr(a.client, "write_register", lambda addr, v, unit: _Resp(True))
    monkeypatch.setattr(armmod.time, "sleep", lambda s: None)
    with pytest.raises(ArmError, match="試了 3 次"):
        a._write(0x02FE, 128)
