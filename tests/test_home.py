# -*- coding: utf-8 -*-
"""回 home 不能在手臂伸遠時直線抬到 home 的高度,停在伸直的姿勢時也不能再用 MovL。
ReachArm 照 12-10 實機的行為:
  - x > 450 時 z 超過 770 到不了 (手臂伸直):MovL 路徑碰到就停在 770、丟 CommandIgnored
  - 停在伸直的姿勢 (x > 450、z >= 769) 時,任何 MovL 都被拒 (連往內水平也是),位置不動
  - MovP 只看終點到不到得了"""
import numpy as np
import pytest

from cubestitch.hw.arm import CommandIgnored, SimArm
from cubestitch.motion import lift_home

HOME = [364.477, -83.009, 809.429, -179.198, 0.559, -107.773]
ROT = HOME[3:]
Z_REACH = 770.0


def _reachable(q):
    return not (q[0] > 450 and q[2] > Z_REACH + 0.5)


class ReachArm(SimArm):
    def __init__(self, start):
        super().__init__(start, time_scale=0.0)
        self.path = []

    def _move(self, pose, speed, linear, poll, timeout):
        a, b = np.asarray(self.p[:3], float), np.asarray(pose[:3], float)
        if linear:
            if a[0] > 450 and a[2] >= Z_REACH - 1:
                raise CommandIgnored("伸直的姿勢:MovL 被拒")
            for t in np.linspace(0, 1, 201):
                q = a + (b - a) * t
                if not _reachable(q):
                    self.p[:3] = [q[0], q[1], Z_REACH]
                    raise CommandIgnored(f"停在 {self.p[:3]}")
        elif not _reachable(b):
            raise CommandIgnored("終點到不了")
        self.path.append(("MovL" if linear else "MovP", [round(v, 1) for v in pose[:3]]))
        return super()._move(pose, speed, linear, poll, timeout)


class Ctx:
    def __init__(self, arm):
        self.arm = arm
        self.settings = {"home": HOME, "speed_travel": 20}


@pytest.fixture(autouse=True)
def _data(tmp_path, monkeypatch):
    monkeypatch.setattr("cubestitch.config.DATA", str(tmp_path))   # 沒有校正 -> 匯入的 z_touch 469.8


def test_model_reproduces_the_real_failures():
    arm = ReachArm([514.7, -89.2, 684.8] + ROT)
    with pytest.raises(CommandIgnored):
        arm.move([514.7, -89.2, HOME[2]] + ROT)                     # 14:20:原地直線抬到 home 高度 -> 停在 770
    assert arm.pose()[2] == pytest.approx(Z_REACH)
    with pytest.raises(CommandIgnored):
        arm.move([364.5, -83.0, Z_REACH] + ROT)                     # 14:45:往內水平的 MovL 也被拒
    assert arm.pose()[:3] == pytest.approx([514.7, -89.2, Z_REACH])


def test_home_from_calibration_point():
    arm = ReachArm([514.7, -89.2, 472.8] + ROT)
    lift_home(Ctx(arm))
    assert np.allclose(arm.pose()[:3], HOME[:3], atol=0.01)
    z_safe = round(469.777 + 150.0, 1)
    assert arm.path == [("MovL", [514.7, -89.2, z_safe]),           # 1. 垂直抬到紙面 + 150
                        ("MovP", [364.5, -83.0, 809.4])]            # 2. 關節移動回 home


def test_home_from_stretched_pose():
    arm = ReachArm([514.7, -89.2, 770.1] + ROT)                     # 現在實機停的地方
    lift_home(Ctx(arm))
    assert np.allclose(arm.pose()[:3], HOME[:3], atol=0.01)
    assert arm.path == [("MovP", [364.5, -83.0, 809.4])]            # 不再用 MovL


def test_home_uses_given_safe_height():
    arm = ReachArm([450.0, -50.0, 500.0] + ROT)
    lift_home(Ctx(arm), z_safe=560.0)                                # 縫合:最高頂面 + clear_mm
    assert arm.path[0] == ("MovL", [450.0, -50.0, 560.0])
    assert np.allclose(arm.pose()[:3], HOME[:3], atol=0.01)


def test_already_home_does_nothing():
    arm = ReachArm(list(HOME))
    lift_home(Ctx(arm))
    assert arm.path == []
