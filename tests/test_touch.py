# -*- coding: utf-8 -*-
"""下筆對話框 touch():大步長、往下 / 水平的軟限制 (走到限制為止 + 「放寬」)、手臂安全下限跟著放寬、
手臂工作範圍擋住時不讓工作出錯。"""
import pytest

from cubestitch.hw.arm import Limits, SimArm
from cubestitch.motion import MAX_DOWN, touch

ROT = [-179.2, 0.56, -107.77]


class FakeCtx:
    def __init__(self, answers, x=400.0, z_min=None):
        self.settings = {"approach_mm": 3.0, "speed_draw": 8}
        self.arm = SimArm([x, -50.0, 600.0] + ROT, time_scale=0.0)
        self.arm.limits = Limits(z_min=z_min, z_max=815.0)
        self.world = None
        self.answers = list(answers)
        self.infos, self.logs = [], []

    def ask(self, kind, info, keep=False):
        self.infos.append(dict(info))
        return self.answers.pop(0)

    def log(self, msg, level="info"):
        self.logs.append((level, msg))

    def close_prompt(self):
        pass

    def stopped(self):
        return False


def down(d):
    return {"action": "nudge", "dz": -d}


def right(d):
    return {"action": "nudge", "dx": d, "dz": 0}


OK, EXTEND = {"action": "ok"}, {"action": "extend"}


def test_big_steps_soft_floor_and_extend():
    # 叉叉校正的情況:手臂安全下限只比預測低 1.5 mm,對話框允許 8 mm -> 以前會 LimitError 讓整個工作出錯
    ctx = FakeCtx([down(5), down(5), down(5), down(5), EXTEND, down(5), OK], z_min=470.0 - 1.5)
    dz = touch(ctx, [400.0, -50.0, 470.0] + ROT, "校正", allow_skip=False)
    zs = [round(i["z"], 2) for i in ctx.infos]
    assert zs == [473.0, 468.0, 463.0, 462.0, 462.0, 462.0, 457.0]      # 一次 5 mm;第 3 下停在限制 (-8)
    assert ctx.infos[3]["limit"]["kind"] == "z" and ctx.infos[3]["limit"]["button"]
    assert ctx.infos[5]["limit"] is None and ctx.infos[5]["down_max"] == 18.0   # 放寬後
    assert dz == pytest.approx(-13.0)
    assert ctx.arm.limits.z_min <= 470.0 - 18.0 - 1.0
    warns = [m for lv, m in ctx.logs if lv == "warn" and "比預測低 8" in m]
    assert len(warns) == 1                                               # 同一個限制只記一次


def test_extend_has_a_cap():
    ctx = FakeCtx([down(5)] * 12 + [EXTEND] + [down(5)] * 2 + [OK])
    dz = touch(ctx, [400.0, -50.0, 470.0] + ROT, "校正", allow_skip=False, approach=0.0, down_max=58.0)
    assert dz == pytest.approx(-MAX_DOWN)
    last = ctx.infos[-1]["limit"]
    assert last["kind"] == "z" and "button" not in last                  # 到上限就不能再放寬


def test_xy_soft_limit_and_extend():
    ctx = FakeCtx([right(10), right(10), right(10), EXTEND, right(10), OK])
    dx, dy, dz = touch(ctx, [400.0, -50.0, 470.0] + ROT, "對準", allow_skip=False, xy=True)
    assert [i["dx"] for i in ctx.infos] == [0, 10, 20, 25, 25, 35]       # 第 3 下停在 25 mm
    assert ctx.infos[3]["limit"]["kind"] == "xy" and ctx.infos[3]["limit"]["button"]
    assert ctx.infos[4]["xy_max"] == 50.0
    assert (dx, dy, dz) == (pytest.approx(35.0), 0.0, pytest.approx(3.0))


def test_arm_workspace_limit_does_not_crash():
    ctx = FakeCtx([right(10), OK], x=695.0)                              # 工作範圍 x <= 700
    dx, dy, dz = touch(ctx, [695.0, -50.0, 470.0] + ROT, "對準", allow_skip=False, xy=True)
    assert ctx.infos[1]["limit"]["kind"] == "hard" and "button" not in ctx.infos[1]["limit"]
    assert (dx, dy) == (0.0, 0.0)
    assert ctx.arm.pose()[0] == pytest.approx(695.0)
