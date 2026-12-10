# -*- coding: utf-8 -*-
"""ModbusArm 遇到教導器警報 / 旗標卡在 2:
  - 旗標 2 不等於有警報 (12-10 實機:清除警報後旗標一直是 2,教導器沒警報、手臂可以動) -> 指令照送
  - 真的有警報 (指令不被接受) -> 幾秒內說明,不乾等 120 秒
  - 移動中停住不動 -> 15 秒報錯
用假的控制器 (暫存器 + 假時鐘) 跑 ModbusArm._move,不連實機。"""
import pytest

from cubestitch.hw import arm as armmod
from cubestitch.hw.arm import ArmError, CommandIgnored, ModbusArm, _dw

ROT = [-179.2, 0.56, -107.77]


class FakeController:
    """flag 1 = 閒置;收到移動指令就以 50 mm/s 走直線 (旗標 2),到了變 1。
    alarm = True:不接受指令。走到 z_stop 以上就停住、旗標留在 2 (= 警報)。"""

    def __init__(self, pose, flag=1, alarm=False, z_stop=None):
        self.pose, self.flag, self.alarm, self.z_stop = list(pose), flag, alarm, z_stop
        self.target, self.moving, self.cmds, self.t = None, False, [], 0.0

    def read(self, addr, n):
        if addr == 0x00F0:
            return sum((_dw(v) for v in self.pose), [])
        if addr == 0x031F:
            return [self.flag]
        return [0] * n

    def write(self, addr, value):
        if addr == 0x0330:
            self.target = [armmod._from_dw(value[i], value[i + 1]) for i in range(0, 12, 2)]
        elif addr == 0x0300:
            self.cmds.append(value)
            if value == 0:
                self.moving = False
            elif not self.alarm:
                self.moving, self.flag = True, 2

    def sleep(self, s):
        self.t += s
        if not self.moving:
            return
        d = [b - a for a, b in zip(self.pose[:3], self.target[:3])]
        n = max(abs(v) for v in d)
        step = 50.0 * s
        if n <= step:
            self.pose[:3], self.moving, self.flag = list(self.target[:3]), False, 1
            return
        nxt = [a + v * step / n for a, v in zip(self.pose[:3], d)]
        if self.z_stop is not None and nxt[2] > self.z_stop:
            self.pose[2], self.moving, self.alarm = self.z_stop, False, True    # 停在這裡、警報,旗標留在 2
            return
        self.pose[:3] = nxt


@pytest.fixture
def arm(monkeypatch):
    def make(ctl):
        a = ModbusArm()
        monkeypatch.setattr(a, "refresh", lambda: None)
        monkeypatch.setattr(a, "_read", lambda addr, n, tries=5: ctl.read(addr, n))
        monkeypatch.setattr(a, "_write", ctl.write)
        monkeypatch.setattr(armmod.time, "sleep", ctl.sleep)
        monkeypatch.setattr(armmod.time, "monotonic", lambda: ctl.t)
        return a
    return make


def test_normal_move(arm):
    ctl = FakeController([400.0, -50.0, 500.0] + ROT)
    end = arm(ctl).move([400.0, -50.0, 600.0] + ROT, speed=20)
    assert end[2] == pytest.approx(600.0) and ctl.cmds == [armmod.MOVL]


def test_flag_stuck_at_2_without_alarm_still_moves(arm):
    """12-10 16:46 實機:清除警報後旗標一直是 2,教導器沒有警報 -> 以前擋住不送,手臂完全不能動。"""
    ctl = FakeController([578.0, -160.5, 678.3] + ROT, flag=2)
    events = []
    a = arm(ctl)
    a.log = lambda t, **kw: events.append(t)
    end = a.move([364.5, -83.0, 809.4] + ROT, speed=20, linear=False)
    assert end[:3] == pytest.approx([364.5, -83.0, 809.4])
    assert ctl.cmds == [armmod.MOVP] and "flag_not_ready" in events


def test_alarm_active_reports_quickly(arm):
    ctl = FakeController([514.7, -89.2, 770.1] + ROT, flag=2, alarm=True)
    with pytest.raises(CommandIgnored, match="沒有執行"):
        arm(ctl).move([364.5, -83.0, 809.4] + ROT, speed=20, linear=False)
    assert ctl.t < 8.0                              # 以前要等 120 秒


def test_stuck_mid_move_reports_early(arm):
    ctl = FakeController([514.7, -89.2, 684.8] + ROT, z_stop=770.0)   # 12-10 實機:抬到 770 停住
    with pytest.raises(ArmError, match="沒動.*警報"):
        arm(ctl).move([514.7, -89.2, 809.4] + ROT, speed=20)
    assert ctl.pose[2] == pytest.approx(770.0)
    assert armmod.STALL_S <= ctl.t < 30.0           # 以前要等 120 秒


def test_move_after_stop(arm):
    ctl = FakeController([400.0, -50.0, 500.0] + ROT)
    a = arm(ctl)
    a.stop()
    ctl.flag = 2                                    # 停止後旗標怎麼變還沒驗證:不能擋住抬筆回家
    end = a.move([400.0, -50.0, 600.0] + ROT, speed=20)
    assert end[2] == pytest.approx(600.0)
    assert armmod.MOVL in ctl.cmds
