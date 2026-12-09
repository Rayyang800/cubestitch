# -*- coding: utf-8 -*-
"""
台達 DRV 手臂 (Modbus TCP) + 模擬手臂,介面相同。

暫存器 (Delta_Arm 專案實機驗證過的):
  0x00F0 x12  讀 TCP 位姿 (int32 x 6,低位字在前,x0.001 mm / 度)
  0x031F      到位旗標 1 = 閒置 / 已到位
  0x0330 x12  寫目標位姿     0x0324 速度 (%)     0x0300 指令 301 = MovP、302 = MovL、0 = 停止
  0x02FE      DO 位元遮罩 (DO7 = 64 夾爪開、DO8 = 128 夾爪夾)

安全規則 (沿用 X 的做法):
  - 旗標競態:送出後先等「旗標變忙碌或位置開始變」,2 秒內沒有 = 手臂沒接受指令 (CommandIgnored)
  - 到位後核對位置 (差 > 1 mm 視為被拒)
  - 等待中 poll() 回傳 True = 使用者按停止:寫 0x0300 = 0,丟 Stopped (呼叫端負責抬筆回 home)
  - 速度上限 50 %;工作範圍與最低高度由 Limits 檢查,超出就不送
  - 閒置 ~20 秒手臂會斷線 -> 每次動作前自動重連
"""
import math
import threading
import time

MOVP, MOVL = 301, 302
MAX_SPEED = 50


class ArmError(RuntimeError):
    pass


class CommandIgnored(ArmError):
    pass


class Stopped(Exception):
    """使用者要求停止 (已送停止指令)。"""


class LimitError(ArmError):
    pass


def _dw(v):
    v = int(round(v * 1000)) & 0xFFFFFFFF
    return [v & 0xFFFF, v >> 16]


def _from_dw(lo, hi):
    v = (hi << 16) | lo
    return (v - (1 << 32) if v >= (1 << 31) else v) / 1000.0


class Limits:
    """手臂座標的安全盒:xy 範圍、最低 z (筆尖不得低於紙面 - floor_margin)、最高 z。"""

    def __init__(self, x=(250.0, 700.0), y=(-300.0, 200.0), z_min=None, z_max=815.0):
        self.x, self.y, self.z_min, self.z_max = tuple(x), tuple(y), z_min, z_max

    def check(self, p):
        x, y, z = p[:3]
        if not (self.x[0] <= x <= self.x[1] and self.y[0] <= y <= self.y[1]):
            raise LimitError(f"目標 ({x:.1f}, {y:.1f}) 超出工作範圍 x{self.x} y{self.y}")
        if self.z_min is not None and z < self.z_min - 1e-6:
            raise LimitError(f"目標 z {z:.2f} 低於安全下限 {self.z_min:.2f} (會壓到紙面以下)")
        if z > self.z_max:
            raise LimitError(f"目標 z {z:.2f} 高於上限 {self.z_max:.2f}")


class _Base:
    limits = None
    log = None              # callable(event_type, **data)

    def _event(self, t, **kw):
        if self.log:
            try:
                self.log(t, **kw)
            except Exception:       # noqa: BLE001 - 紀錄失敗不能影響手臂
                pass

    def move(self, pose, speed=20, linear=True, poll=None, timeout=120.0):
        pose = [float(v) for v in pose]
        speed = int(max(1, min(MAX_SPEED, round(speed))))
        if self.limits is not None:
            self.limits.check(pose)
        t0 = time.monotonic()
        self._event("cmd_move", pose=pose, speed=speed, mov="MovL" if linear else "MovP")
        try:
            end = self._move(pose, speed, linear, poll, timeout)
        except Stopped:
            self._event("move_stopped", dt=round(time.monotonic() - t0, 3))
            raise
        except Exception as e:
            self._event("move_error", error=repr(e))
            raise
        self._event("move_done", pose=end, dt=round(time.monotonic() - t0, 3))
        return end


class ModbusArm(_Base):
    def __init__(self, ip="192.168.1.1", port=502, unit=2, timeout=3.0):
        from pymodbus.client import ModbusTcpClient
        self.ip, self.port, self.unit = ip, port, unit
        self.client = ModbusTcpClient(host=ip, port=port, timeout=timeout)
        self.lock = threading.RLock()
        self.connected = False

    # ---- 連線 ----
    def connect(self):
        with self.lock:
            self.connected = bool(self.client.connect())
            if not self.connected:
                raise ArmError(f"連不上手臂 {self.ip}:{self.port} (網路線、IP 192.168.1.x?)")
            return True

    def close(self):
        with self.lock:
            self.client.close()
            self.connected = False

    def refresh(self):
        with self.lock:
            self.client.close()
            self.connect()

    def _read(self, addr, n, tries=5):
        with self.lock:
            last = None
            for i in range(tries):
                try:
                    r = self.client.read_holding_registers(addr, n, self.unit)
                    if not r.isError():
                        return list(r.registers)
                    last = r
                except Exception as e:      # noqa: BLE001
                    last = e
                    try:
                        self.refresh()
                    except ArmError:
                        pass
                time.sleep(0.05 * (i + 1))
            raise ArmError(f"讀 0x{addr:04X} 失敗: {last}")

    def _write(self, addr, value):
        with self.lock:
            if isinstance(value, list):
                r = self.client.write_registers(addr, value, self.unit)
            else:
                r = self.client.write_register(addr, value, self.unit)
            if r.isError():
                raise ArmError(f"寫 0x{addr:04X} 失敗: {r}")

    # ---- 狀態 ----
    def pose(self):
        r = self._read(0x00F0, 12)
        return [_from_dw(r[i], r[i + 1]) for i in range(0, 12, 2)]

    def flag(self):
        return self._read(0x031F, 1)[0]

    def status(self):
        p = self.pose()
        return {"connected": True, "pose": [round(v, 2) for v in p], "flag": self.flag()}

    # ---- 動作 ----
    def stop(self):
        try:
            self._write(0x0300, 0)
        finally:
            self._event("cmd_stop")

    def gripper(self, close):
        self._write(0x02FE, 128 if close else 64)
        self._event("cmd_gripper", state="close" if close else "open")
        time.sleep(0.8)

    def _move(self, pose, speed, linear, poll, timeout, start_timeout=2.0, arrive_tol=1.0):
        self.refresh()
        start = self.pose()
        regs = []
        for v in pose:
            regs += _dw(v)
        self._write(0x0324, speed)
        self._write(0x0330, regs)
        self._write(0x0300, MOVL if linear else MOVP)
        t0, last_trace = time.monotonic(), 0.0

        def check_stop():
            if poll is not None and poll():
                self.stop()
                raise Stopped("使用者停止")

        try:
            if max(abs(a - b) for a, b in zip(start[:3], pose[:3])) > arrive_tol:
                while True:
                    f, p = self.flag(), self.pose()
                    if f != 1 or max(abs(a - b) for a, b in zip(p[:3], start[:3])) > 0.3:
                        break
                    if time.monotonic() - t0 > start_timeout:
                        raise CommandIgnored("手臂沒有執行移動指令 (旗標沒變、位置沒動):請看教導器模式 / 伺服 / 警報,"
                                             "或目標超出可達範圍")
                    check_stop()
                    time.sleep(0.02)
            else:
                time.sleep(0.3)
            while True:
                check_stop()
                f = self.flag()
                now = time.monotonic()
                if now - last_trace > 0.08:
                    last_trace = now
                    self._event("tcp_trace", pose=self.pose(), flag=f)
                if f == 1:
                    break
                if now - t0 > timeout:
                    raise ArmError(f"{timeout:.0f} 秒內沒有到位 (旗標 {f}),請看教導器警報")
                time.sleep(0.02)
        except KeyboardInterrupt:
            self.stop()
            raise Stopped("Ctrl+C")
        end = self.pose()
        if max(abs(a - b) for a, b in zip(end[:3], pose[:3])) > arrive_tol:
            raise CommandIgnored(f"顯示到位但位置 {[round(v, 1) for v in end[:3]]} 和目標 "
                                 f"{[round(v, 1) for v in pose[:3]]} 不同 (被拒或中途停止)")
        return end


class SimArm(_Base):
    """模擬手臂:直線插補、依速度算時間 (time_scale 可加速),記錄筆尖軌跡給模擬相機畫筆跡。
    100 % 速度 ≈ 250 mm/s (只是估計,模擬用)。"""

    def __init__(self, home, time_scale=0.05):
        self.p = [float(v) for v in home]
        self.time_scale = time_scale
        self.trace = []                 # [(x, y, z)] 每 0.5 mm 一點
        self.connected = True
        self.do = 128
        self.lock = threading.RLock()
        self.on_sample = None           # callable(xyz) 每個軌跡點 (給碰撞檢查)
        self._last_trace = 0.0

    def connect(self):
        return True

    def close(self):
        pass

    def refresh(self):
        pass

    def pose(self):
        return list(self.p)

    def flag(self):
        return 1

    def status(self):
        return {"connected": True, "pose": [round(v, 2) for v in self.p], "flag": 1, "sim": True}

    def stop(self):
        self._event("cmd_stop")

    def gripper(self, close):
        self.do = 128 if close else 64
        self._event("cmd_gripper", state="close" if close else "open")

    def _move(self, pose, speed, linear, poll, timeout):
        a = list(self.p)
        b = list(pose)
        d = math.dist(a[:3], b[:3])
        n = max(1, int(d / 0.5))
        v = 250.0 * speed / 100.0
        dt = (d / v) / n * self.time_scale
        for i in range(1, n + 1):
            if poll is not None and poll():
                self._event("cmd_stop")
                raise Stopped("使用者停止")
            f = i / n
            q = [a[k] + (b[k] - a[k]) * f for k in range(6)]
            self.p = q
            self.trace.append(tuple(q[:3]))
            if self.on_sample:
                self.on_sample(q[:3])
            now = time.monotonic()
            if now - self._last_trace >= 0.05:
                self._last_trace = now
                self._event("tcp_trace", pose=list(q), flag=0)
            if dt > 0:
                time.sleep(dt)
        self.p = b
        return list(b)
