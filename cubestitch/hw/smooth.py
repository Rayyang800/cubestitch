# -*- coding: utf-8 -*-
"""
控制器連續路徑 (點和點之間不停):控制器上的 RL 程式用 MovL + PASS() 走整條折線。

方法與 Lua 程式來自 DanielYut/DeltaArm_Smooth (third_party/deltaarm_smooth/SOURCE.md),
Python 端依 Delta_Arm 專案 DRV-Modbus/smooth_motion.py 的安全規則重寫:
  - 不送 Motion Stop 1000;停止 = 寫取消旗標,走完已送出的段停下,停妥後關 RL
  - 控制器上有別的 RL 程式在跑時拒絕執行
  - 手臂停妥、RL 關掉以前不送任何 GO 指令;確認不了就丟 SmoothStuck

控制器要先做一次:裝 loader.lua 到 RL ID 900、教模板點 P1 (UF0/TF0、垂直描繪姿態)、T2 或 Auto。
會被覆蓋:點位表 501 起、Device Buffer 0x1000~0x1FFF。loader 會執行從 Modbus 送進去的 Lua,只在內網用。
尚未在實機驗證 (Delta_Arm 專案也只在模擬控制器測過)。
"""
import math
import os
import time

from .arm import _dw, _from_dw, Stopped

LUA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "third_party", "deltaarm_smooth", "path_runner.lua")

REG_POSE, REG_MOTION, REG_OP_MODE = 0x00F0, 0x00E0, 0x0139
REG_RL_STATUS, REG_RL_ID, REG_RL_MODE = 0x0213, 0x0220, 0x0228
BUF, PTS, MSG = 0x1000, 0x1020, 0x1F00
REC = 16
MAX_PTS = (MSG - 1 - PTS) // REC
VER, LOADER_READY = 3, 1001
ST_DONE, ST_TEST_DONE, ST_ERR = 3, 6, 9
MAX_SPEED = 15


class SmoothUnavailable(RuntimeError):
    """還沒開始動就發現不能用:改用逐點描繪。"""


class SmoothFailed(RuntimeError):
    """中途失敗,但手臂已停妥、RL 已關:可以照常抬筆回 home。"""


class SmoothStuck(RuntimeError):
    """確認不了手臂停妥或 RL 已關:不能再送 GO,要現場處理 (實體急停)。"""


class Smooth:
    """arm: ModbusArm (用它的 _read / _write / lock)。"""

    def __init__(self, arm, rl_id=900, template=1, slot0=500, lua=LUA):
        self.arm = arm
        self.rl_id, self.template, self.slot0, self.lua = int(rl_id), int(template), int(slot0), lua
        self.checked = False

    def _event(self, t, **kw):
        self.arm._event(t, **kw)

    def read(self, addr, n=1):
        try:
            return self.arm._read(addr, n)
        except Exception as e:      # noqa: BLE001
            raise IOError(str(e))

    def write(self, addr, v):
        try:
            self.arm._write(addr, v)
        except Exception as e:      # noqa: BLE001
            raise IOError(str(e))

    def pose(self):
        r = self.read(REG_POSE, 12)
        return [_from_dw(r[i], r[i + 1]) for i in range(0, 12, 2)]

    def message(self):
        n = min(self.read(MSG - 1)[0], 250)
        out = []
        for i in range(0, n, 10):
            out += self.read(MSG + i, min(10, n - i))
        return bytes(v & 0xFF for v in out).decode("utf-8", errors="replace")

    def diag(self):
        return {"mode": self.read(REG_OP_MODE)[0], "rl_status": self.read(REG_RL_STATUS)[0],
                "rl_id": self.read(REG_RL_ID)[0], "program": self.read(BUF + 2)[0]}

    def _cmd(self, cmd, want, timeout=5.0):
        self.write(BUF, cmd)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            st = self.read(BUF)[0]
            if st == want:
                return
            if st == ST_ERR:
                raise SmoothUnavailable("控制器回報:" + self.message())
            time.sleep(0.02)
        raise SmoothUnavailable(f"控制器沒有回應 (指令 {cmd})")

    def _upload(self):
        with open(self.lua, "rb") as f:
            lines = [ln.strip() for ln in f.read().replace(b"\r\n", b"\n").split(b"\n")]
        src = b"\n".join(ln for ln in lines if ln and not ln.startswith(b"--"))
        self.write(BUF, 23)
        time.sleep(0.1)
        size = (MSG - 1 - PTS) * 2
        for off in range(0, len(src), size):
            part = src[off:off + size]
            b = part + b"\0" if len(part) % 2 else part
            words = [b[i] | (b[i + 1] << 8) for i in range(0, len(b), 2)]
            for i in range(0, len(words), 10):
                self.write(PTS + i, words[i:i + 10])
            self.write(BUF + 1, len(part))
            self._cmd(20, 21, 10.0)
        self.write(BUF, 22)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0:
            if self.read(BUF + 2)[0] == VER:
                return
            if self.read(BUF)[0] == ST_ERR:
                raise SmoothUnavailable("Lua 沒跑起來:" + self.message())
            time.sleep(0.05)
        raise SmoothUnavailable("Lua 沒跑起來")

    def start(self):
        d = self.diag()
        if d["mode"] not in (2, 3):
            raise SmoothUnavailable("控制器要在 T2 或 Auto 模式 (目前 %s)" % {0: "非有線", 1: "T1"}.get(d["mode"], d["mode"]))
        if d["rl_status"] != 0 and d["rl_id"] != self.rl_id:
            raise SmoothUnavailable(f"控制器上有別的 RL 程式 (ID {d['rl_id']}) 在執行,不去動它")
        if d["rl_status"] == 1:
            if d["program"] == VER:
                return
            if d["program"] == LOADER_READY:
                return self._upload()
            raise SmoothUnavailable("RL 在跑不認得的版本,請先在 DRAStudio / 教導器按 Stop")
        self.write(BUF + 2, 0)
        self.write(BUF, 0)
        self.write(REG_RL_ID, self.rl_id)
        for seq in ((2,), (6,), (1, 2)):
            for v in seq:
                self.write(REG_RL_MODE, v)
                time.sleep(0.3)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 3.0:
                v = self.read(BUF + 2)[0]
                if v == VER:
                    return
                if v == LOADER_READY:
                    return self._upload()
                time.sleep(0.1)
        raise SmoothUnavailable(f"RL {self.rl_id} 沒有啟動 (還沒裝 loader?)")

    def _still(self, timeout=10.0):
        t0, last, since = time.monotonic(), self.pose(), time.monotonic()
        while time.monotonic() - t0 < timeout:
            time.sleep(0.1)
            p = self.pose()
            if max(abs(a - b) for a, b in zip(p, last)) > 0.05 or self.read(REG_MOTION)[0] != 0:
                since = time.monotonic()
            elif time.monotonic() - since >= 0.4:
                return True
            last = p
        return False

    def release(self):
        try:
            if self.read(REG_RL_STATUS)[0] == 0 or self.read(REG_RL_ID)[0] != self.rl_id:
                return
            if not self._still():
                raise SmoothStuck("手臂還沒停妥,不關 RL")
            self.write(REG_RL_MODE, 3)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 3.0:
                if self.read(REG_RL_STATUS)[0] != 1:
                    return
                time.sleep(0.05)
        except IOError as e:
            raise SmoothStuck(f"連線失敗,無法確認手臂狀態:{e}")
        raise SmoothStuck("RL 關不掉")

    def preflight(self):
        """不動手臂的自我測試 (每次程式啟動第一次用連續模式時做一次)。"""
        if self.checked:
            return
        try:
            try:
                self.start()
                p = self.pose()
                self._write_points([p], 1)
                self._cmd(5, ST_TEST_DONE)
                r = self.read(0x1010, 12)
                seen = [_from_dw(r[i], r[i + 1]) for i in range(6, 12, 2)]
                if max(abs(a - b) for a, b in zip(seen, p[:3])) > 1.0:
                    raise SmoothUnavailable("RL 和 Modbus 的座標系 (UF / TF) 不一致")
            except IOError as e:
                raise SmoothUnavailable(str(e))
        finally:
            self.release()
        self.checked = True

    def _write_points(self, pts, speed):
        regs = []
        for p in pts:
            for v in p:
                regs += _dw(v)
            regs += [int(round(speed * 10)), 0, 10, 0]
        for i in range(0, len(regs), 10):
            self.write(PTS + i, regs[i:i + 10])
        self.write(BUF + 1, len(pts))
        self.write(BUF + 10, [1, 100, self.template, self.slot0])

    def run(self, pts, speed, poll=None, timeout=300.0):
        """pts 不含目前位置。回傳時手臂已停妥、RL 已關。poll() 為 True = 取消 (丟 Stopped)。"""
        pts = [[float(v) for v in p] for p in pts]
        if not pts or len(pts) > MAX_PTS:
            raise SmoothUnavailable(f"點數要在 1~{MAX_PTS}")
        speed = max(1, min(MAX_SPEED, speed))
        if self.arm.limits is not None:
            for p in pts:
                self.arm.limits.check(p)
        self.preflight()
        sent, why, err = False, "done", None
        try:
            self.start()
            self._write_points(pts, speed)
            self.write(BUF + 3, 0)
            self.write(BUF + 4, 0)
            sent = True
            self.write(BUF, 1)
            self._event("smooth_start", n=len(pts), speed=speed)
            t0, cancel_t, last_trace = time.monotonic(), None, 0.0
            while True:
                st = self.read(BUF)[0]
                if time.monotonic() - last_trace >= 0.08:
                    last_trace = time.monotonic()
                    self._event("tcp_trace", pose=self.pose(), flag=None)
                if st == ST_DONE:
                    break
                if st == ST_ERR:
                    err = self.message() or "RL 回報錯誤"
                    break
                if self.read(REG_RL_STATUS)[0] != 1:
                    err = "RL 中途停了 (看教導器警報)"
                    break
                now = time.monotonic()
                if cancel_t is None and ((poll is not None and poll()) or now - t0 > timeout):
                    why = "stop" if now - t0 <= timeout else "timeout"
                    self.write(BUF + 4, 1)
                    cancel_t = now
                elif cancel_t is not None and now - cancel_t > 20.0:
                    raise SmoothStuck("取消後 20 秒還沒停")
                time.sleep(0.03)
            self.release()
        except IOError as e:
            if sent:
                raise SmoothStuck(f"執行中斷線:{e}")
            self.release()
            raise SmoothUnavailable(str(e))
        except SmoothUnavailable:
            self.release()
            raise
        self._event("smooth_end", reason=why, error=err)
        if why == "stop":
            raise Stopped("使用者停止")
        if err or why == "timeout":
            raise SmoothFailed(err or "逾時")
        end = self.pose()
        if max(abs(a - b) for a, b in zip(end[:3], pts[-1][:3])) > 1.5:
            raise SmoothFailed("走完但不在終點")
        return end


class SimSmooth:
    """模擬控制器的連續路徑:沿折線一次走完 (中間不停)。fail=True 用來測試退回逐點。"""

    def __init__(self, arm, fail=False):
        self.arm, self.fail = arm, fail

    def run(self, pts, speed, poll=None, timeout=300.0):
        if self.fail:
            raise SmoothUnavailable("模擬:連續模式不可用")
        if self.arm.limits is not None:
            for p in pts:
                self.arm.limits.check(p)
        self.arm._event("smooth_start", n=len(pts), speed=speed)
        for p in pts:
            self.arm._move([float(v) for v in p], speed, True, poll, timeout)
        self.arm._event("smooth_end", reason="done")
        return self.arm.pose()


def polyline_len(pts):
    return sum(math.dist(a[:3], b[:3]) for a, b in zip(pts, pts[1:]))
