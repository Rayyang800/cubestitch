# -*- coding: utf-8 -*-
"""
夾筆 (只動夾爪,不移動手臂):python tools/grip_pen.py [--ip 192.168.1.1]
  o = 張開 (會先問:夾著的筆一張開就會掉)
  g = 夾緊 (倒數 3 秒,倒數時手離開夾爪;Ctrl+C 取消)
  s = 讀目前狀態      q / Esc = 離開
網頁的「✋ 夾筆」是同一套流程 (會先回 home、用對話框),網頁在跑工作時不要同時用這支。
夾筆 / 放開會記在 data/memory.json:張開後 (沒有筆) 網頁的校正和縫合會擋住;夾緊後要重做校正。
參考 PBL-path-planning 的 gripper_ctl.py:暫存器 0x02FE。實機的張開 / 夾緊和它的註解相反,
數字在 cubestitch/hw/arm.py 的 GRIP_OPEN / GRIP_CLOSE。
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubestitch import config  # noqa: E402
from cubestitch.hw.arm import ModbusArm  # noqa: E402

NAMES = {"open": "張開", "close": "夾緊", "off": "全部關閉"}
HELP = "o = 張開   g = 夾緊   s = 讀目前狀態   q / Esc = 離開   (不會移動手臂)"


def key():
    """讀一個按鍵 (Windows 不用按 Enter;其他系統要按 Enter)。"""
    try:
        import msvcrt
    except ImportError:
        return (input("> ").strip() or "\r")[0]
    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):          # 方向鍵等特殊鍵有第二碼:丟掉
        msvcrt.getwch()
        return ""
    return ch


def state(arm):
    try:
        return arm.gripper_state()
    except Exception as e:      # noqa: BLE001
        print(f"  讀不到夾爪狀態:{e}")
        return None


def show(arm):
    st = state(arm)
    if st is not None:
        print(f"  夾爪:{NAMES.get(st, '其他 (' + st + ')')}")


def main():
    s = config.settings()
    ap = argparse.ArgumentParser(description="夾筆 (只動夾爪,不移動手臂)")
    ap.add_argument("--ip", default=s["robot_ip"])
    ap.add_argument("--port", type=int, default=int(s["robot_port"]))
    ap.add_argument("--countdown", type=int, default=3, help="按 g 後倒數幾秒才夾")
    a = ap.parse_args()

    arm = ModbusArm(a.ip, a.port)
    try:
        arm.connect()
    except Exception as e:      # noqa: BLE001
        sys.exit(f"連不上手臂:{e}")
    print(HELP)
    show(arm)
    opened = False
    try:
        while True:
            ch = key().lower()
            if ch in ("q", "\x1b", "\x03"):
                break
            if ch == "o":
                print("  要張開了:夾爪上如果有筆,先用手扶住。按 Enter 張開,其他鍵取消")
                if key() not in ("\r", "\n"):
                    print("  取消,沒有張開")
                    continue
                arm.gripper(close=False)
                config.mark_pen_released()
                opened = True
                print("  張開了:把筆放進去 (筆尖朝下、筆身垂直、筆尖露出夾爪下方),扶好後按 g")
            elif ch == "g":
                was = state(arm)
                for n in range(a.countdown, 0, -1):
                    print(f"  {n} ... 手離開夾爪 (Ctrl+C 取消)")
                    time.sleep(1)
                arm.gripper(close=True)
                if opened or was != "close":        # 本來就夾著、也沒張開過 = 筆沒動,不用重做校正
                    config.mark_pen_regripped()
                    print("  夾緊了。換過筆要重做校正 (網頁的「叉叉校正」或「掃描校正」)")
                opened = False
                show(arm)
            elif ch == "s":
                show(arm)
            elif ch.strip():
                print(f"  ({ch!r} 沒有功能) " + HELP)
    except KeyboardInterrupt:
        print("\n  取消" + (" (夾爪還張開著)" if opened else ""))
    finally:
        arm.close()


if __name__ == "__main__":
    main()
