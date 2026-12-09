# -*- coding: utf-8 -*-
"""安裝檢查:python tools/check_env.py [--arm] [--camera]
不加參數只檢查套件與模擬;--camera 試開 RealSense;--arm 試連 Modbus (只讀,不動手臂)。"""
import argparse
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="store_true")
    ap.add_argument("--camera", action="store_true")
    a = ap.parse_args()
    ok = True
    print("Python", sys.version.split()[0])
    for mod, need in (("numpy", True), ("cv2", True), ("pymodbus", False), ("pyrealsense2", False)):
        try:
            m = importlib.import_module(mod)
            print(f"  {mod:13s} {getattr(m, '__version__', '?')}")
        except ImportError as e:
            print(f"  {mod:13s} 沒有安裝 ({'必要' if need else '實機才需要'}): {e}")
            ok = ok and not need
    import cv2
    if not hasattr(cv2, "aruco"):
        print("  cv2 沒有 aruco:請裝 opencv-contrib-python (先移除 opencv-python)")
        ok = False
    from cubestitch.sim import scene, render
    from cubestitch.vision import cubes
    img, dep, K = render.render(scene.preset("grid2x2"))
    r = cubes.detect(img, dep, K)
    total = sum(x["length_mm"] for x in r["seams"])
    print(f"  模擬自我測試 (2x2 方塊):接縫總長 {total:.0f} mm (應該約 120 mm,十字兩條)")
    ok = ok and 105 < total < 125
    if a.camera:
        from cubestitch.camera import RealSenseCamera
        cam = RealSenseCamera()
        s = cam.grab(3)
        cam.close()
        print(f"  RealSense:{s.color.shape},深度有效 {(s.depth_mm > 0).mean() * 100:.0f}%")
    if a.arm:
        from cubestitch import config
        from cubestitch.hw.arm import ModbusArm
        st = config.settings()
        arm = ModbusArm(st["robot_ip"], int(st["robot_port"]))
        arm.connect()
        print("  手臂:", arm.status())
        arm.close()
    print("OK" if ok else "有問題,看上面")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
