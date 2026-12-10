# -*- coding: utf-8 -*-
"""
執行計畫:抬筆移動、下筆、描繪、抬筆。

描繪方式 (網頁開關):
  continuous  控制器連續:直線 = 一個 MovL;折線 = RL 程式 MovL + PASS (中間不停)。
              RL 不能用 (SmoothUnavailable) -> 自動改成逐點並在紀錄說明;本次工作其餘筆畫也用逐點。
  stepwise    逐點:每 step_mm 一個 MovL (斷斷續續,但最可靠)。
下筆確認 (網頁開關):
  auto   完全相信深度量到的高度
  first  第一條先停在上方,網頁按鈕微調到剛好碰到,之後各條套用同樣修正
  each   每條都確認
任何時候按停止:目前動作停下 -> 抬筆 -> 回 home。
"""
import numpy as np

from .hw.arm import Stopped
from .hw.smooth import SmoothUnavailable, SmoothFailed, SmoothStuck
from .planner import densify


class Aborted(Exception):
    pass


def lift_home(ctx, z_safe=None):
    """不管發生什麼都要能做:先垂直抬到安全高度,再回 home。不看停止旗標。"""
    arm, home = ctx.arm, ctx.settings["home"]
    p = arm.pose()
    z = max(p[2], z_safe if z_safe is not None else home[2])
    z = min(z, home[2])
    if z - p[2] > 0.5:
        arm.move(p[:2] + [z] + p[3:], speed=ctx.settings["speed_travel"], linear=True)
    if max(abs(a - b) for a, b in zip(arm.pose()[:3], home[:3])) > 1.0:
        arm.move(home, speed=ctx.settings["speed_travel"], linear=False)


def _with_z(p, z):
    return [p[0], p[1], z] + list(p[3:])


def touch(ctx, pose_contact, title, allow_skip=True, xy=False, approach=None, sim_aim=None, down_max=8.0):
    """手臂停在 pose_contact 上方 approach_mm,讓使用者用按鈕微調到剛好碰到。
    回傳修正量 dz (= 實際接觸 z − 預測接觸 z),或 None = 跳過。
    xy=True:也可以水平微調 (掃描校正:把筆尖對準 tag 的角),回傳 (dx, dy, dz)。
    sim_aim:模擬用,回傳筆尖該去的手臂 xy (給模擬操作員 / 網頁顯示差多少)。"""
    s = ctx.settings
    arm = ctx.arm
    z_pred = pose_contact[2]
    z = z_pred + (s["approach_mm"] if approach is None else approach)
    x, y = float(pose_contact[0]), float(pose_contact[1])
    x0, y0 = x, y
    arm.move([x, y, z] + list(pose_contact[3:]), speed=s["speed_draw"], linear=True, poll=ctx.stopped)
    while True:
        info = {"title": title, "z": round(z, 2), "z_pred": round(z_pred, 2), "dz": round(z - z_pred, 2),
                "skip": allow_skip, "xy": bool(xy)}
        if xy:
            info.update({"dx": round(x - x0, 2), "dy": round(y - y0, 2)})
        if ctx.world is not None:
            info["sim_gap"] = round(ctx.world.gap(arm.pose()), 2)
            if sim_aim is not None:
                aim = np.asarray(sim_aim(), float)
                info["sim_xy"] = [round(float(aim[0] - x), 2), round(float(aim[1] - y), 2)]
        ans = ctx.ask("touch", info, keep=True)
        a = ans.get("action")
        if a == "nudge":
            dz = float(np.clip(float(ans.get("dz", 0) or 0), -3, 3))
            dx = float(np.clip(float(ans.get("dx", 0) or 0), -3, 3)) if xy else 0.0
            dy = float(np.clip(float(ans.get("dy", 0) or 0), -3, 3)) if xy else 0.0
            z_new = z + dz
            if z_new < z_pred - down_max:
                ctx.log(f"不能再往下:已經比預測低 {down_max:.0f} mm (請確認筆有沒有夾好)", "warn")
                continue
            if abs(x + dx - x0) > 25 or abs(y + dy - y0) > 25:
                ctx.log("水平微調不能超過 25 mm:估計差太多,請停止後檢查", "warn")
                continue
            if (dx or dy) and ctx.world is not None and ctx.world.gap([x + dx, y + dy, z_new]) < -0.3:
                ctx.log("模擬:筆尖壓著表面時不要水平移動,先往上一點", "warn")
                continue
            arm.move([x + dx, y + dy, z_new] + list(pose_contact[3:]), speed=min(5, s["speed_draw"]), linear=True,
                     poll=ctx.stopped)
            x, y, z = x + dx, y + dy, z_new
        elif a == "ok":
            ctx.close_prompt()
            return (x - x0, y - y0, z - z_pred) if xy else z - z_pred
        elif a == "skip" and allow_skip:
            ctx.close_prompt()
            return None
        elif a == "abort":
            ctx.close_prompt()
            raise Aborted("使用者中止")


def _tap_stroke(ctx, st, z_fix, hop, k, n):
    """只點關鍵點:每點都「空中水平移到正上方 -> 垂直點下去 -> 垂直抬起」,筆不在表面上拖,
    所以方塊沒有黏住也不會被推動。兩點之間的空中高度 = 兩點中較高的接觸面 + hop。回傳點了幾點。"""
    s, arm = ctx.settings, ctx.arm
    prev_c = None
    dots = st["dots"]
    for i, d in enumerate(dots):
        if ctx.stopped():
            raise Stopped("使用者停止")
        ctx.progress(k, n, f"第 {k + 1}/{n} 條 · 點 {i + 1}/{len(dots)}", stroke=st["id"])
        p = d["robot"]
        zc = d["z_contact"] + z_fix                    # 剛好碰到
        zt = p[2] + z_fix                              # 再壓 dot_press_mm
        z_air = max(zc, prev_c if prev_c is not None else zc) + hop
        cur = arm.pose()
        if cur[2] < z_air - 0.05:                      # 先垂直抬到夠高,才水平移動
            arm.move(_with_z(cur, z_air), speed=s["speed_draw"], linear=True, poll=ctx.stopped)
        arm.move([p[0], p[1], z_air] + list(p[3:]), speed=s["speed_travel"], linear=True, poll=ctx.stopped)
        arm.move([p[0], p[1], zt] + list(p[3:]), speed=s["speed_draw"], linear=True, poll=ctx.stopped)
        arm.move([p[0], p[1], zc + hop] + list(p[3:]), speed=s["speed_draw"], linear=True, poll=ctx.stopped)
        prev_c = zc
    return len(dots)


def run_plan(ctx, plan, on_stroke=None):
    """回傳 {"done": [...], "skipped": [...], "failed": [...], "mode_used": ..., "z_fix": ...}。"""
    s, arm = ctx.settings, ctx.arm
    mode = s["motion"]
    z_safe = plan["z_safe"]
    press = plan["press_mm"]
    rep = {"done": [], "skipped": [], "failed": [], "mode_used": mode, "z_fix": 0.0, "touched": []}
    z_fix, fixed = 0.0, False
    if not plan["strokes"]:
        return rep
    try:
        lift_home(ctx)
        for k, st in enumerate(plan["strokes"]):
            if ctx.stopped():
                raise Stopped("使用者停止")
            ctx.progress(k, len(plan["strokes"]), f"第 {k + 1}/{len(plan['strokes'])} 條 ({st['length_mm']:.0f} mm)", stroke=st["id"])
            pts = [list(p) for p in st["robot"]]
            above = _with_z(pts[0], z_safe)
            arm.move(above, speed=s["speed_travel"], linear=False, poll=ctx.stopped)
            # ---- 下筆高度 ----
            need = s["touch"] == "each" or (s["touch"] == "first" and not fixed)
            if need:
                contact = _with_z(pts[0], pts[0][2] + press + z_fix)
                dz = touch(ctx, contact, f"第 {k + 1} 條起點:把筆降到剛好碰到頂面")
                if dz is None:
                    rep["skipped"].append(st["id"])
                    arm.move(above, speed=s["speed_travel"], linear=True)
                    continue
                z_fix += dz
                fixed = True
                if hasattr(ctx, "set_zfix"):
                    ctx.set_zfix(z_fix)
                rep["touched"].append({"stroke": st["id"], "dz": round(z_fix, 3)})
                ctx.log(f"下筆修正 {z_fix:+.2f} mm (之後的筆畫都套用)" if s["touch"] == "first" else
                        f"下筆修正 {z_fix:+.2f} mm")
            pts = [_with_z(p, p[2] + z_fix) for p in pts]
            if plan.get("style") == "dots":
                rep["mode_used"] = "dots"
                rep.setdefault("dots", 0)
                rep["dots"] += _tap_stroke(ctx, st, z_fix, plan.get("dot_hop_mm", 4.0), k, len(plan["strokes"]))
                arm.move(_with_z(arm.pose(), z_safe), speed=s["speed_travel"], linear=True, poll=ctx.stopped)
                rep["done"].append(st["id"])
                if on_stroke:
                    on_stroke(st)
                continue
            arm.move(_with_z(pts[0], pts[0][2] + s["approach_mm"]), speed=s["speed_travel"], linear=True, poll=ctx.stopped)
            arm.move(pts[0], speed=s["speed_draw"], linear=True, poll=ctx.stopped)
            # ---- 描繪 ----
            try:
                if mode == "continuous":
                    if len(pts) == 2:
                        arm.move(pts[1], speed=s["speed_draw"], linear=True, poll=ctx.stopped)
                    else:
                        try:
                            ctx.smooth().run(pts[1:], s["speed_continuous"], poll=ctx.stopped)
                        except SmoothUnavailable as e:
                            ctx.log(f"連續模式不能用 ({e}) -> 這次改用逐點", "warn")
                            mode = rep["mode_used"] = "stepwise"
                            for q in densify(pts, s["step_mm"])[1:]:
                                arm.move(q, speed=s["speed_draw"], linear=True, poll=ctx.stopped)
                else:
                    for q in densify(pts, s["step_mm"])[1:]:
                        arm.move(q, speed=s["speed_draw"], linear=True, poll=ctx.stopped)
            except SmoothFailed as e:
                ctx.log(f"第 {k + 1} 條連續路徑中途失敗:{e} (已停妥),其餘改用逐點", "warn")
                rep["failed"].append(st["id"])
                mode = rep["mode_used"] = "stepwise"
                arm.move(_with_z(arm.pose(), z_safe), speed=s["speed_travel"], linear=True)
                continue
            arm.move(_with_z(pts[-1], z_safe), speed=s["speed_travel"], linear=True, poll=ctx.stopped)
            rep["done"].append(st["id"])
            if on_stroke:
                on_stroke(st)
    except SmoothStuck as e:
        ctx.log(f"連續路徑狀態不明:{e}。不再送任何動作,請現場確認 (必要時按實體急停)", "error")
        raise
    except (Stopped, Aborted):
        ctx.log("已停止:抬筆回 home", "warn")
        lift_home(ctx, z_safe)
        raise
    except Exception:
        try:
            lift_home(ctx, z_safe)
        except Exception as e2:      # noqa: BLE001
            ctx.log(f"抬筆回 home 也失敗:{e2}", "error")
        raise
    lift_home(ctx, z_safe)
    rep["z_fix"] = round(z_fix, 3)
    return rep
