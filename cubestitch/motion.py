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


SAFE_ABOVE_PAPER = 150.0   # 沒給 z_safe 時,回家前的安全高度 = 紙面接觸高度 + 150 mm (高過工作台上的方塊)


def _default_safe_z():
    from . import config
    cal = config.memory().get("calibration") or config.default_calibration()
    return float(cal["z_touch"]) + SAFE_ABOVE_PAPER


def lift_home(ctx, z_safe=None):
    """回 home,不管發生什麼都要能做 (不看停止旗標):
      1. 比安全高度低才垂直 (MovL) 抬到安全高度 (z_safe;沒給 = 紙面 + 150 mm),筆不會斜著拖過紙和方塊
      2. 關節移動 (MovP) 回 home
    12-10 實機:
      - 在 x 515 直線抬到 home 的高度 z 809 -> 抬到 z 770 手臂伸直了 (到達範圍邊界),停住、教導器警報。
        所以只抬到安全高度,不抬到 home 的高度。
      - 停在伸直的姿勢之後,連「往內水平」的 MovL 都被拒、又警報 (直線插補在伸直的地方算不出來);
        MovP 只算起點和終點的關節角,不受影響。所以最後一段一定用 MovP。"""
    arm, home = ctx.arm, ctx.settings["home"]
    sp = ctx.settings["speed_travel"]
    p = arm.pose()
    if max(abs(a - b) for a, b in zip(p[:3], home[:3])) <= 1.0:
        return
    z = min(_default_safe_z() if z_safe is None else z_safe, home[2])
    if z - p[2] > 0.5:
        arm.move(p[:2] + [z] + p[3:], speed=sp, linear=True)
    arm.move(home, speed=sp, linear=False)


def _with_z(p, z):
    return [p[0], p[1], z] + list(p[3:])


TOUCH_STEP_Z = 5.0         # 一次最多上下幾 mm (網頁 ▲5 / ▼5)
TOUCH_STEP_XY = 10.0       # 一次最多水平幾 mm
TOUCH_XY_MAX = 25.0        # 水平微調的範圍 (軟限制)
EXTEND_Z, EXTEND_XY = 10.0, 25.0          # 每按一次「放寬」多幾 mm
MAX_DOWN, MAX_XY = 60.0, 100.0            # 放寬的上限:再多就是估計整個錯了 (筆 / 相機 / 板子)


def _lower_floor(arm, z):
    """手臂的安全下限 (Limits.z_min) 至少放到 z,不然對話框允許的範圍會被它擋住,整個工作出錯。"""
    lim = getattr(arm, "limits", None)
    if lim is not None and lim.z_min is not None and z < lim.z_min:
        lim.z_min = z


def _limit_info(kind, down_max, xy_max):
    """對話框顯示的限制說明;還能放寬就附「放寬」按鈕。"""
    if kind == "z":
        if down_max >= MAX_DOWN:
            return {"kind": "z", "text": f"已經比預測低 {down_max:.0f} mm 還沒碰到,不能再放寬:"
                                         "請停止,檢查筆有沒有夾好、筆尖露出多少、工作台高度"}
        return {"kind": "z", "text": f"已經比預測低 {down_max:.0f} mm 還沒碰到 (筆可能夾得比較短)。"
                                     "確定筆尖下面是空的、還沒碰到,可以放寬再往下。",
                "button": f"放寬,再往下 {EXTEND_Z:.0f} mm"}
    if xy_max >= MAX_XY:
        return {"kind": "xy", "text": f"水平已經移動 {xy_max:.0f} mm,不能再放寬:請停止,確認要對準的角和相機有沒有動過"}
    return {"kind": "xy", "text": f"水平已經移動 {xy_max:.0f} mm,和預測差很多。先確認方向和要對準的角 (看圖),"
                                  "確定的話可以放寬。",
            "button": f"放寬,再移 {EXTEND_XY:.0f} mm"}


def touch(ctx, pose_contact, title, allow_skip=True, xy=False, approach=None, sim_aim=None, down_max=8.0, img=None):
    """手臂停在 pose_contact 上方 approach_mm,讓使用者用按鈕微調到剛好碰到。
    回傳修正量 dz (= 實際接觸 z − 預測接觸 z),或 None = 跳過。
    xy=True:也可以水平微調 (掃描校正:把筆尖對準 tag 的角),回傳 (dx, dy, dz)。
    往下 (比預測低 down_max) 和水平 (TOUCH_XY_MAX) 是「軟限制」:走到限制會停在限制上,對話框說明原因並出現
    「放寬」按鈕,使用者確認後每次多 EXTEND_Z / EXTEND_XY;手臂的安全下限跟著放寬,不會卡死也不會讓工作出錯。
    sim_aim:模擬用,回傳筆尖該去的手臂 xy (給模擬操作員 / 網頁顯示差多少)。img:對話框裡顯示的提示圖名稱。"""
    from .hw.arm import LimitError
    s = ctx.settings
    arm = ctx.arm
    z_pred = pose_contact[2]
    z = z_pred + (s["approach_mm"] if approach is None else approach)
    x, y = float(pose_contact[0]), float(pose_contact[1])
    x0, y0 = x, y
    xy_max = TOUCH_XY_MAX
    limit = None               # 目前擋住的原因 (對話框顯示):{"kind": "z" | "xy" | "hard", "text", "button"}
    _lower_floor(arm, z_pred - down_max - 1.0)
    arm.move([x, y, z] + list(pose_contact[3:]), speed=s["speed_draw"], linear=True, poll=ctx.stopped)
    while True:
        info = {"title": title, "z": round(z, 2), "z_pred": round(z_pred, 2), "dz": round(z - z_pred, 2),
                "skip": allow_skip, "xy": bool(xy), "limit": limit, "down_max": down_max, "img": img}
        if xy:
            info.update({"dx": round(x - x0, 2), "dy": round(y - y0, 2), "xy_max": xy_max})
        if ctx.world is not None:
            info["sim_gap"] = round(ctx.world.gap(arm.pose()), 2)
            if sim_aim is not None:
                aim = np.asarray(sim_aim(), float)
                info["sim_xy"] = [round(float(aim[0] - x), 2), round(float(aim[1] - y), 2)]
        ans = ctx.ask("touch", info, keep=True)
        a = ans.get("action")
        if a == "nudge":
            dz = float(np.clip(float(ans.get("dz", 0) or 0), -TOUCH_STEP_Z, TOUCH_STEP_Z))
            dx = float(np.clip(float(ans.get("dx", 0) or 0), -TOUCH_STEP_XY, TOUCH_STEP_XY)) if xy else 0.0
            dy = float(np.clip(float(ans.get("dy", 0) or 0), -TOUCH_STEP_XY, TOUCH_STEP_XY)) if xy else 0.0
            hit = None
            z_new = z + dz
            z_lim = z_pred - down_max
            if dz < 0 and z_new < z_lim - 1e-6:                      # 走到限制為止,剩下的不走
                z_new = max(z_lim, min(z, z_new)) if z > z_lim else z
                hit = "z"
            x_new = x0 + float(np.clip(x + dx - x0, -xy_max, xy_max))
            y_new = y0 + float(np.clip(y + dy - y0, -xy_max, xy_max))
            if abs(x_new - (x + dx)) > 1e-6 or abs(y_new - (y + dy)) > 1e-6:
                hit = hit or "xy"
            if (x_new != x or y_new != y) and ctx.world is not None and ctx.world.gap([x_new, y_new, z_new]) < -0.3:
                ctx.log("模擬:筆尖壓著表面時不要水平移動,先往上一點", "warn")
                continue
            if abs(x_new - x) > 1e-6 or abs(y_new - y) > 1e-6 or abs(z_new - z) > 1e-6:
                try:
                    arm.move([x_new, y_new, z_new] + list(pose_contact[3:]), speed=min(5, s["speed_draw"]),
                             linear=True, poll=ctx.stopped)
                    x, y, z = x_new, y_new, z_new
                except LimitError as e:              # 手臂工作範圍 (xy 盒子 / 最高 z):不能放寬,但不讓工作出錯
                    hit = "hard"
                    limit = {"kind": "hard", "text": f"手臂安全範圍擋住了:{e}"}
                    ctx.log(limit["text"], "warn")
                    continue
            new_limit = _limit_info(hit, down_max, xy_max) if hit else None
            if new_limit and (limit is None or limit.get("kind") != new_limit["kind"]):
                ctx.log(new_limit["text"], "warn")       # 同一個限制只記一次,不要洗版
            limit = new_limit
        elif a == "extend" and limit and limit.get("button"):
            if limit["kind"] == "z":
                down_max = min(MAX_DOWN, down_max + EXTEND_Z)
                _lower_floor(arm, z_pred - down_max - 1.0)
                ctx.log(f"放寬:最多可以比預測低 {down_max:.0f} mm")
            elif limit["kind"] == "xy":
                xy_max = min(MAX_XY, xy_max + EXTEND_XY)
                ctx.log(f"放寬:水平最多可以移動 {xy_max:.0f} mm")
            limit = None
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
