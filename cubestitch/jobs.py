# -*- coding: utf-8 -*-
"""
工作流程與狀態 (網頁和命令列共用)。

一鍵「縫合」= 拍照 -> 找接縫 -> 規劃 -> 描繪 -> 再拍照檢查 -> 回饋記憶。
同時只跑一個工作;停止按鈕 = 目前動作停下 -> 抬筆 -> 回 home。
"""
import json
import os
import queue
import threading
import time
import traceback

import cv2
import numpy as np

from . import config
from .hw.arm import Limits, ModbusArm, SimArm, Stopped
from .hw.smooth import Smooth, SimSmooth
from .motion import Aborted, lift_home, run_plan
from .planner import Mapping, plan as make_plan
from .vision import cubes
from .vision.inkcheck import check as ink_check

STAGES = {
    "stitch": ["photo", "seams", "plan", "draw", "check"],
    "scan": ["photo", "seams", "plan"],
    "draw": ["draw", "check"],
    "calibrate": ["photo", "touch", "draw", "measure"],
    "calibrate_scan": ["photo", "scan", "touch", "measure"],
    "home": ["home"],
    "check": ["check"],
}


class App:
    def __init__(self):
        self.lock = threading.RLock()
        self.subs = []
        self.logs = []
        self.images = {}             # name -> jpeg bytes
        self.job = None              # {"name", "stage", "stages", "progress", "t0"}
        self.thread = None
        self.stop_ev = threading.Event()
        self.prompt = None
        self.answers = queue.Queue()
        self.arm = None
        self.cam = None
        self.world = None
        self._smooth = None
        self.result = {}             # detection / plan / report / check (JSON)
        self.view = {}               # 給網頁畫的像素座標幾何
        self.pf = None               # 最近一張照片的紙座標系
        self.before = None           # 最近一次規劃時的照片 (畫完比對用)
        self.run_dir = None
        self._last_pose_t = 0.0
        self.z_fix_live = 0.0
        self.reset_hardware()

    # ------------------------------------------------------------ 事件
    def publish(self, kind, data):
        msg = {"type": kind, "data": data, "t": time.time()}
        with self.lock:
            for q in list(self.subs):
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    pass

    def subscribe(self):
        q = queue.Queue(maxsize=500)
        with self.lock:
            self.subs.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.subs:
                self.subs.remove(q)

    def log(self, msg, level="info"):
        rec = {"t": time.strftime("%H:%M:%S"), "msg": str(msg), "level": level}
        with self.lock:
            self.logs.append(rec)
            self.logs = self.logs[-300:]
        if self.run_dir:
            with open(os.path.join(self.run_dir, "log.txt"), "a", encoding="utf-8") as f:
                f.write(f"{rec['t']} [{level}] {msg}\n")
        self.publish("log", rec)

    # ------------------------------------------------------------ 硬體
    def reset_hardware(self, scene=None):
        s = config.settings()
        with self.lock:
            if self.job:
                raise RuntimeError("工作進行中,不能切換")
            if self.arm is not None:
                try:
                    self.arm.close()
                except Exception:      # noqa: BLE001
                    pass
            if self.cam is not None:
                try:
                    self.cam.close()
                except Exception:      # noqa: BLE001
                    pass
            self._smooth = None
            cal = config.memory().get("calibration") or config.default_calibration()
            if s["mode"] == "sim":
                from .camera import SimCamera, SimWorld
                from .sim import scene as sc
                if scene is None:
                    scene = sc.preset(s["sim_scene"], seed=int(s["sim_seed"]))
                self.world = SimWorld(scene, board=s.get("board", "sheet"))
                self.arm = SimArm(s["home"], time_scale=float(s["sim_time_scale"]))
                self.arm.on_sample = self._sim_sample
                self.cam = SimCamera(self.world, self.arm.pose, s["home"])
            else:
                from .camera import RealSenseCamera
                self.world = None
                self.arm = ModbusArm(s["robot_ip"], int(s["robot_port"]))
                self.cam = RealSenseCamera()
            self.arm.limits = Limits(z_min=float(cal["z_touch"]) - 1.5, z_max=float(s["home"][2]) + 5.0)
            self.arm.log = self._arm_event
            self.result, self.view, self.images, self.pf, self.before = {}, {}, {}, None, None
        self.publish("state", self.state())

    def _sim_sample(self, xyz):
        self.world.sample(xyz)

    def _arm_event(self, t, **kw):
        if t == "tcp_trace" and kw.get("pose"):
            now = time.monotonic()
            if now - self._last_pose_t >= 0.06:
                self._last_pose_t = now
                self.publish("pose", self._pose_view(kw["pose"]))
            return                       # 軌跡點太多,不寫檔
        if t in ("move_done", "move_stopped", "move_error", "cmd_stop", "smooth_start", "smooth_end"):
            self.publish("arm", {"event": t, **{k: v for k, v in kw.items() if k != "pose"},
                                 "pose": self._pose_view(kw.get("pose"))})
        if self.run_dir:
            with open(os.path.join(self.run_dir, "arm_events.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(time.time(), 3), "type": t, **kw}, ensure_ascii=False) + "\n")

    def _pose_view(self, pose=None):
        try:
            p = pose or self.arm.pose()
        except Exception:      # noqa: BLE001
            return None
        out = {"robot": [round(v, 2) for v in p[:3]]}
        if self.pf is not None:
            cal = config.memory().get("calibration") or config.default_calibration()
            mp = Mapping(cal)
            xy = mp.to_paper(p[:2])
            h = float(np.clip(p[2] - mp.z_touch, 0, 0.8 * self.pf.cam_h))
            uv = self.pf.paper_to_pix([xy], h)[0]
            uv0 = self.pf.paper_to_pix([xy], 0.0)[0]
            out["down"] = self._pen_down(p)
            out.update({"paper": [round(float(v), 1) for v in xy], "h": round(h, 1),
                        "px": [round(float(v), 1) for v in uv], "px0": [round(float(v), 1) for v in uv0]})
        return out

    def _pen_down(self, p):
        """筆尖有沒有碰到表面 (給網頁畫同步筆跡):靠近某條筆畫且高度到了那條的接觸高度。
        校正時 (沒有筆畫) 用紙面高度。"""
        pl = (self.result or {}).get("plan")
        z = float(p[2])
        if self.job and self.job.get("name") in ("calibrate", "calibrate_scan") or not pl:
            cal = config.memory().get("calibration") or config.default_calibration()
            return z <= float(cal["z_touch"]) + 0.8
        best = None
        for st in pl["strokes"]:
            R = np.asarray(st["robot"], float)
            for a, b in zip(R, R[1:]):
                d = b[:2] - a[:2]
                tt = float(np.clip((np.asarray(p[:2]) - a[:2]) @ d / max(1e-9, d @ d), 0, 1))
                dist = float(np.linalg.norm(a[:2] + tt * d - p[:2]))
                if best is None or dist < best[0]:
                    best = (dist, st["z_contact"])
        return bool(best and best[0] < 4.0 and z <= best[1] + self.z_fix_live + 0.8)

    def pose_tick(self):
        """網頁定時輪詢用 (模擬時手臂動得快,用事件流送 10 Hz)。"""
        return self._pose_view()

    def smooth(self):
        if self._smooth is None:
            self._smooth = SimSmooth(self.arm) if isinstance(self.arm, SimArm) else Smooth(self.arm)
        return self._smooth

    # ------------------------------------------------------------ 狀態
    def state(self):
        mem = config.memory()
        cal = mem.get("calibration")
        with self.lock:
            return {"settings": config.settings(), "job": self.job, "prompt": self.prompt,
                    "logs": self.logs[-80:], "images": sorted(self.images), "result": self.result,
                    "view": self.view, "calibration": cal or dict(config.default_calibration()),
                    "calibrated": bool(cal), "feedback": {"height_bias": mem.get("height_bias", [])[-5:],
                                                          "xy_offset": mem.get("xy_offset", [])[-5:]},
                    "sim": self.world is not None,
                    "scene": self.world.scene.get("name") if self.world is not None else None,
                    "pose": self._pose_view()}

    def set_image(self, name, bgr, w=1280):
        if bgr.shape[1] > w:
            bgr = cv2.resize(bgr, (w, int(bgr.shape[0] * w / bgr.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            with self.lock:
                self.images[name] = buf.tobytes()
            self.publish("image", {"name": name, "v": time.time()})

    # ------------------------------------------------------------ 工作
    def start(self, name, **kw):
        fn = {"stitch": self._job_stitch, "scan": self._job_scan, "draw": self._job_draw,
              "calibrate": self._job_calibrate, "calibrate_scan": self._job_calibrate_scan,
              "home": self._job_home, "check": self._job_check}.get(name)
        if fn is None:
            raise KeyError(name)
        with self.lock:
            if self.job:
                raise RuntimeError(f"「{self.job['name']}」還在進行")
            if name == "draw" and not self.result.get("plan"):
                raise RuntimeError("還沒有規劃:先按「看一看」或直接「縫合」")
            self.stop_ev.clear()
            self.z_fix_live = 0.0
            self.job = {"name": name, "stage": None, "stages": STAGES[name], "done": [], "progress": None,
                        "t0": time.time()}
            self.prompt = None
            while not self.answers.empty():
                self.answers.get_nowait()
            self.run_dir = os.path.join(config.RUNS, time.strftime("%Y%m%d_%H%M%S_") + name)
            os.makedirs(self.run_dir, exist_ok=True)
        self.publish("job", self.job)
        self.thread = threading.Thread(target=self._wrap, args=(name, fn, kw), daemon=True)
        self.thread.start()

    def _wrap(self, name, fn, kw):
        ctx = Ctx(self)
        ok = False
        try:
            if not self.arm_connected():
                self.arm.connect()
            fn(ctx, **kw)
            ok = True
        except (Stopped, Aborted) as e:
            self.log(f"已停止:{e}", "warn")
        except Exception as e:      # noqa: BLE001
            self.log(f"{type(e).__name__}: {e}", "error")
            if self.run_dir:
                with open(os.path.join(self.run_dir, "error.txt"), "w", encoding="utf-8") as f:
                    f.write(traceback.format_exc())
        finally:
            with self.lock:
                j = self.job or {}
                self.job = None
                self.prompt = None
            self.publish("job_end", {"name": name, "ok": ok, "dt": round(time.time() - j.get("t0", time.time()), 1)})
            self.publish("state", self.state())

    def arm_connected(self):
        return bool(getattr(self.arm, "connected", False))

    def stop(self):
        self.stop_ev.set()
        with self.lock:
            self.prompt = None
        self.answers.put({"action": "abort"})
        self.log("停止!", "warn")
        if self.job is None:
            return
        try:
            if not isinstance(self.arm, SimArm):
                pass                    # 實機:等待中的 move() 看到停止旗標會送 0x0300=0
        except Exception:      # noqa: BLE001
            pass

    def answer(self, ans):
        with self.lock:
            if self.prompt is None:
                return False
            if ans.get("id") not in (None, self.prompt["id"]):
                return False
        self.answers.put(ans)
        return True

    # ---- 個別工作 ----
    def _scan(self, ctx):
        s = ctx.settings
        ctx.stage("photo")
        lift_home(ctx)
        snap = ctx.grab("scan")
        ctx.stage("seams")
        t0 = time.time()
        det = cubes.detect(snap.color, snap.depth_mm, snap.K)
        self.pf = det["pf"]
        summ = cubes.summary(det)
        if s.get("look_close", True) and det["groups"]:
            summ = self._look_close(ctx, det, summ)
        self.log(f"找到 {len(det['groups'])} 個頂面平台、{len(det['seams'])} 條接縫、{len(det['steps'])} 條高低差邊 "
                 f"({time.time() - t0:.1f} s)。方塊邊長估計 {det['cube_mm']:.0f} mm")
        ctx.stage("plan")
        mem = config.memory()
        cal = mem.get("calibration") or config.default_calibration()
        if not mem.get("calibration"):
            self.log("還沒做過叉叉校正:先用 Delta_Arm 匯入的換算 (誤差可能幾 mm)", "warn")
        pl = make_plan(summ, cal, s, mem)
        if pl["strokes"]:
            z_lo = min(p[2] for st in pl["strokes"] for p in st["robot"])
            self.arm.limits.z_min = min(self.arm.limits.z_min, z_lo - 0.5)
        if pl.get("style") == "dots":
            self.log(f"只點關鍵點 (測試):{len(pl['strokes'])} 條接縫共 {pl['n_dots']} 點 (端點、轉角、"
                     f"每 ≤{ctx.settings.get('dot_spacing_mm', 20):.0f} mm 一點),每點垂直點下去,不拖")
        self.log(f"規劃 {len(pl['strokes'])} 筆,描繪 {pl['draw_mm']:.0f} mm、空中 {pl['travel_mm']:.0f} mm"
                 + (f";靠近高牆切掉 {pl['wall_cut_mm']:.0f} mm" if pl.get("wall_cut_mm") else "")
                 + (f";套用回饋 xy {pl['xy_offset']} z {pl['z_bias']:+.2f}" if (any(pl["xy_offset"]) or pl["z_bias"]) else ""))
        self.before = snap
        self.result = {"detect": _jsonable(summ), "plan": pl}
        self.view = self._geometry(det, pl)
        with open(os.path.join(self.run_dir, "result.json"), "w", encoding="utf-8") as f:
            json.dump(self.result, f, ensure_ascii=False, indent=1, default=_jd)
        self.publish("result", {"result": self.result, "view": self.view})
        return pl

    def _look_close(self, ctx, det, summ):
        """垂直下降 look_dz 近拍,重量每個頂面平台的高度 (遠距離深度有固定偏差,近一點才準)。"""
        from .vision.closeup import frame_for_close, remeasure
        s = ctx.settings
        home = list(s["home"])
        cal = config.memory().get("calibration") or config.default_calibration()
        mp = Mapping(cal)
        hmax = max([float(g["level"]) for g in summ["groups"]] + [0.0])
        dz = float(s.get("look_dz", 150.0))
        room = home[2] - (mp.z_touch + hmax + 40.0)          # 筆尖要比最高的面高 40 mm 以上
        if room < dz:
            dz = room
        if dz < 40.0:
            self.log(f"近拍略過:方塊太高 ({hmax:.0f} mm),下降空間不夠", "warn")
            return summ
        ctx.stage("photo")
        self.arm.move(home[:2] + [home[2] - dz] + home[3:], speed=s["speed_travel"], linear=True, poll=ctx.stopped)
        close = ctx.grab("close", show=False)
        lift_home(ctx)
        k = float(np.sqrt(abs(np.linalg.det(np.asarray(cal["A"], float)))))      # 紙面單位 -> mm
        pf_c = frame_for_close(det["pf"], close, [0.0, 0.0, dz / k])
        try:
            summ2, rep = remeasure(summ, close, pf_c)
        except RuntimeError as e:
            self.log(f"近拍量不到 ({e}),用 home 的高度", "warn")
            return summ
        parts = [f"#{g['id']} {g['home_mm']:.1f}→{g['close_mm']:.1f}" if g.get("used") else
                 f"#{g['id']} {g['home_mm']:.1f} (沒改:{g.get('why', '')})" for g in rep["groups"]]
        self.log(f"近拍 (下降 {dz:.0f} mm,相機離紙 {rep['cam_to_plane_mm']:.0f} mm,"
                 f"{'看到四個 tag' if rep['frame'] == 'detected' else '用手臂下降量推算座標'}) 重量高度:" + "、".join(parts) + " mm")
        summ2["close_look"] = rep
        return summ2

    def _geometry(self, det, pl):
        pf = det["pf"]

        def px(pts, h):
            return np.asarray(pf.paper_to_pix(np.asarray(pts, float), h)).round(1).tolist()
        g = [{"id": gr["id"], "level": round(gr["level"], 1), "outline": [px(o, gr["level"]) for o in gr["outline"]]}
             for gr in det["groups"]]
        se = [{"id": s["id"], "px": px([s["p0"], s["p1"]], s["h"]), "len": round(s["length_mm"], 1),
               "h": round(s["h"], 1), "score": round(float(s.get("score", 0)), 2)} for s in det["seams"]]
        stp = [{"px": px([s["p0"], s["p1"]], s["h_high"]), "len": round(s["length_mm"], 1)} for s in det["steps"]]
        sk = [{"id": st["id"], "px": [px([p], h)[0] for p, h in zip(st["paper"], st["h"])], "len": st["length_mm"],
               "kind": st["kind"], "dots": [px([d["paper"]], d["h"])[0] for d in st.get("dots", [])]}
              for st in pl["strokes"]]
        tags = [np.asarray(v).round(1).tolist() for v in pf.tag_corner_pixels().values()]
        crop = _crop(pf, det["H"].shape)
        return {"groups": g, "seams": se, "steps": stp, "strokes": sk, "tags": tags, "crop": crop,
                "size": [int(det["H"].shape[1]), int(det["H"].shape[0])]}

    def set_paper_view(self, pf, shape):
        """只有紙 (校正時):網頁需要紙座標系才能畫筆尖與同步筆跡。"""
        self.pf = pf
        self.view = {"groups": [], "seams": [], "steps": [], "strokes": [], "crop": _crop(pf, shape),
                     "tags": [np.asarray(v).round(1).tolist() for v in pf.tag_corner_pixels().values()],
                     "size": [int(shape[1]), int(shape[0])]}
        self.publish("view", self.view)

    def _draw(self, ctx, pl):
        ctx.stage("draw")
        done_px = []

        def on_stroke(st):
            done_px.append(st["id"])
            self.publish("stroke_done", {"id": st["id"]})
        rep = run_plan(ctx, pl, on_stroke)
        self.result["report"] = rep
        self.log(f"畫完 {len(rep['done'])} 條" + (f",跳過 {len(rep['skipped'])}" if rep["skipped"] else "")
                 + (f",失敗 {len(rep['failed'])}" if rep["failed"] else "") + f"(方式:{rep['mode_used']})")
        if rep["touched"]:
            config.add_feedback("height_bias", {"dz": round(pl["z_bias"] + rep["z_fix"], 3),
                                                "close": bool(pl.get("close_look"))})
            self.log(f"記住下筆高度修正 {pl['z_bias'] + rep['z_fix']:+.2f} mm (下次自動套用)")
        return rep

    def _check(self, ctx, pl):
        ctx.stage("check")
        if self.before is None:
            raise RuntimeError("沒有畫之前的照片可以比對")
        lift_home(ctx)
        after = ctx.grab("after")
        done = set(self.result.get("report", {}).get("done", [st["id"] for st in pl["strokes"]]))
        strokes = [st for st in pl["strokes"] if st["id"] in done]
        if not strokes:
            return None
        if pl.get("style") == "dots":
            from .vision.dotcheck import check as dot_check
            ck = dot_check(self.before.color, after.color, strokes, after.K)
            self.result["check"] = ck
            msg = f"檢查:找到 {ck['found']}/{ck['n']} 個點"
            if ck.get("err_mean_mm") is not None:
                msg += (f",落點誤差 平均 {ck['err_mean_mm']} / 最大 {ck['err_max_mm']} mm"
                        f";垂直接縫 平均 {ck.get('lateral_mean_mm')} / 最大 {ck.get('lateral_max_mm')} mm"
                        f";整體偏移 (紙面) {ck['offset_paper']} mm,扣掉整體偏移後的散布 {ck['spread_mm']} mm")
            self.log(msg)
            miss = [r for r in ck["dots"] if not r["found"]]
            if miss:
                self.log(f"{len(miss)} 個點沒找到 (筆沒碰到?或點在和筆同色的面上)", "warn")
            self.view["dotcheck"] = self._dot_view(ck)
        else:
            ck = ink_check(self.before.color, after.color, strokes, after.K)
            self.result["check"] = ck
            self.log(f"檢查:平均覆蓋 {ck['coverage'] * 100:.0f}%" +
                     (f",筆跡整體偏移 (紙面) {ck['offset_paper']} mm" if ck["offset_paper"] else ""))
            bad = [r["id"] for r in ck["strokes"] if r["coverage"] < 0.6]
            if bad:
                self.log(f"第 {', '.join(str(b + 1) for b in bad)} 條覆蓋不足 (筆沒碰到?壓太輕?)", "warn")
        if ck["offset_paper"] and ctx.settings.get("use_feedback", True) and                 (pl.get("style") != "dots" or ck["found"] >= 4):
            e = np.asarray(ck["offset_paper"])
            if 0.3 < np.linalg.norm(e) < 6.0:
                cal = config.memory().get("calibration") or config.default_calibration()
                A = np.asarray(cal["A"], float)
                d = np.asarray(pl["xy_offset"], float) - A @ e
                config.add_feedback("xy_offset", {"d": d.round(3).tolist(), "e_paper": e.round(3).tolist()})
                self.log(f"記住 xy 修正 {d.round(2).tolist()} mm (手臂座標,下次自動套用)")
        self.publish("result", {"result": self.result, "view": self.view})
        return ck

    def _dot_view(self, ck):
        pf = self.pf
        if pf is None:
            return []
        out = []
        for r in ck["dots"]:
            t = pf.paper_to_pix([r["target"]], r["h"])[0]
            v = {"t": np.round(t, 1).tolist(), "found": r["found"]}
            if r["found"]:
                v["f"] = np.round(pf.paper_to_pix([r["paper"]], r["h"])[0], 1).tolist()
                v["err"] = r["err_mm"]
            out.append(v)
        return out

    def _job_scan(self, ctx):
        self._scan(ctx)

    def _job_stitch(self, ctx):
        pl = self._scan(ctx)
        if not pl["strokes"]:
            self.log("沒有需要畫的接縫", "warn")
            return
        self._draw(ctx, pl)
        self._check(ctx, pl)

    def _job_draw(self, ctx):
        pl = self.result["plan"]
        self._draw(ctx, pl)
        self._check(ctx, pl)

    def _job_check(self, ctx):
        self._check(ctx, self.result["plan"])

    def _job_home(self, ctx):
        ctx.stage("home")
        lift_home(ctx)

    def _job_calibrate_scan(self, ctx):
        from . import calib_scan
        if ctx.settings.get("board") != "aruco":
            raise RuntimeError("掃描校正是給 ArUco 工作台用的:先在設定把「工作台」切到 ArUco")
        cal = calib_scan.run(ctx)
        config.set_calibration(cal)
        self.result["calibration"] = cal
        self.arm.limits.z_min = cal["z_touch"] - 1.5 - 3.0

    def _job_calibrate(self, ctx):
        from . import calib
        cal = calib.run(ctx)
        config.set_calibration(cal)
        self.result["calibration"] = cal
        self.arm.limits.z_min = cal["z_touch"] - 1.5


class Ctx:
    def __init__(self, app):
        self.app = app
        self.settings = config.settings()
        self.arm = app.arm
        self.world = app.world
        self._pid = 0

    def stopped(self):
        return self.app.stop_ev.is_set()

    def log(self, msg, level="info"):
        self.app.log(msg, level)

    def stage(self, name):
        j = self.app.job
        if j:
            if j["stage"] and j["stage"] not in j["done"]:
                j["done"].append(j["stage"])
            j["stage"] = name
            j["progress"] = None
            self.app.publish("job", j)

    def progress(self, i, n, text, stroke=None):
        j = self.app.job
        if j:
            j["progress"] = {"i": i, "n": n, "text": text, "stroke": stroke}
            self.app.publish("job", j)

    def smooth(self):
        return self.app.smooth()

    def set_zfix(self, dz):
        self.app.z_fix_live = float(dz)

    def grab(self, name, show=True):
        snap = self.app.cam.grab()
        if self.app.run_dir:
            snap.save(os.path.join(self.app.run_dir, name))
        if show:                         # 近拍不換畫面 (網頁的疊圖是 home 照片的像素座標)
            self.app.set_image("photo", snap.color)
        return snap

    def image(self, name, bgr):
        self.app.set_image(name, bgr)

    def ask(self, kind, info, keep=False):
        """顯示提示並等回答。keep=True:回答後提示不關 (同一個 id),連續按的微調都會依序處理。"""
        with self.app.lock:
            cur = self.app.prompt
            if not (keep and cur and cur["kind"] == kind):
                self._pid += 1
            p = {"id": self._pid, "kind": kind, "info": info}
            self.app.prompt = p
        self.app.publish("prompt", p)
        try:
            while True:
                if self.app.stop_ev.is_set():
                    raise Stopped("使用者停止")
                try:
                    a = self.app.answers.get(timeout=0.2)
                except queue.Empty:
                    continue
                if a.get("action") == "abort" and self.app.stop_ev.is_set():
                    raise Stopped("使用者停止")
                if a.get("id") not in (None, self._pid):
                    continue
                if keep and a.get("action") == "nudge":
                    return a
                keep = False
                return a
        finally:
            if not keep:
                self.close_prompt()

    def close_prompt(self):
        with self.app.lock:
            self.app.prompt = None
        self.app.publish("prompt", None)


def _crop(pf, shape):
    box = pf.drawable_box(margin=-40.0)                 # 紙外再多一點
    c = pf.paper_to_pix([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]])
    x0, y0 = np.maximum(c.min(0), 0)
    x1, y1 = np.minimum(c.max(0), [shape[1], shape[0]])
    return [round(float(x0), 1), round(float(y0), 1), round(float(x1 - x0), 1), round(float(y1 - y0), 1)]


def _jd(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def _jsonable(x):
    return json.loads(json.dumps(x, default=_jd))
