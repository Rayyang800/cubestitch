# -*- coding: utf-8 -*-
"""12-10 實機:紙和 Delta_Arm 12-09 校正時相比轉了 180°。
以前叉叉校正只修平移,其餘 8 點以第一點為中心整個轉過來,畫到 tag 上,之後的照片找不到紙 -> 校正失敗。
現在:第二點量方向 -> 修正 -> 再畫其餘點;之後的照片有 tag 被蓋住但相機沒動,也沿用之前照片的紙面位置。
第一點旁邊有方塊、放不下第二點,而且第一點偏很多 -> 停下來請人把方塊移開 (不能冒險,舊流程會壓到方塊)。"""
import threading
import time

import numpy as np
import pytest

from cubestitch.calib import fix_rotation, second_point
from cubestitch.planner import Mapping

CENTER = np.array([148.1, 105.3])        # 護貝紙可畫範圍中央


def _rotated_truth():
    """紙轉 180° (繞離中央 15 mm 的點):中央那點差約 31 mm,和實機一樣。"""
    from cubestitch import camera
    t = camera._orig_sim_truth()
    A0, t0 = np.asarray(t["A"], float), np.asarray(t["t"], float)
    pc = CENTER + [10.5, 11.5]
    return dict(t, A=(-A0).tolist(), t=(A0 @ (2 * pc) + t0).tolist())


def _corner_cube(name, seed=0):
    """紙中央空著 (和實機校正時一樣),右下角放一個方塊。"""
    from cubestitch.sim import scene as sc
    return {"name": "corner", "cubes": [sc.cube(215.0, 135.0, "orange")], "ink": []}


@pytest.fixture()
def app(tmp_path, monkeypatch, request):
    monkeypatch.setattr("cubestitch.config.DATA", str(tmp_path))
    monkeypatch.setattr("cubestitch.config.RUNS", str(tmp_path / "runs"))
    from cubestitch import camera, config, jobs
    from cubestitch.sim import scene as sc
    monkeypatch.setattr(camera, "_orig_sim_truth", camera.sim_truth, raising=False)
    monkeypatch.setattr(camera, "sim_truth", lambda seed=7: _rotated_truth())
    scene = getattr(request, "param", "corner")
    if scene == "corner":
        monkeypatch.setattr(sc, "preset", _corner_cube)
    config.update_settings({"mode": "sim", "sim_time_scale": 0.0, "touch": "first", "sim_scene": scene})
    a = jobs.App()
    q = a.subscribe()
    stop = threading.Event()

    def answer():
        while not stop.is_set():
            try:
                m = q.get(timeout=0.1)
            except Exception:   # noqa: BLE001
                continue
            if m["type"] == "prompt" and m["data"]:
                g = m["data"]["info"].get("sim_gap")
                if g is not None and abs(g) > 0.1:
                    a.answer({"id": m["data"]["id"], "action": "nudge", "dz": -g})
                else:
                    a.answer({"id": m["data"]["id"], "action": "ok"})
    th = threading.Thread(target=answer, daemon=True)
    th.start()
    yield a
    stop.set()


def _run(app, job, timeout=300):
    app.start(job)
    t0 = time.time()
    while app.job and time.time() - t0 < timeout:
        time.sleep(0.05)
    assert app.job is None


def _ink_on_tags(world):
    from cubestitch.vision.paper import PaperFrame
    lay = PaperFrame().layout
    boxes = [np.asarray(t["corners_mm"], float) for t in lay["tags"]]
    bad = []
    for k in world.ink:
        for p in k["pts"]:
            for b in boxes:
                if b[:, 0].min() - 1 <= p[0] <= b[:, 0].max() + 1 and b[:, 1].min() - 1 <= p[1] <= b[:, 1].max() + 1:
                    bad.append(p)
    return bad


def test_sheet_rotated_180_calibrates_without_touching_tags(app):
    from cubestitch import config
    _run(app, "calibrate")
    errs = [l["msg"] for l in app.logs if l["level"] == "error"]
    assert not errs, errs
    assert any("方向相反" in l["msg"] for l in app.logs)
    assert not _ink_on_tags(app.world)
    cal = config.memory()["calibration"]
    tr = _rotated_truth()
    assert np.abs(np.array(cal["A"]) - tr["A"]).max() < 0.01
    assert np.abs(np.array(cal["t"]) - tr["t"]).max() < 1.0
    assert not app.world.crash


@pytest.mark.parametrize("app", ["tower"], indirect=True)
def test_rotated_and_crowded_center_stops_instead_of_hitting_cubes(app):
    """tower:紙中央左右都有方塊,第一點落點旁邊放不下第二點 -> 停下來,不冒險畫其餘點。"""
    from cubestitch import config
    _run(app, "calibrate")
    errs = [l["msg"] for l in app.logs if l["level"] == "error"]
    assert len(errs) == 1 and "方塊移開" in errs[0], errs
    assert not app.world.crash and not _ink_on_tags(app.world)
    assert config.memory().get("calibration") is None


def test_fix_rotation_math():
    rng = np.random.default_rng(3)
    A0 = np.array([[-0.0075, -1.0291], [-1.0327, 0.0077]])
    t0 = np.array([620.6, 66.5])
    for deg in (180.0, 90.0, -37.0, 3.0):
        a = np.radians(deg)
        Rt = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pc = CENTER + rng.normal(0, 6, 2)                       # 繞中央附近的點轉
        true_to_paper = lambda r: Rt @ (np.linalg.solve(A0, r - t0) - pc) + pc   # noqa: E731
        mp = Mapping({"A": A0.tolist(), "t": t0.tolist(), "z_touch": 470.0})
        f0 = true_to_paper(mp.to_robot(CENTER))
        mp.t = mp.t - mp.A @ (f0 - CENTER)
        p2, d = second_point(f0, (53, 52, 243, 158), CENTER)
        f2 = true_to_paper(mp.to_robot(p2))
        assert np.linalg.norm(f2 - f0) == pytest.approx(d)       # 不管轉幾度,都在半徑 d 的圓上
        got, ratio = fix_rotation(mp, f0, p2, f2)
        assert ((got - deg + 180) % 360 - 180) == pytest.approx(0, abs=1e-6) and ratio == pytest.approx(1)
        for q in ([61, 60], [235, 150], [148, 105]):
            assert np.allclose(true_to_paper(mp.to_robot(q)), q, atol=1e-6)


def test_second_point_refuses_when_first_mark_is_at_the_edge():
    with pytest.raises(RuntimeError, match="太靠近"):
        second_point([58.0, 100.0], (53, 52, 243, 158), CENTER)


def _x(c, a=6.0, w=3.0):
    return [{"pts": [[c[0] - a, c[1] - a], [c[0] + a, c[1] + a]], "h": 0.0, "color": [150, 60, 25], "width": w},
            {"pts": [[c[0] - a, c[1] + a], [c[0] + a, c[1] - a]], "h": 0.0, "color": [150, 60, 25], "width": w}]


def test_after_photo_with_covered_tag_uses_before_frame():
    from cubestitch.sim import scene as sc
    from cubestitch.sim.render import render
    from cubestitch.vision.marks import find_marks
    from cubestitch.vision.paper import PaperFrame
    base = dict(sc.preset("photo_l", seed=1), ink=[], cubes=[])     # 中央的方塊拿掉,記號畫在紙上
    lay = PaperFrame().layout
    tag = np.asarray(next(t for t in lay["tags"] if t["id"] == 1)["corners_mm"], float)
    cover = []
    for dx in (-8, 0, 8):
        cover += _x(tag.mean(0) + [dx, 0], a=7.0, w=4.0)
    before, _, K = render(base, seed=1)
    after, _, _ = render(dict(base, ink=cover + _x([150.0, 100.0])), seed=2)
    pa = PaperFrame(K=K)
    assert not pa.detect(after) and pa.missing == [1]             # tag 1 被記號蓋住
    notes = []
    f = find_marks(before, after, [[150.0, 100.0]], K=K, radius=12.0, on_note=notes.append)[0]
    assert f["ok"] and np.hypot(*(np.asarray(f["paper_mm"]) - [150.0, 100.0])) < 1.0
    assert notes and "沿用之前照片" in notes[0]
    moved, _, _ = render(dict(base, ink=cover), cam_offset=(10.0, 0.0, 0.0), seed=3)
    with pytest.raises(RuntimeError, match="之後的照片"):              # 相機動了就不能沿用
        find_marks(before, moved, [[150.0, 100.0]], K=K, radius=12.0)


def test_travel_height_only_looks_at_the_paper():
    """12-10 實機:照片上緣紙外的線材 / 支架高度 266 mm,以前當成紙上的東西,記號之間抬 215 mm,遠角抬不到 -> 警報。"""
    from cubestitch.calib import clearance_map
    from cubestitch.sim import scene as sc
    from cubestitch.sim.render import render
    from cubestitch.vision.paper import PaperFrame
    img, _, K = render(dict(sc.preset("photo_l", seed=1), ink=[], cubes=[]), seed=1)
    pf = PaperFrame(K=K)
    assert pf.detect(img)
    H = np.zeros(img.shape[:2], np.float32)
    top = pf.paper_to_pix([[0.0, 0.0], [pf.W, 0.0]])
    v0 = int(min(top[:, 1])) - 20
    H[:v0, :] = 266.0                                     # 紙外 (照片上緣) 很高的東西
    box = pf.drawable_box(margin=10.0)
    _, at, h = clearance_map(H, pf, box)
    assert h < 1.0
    u, v = np.round(pf.paper_to_pix([[150.0, 105.0]])[0]).astype(int)
    H[v - 15:v + 15, u - 15:u + 15] = 30.0               # 紙上一個 30 mm 的方塊
    H[v + 60, u + 60] = 250.0                             # 單一雜點
    _, at, h = clearance_map(H, pf, box)
    assert h == pytest.approx(30.0)
    assert at([150.0, 105.0]) == 0.0 and at([150.0, 160.0]) == 0.0      # 方塊上、safe box 外都不能畫
