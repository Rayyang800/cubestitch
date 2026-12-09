# -*- coding: utf-8 -*-
"""
用 NVIDIA Isaac Sim (RTX 路徑追蹤) 渲染同一個場景,當作第二種模擬相機,交叉驗證接縫偵測
(numpy 光線追蹤的 render.py 和偵測是同一個人寫的,怕互相「配合」)。

需要 Isaac Sim 6.x 的 Python (例如 conda env_isaac61),本專案的 cubestitch 套件要在 sys.path。
  <isaac python> -m cubestitch.sim.isaac_render --preset photo_l --out data/isaac/photo_l
  <isaac python> -m cubestitch.sim.isaac_render --all --out data/isaac
輸出 = 本專案快照格式 (color.png / depth.png / cam.json) + scene.json,
之後用一般環境跑:python -m cubestitch.sim.evaluate --snapshots data/isaac

座標:世界 = 紙面繞 x 轉 180° (紙面 z 朝下 -> 世界 z 朝上),單位 m。相機姿態 = Delta_Arm 實機 home 的 PnP。
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from cubestitch.sim import scene as S          # noqa: E402
from cubestitch.sim.render import load_camera, paper_texture, face_texture, TEX_PPM   # noqa: E402
from cubestitch.vision.paper import DEFAULT_LAYOUT   # noqa: E402

RX = np.diag([1.0, -1.0, -1.0])


def to_world(p_mm):
    return (RX @ np.asarray(p_mm, float).T).T / 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="photo_l")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="全部預設場景 + 幾個隨機場景")
    ap.add_argument("--random", type=int, default=4)
    ap.add_argument("--out", default=os.path.join("data", "isaac"))
    ap.add_argument("--spp", type=int, default=16, help="rt_subframes")
    ap.add_argument("--pp-sign", type=float, default=-1.0, help="主點偏移方向 (驗證用)")
    a = ap.parse_args()

    jobs = []
    if a.all:
        jobs = [(p, 0) for p in S.PRESETS if p != "random"] + [("random", s) for s in range(a.random)]
    else:
        jobs = [(a.preset, a.seed)]

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": 1280, "height": 720})
    import cv2
    import omni.replicator.core as rep
    import isaacsim.core.experimental.utils.stage as stage_utils
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    cam = load_camera()
    K = cam["K"]
    tex_dir = os.path.abspath(os.path.join(a.out, "_tex"))
    os.makedirs(tex_dir, exist_ok=True)
    paper_png = os.path.join(tex_dir, "paper.png")
    cv2.imwrite(paper_png, paper_texture(DEFAULT_LAYOUT, TEX_PPM))
    with open(DEFAULT_LAYOUT, encoding="utf-8") as f:
        lay = json.load(f)
    PW, PH = lay["paper_mm"]

    for name, seed in jobs:
        sc = S.preset(name, seed=seed)
        tag = name if name != "random" else f"random{seed}"
        out = os.path.abspath(os.path.join(a.out, tag))
        os.makedirs(out, exist_ok=True)

        stage_utils.create_new_stage()
        stage = stage_utils.get_current_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(700)
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(1500)
        sun.CreateAngleAttr(2.0)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(25, 12, 0))
        mats = {}

        def material(key, color=None, texture=None, rough=0.7):
            if key in mats:
                return mats[key]
            path = f"/World/Looks/{key}"
            mat = UsdShade.Material.Define(stage, path)
            sh = UsdShade.Shader.Define(stage, path + "/Shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
            if texture:
                st = UsdShade.Shader.Define(stage, path + "/st")
                st.CreateIdAttr("UsdPrimvarReader_float2")
                st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                tx = UsdShade.Shader.Define(stage, path + "/tex")
                tx.CreateIdAttr("UsdUVTexture")
                tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture.replace("\\", "/"))
                tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
                sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
            else:
                sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            mats[key] = mat
            return mat

        def mesh(path, pts_mm, faces, mat, st=None):
            m = UsdGeom.Mesh.Define(stage, path)
            m.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in to_world(pts_mm)])
            m.CreateFaceVertexCountsAttr([len(f) for f in faces])
            m.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
            m.CreateSubdivisionSchemeAttr("none")
            m.CreateDoubleSidedAttr(True)
            if st is not None:
                pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                          UsdGeom.Tokens.faceVarying)
                pv.Set([Gf.Vec2f(*s) for s in st])
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
            return m

        # 桌面 + 紙 (紙面 z = 0,世界 z 朝上 = 紙面 -z)
        mesh("/World/Table", [[-400, -300, 0.6], [700, -300, 0.6], [700, 500, 0.6], [-400, 500, 0.6]], [[0, 1, 2, 3]],
             material("table", (0.78, 0.76, 0.74), rough=0.9))
        mesh("/World/Paper", [[0, 0, 0], [PW, 0, 0], [PW, PH, 0], [0, PH, 0]], [[0, 1, 2, 3]],
             material("paper", texture=paper_png, rough=0.85), st=[(0, 1), (1, 1), (1, 0), (0, 0)])
        # 方塊:頂面貼圖、側面同色稍暗、0.6 mm 倒角省略 (Isaac 的邊比較銳利,剛好當另一種條件)
        for k, c in enumerate(sc["cubes"]):
            a_ = c["size"] / 2
            th = math.radians(c["yaw"])
            R2 = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
            loc = np.array([[-a_, -a_], [a_, -a_], [a_, a_], [-a_, a_]])
            xy = loc @ R2.T + [c["x"], c["y"]]
            z0, z1 = -c["z0"], -(c["z0"] + c["h"])             # 紙面 z 朝下
            top = [[*p, z1] for p in xy]
            bot = [[*p, z0] for p in xy]
            png = os.path.join(tex_dir, f"{tag}_cube{k}.png")
            cv2.imwrite(png, face_texture(c, TEX_PPM, seed=k).astype(np.uint8))
            mesh(f"/World/Cube{k}/top", top, [[0, 1, 2, 3]], material(f"{tag}_top{k}", texture=png, rough=0.5),
                 st=[(0, 1), (1, 1), (1, 0), (0, 0)])
            col = tuple(np.array(c["color"][::-1], float) / 255.0 * 0.85)
            sides = [[bot[i], bot[(i + 1) % 4], top[(i + 1) % 4], top[i]] for i in range(4)]
            P = [p for s_ in sides for p in s_]
            mesh(f"/World/Cube{k}/sides", P, [[4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3] for i in range(4)],
                 material(f"{tag}_side{k}", col, rough=0.6))

        # 相機
        Rcp, t = cam["R"], cam["t"]
        C = -Rcp.T @ t
        Rcw = RX @ Rcp.T
        Ru = Rcw @ np.diag([1.0, -1.0, -1.0])
        p = to_world([C])[0]
        cm = UsdGeom.Camera.Define(stage, "/World/D435")
        ha = 20.955
        cm.CreateHorizontalApertureAttr(ha)
        cm.CreateVerticalApertureAttr(ha * K["height"] / K["width"])
        cm.CreateFocalLengthAttr(float(K["fx"]) * ha / K["width"])
        # 主點偏移 (USD:正的 offset = 影像中心往 +x / +y(上) 移;影像 v 朝下所以 y 取負)
        cm.CreateHorizontalApertureOffsetAttr(float(K["ppx"] - K["width"] / 2) * ha / K["width"] * a.pp_sign)
        cm.CreateVerticalApertureOffsetAttr(-float(K["ppy"] - K["height"] / 2) * ha / K["width"] * a.pp_sign)
        cm.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10))
        UsdGeom.Xformable(cm).AddTransformOp().Set(
            Gf.Matrix4d(*Ru[:, 0], 0, *Ru[:, 1], 0, *Ru[:, 2], 0, *p, 1))
        for _ in range(10):
            app.update()
        rp = rep.create.render_product("/World/D435", (int(K["width"]), int(K["height"])))
        a_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        a_dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        a_rgb.attach([rp])
        a_dep.attach([rp])
        rep.orchestrator.step(rt_subframes=a.spp, pause_timeline=False)
        rgb = np.asarray(a_rgb.get_data())[..., :3].astype(np.uint8)
        dep = np.asarray(a_dep.get_data(), np.float32) * 1000.0
        dep[~np.isfinite(dep)] = 0
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(out, "color.png"), bgr)
        cv2.imwrite(os.path.join(out, "depth.png"), np.clip(dep * 10.0, 0, 65535).astype(np.uint16))
        with open(os.path.join(out, "cam.json"), "w", encoding="utf-8") as f:
            json.dump({"K": K, "depth_scale_m": 0.0001, "meta": {"source": "isaac", "scene": tag}}, f, indent=1)
        S.save(sc, os.path.join(out, "scene.json"))
        a_rgb.detach()
        a_dep.detach()
        rp.destroy()
        print(f"[isaac] {tag}: {out}", flush=True)
    app.close()


if __name__ == "__main__":
    main()
