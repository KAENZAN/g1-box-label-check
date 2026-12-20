"""Render what the head camera sees of the shipping tags laid out for the robot, to test the tag scan
(perception/label_check.scan_tags, `robot_run.py tags`) before the real camera is there.

Layout (team decision, 12/18): the three tags lie in a column at the left or right side of the table,
each on a small block with one edge hanging over it, so the gripper can take it by that edge. Per scene
the side, the text direction, the block height, the overhang, the order of the tags, the camera mount
(configs/sim.yaml randomization.camera_jitter_*), the table colour and the lights are drawn at random.
No robot in the scene (needs no robot assets): camera at the head camera's nominal pose.

  source scripts/isaac_env.sh
  python scripts/tags_scene_sim.py --n 24 --out outputs/tags_scene
  .venv-ocr/bin/python scripts/read_label.py --tags outputs/tags_scene/s*.png

Writes s00.png .. (1440x1080, the robot's OCR stream) and expected.json: per scene the tags far to near
with their 品番, where they are in the picture and whether all of them are fully in view.
"""
import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=24)
parser.add_argument("--seed", type=int, default=100)
parser.add_argument("--out", default="outputs/tags_scene")
parser.add_argument("--settle", type=int, default=24, help="frames rendered before a picture is taken")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402

T_NOMINAL = np.array([[0, -0.7385, 0.6743, 0.0537], [-1, 0, 0, 0.0175], [0, -0.6743, -0.7385, 0.4739], [0, 0, 0, 1.0]])


def rot(axis, a):
    x, y, z = axis
    c, s = np.cos(a), np.sin(a)
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def quat_xyzw(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2 * np.sign(R[2, 1] - R[1, 2] or 1)
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2 * np.sign(R[0, 2] - R[2, 0] or 1)
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2 * np.sign(R[1, 0] - R[0, 1] or 1)
    return [x, y, z, w]


def main():
    from g1_box_flip.sim import text_labels as TL
    from g1_box_flip.sim_config import CFG

    os.makedirs(args.out, exist_ok=True)
    try:
        from g1_box_flip.robot.routine import head_cam_T_nominal

        T0 = head_cam_T_nominal()
    except Exception as err:  # no pinocchio / URDF here: the pose it gives for the stock G1
        print(f"head_cam_T_nominal unavailable ({err}); using the stored nominal pose", flush=True)
        T0 = T_NOMINAL
    SC = float(CFG.camera.hires_scale)
    W, H = int(CFG.camera.width * SC), int(CFG.camera.height * SC)
    K = np.array([[CFG.camera.fx * SC, 0, CFG.camera.cx * SC], [0, CFG.camera.fy * SC, CFG.camera.cy * SC], [0, 0, 1.0]])
    PZ = float(CFG.robot.pelvis_height)             # world = pelvis frame + (0, 0, PZ)
    TZ = float(CFG.table.top_height) - PZ           # table top in the pelvis frame
    tsx, tsy, tsz = map(float, CFG.table.size)
    tfx = float(CFG.table.front_x)
    jp, jr = float(CFG.randomization.camera_jitter_pos), float(CFG.randomization.camera_jitter_rot)
    tags = TL.make_tags(os.path.join(args.out, "cards"), seed=3)
    for t in tags:  # the same tags as a ruled table (drawn before the renderer starts reading textures)
        t["png_table"] = os.path.join(args.out, "cards", f"table_{t['id']}.png")
        TL._draw_card(t["png_table"], [("行き先", t["destination"]), ("品番", t["part_no"])], t["w"], t["h"], "table",
                      TL._font(__import__("random").Random(3)), paper=(0.96, 0.93, 0.84))

    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 60, device=args.device)
    with launch_simulation(sim_cfg, args):
        from pxr import Gf, UsdLux

        from isaaclab.sensors.camera import CameraCfg
        from isaaclab.sim.utils import get_current_stage
        from isaaclab.utils import instantiate

        sim = sim_utils.SimulationContext(sim_cfg)
        stage = get_current_stage()
        TexturedQuadCfg = TL._spawner_classes()
        sim_utils.DomeLightCfg(intensity=600.0).func("/World/dome", sim_utils.DomeLightCfg(intensity=600.0))
        sun_cfg = sim_utils.DistantLightCfg(intensity=500.0, angle=5.0)
        sun_cfg.func("/World/sun", sun_cfg)
        cam = instantiate(CameraCfg(
            prim_path="/World/head_cam", update_period=0, width=W, height=H, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(K.reshape(-1).tolist(), W, H, clipping_range=(0.05, 20.0))))

        def w(p):  # pelvis frame -> world
            return (float(p[0]), float(p[1]), float(p[2]) + PZ)

        def cuboid(path, size, pos, color, yaw=0.0, rough=0.7):
            cfg = sim_utils.CuboidCfg(size=tuple(map(float, size)),
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(map(float, color)), roughness=rough))
            q = quat_xyzw(rot((0, 0, 1), yaw))
            cfg.func(path, cfg, translation=w(pos), orientation=tuple(q))

        def build(i):
            rng = np.random.default_rng(args.seed + i)
            if stage.GetPrimAtPath("/World/S"):
                stage.RemovePrim("/World/S")
            sim_utils.create_prim("/World/S", "Xform")
            floor = rng.uniform(0.15, 0.6)
            cuboid("/World/S/floor", (30, 30, 0.01), (0, 0, -PZ - 0.005), (floor, floor, floor * rng.uniform(0.9, 1.1)))
            tc = np.array([(0.55, 0.43, 0.30), (0.78, 0.77, 0.74), (0.30, 0.26, 0.22), (0.62, 0.58, 0.52), (0.45, 0.42, 0.40),
                           (0.85, 0.83, 0.78)][int(rng.integers(6))]) * rng.uniform(0.85, 1.1)
            cuboid("/World/S/table", (tsx, tsy, tsz), (tfx + tsx / 2, 0, TZ - tsz / 2), np.clip(tc, 0, 1), rough=rng.uniform(0.25, 0.8))
            # the box being checked, somewhere between the rotation zone and the view zone
            bx = 0.125
            cuboid("/World/S/box", (bx, bx, bx), (rng.uniform(0.24, 0.36), rng.uniform(-0.03, 0.03), TZ + bx / 2),
                   (0.62, 0.46, 0.30), yaw=rng.uniform(-0.2, 0.2), rough=0.85)
            side = int(rng.choice([-1, 1]))                       # +1: tags on the robot's left (+y)
            text_up = str(rng.choice(["away", "inward"]))          # text upright for the robot / read from the table centre
            layout = str(rng.choice(["colon", "colon", "table"]))
            bh = rng.uniform(0.025, 0.06)
            y_col = side * rng.uniform(0.17, 0.25)
            pitch = rng.uniform(0.095, 0.125) if text_up == "away" else rng.uniform(0.115, 0.14)
            x0 = rng.uniform(0.31, 0.40)
            gt = []
            for j, k in enumerate(rng.permutation(3)):
                t = tags[int(k)]
                c = np.array([x0 + j * pitch, y_col + rng.uniform(-0.01, 0.01), TZ])
                yaw = rng.uniform(-0.14, 0.14)
                Rz = rot((0, 0, 1), yaw)
                up = Rz @ (np.array([1.0, 0, 0]) if text_up == "away" else np.array([0, -side * 1.0, 0]))
                right = np.cross(up, [0, 0, 1.0])
                bs = (rng.uniform(0.05, 0.07), rng.uniform(0.05, 0.07), bh)
                bc = [(0.66, 0.50, 0.33), (0.45, 0.45, 0.47), (0.82, 0.80, 0.75), (0.2, 0.2, 0.22)][int(rng.integers(4))]
                cuboid(f"/World/S/block{j}", bs, c + [0, 0, bh / 2], bc, yaw=yaw + rng.uniform(-0.2, 0.2))
                # the card hangs over the block toward the table centre; its free edge droops a little
                tilt = rot(tuple(Rz @ np.array([1.0, 0, 0])), side * rng.uniform(0.0, 0.12))
                tcn = c + [0, 0, bh + 0.002] + np.array([0, -side * rng.uniform(0.025, 0.045), 0])
                hw, hh = t["w"] / 2, t["h"] / 2
                png = t["png"] if layout == "colon" else t["png_table"]
                bl, br = tcn + tilt @ (-right * hw - up * hh), tcn + tilt @ (right * hw - up * hh)
                tr, tl = tcn + tilt @ (right * hw + up * hh), tcn + tilt @ (-right * hw + up * hh)
                q = TexturedQuadCfg(corners=[list(w(p)) for p in (bl, br, tr, tl)], texture=os.path.abspath(png))
                q.func(f"/World/S/tag{j}", q)
                # the card has a back and a thickness: a thin sheet just under the printed face
                under = TexturedQuadCfg(corners=[list(w(p - [0, 0, 0.0008])) for p in (tl, tr, br, bl)], texture=os.path.abspath(png))
                under.func(f"/World/S/tag{j}_back", under)
                gt.append({"part_no": t["part_no"], "destination": t["destination"], "quad3d": [p.tolist() for p in (tl, tr, br, bl)]})
            # lights
            UsdLux.DomeLight(stage.GetPrimAtPath("/World/dome")).GetIntensityAttr().Set(float(rng.uniform(120, 520)))
            sun = UsdLux.DistantLight(stage.GetPrimAtPath("/World/sun"))
            sun.GetIntensityAttr().Set(float(rng.uniform(50, 900)))
            sun.GetColorAttr().Set(Gf.Vec3f(1.0, float(rng.uniform(0.85, 1.0)), float(rng.uniform(0.7, 1.0))))
            from pxr import UsdGeom

            xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/sun"))
            xf.ClearXformOpOrder()
            xf.AddRotateXYZOp().Set(Gf.Vec3f(float(rng.uniform(-50, 50)), float(rng.uniform(-50, 50)), float(rng.uniform(0, 360))))
            # camera mount
            T = T0.copy()
            T[:3, :3] = T[:3, :3] @ rot((1, 0, 0), rng.uniform(-jr, jr)) @ rot((0, 1, 0), rng.uniform(-jr, jr) / 2) @ rot((0, 0, 1), rng.uniform(-jr, jr) / 2)
            T[:3, 3] += rng.uniform(-jp, jp, 3)
            Ti = np.linalg.inv(T)
            for g in gt:
                P = np.array(g.pop("quad3d"))
                c = P @ Ti[:3, :3].T + Ti[:3, 3]
                uv = (c @ K.T)[:, :2] / c[:, 2:3]
                g["quad"], g["uv"] = uv.round(1).tolist(), uv.mean(0).round(1).tolist()
                g["text_px"] = float(np.linalg.norm(uv[3] - uv[0]) * 0.25)
            meta = {"side": "left" if side > 0 else "right", "text": text_up, "layout": layout, "block_h_cm": round(bh * 100, 1),
                    "tags": gt, "all_in_view": bool(all(0 < u < W and 0 < v < H for g in gt for u, v in g["quad"])),
                    "T_base_cam": T.tolist()}
            return T, meta

        from PIL import Image

        T, meta0 = build(0)
        sim.reset()
        out = {}
        for i in range(args.n):
            if i:
                T, meta0 = build(i)
            pos = torch.tensor([w(T[:3, 3])], dtype=torch.float32, device=sim.device)
            quat = torch.tensor([quat_xyzw(T[:3, :3])], dtype=torch.float32, device=sim.device)
            cam.set_world_poses(pos, quat, convention="ros")
            for _ in range(args.settle):
                sim.step()
                cam.update(dt=sim.get_physics_dt())
            rgb = cam.data.output["rgb"]
            rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[0, ..., :3].cpu().numpy()
            Image.fromarray(rgb).save(os.path.join(args.out, f"s{i:02d}.png"))
            out[f"s{i:02d}"] = meta0
            print(f"s{i:02d} {meta0['side']} {meta0['text']} {meta0['layout']} "
                  f"{'in view' if meta0['all_in_view'] else 'CUT OFF'} text px {[round(t['text_px']) for t in meta0['tags']]}", flush=True)
        with open(os.path.join(args.out, "expected.json"), "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
