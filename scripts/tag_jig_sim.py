"""The tag jig in the challenge scene, in Isaac Sim: what it looks like from outside and from the head camera.

  source scripts/isaac_env.sh
  python scripts/tag_jig_sim.py --out outputs/tag_jig [--n_rows 3 --n_cols 1 --near_x 0.26 --tilt_deg -30 ...]      (no window; add --visualizer kit for one)

Scene: the G1 (Dex1-1 on the right arm, rubber hand on the left) in the ready pose, the table with its near edge
table.front_x (22 cm) ahead of the pelvis, the 12.5 cm box at --box_x (33 cm) on the centre line, and at the right
the jig of src/g1_box_flip/tag_jig.py with its tags (default: one column of three). The jig and the tags are pictures only (no collision, no
physics): this script shows the layout, it does not pick anything.

Writes into --out:
  head_full.png      1920x1080, the head camera's whole colour frame (what the YOLO detector gets)
  head_crop.png      1440x1080, its 4:3 centre crop (what the policy and the OCR get)
  head_depth.png     depth of the whole frame, 0.2 .. 1.2 m, near = bright;  head_depth.npy in metres
  view_*.png         1280x720 from outside
  scene.json         jig numbers, the tags' corners (pelvis frame), where they are in head_full.png, camera pose
"""
import argparse
import dataclasses
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from g1_box_flip.tag_jig import TAG_LONG, Jig  # noqa: E402

parser = argparse.ArgumentParser()
for f in dataclasses.fields(Jig):
    parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
parser.add_argument("--table_z", type=float, default=-0.065, help="table top vs pelvis [m] (venue 12/19: -5.9 .. -7.3 cm)")
parser.add_argument("--box_x", type=float, default=0.33)
parser.add_argument("--out", default="outputs/tag_jig")
parser.add_argument("--settle", type=int, default=20, help="control steps before the pictures")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

import yaml  # noqa: E402

_cfg_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "sim.yaml")
_pz = float(yaml.safe_load(open(_cfg_file))["robot"]["pelvis_height"])
os.environ["G1_SIM_SET"] = ",".join(filter(None, [os.environ.get("G1_SIM_SET", ""), "labels.tags=false", f"table.top_height={_pz + args.table_z:.4f}"]))

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402

FULL_W, FULL_H = 1920, 1080


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def quat_xyzw(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2 * np.sign(R[2, 1] - R[1, 2] or 1)
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2 * np.sign(R[0, 2] - R[2, 0] or 1)
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2 * np.sign(R[1, 0] - R[0, 1] or 1)
    return (float(x), float(y), float(z), float(w))


def main():
    from PIL import Image

    from g1_box_flip.sim import text_labels as TL

    os.makedirs(args.out, exist_ok=True)
    jig = Jig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(Jig)})
    cards = TL.make_tags(os.path.join(args.out, "cards"), seed=3)  # three tags; each is used twice
    from g1_box_flip.sim.constants import PHYSICS_HZ

    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / PHYSICS_HZ, render_interval=PHYSICS_HZ // 30, device=args.device)
    with launch_simulation(sim_cfg, args):
        from g1_box_flip.sim import scene as S
        from g1_box_flip.sim.runner import BoxSimRunner

        # the head camera's whole 16:9 frame instead of the 4:3 crop the box task uses (same lens, same scale)
        sc = FULL_H / S.HEAD_CAM_H
        fx, cx, fy, cy = S.HEAD_CAM_K[0] * sc, S.HEAD_CAM_K[2] * sc + (FULL_W - S.HEAD_CAM_W * sc) / 2, S.HEAD_CAM_K[4] * sc, S.HEAD_CAM_K[5] * sc
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        S._HEAD_CAM = S._HEAD_CAM.replace(width=FULL_W, height=FULL_H, spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            K.reshape(-1).tolist(), FULL_W, FULL_H, clipping_range=(0.05, 20.0)))
        R = BoxSimRunner(sim_cfg, 1, seed=0, randomize=False, overview=True, depth=True, lateral=0.0)
        R.table_dx, R.table_dx_range = 0.0, (0.0, 0.0)
        spec, q = R.reset("push")
        PZ, TZ = float(S.PELVIS_Z), float(S.TABLE_TOP_Z - S.PELVIS_Z)
        org = R.origins[0].cpu().numpy()

        def w(p):  # pelvis frame -> world
            return (float(p[0] + org[0]), float(p[1] + org[1]), float(p[2] + org[2] + PZ))

        # the box: square on the centre line
        b = R.boxes[int(R.var[0])]
        pose = b.data.root_pose_w.torch.clone()
        lz = float(R.sizes_all[R.var[0], 2])
        pose[0, :3] = torch.tensor(w((args.box_x, 0.0, TZ + lz / 2)), device=R.dev)
        pose[0, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=R.dev)
        b.write_root_pose_to_sim_index(root_pose=pose)
        b.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=R.dev))

        # the jig and its tags (pictures only)
        sim_utils.create_prim("/World/Jig", "Xform")
        for p in jig.parts(TZ):
            col = (0.05, 0.05, 0.06) if p["name"].startswith("jaw") else (0.16, 0.17, 0.19)
            cfg = sim_utils.CuboidCfg(size=tuple(map(float, p["size"])), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=col, roughness=0.6))
            cfg.func(f"/World/Jig/{p['name']}", cfg, translation=w(p["centre"]), orientation=quat_xyzw(rot_y(p["pitch"])))
        Quad = TL._spawner_classes()
        d, n, s = jig.axes()
        long_down = jig.along == TAG_LONG
        right, up = (d, np.cross(n, d)) if long_down else (-s, -d)  # the text's reading direction and its top
        tags = jig.tags(TZ)
        for i, t in enumerate(tags):
            card = cards[i % len(cards)]
            hw, hh, c = card["w"] / 2, card["h"] / 2, t["centre"] + n * 0.0006
            bl, br, tr, tl = c - right * hw - up * hh, c + right * hw - up * hh, c + right * hw + up * hh, c - right * hw + up * hh
            front = Quad(corners=[list(w(p)) for p in (bl, br, tr, tl)], texture=os.path.abspath(card["png"]))
            front.func(f"/World/Jig/tag_{t['name']}", front)
            back = Quad(corners=[list(w(p - n * 0.0012)) for p in (tl, tr, br, bl)], texture=os.path.abspath(card["png"]))
            back.func(f"/World/Jig/tag_{t['name']}_back", back)
            t["part_no"] = card["part_no"]

        def settle(k):
            for _ in range(k):
                R.step(q)

        def img(x):
            x = x.torch if hasattr(x, "torch") else x
            return x[0].cpu().numpy()

        settle(args.settle)
        rgb = img(R.rgb()).astype(np.uint8)
        Image.fromarray(rgb).save(os.path.join(args.out, "head_full.png"))
        x0 = (FULL_W - 1440) // 2
        Image.fromarray(rgb[:, x0:x0 + 1440]).save(os.path.join(args.out, "head_crop.png"))
        dep = img(R.depth()).astype(np.float32)
        np.save(os.path.join(args.out, "head_depth.npy"), dep)
        Image.fromarray((255 * (1 - np.clip((dep - 0.2) / 1.0, 0, 1))).astype(np.uint8)).save(os.path.join(args.out, "head_depth.png"))
        T = R.cam_T_base()[0].cpu().numpy().astype(np.float64)
        Ti = np.linalg.inv(T)
        rows = []
        for t in tags:
            P = np.array(t["corners"])
            cam = P @ Ti[:3, :3].T + Ti[:3, 3]
            uv = (cam @ K.T)[:, :2] / cam[:, 2:3]
            v = uv.mean(0)
            # how squarely the camera sees the printed face: 0 deg = face on
            to_cam = T[:3, 3] - t["centre"]
            inc = float(np.degrees(np.arccos(np.clip(n @ to_cam / np.linalg.norm(to_cam), -1, 1))))
            rows.append(dict(name=t["name"], part_no=t["part_no"], free=np.round(t["free"], 4).tolist(), corners=np.round(P, 4).tolist(),
                             uv=uv.round(1).tolist(), in_full=bool(((uv[:, 0] > 0) & (uv[:, 0] < FULL_W) & (uv[:, 1] > 0) & (uv[:, 1] < FULL_H)).all()),
                             in_crop=bool(((uv[:, 0] > x0) & (uv[:, 0] < x0 + 1440) & (uv[:, 1] > 0) & (uv[:, 1] < FULL_H)).all()),
                             px=[float(np.linalg.norm(uv[0] - uv[1])), float(np.linalg.norm(uv[1] - uv[2]))], view_angle_deg=inc))
            print(f"{t['name']}: free edge ({t['free'][0] * 100:.1f}, {t['free'][1] * 100:+.1f}) cm, {100 * (t['free'][2] - TZ):.1f} cm above the table; in the "
                  f"picture at ({v[0]:.0f}, {v[1]:.0f}), {rows[-1]['px'][0]:.0f} x {rows[-1]['px'][1]:.0f} px, seen {inc:.0f} deg off face-on; "
                  f"{'whole frame: in view' if rows[-1]['in_full'] else 'CUT OFF the whole frame'}, {'4:3 crop: in view' if rows[-1]['in_crop'] else '4:3 crop: cut off'}", flush=True)
        json.dump(dict(jig=dataclasses.asdict(jig), table_z=TZ, box_x=args.box_x, table_front_x=float(S.TABLE_FRONT_X), K=K.tolist(), T_base_cam=T.tolist(), tags=rows),
                  open(os.path.join(args.out, "scene.json"), "w"), indent=1, ensure_ascii=False)
        # from outside. eye / target in the env frame (robot base on the floor at the origin)
        views = {"front_right": ([1.20, -0.85, 1.35], [0.30, -0.12, 0.76]), "shoulder": ([-0.45, -0.55, 1.45], [0.36, -0.18, 0.74]),
                 "side": ([0.36, -1.15, 0.92], [0.36, -0.20, 0.78]), "top": ([0.30, -0.12, 1.75], [0.34, -0.12, 0.70]),
                 "jig_close": ([0.02, -0.62, 1.02], [0.38, -0.24, 0.76])}
        for name, (eye, tgt) in views.items():
            R.set_overview_view(eye, tgt)
            settle(6)
            Image.fromarray(img(R.overview_rgb()).astype(np.uint8)).save(os.path.join(args.out, f"view_{name}.png"))
        print("wrote", os.path.abspath(args.out), flush=True)


if __name__ == "__main__":
    main()
