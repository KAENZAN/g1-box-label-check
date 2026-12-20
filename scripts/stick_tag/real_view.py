"""Render what the real head camera would see in Isaac Sim and lay it over a real picture.

  python scripts/stick_tag/real_view.py --photo real.png --front_x 0.33 --box 0.454 -0.046 --out outputs/real_view
Writes sim.png (the simulated frame), blend.png (half real, half simulated) and edges.png (the real picture with the
simulated table and box outlines drawn on it).
"""
import argparse
import os

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--photo", required=True)
parser.add_argument("--front_x", type=float, default=0.33, help="table edge nearest to the robot, ahead of the pelvis centre")
parser.add_argument("--box", type=float, nargs=2, default=(0.454, -0.046))
parser.add_argument("--box_yaw", type=float, default=0.0)
parser.add_argument("--table_yaw", type=float, default=0.0)
parser.add_argument("--crop", action="store_true", help="the photo is the 4:3 centre crop (what the policy sees), not the whole 16:9 frame")
parser.add_argument("--out", default="outputs/real_view")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

import sys  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_cam  # noqa: E402

K, T, TZ = real_cam.load()
_pz = float(yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "sim.yaml")))["robot"]["pelvis_height"])
os.environ["G1_SIM_SET"] = ",".join(filter(None, [os.environ.get("G1_SIM_SET", ""), "labels.tags=false", f"table.top_height={_pz + TZ:.4f}", f"table.front_x={args.front_x}"]))

import math  # noqa: E402

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402


def main():
    from PIL import Image, ImageFilter

    from g1_box_flip.sim.constants import PHYSICS_HZ

    os.makedirs(args.out, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / PHYSICS_HZ, render_interval=PHYSICS_HZ // 30, device=args.device)
    with launch_simulation(sim_cfg, args):
        from isaaclab.sim.utils import get_current_stage

        from g1_box_flip.sim import scene as S
        from g1_box_flip.sim.runner import BoxSimRunner

        W, H = real_cam.patch_scene(S, sim_utils, K)
        R = BoxSimRunner(sim_cfg, 1, seed=0, randomize=False, overview=False, lateral=0.0)
        R.table_dx, R.table_dx_range = 0.0, (0.0, 0.0)
        spec, q_ready = R.reset("push")
        print("camera placed, worst difference to the calibration:", real_cam.place_camera(R, T), flush=True)
        real_cam.dress_table(get_current_stage(), yaw_deg=args.table_yaw)
        org, PZ = R.origins[0].cpu().numpy(), float(S.PELVIS_Z)
        b = R.boxes[int(R.var[0])]
        pose = b.data.root_pose_w.torch.clone()
        pose[0, :3] = torch.tensor([args.box[0] + org[0], args.box[1] + org[1], TZ + 0.0625 + org[2] + PZ], device=R.dev, dtype=torch.float32)
        h = math.radians(args.box_yaw) / 2
        pose[0, 3:] = torch.tensor([0.0, 0.0, math.sin(h), math.cos(h)], device=R.dev)
        b.write_root_pose_to_sim_index(root_pose=pose)
        b.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=R.dev))
        for _ in range(30):
            R.step(q_ready)
        R.sim.render()
        x = R.rgb()
        x = x.torch if hasattr(x, "torch") else x
        sim = Image.fromarray(x[0].cpu().numpy().astype(np.uint8))
        sim.save(os.path.join(args.out, "sim.png"))
        if args.crop:
            sim = sim.crop(((W - H * 4 // 3) // 2, 0, (W + H * 4 // 3) // 2, H))
            W = H * 4 // 3
            sim.save(os.path.join(args.out, "sim.png"))
        real = Image.open(args.photo).convert("RGB").resize((W, H))
        Image.blend(real, sim, 0.5).save(os.path.join(args.out, "blend.png"))
        e = np.asarray(sim.convert("L").filter(ImageFilter.FIND_EDGES)) > 40
        out = np.asarray(real).copy()
        out[e] = (0, 255, 0)
        Image.fromarray(out).save(os.path.join(args.out, "edges.png"))
        Image.fromarray(np.hstack([np.asarray(real), np.asarray(sim)])).save(os.path.join(args.out, "side_by_side.jpg"), quality=90)
        print("wrote", os.path.abspath(args.out), flush=True)


if __name__ == "__main__":
    main()
