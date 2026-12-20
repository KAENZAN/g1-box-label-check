"""Kinematic reachability of the two-palm squeeze pose for the yaw primitive.

Each env gets one (box x, contact height z, palm half-separation, yaw) combination; joints are
written directly (no dynamics) while IK iterates, then the residual pose error is reported.
"""
import argparse
import itertools

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--iters", type=int, default=300)
parser.add_argument("--out", default="outputs/reach_test.csv")
add_launcher_args(parser)
args = parser.parse_args()

import math  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate  # noqa: E402
from isaaclab.utils.math import quat_error_magnitude, quat_from_euler_xyz  # noqa: E402

XS = [0.20, 0.25, 0.30, 0.35]
ZS = [0.70, 0.74, 0.78, 0.82, 0.86, 0.90]  # absolute palm height; pelvis at 0.76
HALF_W = [0.08, 0.12, 0.16]
YAWS = [-45, -30, -15, 0, 15, 30, 45]
PITCHES = [0, 30, 60]  # fingers tilted down about the palm normal; does not change the squeeze direction


def main():
    combos = list(itertools.product(XS, ZS, HALF_W, YAWS, PITCHES))
    n = len(combos)
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device)
    with launch_simulation(sim_cfg, args):
        from g1_box_flip.sim.assets import g1_dex3_fixed_cfg
        from g1_box_flip.sim.ik import DualArmIK

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            robot = g1_dex3_fixed_cfg()

        sim = sim_utils.SimulationContext(sim_cfg)
        scene = instantiate(SceneCfg(num_envs=n, env_spacing=2.0))
        sim.reset()
        robot = scene["robot"]
        dev = robot.device
        ik = DualArmIK(robot, n, dev)

        c = torch.tensor(combos, device=dev, dtype=torch.float32)
        x, z, hw, yaw, pitch = c[:, 0], c[:, 1] - 0.76, c[:, 2], torch.deg2rad(c[:, 3]), torch.deg2rad(c[:, 4])
        side = torch.stack([-torch.sin(yaw), torch.cos(yaw), torch.zeros_like(yaw)], -1)  # Rz(yaw) @ +y
        center = torch.stack([x, torch.zeros_like(x), z], -1)
        tgt_p = torch.stack([center + side * hw[:, None], center - side * hw[:, None]], 1)
        q = quat_from_euler_xyz(torch.zeros_like(yaw), pitch, yaw)  # R = Rz(yaw) Ry(pitch)
        tgt_q = torch.stack([q, q], 1)

        # Start from elbows bent ~90 deg so the IK does not begin at a singular straight arm.
        q_all = robot.data.default_joint_pos.torch.clone()
        for name, val in (("left_elbow_joint", 0.0), ("right_elbow_joint", 0.0)):
            q_all[:, robot.joint_names.index(name)] = val
        for _ in range(args.iters):
            q_arm = ik.compute(tgt_p, tgt_q)
            q_all[:, ik.arm_ids] = q_arm
            robot.write_joint_position_to_sim_index(position=q_all)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q_all))
            robot.set_joint_position_target_index(target=q_all)
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(sim.get_physics_dt())

        pos, quat = ik.palm_poses_b()
        perr = (pos - tgt_p).norm(dim=-1).max(dim=1).values * 100  # cm, worst of two palms
        rerr = torch.rad2deg(torch.stack([quat_error_magnitude(quat[:, s], tgt_q[:, s]) for s in range(2)], 1)).max(1).values
        q_arm = q_all[:, ik.arm_ids]
        at_lim = ((q_arm - ik.q_lo).abs() < 1e-3) | ((ik.q_hi - q_arm).abs() < 1e-3)
        ok = (perr < 1.0) & (rerr < 5.0)

        res = np.column_stack([c.cpu().numpy(), perr.cpu().numpy(), rerr.cpu().numpy(), at_lim.any(1).cpu().numpy(), ok.cpu().numpy()])
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        np.savetxt(args.out, res, delimiter=",", header="x,z,half_w,yaw_deg,pitch_deg,pos_err_cm,rot_err_deg,at_limit,ok", comments="", fmt="%.4f")
        print(f"REACH ok {int(ok.sum())}/{n}")
        # Summary: for each (x, z, half_w) the yaw range that is fully reachable.
        print("REACH  x     z   half_w  reachable yaws per finger pitch " + str(PITCHES))
        for xi, zi, wi in itertools.product(XS, ZS, HALF_W):
            cells = []
            for pi in PITCHES:
                m = (c[:, 0] == xi) & (c[:, 1] == zi) & (c[:, 2] == wi) & (c[:, 4] == pi)
                ys = [int(v) for v, o in zip(c[m, 3].tolist(), ok[m].tolist()) if o]
                cells.append(f"{min(ys):+d}..{max(ys):+d}" if ys else "   --   ")
            print(f"REACH {xi:.2f} {zi:.2f} {wi:.2f}  " + "  ".join(f"{x:>9s}" for x in cells))


if __name__ == "__main__":
    main()
