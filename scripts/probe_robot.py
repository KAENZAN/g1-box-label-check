"""Spawn the fixed-base G1 and print joint order, link names and key link poses.

Usage: python scripts/probe_robot.py [--out outputs/probe]
"""
import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="outputs/probe")
add_launcher_args(parser)
args = parser.parse_args()

import os  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate  # noqa: E402


def main():
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device)
    with launch_simulation(sim_cfg, args):
        from g1_box_flip.sim.assets import g1_dex3_fixed_cfg

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
            light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
            robot = g1_dex3_fixed_cfg()

        sim = sim_utils.SimulationContext(sim_cfg)
        scene = instantiate(SceneCfg(num_envs=1, env_spacing=2.0))
        sim.reset()
        for _ in range(100):
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())

        robot = scene["robot"]
        print("JOINTS", len(robot.joint_names))
        for i, n in enumerate(robot.joint_names):
            print(f"  j{i:02d} {n}")
        print("BODIES", len(robot.body_names))
        pose = robot.data.body_pose_w.torch[0].cpu().numpy()
        for i, n in enumerate(robot.body_names):
            p = pose[i]
            print(f"  b{i:02d} {n:32s} pos=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}) quat_xyzw=({p[3]:+.3f},{p[4]:+.3f},{p[5]:+.3f},{p[6]:+.3f})")

        import omni.usd

        stage = omni.usd.get_context().get_stage()
        print("PRIMS matching camera/head/palm:")
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            low = path.lower()
            if path.startswith("/World/envs/env_0/Robot") and any(k in low for k in ("d435", "camera", "head", "palm", "mid360", "logo")):
                if path.count("/") <= 7:
                    print("  ", path, prim.GetTypeName())
        os.makedirs(args.out, exist_ok=True)


if __name__ == "__main__":
    main()
