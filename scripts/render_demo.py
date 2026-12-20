"""Render scripted-expert episodes from a third-person camera (plus the head camera) for demo videos.

  source scripts/isaac_env.sh
  python scripts/render_demo.py --num_envs 4 --out outputs/demo/raw
Writes envXX_overview.mp4 and envXX_head.mp4 per env, and meta.json (task, success).
"""
import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--out", default="outputs/demo/raw")
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--eye", type=float, nargs=3, default=[1.0, 0.72, 1.28])
parser.add_argument("--target", type=float, nargs=3, default=[0.22, 0.0, 0.86])
parser.add_argument("--hold_s", type=float, default=0.7, help="extra still frames before/after the stroke")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from g1_box_flip.video import VideoWriter  # noqa: E402


def main():
    torch.manual_seed(args.seed)
    from g1_box_flip.sim.constants import PHYSICS_HZ

    fps = 30
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / PHYSICS_HZ, render_interval=PHYSICS_HZ // fps, device=args.device)
    with launch_simulation(sim_cfg, args):
        from g1_box_flip.sim import scene as S
        from g1_box_flip.sim.runner import BoxSimRunner
        from g1_box_flip.sim.yaw_expert import Timeline, YawExpert, yaw_of

        R = BoxSimRunner(sim_cfg, args.num_envs, fps=fps, seed=args.seed, overview=True)
        R.set_overview_view(args.eye, args.target)
        os.makedirs(args.out, exist_ok=True)
        spec, q_cmd = R.reset()
        # hide the parked (inactive) box variants: they sit behind the robot and clutter the view
        import omni.usd
        from pxr import UsdGeom

        stage = omni.usd.get_context().get_stage()
        for e in range(R.n):
            for i in range(S.NUM_BOX_VARIANTS):
                if i != int(spec.var[e]):
                    UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/envs/env_{e}/Box{i}")).MakeInvisible()
        for _ in range(3):
            R.step(q_cmd)
        tl = Timeline(rotate=float(spec.mag.max()) / math.radians(25))
        ex = YawExpert(spec.start[:, :3], yaw_of(spec.start[:, 3:]), spec.size, spec.delta, R.table_z_b,
                       spec.ready_pos, spec.ready_quat, tl)
        n = R.n
        ov = [VideoWriter(os.path.join(args.out, f"env{e:02d}_overview.mp4"), S.OVERVIEW_W, S.OVERVIEW_H, fps, crf=18)
              for e in range(n)]
        hd = [VideoWriter(os.path.join(args.out, f"env{e:02d}_head.mp4"), S.HEAD_CAM_W, S.HEAD_CAM_H, fps, crf=18)
              for e in range(n)]

        def grab():
            o, h = R.overview_rgb().cpu().numpy(), R.rgb().cpu().numpy()
            for e in range(n):
                ov[e].write(o[e])
                hd[e].write(h[e])

        hold = int(args.hold_s * fps)
        for _ in range(hold):
            grab()
            R.step(q_cmd)
        for k in range(int(math.ceil(tl.total * fps))):
            grab()
            p, q, _ = ex.targets(k / fps)
            q_cmd, _ = R.solve_ik(p, q, q_cmd)
            R.step(q_cmd)
        for _ in range(hold):
            grab()
            R.step(q_cmd)
        for w in ov + hd:
            w.close()
        ev = R.evaluate(spec)
        meta = [{"env": e, "task": spec.instructions()[e], "delta_deg": float(torch.rad2deg(spec.delta[e])),
                 "success": bool(ev["success"][e]), "size": spec.size[e].tolist()} for e in range(n)]
        with open(os.path.join(args.out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print("RENDER DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
