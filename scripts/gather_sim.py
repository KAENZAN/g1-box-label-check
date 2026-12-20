"""Test of "gather" (sim/gather_expert.py): boxes put down anywhere in a range, one hand slides each to the
reading spot. Scripted expert with the true box pose, parallel envs. A box the planner cannot reach (hand
short of its path, or an arm closer than --guard_m to the body at any step) is left alone and counted.

  python scripts/gather_sim.py --num_envs 16 --seed 1 --out outputs/gather1 --range 0.30 0.40 -0.24 0.24
"""
import argparse

from g1_box_flip.sim_config import CFG

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--out", default="outputs/gather")
parser.add_argument("--range", type=float, nargs=4, default=[0.30, 0.40, -0.24, 0.24], help="box start: x lo, x hi, y lo, y hi [m]")
parser.add_argument("--guard_m", type=float, default=0.022)
parser.add_argument("--passes", type=int, default=2, help="gathers per box at most (the second corrects the first)")
parser.add_argument("--done_m", type=float, default=0.04, help="no further gather when the box is within this of the reading spot [m]")
parser.add_argument("--overview_envs", type=int, default=2)
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from g1_box_flip.video import VideoWriter  # noqa: E402


def main():
    torch.manual_seed(args.seed)
    from g1_box_flip.sim.constants import PHYSICS_HZ

    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / PHYSICS_HZ, render_interval=PHYSICS_HZ // args.fps, device=args.device)
    with launch_simulation(sim_cfg, args):
        import cv2
        from g1_box_flip.sim import scene as S
        from g1_box_flip.sim.clearance_guard import ClearanceGuard
        from g1_box_flip.sim.free_motion import ExpertJointPlan
        from g1_box_flip.sim.gather_expert import GatherExpert, GatherTimeline
        from g1_box_flip.sim.runner import BoxSimRunner
        from g1_box_flip.sim.show_expert import SHOW_HOME
        from g1_box_flip.sim.yaw_expert import tilt_of

        os.makedirs(args.out, exist_ok=True)
        R = BoxSimRunner(sim_cfg, args.num_envs, fps=args.fps, seed=args.seed, dyn_randomize=True,
                         cam_jitter=(CFG.randomization.camera_jitter_pos, CFG.randomization.camera_jitter_rot),
                         overview=args.overview_envs > 0, mass_range=tuple(CFG.randomization.box_mass),
                         hand_friction=CFG.randomization.hand_friction, table_dz=CFG.randomization.table_dz,
                         lateral=CFG.randomization.lateral, label_seed=args.seed, clutter=0)
        if args.overview_envs:
            R.set_overview_view([1.0, -0.75, 1.25], [0.25, 0.0, 0.84])
        n, dev = R.n, R.dev
        R.place_range = tuple(args.range)
        spec, q_cmd = R.reset("straighten")
        q_ready = np.array(q_cmd, copy=True)
        guard = ClearanceGuard(R.kin, CFG.robot.hand_side, args.guard_m)
        tl = GatherTimeline()
        ovw = [VideoWriter(os.path.join(args.out, f"env{e:02d}_overview.mp4"), S.OVERVIEW_W, S.OVERVIEW_H, args.fps)
               for e in range(min(args.overview_envs, n))]
        hw = [VideoWriter(os.path.join(args.out, f"env{e:02d}_head.mp4"), S.HEAD_CAM_W, S.HEAD_CAM_H, args.fps)
              for e in range(min(args.overview_envs, n))]
        home = torch.tensor(SHOW_HOME, device=dev)
        p0 = R.box_pose()
        rows = [{"env": e, "start": [float(p0[e, 0]), float(p0[e, 1])], "table_z": float(R.table_z_b[e]), "passes": []} for e in range(n)]
        min_clear = np.full(n, 9.0)
        for pas in range(args.passes):
            bp = R.box_pose()
            off = (bp[:, :2] - home).norm(dim=-1)
            todo = (off > args.done_m).cpu().numpy() & (torch.rad2deg(tilt_of(bp[:, 3:])) < 8).cpu().numpy()
            expert = GatherExpert(bp[:, :3], spec.size, R.table_z_b, spec.ready_pos, spec.ready_quat, tl)

            def solve(p, qu, q):
                return R.solve_ik(p, qu, q, iters=30, track=True, slide=False)[0]

            def solve_reach(p, qu, q):
                return R.solve_ik(p, qu, q, iters=300, track=False, slide=False)[0]
            plan = ExpertJointPlan(expert, tl, solve, q_cmd, args.fps, solve_reach=solve_reach)
            plan.q_ready = q_ready
            # dry run of the whole plan per env: reach of the pushing hand and clearance (as robot/routine.plan_gather)
            arm = expert.arm.cpu().numpy()
            q, short, clear = np.array(q_cmd, copy=True), np.zeros(n), np.full(n, 9.0)
            traj = []
            for k in range(int(math.ceil(tl.total * args.fps))):
                q, p, _, ph = plan.command(k / args.fps, q)
                q = np.asarray(q.cpu() if torch.is_tensor(q) else q, dtype=np.float64)
                traj.append(q.copy())
                if ph in (1, 2):
                    for e in np.flatnonzero(todo):
                        M = R.kin.palm_poses(q[e])[arm[e]]
                        short[e] = max(short[e], float(np.linalg.norm(M.translation - p[e, arm[e]].cpu().numpy())))
            for e in np.flatnonzero(todo):
                m = 9.0
                for k in range(0, len(traj), 2):
                    m = guard.minimum(traj[k][e], m)
                clear[e] = m
            go = todo & (short <= 0.015) & (clear >= args.guard_m)
            plan.q_ret0 = None
            for k in range(len(traj)):
                if ovw:
                    o, h = R.overview_rgb().cpu().numpy(), R.rgb().cpu().numpy()
                    for e, w in enumerate(ovw):
                        w.write(o[e])
                        hw[e].write(cv2.resize(h[e].astype(np.uint8), (S.HEAD_CAM_W, S.HEAD_CAM_H), interpolation=cv2.INTER_AREA))
                cmd = np.where(go[:, None], traj[k], q_ready)
                applied = R.step(torch.as_tensor(cmd, device=dev).float()).cpu().numpy()
                if k % 3 == 0:
                    for e in np.flatnonzero(go):
                        min_clear[e] = guard.minimum(applied[e], min_clear[e])
            for _ in range(8):
                R.step(torch.as_tensor(q_ready, device=dev).float())
            q_cmd = np.array(q_ready, copy=True)
            end = R.box_pose()
            for e in range(n):
                rows[e]["passes"].append({"needed": bool(todo[e]), "ran": bool(go[e]), "arm": "LR"[arm[e]], "hand_short_cm": float(short[e] * 100),
                                          "plan_clear_cm": float(clear[e] * 100), "end": [float(end[e, 0]), float(end[e, 1])],
                                          "end_off_cm": float((end[e, :2] - home).norm() * 100), "tilt_deg": float(torch.rad2deg(tilt_of(end[e:e + 1, 3:]))[0])})
            print(f"PASS {pas}: needed {int(todo.sum())}/{n}, planned {int(go.sum())}; refused: hand short {int((todo & (short > 0.015)).sum())}, "
                  f"too close to the body {int((todo & (short <= 0.015) & (clear < args.guard_m)).sum())}", flush=True)
        end = R.box_pose()
        off = ((end[:, :2] - home).norm(dim=-1) * 100).cpu().numpy()
        fell = (torch.rad2deg(tilt_of(end[:, 3:])) > 8).cpu().numpy()
        for e in range(n):
            rows[e].update(end_off_cm=float(off[e]), fell=bool(fell[e]), min_clear_cm=float(min_clear[e] * 100))
        ok = (off <= 4.0) & ~fell
        ran = np.array([any(p["ran"] for p in r["passes"]) for r in rows])
        print(f"GATHER {int(ok.sum())}/{n} boxes end within 4 cm of the reading spot (of the {int(ran.sum())} that were moved: {int((ok & ran).sum())}); "
              f"fell {int(fell.sum())}; never planned {int((~ran & ~ok).sum())}; end offset median {np.median(off):.1f} cm; "
              f"min arm clearance {min_clear[ran].min() * 100 if ran.any() else float('nan'):.1f} cm", flush=True)
        json.dump({"args": vars(args), "home": list(SHOW_HOME), "envs": rows}, open(os.path.join(args.out, "gather.json"), "w"), indent=1)
        for w in ovw + hw:
            w.close()


if __name__ == "__main__":
    main()
