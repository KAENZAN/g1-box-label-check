"""Check the depth box-pose estimator (perception/box_pose.py) against the sim's ground truth.

  source scripts/isaac_env.sh
  python scripts/test_box_pose_sim.py --num_envs 32 --batches 4 --table_dz 0.03 --lateral 0.05
Boxes are placed as at the start of each primitive (rotation zone and view zone). The estimator gets
the nominal camera pose (what we will have on the robot after calibration) unless --true_extrinsics.
"""
import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--batches", type=int, default=4)
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--table_dz", type=float, default=0.03)
parser.add_argument("--lateral", type=float, default=0.05)
parser.add_argument("--cam_jitter", type=float, nargs=2, default=(0.0, 0.0))
parser.add_argument("--true_extrinsics", action="store_true", help="give the estimator the jittered camera pose")
parser.add_argument("--known_size", action="store_true", help="pass the true footprint (organizers' spec)")
parser.add_argument("--out", default="outputs/box_pose_sim.json")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402


def main():
    torch.manual_seed(args.seed)
    from g1_box_flip.perception.box_pose import estimate_box
    from g1_box_flip.sim import scene as S
    from g1_box_flip.sim.constants import PHYSICS_HZ

    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / PHYSICS_HZ, render_interval=PHYSICS_HZ // 30, device=args.device)
    with launch_simulation(sim_cfg, args):
        from g1_box_flip.sim.runner import BoxSimRunner
        from g1_box_flip.sim.yaw_expert import wrap90, yaw_of

        R = BoxSimRunner(sim_cfg, args.num_envs, seed=args.seed, cam_jitter=tuple(args.cam_jitter),
                         table_dz=args.table_dz, lateral=args.lateral, depth=True)
        K = np.array(S.HEAD_CAM_K, dtype=np.float64).reshape(3, 3)
        rows = []
        prims = ["straighten", "push", "pull", "yaw"]
        T_nom = None
        for b in range(args.batches):
            prim = prims[b % len(prims)]
            spec, q = R.reset(prim)
            for _ in range(3):
                R.step(q)
            depth = R.depth().cpu().numpy()
            T_true = R.cam_T_base().cpu().numpy()
            if T_nom is None:  # nominal mount (camera pose in the pelvis frame does not depend on base height)
                R.cam_jitter, saved = (0.0, 0.0), R.cam_jitter
                R._jitter_camera() if any(saved) else None
                R.step(q)
                T_nom = R.cam_T_base().cpu().numpy()
                R.cam_jitter = saved
                R._jitter_camera() if any(saved) else None
                R.step(q)
                T_true = R.cam_T_base().cpu().numpy()
                depth = R.depth().cpu().numpy()
            bp = R.box_pose().cpu().numpy()
            yaw = wrap90(yaw_of(R.box_pose()[:, 3:])).cpu().numpy()
            for e in range(R.n):
                T = T_true[e] if args.true_extrinsics else T_nom[e]
                fp = tuple(spec.size[e, :2].tolist()) if args.known_size else None
                est = estimate_box(depth[e], K, T, known_footprint=fp)
                err_xy = float(np.linalg.norm(est.center[:2] - bp[e, :2])) if est.ok else None
                dyaw = math.degrees((est.yaw - yaw[e] + math.pi / 4) % (math.pi / 2) - math.pi / 4) if est.ok else None
                rows.append({"primitive": prim, "ok": est.ok, "reason": est.reason, "err_xy_cm": None if err_xy is None else err_xy * 100,
                             "err_yaw_deg": dyaw, "err_h_cm": (est.size[2] - float(spec.size[e, 2])) * 100 if est.ok else None,
                             "err_table_cm": (est.table_z - float(R.table_z_b[e])) * 100 if est.ok else None,
                             "box_x": float(bp[e, 0])})
        ok = [r for r in rows if r["ok"]]
        summ = {"n": len(rows), "ok": len(ok)}
        for k in ("err_xy_cm", "err_yaw_deg", "err_h_cm", "err_table_cm"):
            v = np.abs([r[k] for r in ok])
            summ[k] = {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}
        trunc = [r for r in ok if "truncated" in r["reason"]]
        summ["truncated"] = len(trunc)
        if trunc:
            summ["truncated_err_xy_cm_p95"] = float(np.percentile([r["err_xy_cm"] for r in trunc], 95))
        with open(args.out, "w") as f:
            json.dump({"summary": summ, "rows": rows}, f, indent=1)
        print("BOX POSE", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
