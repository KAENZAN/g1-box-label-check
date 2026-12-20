"""How often the IK reaches the scripted experts' hand targets: pinocchio IK, as on the real robot
(robot/routine.plan_expert), on boxes sampled like the training data. No simulator needed.

For every 1/30 s step of every primitive it records the palm position and orientation error after
solving (both arms, the worse one). "Contact" steps are those where the hand touches the box; there a
miss means the hand presses elsewhere than planned. Free-space misses (backing off a wide box) only
mean the arm stops at the closest pose.

  python scripts/ik_stats.py --episodes 200
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

from g1_box_flip.kinematics import NOMINAL_ARM_Q, G1ArmKinematics, quat_xyzw_to_mat
from g1_box_flip.perception.box_pose import BoxEstimate
from g1_box_flip.robot import routine as R
from g1_box_flip.sim.constants import NEAR_ZONE, VIEW_NEAR_FACE
from g1_box_flip.sim.planar_expert import PlanarTimeline, PullExpert, PushExpert
from g1_box_flip.sim.yaw_expert import Timeline, YawExpert
from g1_box_flip.sim_config import CFG

POS_OK = 0.005  # [m]
ROT_OK = math.radians(3.0)


def sample(prim: str, rng: np.random.Generator):
    size = np.array(CFG.boxes.sizes[rng.integers(len(CFG.boxes.sizes))], float)
    if rng.random() < 0.5:
        size[[0, 1]] = size[[1, 0]]  # either face pair toward the robot
    table_z = CFG.table.top_height - CFG.robot.pelvis_height + rng.uniform(-1, 1) * CFG.randomization.table_dz
    u = lambda lo, hi: float(rng.uniform(lo, hi))  # noqa: E731
    if prim in ("rotate_ccw", "rotate_cw"):
        x, y, yaw = u(*CFG.workspace.rotate_center_x), u(-1, 1) * CFG.randomization.lateral, math.radians(u(-52, 52))
    elif prim == "straighten":
        x, y = u(*CFG.workspace.rotate_center_x), u(-1, 1) * CFG.randomization.lateral
        yaw = math.radians(u(*CFG.primitives.straighten.start)) * rng.choice([-1, 1])
    elif prim == "push":
        x, y, yaw = u(*NEAR_ZONE), u(-1, 1) * CFG.randomization.lateral, math.radians(u(-1, 1) * CFG.primitives.push.start_yaw)
    else:
        x = u(*VIEW_NEAR_FACE) + size[0] / 2
        y, yaw = u(-1, 1) * CFG.primitives.pull.lateral, math.radians(u(-1, 1) * CFG.primitives.pull.start_yaw)
    est = BoxEstimate(ok=True, center=np.array([x, y, table_z + size[2] / 2]), yaw=yaw, size=size, table_z=table_z, n_points=0)
    return est, table_z


def expert(prim, est, table_z):
    """Same construction as routine.plan_expert (45 deg strokes)."""
    size = torch.tensor([est.size.tolist()], dtype=torch.float32)
    center = torch.tensor([[est.center[0], est.center[1], table_z + est.size[2] / 2]], dtype=torch.float32)
    yaw = torch.tensor([est.yaw], dtype=torch.float32)
    rpos, rquat = R.ready_pose(table_z)
    if prim in ("rotate_ccw", "rotate_cw", "straighten"):
        delta = -yaw if prim == "straighten" else torch.tensor([math.radians(45.0) * (1 if prim == "rotate_ccw" else -1)])
        tl = Timeline(rotate=max(abs(float(delta)) / math.radians(20.0), 0.3))
        return YawExpert(center, yaw, size, delta, table_z, rpos, rquat, tl), tl.bounds()[-1], (1, 2, 3)
    hd = float(PushExpert(center, yaw, size, center[:, 0], table_z, rpos, rquat, PlanarTimeline()).hd[0])
    if prim == "push":
        target = torch.tensor([sum(VIEW_NEAR_FACE) / 2 + hd])
        tl = PlanarTimeline(move=abs(float(target - center[0, 0])) / 0.07)
        return PushExpert(center, yaw, size, target, table_z, rpos, rquat, tl), tl.bounds()[-1], (1, 2)
    target = torch.tensor([NEAR_ZONE[0] + 0.005])
    tl = PlanarTimeline(move=abs(float(target - center[0, 0])) / 0.05, approach=1.0)
    return PullExpert(center, yaw, size, target, table_z, rpos, rquat, tl), tl.bounds()[-1], (1, 2)


def run(prim: str, n: int, kin, rng) -> dict:
    steps_c, steps_f, ep_ok, worst_c = [], [], [], []
    for _ in range(n):
        est, table_z = sample(prim, rng)
        rpos, rquat = R.ready_pose(table_z)
        q, _ = R.ik(kin, rpos, rquat, NOMINAL_ARM_Q, iters=60)
        ex, total, contact = expert(prim, est, table_z)
        ok, wc = True, 0.0
        for k in range(int(math.ceil(total * R.FPS))):
            p, qu, phase = ex.targets(k / R.FPS)
            q, _ = R.ik(kin, p, qu, q)
            tgt_p, tgt_r = p[0].numpy(), quat_xyzw_to_mat(qu[0].numpy().astype(np.float64))
            pe = re = 0.0
            for s, T in enumerate(kin.palm_poses(q)):
                pe = max(pe, float(np.linalg.norm(T.translation - tgt_p[s])))
                c = (np.trace(T.rotation.T @ tgt_r[s]) - 1) / 2
                re = max(re, math.acos(max(-1.0, min(1.0, c))))
            if phase in contact:
                steps_c.append((pe, re))
                wc = max(wc, pe)
                ok &= pe < POS_OK and re < ROT_OK
            else:
                steps_f.append((pe, re))
        ep_ok.append(ok)
        worst_c.append(wc)
    c, f, w = np.array(steps_c), np.array(steps_f), np.array(worst_c)
    good = lambda a: float(np.mean((a[:, 0] < POS_OK) & (a[:, 1] < ROT_OK)))  # noqa: E731
    return {"episodes": n,
            "contact_steps_ok": good(c), "free_steps_ok": good(f),
            "episodes_all_contact_steps_ok": float(np.mean(ep_ok)),
            "contact_pos_err_cm_median": float(np.median(c[:, 0]) * 100),
            "contact_pos_err_cm_p95": float(np.percentile(c[:, 0], 95) * 100),
            "contact_rot_err_deg_p95": float(np.degrees(np.percentile(c[:, 1], 95))),
            "episode_worst_contact_cm_median": float(np.median(w) * 100),
            "episodes_worst_contact_below_3cm": float(np.mean(w < 0.03))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--sides", nargs="+", default=["right", "left"])
    ap.add_argument("--prims", nargs="+", default=["rotate_ccw", "rotate_cw", "straighten", "push", "pull"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = {}
    for side in args.sides:
        CFG.robot.hand_side = side
        kin = G1ArmKinematics()
        for prim in args.prims:
            r = run(prim, args.episodes, kin, np.random.default_rng(args.seed))
            out[f"{side}/{prim}"] = r
            print(f"gripper {side:5s} {prim:10s} contact steps ok {r['contact_steps_ok'] * 100:5.1f}%  "
                  f"episodes all ok {r['episodes_all_contact_steps_ok'] * 100:5.1f}%  "
                  f"contact err median {r['contact_pos_err_cm_median']:.2f} cm p95 {r['contact_pos_err_cm_p95']:.1f} cm  "
                  f"worst<3cm {r['episodes_worst_contact_below_3cm'] * 100:5.1f}%  free ok {r['free_steps_ok'] * 100:5.1f}%",
                  flush=True)
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
