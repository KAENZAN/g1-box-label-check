"""Generate primitive demos (yaw rotation, tilt-to-show) with the scripted experts in Isaac Lab.

Each batch runs one synchronised episode in every env with per-env randomisation, checks success
and writes one .npz + head-camera .mp4 per successful env episode (failed ones keep only the .npz).

Usage:
  source scripts/isaac_env.sh
  python scripts/gen_demos.py --primitive yaw --num_envs 64 --batches 16 --out outputs/yaw_v1
"""
import argparse

from g1_box_flip.sim_config import CFG

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--turn_out_extra_deg", type=float, default=0.0, help="show: command this much more than the turn out wanted")
parser.add_argument("--batches", type=int, default=1)
parser.add_argument("--out", default="outputs/yaw_test")
parser.add_argument("--success_only", action="store_true", help="omit failed NPZ files as well as videos")
parser.add_argument("--keep_failed_videos", action="store_true")
parser.add_argument("--no_randomize", action="store_true")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--yaw_span", type=float, default=None, help="push/pull: initial box yaw range +-deg")
parser.add_argument("--yaw_start", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="yaw: start face angle range in deg, against the stroke direction (default 0 45)")
parser.add_argument("--primitive", default="yaw", choices=["yaw", "straighten", "tilt", "push", "pull", "lift", "show"])
parser.add_argument("--lift_mode", default="edge", choices=["edge", "lift"], help="lift: tilt about the far bottom edge (stays on the table) or carry in the air")
parser.add_argument("--lift_tilt", type=float, default=40.0, help="lift: tilt of the near face toward the camera [deg]")
parser.add_argument("--lift_x", type=float, nargs=2, default=None, help="lift: box-centre x range at the start [m] (default: the rotation zone)")
parser.add_argument("--edge_x", type=float, default=0.255, help="lift, edge mode: box-centre x the box is slid to while tilted [m] (<= 0: stay)")
parser.add_argument("--tilt_gain", type=float, default=0.0, help="lift: closed loop on the box tilt (0 = open loop)")
parser.add_argument("--squeeze", type=float, default=0.015, help="lift: commanded squeeze into the side faces [m]")
parser.add_argument("--grip_back", type=float, default=0.02, help="lift: hands this far toward the robot from the middle of the side faces [m]")
parser.add_argument("--hold_png", action="store_true", help="lift: save the head-camera frame of the hold (the read) per episode")
parser.add_argument("--mass_range", type=float, nargs=2, default=CFG.randomization.box_mass)
parser.add_argument("--hand_friction", type=float, default=CFG.randomization.hand_friction, help="robot surface friction")
parser.add_argument("--overview_envs", type=int, default=0, help="also save third-person videos of the first K envs")
parser.add_argument("--dyn_randomize", action=argparse.BooleanOptionalAction, default=CFG.randomization.dynamics, help="per-episode box mass and friction")
parser.add_argument("--cam_jitter", type=float, nargs=2, default=[CFG.randomization.camera_jitter_pos, CFG.randomization.camera_jitter_rot], metavar=("POS_M", "ROT_RAD"))
parser.add_argument("--table_dz", type=float, default=CFG.randomization.table_dz, help="+- table height change vs. the pelvis [m]")
parser.add_argument("--lateral", type=float, default=CFG.randomization.lateral, help="+- box lateral placement [m]")
parser.add_argument("--act_noise", type=float, default=CFG.randomization.action_noise,
                    help="DART-style: max std [rad] of smooth noise added to the executed joint targets (labels stay "
                         "clean, so the data shows how to get back onto the plan)")
parser.add_argument("--noise_frac", type=float, default=CFG.randomization.noise_fraction, help="fraction of episodes with action noise")
parser.add_argument("--random_labels", action=argparse.BooleanOptionalAction, default=CFG.randomization.random_labels, help="random product-label layouts (seeded by --seed)")
parser.add_argument("--clutter", type=int, default=CFG.randomization.clutter, help="flat sheets on the table + floor backdrop")
parser.add_argument("--nudge_frac", type=float, default=CFG.randomization.nudge_fraction,
                    help="share of episodes where the box is moved during the approach and the expert re-plans")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True  # the head camera needs the RTX renderer

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from g1_box_flip.video import VideoWriter  # noqa: E402
from isaaclab.utils.math import quat_error_magnitude  # noqa: E402


def main():
    torch.manual_seed(args.seed)
    from g1_box_flip.sim.constants import PHYSICS_HZ

    decim = PHYSICS_HZ // args.fps
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / PHYSICS_HZ, render_interval=decim, device=args.device)
    with launch_simulation(sim_cfg, args):
        from g1_box_flip.sim import scene as S
        from g1_box_flip.sim.runner import BoxSimRunner
        from g1_box_flip.sim.planar_expert import PlanarTimeline, PullExpert, PushExpert
        from g1_box_flip.sim.tilt_expert import TiltExpert, TiltTimeline
        from g1_box_flip.sim.yaw_expert import Timeline, YawExpert, tilt_of, yaw_of
        from g1_box_flip.kinematics import quat_xyzw_to_mat
        from g1_box_flip.sim.free_motion import ExpertJointPlan

        R = BoxSimRunner(sim_cfg, args.num_envs, fps=args.fps, seed=args.seed, randomize=not args.no_randomize,
                         dyn_randomize=args.dyn_randomize, cam_jitter=tuple(args.cam_jitter),
                         overview=args.overview_envs > 0, mass_range=tuple(args.mass_range),
                         hand_friction=args.hand_friction, table_dz=args.table_dz,
                         lateral=args.lateral, label_seed=args.seed if args.random_labels else None,
                         clutter=args.clutter)
        if args.overview_envs:
            R.set_overview_view([1.0, -0.75, 1.25], [0.25, 0.0, 0.84])
        n, dev = R.n, R.dev
        os.makedirs(args.out, exist_ok=True)
        import yaml
        with open(os.path.join(args.out, "sim_config.yaml"), "w") as f:  # the config this data was made with
            yaml.safe_dump(CFG.raw, f, sort_keys=False)
        stats = []
        if args.primitive == "show":
            from g1_box_flip.sim.clearance_guard import ClearanceGuard, trajectory_clearance
            guard = ClearanceGuard(R.kin, CFG.robot.hand_side, 0.02)
        for batch in range(args.batches):
            # lift (lift and show the near face): the box starts as for a straighten stroke
            spec, q_cmd = R.reset("straighten" if args.primitive == "lift" else args.primitive, args.yaw_span, args.yaw_start)
            show_yaw = None
            if args.primitive in ("yaw", "straighten"):
                speed = math.radians(20 + 10 * torch.rand(1).item())
                tl = Timeline(rotate=float(spec.mag.max()) / speed)

                def make_expert(start):
                    return YawExpert(start[:, :3], yaw_of(start[:, 3:]), spec.size, spec.delta, R.table_z_b,
                                     spec.ready_pos, spec.ready_quat, tl)
                expert = make_expert(spec.start)
                hold_phase = -1
            elif args.primitive == "lift":
                from g1_box_flip.sim.lift_expert import LiftReadExpert, LiftTimeline
                tl = LiftTimeline()
                def make_expert(start):
                    return LiftReadExpert(start[:, :3], yaw_of(start[:, 3:]), spec.size, spec.delta, R.table_z_b,
                                          spec.ready_pos, spec.ready_quat, tl, tilt=math.radians(args.lift_tilt),
                                          mode=args.lift_mode, grip_back=args.grip_back,
                                          edge_x=args.edge_x if args.edge_x > 0 else None,
                                          tilt_gain=args.tilt_gain, squeeze=args.squeeze)
                expert = make_expert(spec.start)
                hold_phase = 4
            elif args.primitive == "show":
                from g1_box_flip.sim.show_expert import HOLD, ShowFaceExpert, ShowTimeline
                from g1_box_flip.sim.yaw_expert import wrap90
                from g1_box_flip.sim.show_expert import SHOW_TILT
                show_flat = SHOW_TILT == 0  # fingertip pinch: the box is read flat, the tilt phase is a 0.5 s dwell
                tl = ShowTimeline(tilt=0.5, lower=0.05) if show_flat else ShowTimeline()  # as robot/routine.plan_show

                def make_expert(start):
                    yaw, d = yaw_of(start[:, 3:]), spec.direction
                    q45 = math.pi / 4
                    # turn in: square up the nearest face (first face) or go on from the diagonal
                    turn_in = torch.where(spec.show_first, -wrap90(yaw), -(wrap90(yaw + d * q45) - d * q45))
                    # --turn_out_extra_deg: the box follows the hands about 10 deg short on the turn out (median over
                    # 8,665 attempts, more at a higher table): command more, score against the 45 deg wanted
                    # ... scaled with the table height: measured on the box trajectories (12/19), 45 deg commanded turns
                    # the box 39.6 deg with the table 6.5-10 cm below the pelvis and 34.6 deg at 0-4.5 cm; +10 deg
                    # gives 48.7 and 44.4. So the full extra at -4 cm and above, 60% of it at -7 cm, 50% at least.
                    scale = (0.6 + (R.table_z_b + 0.07) / 0.03 * 0.4).clamp(0.5, 1.0)
                    # ... and with primitives.show.rest_back (the box is slid toward the robot during the turn out) it follows
                    # another 3-5 deg short: first 89 low-table episodes with rest_back 0.02 (12/20): 41.4 deg median
                    # (40.1 at -9..-10.8 cm, 43.4 at -5..-7 cm). 1.5 deg more per cm of rest_back.
                    rest_extra = 150.0 * float(CFG.raw["primitives"]["show"].get("rest_back", 0.0)) if args.turn_out_extra_deg else 0.0
                    out_cmd = spec.delta + torch.sign(spec.delta) * (math.radians(args.turn_out_extra_deg) * scale + math.radians(rest_extra))
                    return ShowFaceExpert(start[:, :3], yaw, spec.size, turn_in, out_cmd, R.table_z_b,
                                          spec.ready_pos, spec.ready_quat, tl, recenter=show_flat)
                expert = make_expert(spec.start)
                hold_phase = HOLD
                show_yaw = torch.zeros(n, device=dev)
            elif args.primitive in ("push", "pull"):
                v = (0.08 if args.primitive == "push" else 0.06) * (1 + 0.25 * torch.rand(1).item())  # m/s
                dist = float((spec.target - spec.start[:, 0]).abs().max())
                tl = PlanarTimeline(move=dist / v, approach=0.6 if args.primitive == "push" else 1.0)
                cls = PushExpert if args.primitive == "push" else PullExpert

                def make_expert(start):
                    return cls(start[:, :3], yaw_of(start[:, 3:]), spec.size, spec.target, R.table_z_b,
                               spec.ready_pos, spec.ready_quat, tl)
                expert = make_expert(spec.start)
                hold_phase = -1
            else:
                speed = math.radians(25 + 10 * torch.rand(1).item())
                tl = TiltTimeline(tilt_up=float(spec.mag.max()) / speed, tilt_down=float(spec.mag.max()) / speed)
                expert = TiltExpert(spec.start[:, :3], yaw_of(spec.start[:, 3:]), spec.size, spec.mag, R.table_z_b,
                                    spec.ready_pos, spec.ready_quat, tl)
                hold_phase = 4
            # head camera in the pelvis frame, and the near-face normal at the start (for view-angle checks)
            cam_b = R.cam_T_base()[:, :3, 3]
            R0 = torch.tensor(quat_xyzw_to_mat(spec.start[:, 3:].cpu().numpy().astype(np.float64)), device=dev, dtype=torch.float32)
            n_near0 = -torch.stack([torch.cos(expert.phi0), torch.sin(expert.phi0), torch.zeros_like(expert.phi0)], -1)
            n_near_local = torch.einsum("nji,nj->ni", R0, n_near0)
            hold_tilt = torch.full((n,), 1e9, device=dev)
            hold_view = torch.full((n,), 1e9, device=dev)
            ovw = [VideoWriter(os.path.join(args.out, f"ep{batch * n + e:05d}_overview.mp4"), S.OVERVIEW_W, S.OVERVIEW_H,
                               args.fps) for e in range(min(args.overview_envs, n))]
            applied = []
            steps = int(math.ceil(tl.total * args.fps))
            states, actions, box_traj, phases, perr_t, rerr_t, ik_res = [], [], [], [], [], [], []
            writers = [VideoWriter(os.path.join(args.out, f"ep{batch * n + e:05d}.mp4"), S.HEAD_CAM_W, S.HEAD_CAM_H, args.fps)
                       for e in range(n)]
            # per-episode noise level (0 for 1 - noise_frac of the episodes); OU process, tau 0.4 s
            sig = torch.rand(n, 1, device=dev) * args.act_noise * (torch.rand(n, 1, device=dev) < args.noise_frac)
            contact_phases = (1, 2, 3) if args.primitive in ("yaw", "straighten") else ((1, 2, 3, 4, 5, 6) if args.primitive == "lift" else
                                                                                      (tuple(range(1, 9)) if args.primitive == "show" else (1, 2)))
            hold_z = torch.zeros(n, device=dev)
            hold_saved = False
            ou = torch.zeros(n, 14, device=dev)
            a_ou = math.exp(-1.0 / (0.4 * args.fps))
            # Recovery data: in some episodes the box is bumped 1-2 cm while the hands approach it, and the
            # expert re-plans to where it is now (targets blended over 0.4 s), so the policy learns to look
            # at the box all the way in rather than replay a memorized reach.
            nudged = (torch.rand(n, device=dev) < args.nudge_frac) if args.primitive != "tilt" else torch.zeros(n, dtype=torch.bool, device=dev)
            nudge_k = int(args.fps * tl.pre * (0.3 + 0.5 * torch.rand(1).item()))
            last_res = [np.zeros((n, 2))]

            def solve(p, qu, q):  # tracking: every joint within max_joint_speed / fps of the last command
                q, r = R.solve_ik(p, qu, q, iters=30, track=True, slide=not (args.primitive == "show" and getattr(expert, "last_phase", 0) in (4, 5, 6)))
                last_res[0] = r
                return q

            def solve_reach(p, qu, q):
                return R.solve_ik(p, qu, q, iters=300, track=False)[0]
            # joint-space reach and retreat, IK tracking while touching the box (sim/free_motion.py)
            plan = ExpertJointPlan(expert, tl, solve, q_cmd, args.fps, solve_reach=solve_reach)
            for k in range(steps):
                if k == nudge_k and nudged.any():
                    ids = torch.nonzero(nudged).squeeze(-1)
                    lo, hi = CFG.randomization.nudge
                    ang = 2 * math.pi * torch.rand(len(ids), device=dev)
                    d = lo + (hi - lo) * torch.rand(len(ids), device=dev)
                    dxy = torch.stack([d * torch.cos(ang), d * torch.sin(ang)], -1)
                    R.nudge_box(ids, dxy)
                    spec.start = spec.start.clone()
                    spec.start[ids, :2] += dxy
                    expert = make_expert(spec.start)
                    plan.replan(expert, q_cmd, k / args.fps)
                rgb_np = R.rgb().cpu().numpy()
                for e in range(n):
                    writers[e].write(rgb_np[e])
                if ovw:
                    o = R.overview_rgb().cpu().numpy()
                    for e, w in enumerate(ovw):
                        w.write(o[e])
                if hasattr(expert, "observe"):  # closed-loop experts (push): privileged box pose
                    expert.observe(R.box_pose())
                last_res[0] = np.zeros((n, 2))
                q_cmd, tgt_p, tgt_q, ph = plan.command(k / args.fps, q_cmd)
                cur_p, cur_q = R.ik_meas.palm_poses_b()
                follow = 1.0 if 0 < ph < plan.ret_ph else 0.0  # tracking error only where the palms follow targets
                perr_t.append(follow * (cur_p - tgt_p).norm(dim=-1).max(1).values * 100)
                rerr_t.append(follow * torch.rad2deg(torch.stack([quat_error_magnitude(cur_q[:, i], tgt_q[:, i]) for i in range(2)], 1)).max(1).values)
                states.append(R.arm_q())
                ik_res.append(last_res[0].max(1))
                q_lab = R.limit_arm(q_cmd).float()  # the command the (rate-limited) arms can follow: the label
                actions.append(q_lab)
                bp = R.box_pose()
                box_traj.append(bp)
                phases.append(ph)
                if ph == hold_phase and args.primitive == "show":
                    show_yaw = yaw_of(bp[:, 3:])
                if ph == hold_phase and args.primitive == "lift":
                    hold_z = torch.maximum(hold_z, bp[:, 2] - spec.start[:, 2])
                    if args.hold_png and not hold_saved and k / args.fps > (tl.bounds()[4] + tl.bounds()[5]) / 2:
                        from PIL import Image
                        for e in range(n):
                            Image.fromarray(rgb_np[e]).save(os.path.join(args.out, f"ep{batch * n + e:05d}_hold.png"))
                        hold_saved = True
                if ph == hold_phase or (args.primitive in ("push", "pull") and k == steps - 1):
                    hold_tilt = torch.minimum(hold_tilt, torch.rad2deg(tilt_of(bp[:, 3:])))
                    Rb = torch.tensor(quat_xyzw_to_mat(bp[:, 3:].cpu().numpy().astype(np.float64)), device=dev, dtype=torch.float32)
                    nrm = torch.einsum("nij,nj->ni", Rb, n_near_local)
                    face_c = bp[:, :3] + nrm * expert.hd[:, None] if hasattr(expert, "hd") else bp[:, :3]
                    ray = torch.nn.functional.normalize(cam_b - face_c, dim=-1)
                    hold_view = torch.minimum(hold_view, torch.rad2deg(torch.acos((ray * nrm).sum(-1).clamp(-1, 1))))
                if args.act_noise > 0:
                    ou = a_ou * ou + math.sqrt(1 - a_ou * a_ou) * torch.randn_like(ou)
                    scale = sig * (0.3 if ph in contact_phases else 1.0)
                    target = q_lab + scale * ou
                else:
                    target = q_lab
                executed = R.step(target)
                if args.primitive == "show":
                    applied.append(executed)

            ac = torch.stack(actions, 1).cpu().numpy()
            ev = R.evaluate(spec)
            if args.primitive in ("push", "pull"):
                ev["end_view_deg"] = hold_view  # near face vs. line of sight to the head camera, at the end
            if args.primitive == "lift":
                ev["hold_tilt_deg"], ev["hold_view_deg"], ev["hold_lift_cm"] = hold_tilt, hold_view, hold_z * 100
                # success = lifted, its near face shown to the camera, and back down square where it was
                ev["success"] = ev["success"] & (hold_view <= 35.0) & (hold_z > (0.08 if args.lift_mode == "lift" else 0.015))
            if args.primitive == "show":
                # success: a face square to the robot and tilted up at the read; afterwards the box flat at the
                # home position, turned on by the turn out
                end = R.box_pose()
                w90 = lambda a: torch.remainder(a + math.pi / 4, math.pi / 2) - math.pi / 4  # noqa: E731
                w180 = lambda a: torch.remainder(a + math.pi, 2 * math.pi) - math.pi  # noqa: E731
                ev["hold_tilt_deg"] = hold_tilt
                ev["hold_align_deg"] = torch.rad2deg(w90(show_yaw)).abs()
                ev["out_err_deg"] = torch.rad2deg(w180(yaw_of(end[:, 3:]) - show_yaw - spec.delta)).abs()
                from g1_box_flip.sim.show_expert import SHOW_HOME
                ev["home_err_cm"] = (end[:, :2] - torch.tensor(SHOW_HOME, device=dev)).norm(dim=-1) * 100
                tilt_ok = (hold_tilt < 8.0) if show_flat else ((hold_tilt >= 18.0) & (hold_tilt <= 44.0))
                ev["success"] = (tilt_ok & (ev["hold_align_deg"] <= 12.0) & (ev["out_err_deg"] <= 12.0)
                                 & (ev["home_err_cm"] <= 4.0) & (ev["tilt_deg"] < 8.0))
                # no demonstration with an arm within 2 cm of the body (self-collision is off in the sim)
                targets = torch.stack(applied, 1).cpu().numpy()
                clear = np.full(n, np.nan)
                for e in torch.nonzero(ev["success"]).flatten().tolist():
                    clear[e] = trajectory_clearance(guard, ac[e], targets[e])
                ev["success"] &= torch.as_tensor(clear >= guard.threshold, device=dev)
            if args.primitive == "tilt":
                ev["hold_tilt_deg"] = hold_tilt
                ev["hold_view_deg"] = hold_view
                # success = the front face was turned toward the camera (<= 40 deg off the line of sight)
                ev["success"] = ev["success"] & (hold_view <= 40.0)
            success = ev["success"]
            for w in ovw:
                w.close()
            st = torch.stack(states, 1).cpu().numpy()
            bt = torch.stack(box_traj, 1).cpu().numpy()
            pe = torch.stack(perr_t, 1)
            instr = spec.instructions()
            for e in range(n):
                ep = batch * n + e
                if not args.success_only or success[e]:
                    np.savez_compressed(
                        os.path.join(args.out, f"ep{ep:05d}.npz"),
                        state=st[e], action=ac[e], box_pose=bt[e], phase=np.array(phases),
                        success=bool(success[e]), size=spec.size[e].cpu().numpy(), delta=float(spec.delta[e]),
                        instruction=instr[e], fps=args.fps, first_frame_valid=True, table_z=float(R.table_z_b[e]),
                    )
                stats.append({
                    "ep": ep, "success": bool(success[e]), "variant": int(spec.var[e]),
                    "delta_deg": float(torch.rad2deg(spec.delta[e])),
                    **({"show_first": bool(spec.show_first[e]), "show_last": bool(spec.show_last[e])} if spec.show_first is not None else {}),
                    "phi0_deg": float(torch.rad2deg(expert.phi0[e])), "box_x": float(spec.start[e, 0]),
                    "target_x": float(spec.target[e]) if spec.target is not None else None,
                    "hw": float(expert.hw[e]), "max_track_err_cm": float(pe[e].max()), "batch": batch,
                    "table_z": float(R.table_z_b[e]), "box_y": float(spec.start[e, 1]), "act_noise": float(sig[e]),
                    "nudged": bool(nudged[e]),
                    **{k: float(v[e]) for k, v in ev.items() if k != "success"}, **spec.vis,
                    **{k: float(v[e]) for k, v in spec.dyn.items()},
                })
                if args.primitive == "show":
                    stats[-1]["body_clear_cm"] = float(clear[e] * 100) if np.isfinite(clear[e]) else None
            for e, w in enumerate(writers):
                w.close()
                if not bool(success[e]) and (args.success_only or not args.keep_failed_videos):
                    os.remove(w.path)
            print(f"BATCH {batch}: success {int(success.sum())}/{n}  steps {steps}  nudged success "
                  f"{int((success & nudged).sum())}/{int(nudged.sum())}", flush=True)
            re_, ph_arr = torch.stack(rerr_t, 1), torch.tensor(phases, device=dev)
            ikr = np.stack(ik_res, 1)
            print(f"IK residual: mean {ikr.mean():.4f} max {ikr.max():.4f}", flush=True)
            for ph in range(11):
                m = ph_arr == ph
                if m.any():
                    print(f"TRACK phase {ph}: palm pos err cm mean {pe[:, m].mean():.1f} max {pe[:, m].max():.1f} | "
                          f"rot err deg mean {re_[:, m].mean():.1f} max {re_[:, m].max():.1f}", flush=True)

        with open(os.path.join(args.out, "stats.json"), "w") as f:
            json.dump(stats, f, indent=1)
        print(f"TOTAL success {sum(s['success'] for s in stats)}/{len(stats)}")


if __name__ == "__main__":
    main()
