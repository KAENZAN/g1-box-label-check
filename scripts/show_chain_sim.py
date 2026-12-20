"""Whole-box test of the "show the next face" primitive: four shows in a row per box, scripted expert
with the true box pose (as in data generation), in parallel envs.

Per face: turn a face square, tilt it up on the far bottom edge for the head camera, save the frame of
the hold (the read), lower, turn on 45 deg. Saves per env and face the hold frame (1440x1080, the OCR
resolution of the real camera) and truth.json (which face was shown, how the box moved); score the
reads and the accept / reject decision with scripts/show_chain_score.py (OCR environment).

  python scripts/show_chain_sim.py --num_envs 16 --seed 1 --out outputs/show_chain
"""
import argparse

from g1_box_flip.sim_config import CFG

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--out", default="outputs/show_chain")
parser.add_argument("--tilt", type=float, default=float(getattr(CFG.primitives.show, "tilt_deg", 34.0)), help="tilt of the shown face toward the camera [deg]")
parser.add_argument("--read_x", type=float, default=None, help="box-centre x while tilted [m] (default: configs/sim.yaml primitives.show)")
parser.add_argument("--home_x", type=float, default=None, help="box-centre x the box is put down at [m] (default: the config)")
parser.add_argument("--grip_back", type=float, default=None)
parser.add_argument("--grip_up", type=float, default=getattr(CFG.primitives.show, "grip_up", None), help="grip height above the box centre [m] (default: as the rotation)")
parser.add_argument("--pitch_follow", type=float, default=0.5)
parser.add_argument("--squeeze", type=float, default=float(getattr(CFG.primitives.show, "squeeze", 0.025)))
parser.add_argument("--tl", default="{}", help='JSON: ShowTimeline phase times [s], e.g. {"turn_in": 1.0, "tilt": 0.9}')
parser.add_argument("--turn_dir", default="auto", choices=["auto", "ccw", "cw"])
parser.add_argument("--act_noise", type=float, default=CFG.randomization.action_noise)
parser.add_argument("--overview_envs", type=int, default=0)
parser.add_argument("--mismatch_frac", type=float, default=0.4)
parser.add_argument("--executor", default="expert", choices=["expert", "policy"])
parser.add_argument("--mode", default="show", choices=["show", "dial", "couple", "poke", "sweep"], help="couple: two point contacts turn the box in place in short strokes (sim/couple_expert.py); dial: the box stays at the reading distance; one arm turns it from above (sim/dial_expert.py)")
parser.add_argument("--dial_xy", type=float, nargs=2, default=[0.33, 0.0], help="dial: box centre x, and y toward the gripper arm [m]")
parser.add_argument("--guard_m", type=float, default=0., help="stop each box before violating this arm clearance [m]")
parser.add_argument("--recenter", action="store_true", help="slide the flat box to home during turn_in")
parser.add_argument("--ratchet", type=int, default=0, help="show: 1 = between faces the hands go round the box at a clearance to the next grasp (no return to the ready pose)")
parser.add_argument("--window", type=float, default=45.0, help="show: half range of hand yaw per grasp [deg]. Below 45 (e.g. 22.5) each face is two grasps: on the faces, then on two opposite vertical edges (the box held across its diagonal)")
parser.add_argument("--poke_len", type=float, default=0.07)
parser.add_argument("--poke_lat", type=float, default=0.04)
parser.add_argument("--dial_radius", type=float, default=0.05)
parser.add_argument("--dial_press", type=float, default=0.012)
parser.add_argument("--dial_pitch", type=float, default=75.0)
parser.add_argument("--dial_sweep_s", type=float, default=1.6)
parser.add_argument("--dial_over", type=float, default=0.0, help="dial: sweep this fraction more than the turn wanted")
parser.add_argument("--server", default="tcp://127.0.0.1:5555")
parser.add_argument("--exec_steps", type=int, default=None)
parser.add_argument("--end_max_step", type=int, default=145, help="policy, --end still: a face ends at this step at the latest")
parser.add_argument("--end_still_rad", type=float, default=0.04, help="policy, --end still: the arms count as resting when no joint moved more than this in the last 10 steps. 0.1 was too loose: it ended faces at step 110 during the turn out (net turn 84 -> 67 deg)")
parser.add_argument("--end_min_step", type=int, default=120, help="policy, --end still: not before this step. The read in the middle of the show is also still (steps 84-113 in the data, 84-94 with --cut 90:110), so the step has to be past it; a trimmed and cut episode ends at step 140")
parser.add_argument("--end", default="ready", choices=["ready", "still"], help="policy: a face ends when the arms are back near ready and still, or still anywhere after 3 s")
parser.add_argument("--kick_samples", type=int, default=1, help="policy: while a box has not left the ready pose, draw this many chunks and run the one that moves most")
parser.add_argument("--policy_extra_s", type=float, default=1.0, help="policy: time per show beyond the expert's [s]")
add_launcher_args(parser)
args = parser.parse_args()
if args.guard_m and (not 0 < args.guard_m < 1 or args.executor != "expert" or args.mode != "show" or args.window < 45):
    parser.error("--guard_m requires a positive margin, show expert and a single grasp per face")
if args.recenter and (args.executor != "expert" or args.mode != "show" or args.tilt != 0 or args.window < 45):
    parser.error("--recenter requires flat single-grasp show expert")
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
        from g1_box_flip.kinematics import quat_xyzw_to_mat
        from g1_box_flip.sim.free_motion import ExpertJointPlan
        from g1_box_flip.sim.runner import BoxSimRunner
        from g1_box_flip.sim.show_expert import SHOW_HOME, TILTED, HOLD, ShowFaceExpert, ShowTimeline
        from g1_box_flip.sim.text_labels import make_label_set
        from g1_box_flip.sim.yaw_expert import tilt_of, wrap90, yaw_of

        os.makedirs(args.out, exist_ok=True)
        labels = make_label_set(os.path.join(os.path.abspath(args.out), "labels"), S.BOX_SIZES, seed=args.seed,
                                mismatch_frac=args.mismatch_frac)
        R = BoxSimRunner(sim_cfg, args.num_envs, fps=args.fps, seed=args.seed, dyn_randomize=True,
                         cam_jitter=(CFG.randomization.camera_jitter_pos, CFG.randomization.camera_jitter_rot),
                         overview=args.overview_envs > 0, mass_range=tuple(CFG.randomization.box_mass),
                         hand_friction=CFG.randomization.hand_friction, table_dz=CFG.randomization.table_dz,
                         lateral=CFG.randomization.lateral, label_seed=args.seed, clutter=CFG.randomization.clutter,
                         text_labels=labels, hires_head=True)
        if args.overview_envs:
            R.set_overview_view([1.0, -0.75, 1.25], [0.25, 0.0, 0.84])
        n, dev = R.n, R.dev
        R.place_show = True  # start where the shows keep the box (configs/sim.yaml primitives.show.home)
        if args.mode != "show":
            R.place_xy = (args.dial_xy[0], (1.0 if CFG.robot.hand_side == "left" else -1.0) * args.dial_xy[1])
        spec, q_cmd = R.reset("straighten")
        q_ready = np.array(q_cmd, copy=True)
        side = CFG.robot.hand_side
        turn = args.turn_dir if args.turn_dir != "auto" else CFG.raw["primitives"]["rotate"]["routine_turn"][side]
        d = 1.0 if turn == "ccw" else -1.0
        tl = ShowTimeline(**json.loads(args.tl))
        steps = int(math.ceil(tl.total * args.fps))
        b = tl.bounds()
        k_hold = int((b[HOLD] + b[HOLD + 1]) / 2 * args.fps)
        ovw = [VideoWriter(os.path.join(args.out, f"env{e:02d}_overview.mp4"), S.OVERVIEW_W, S.OVERVIEW_H, args.fps)
               for e in range(min(args.overview_envs, n))]
        hw = [VideoWriter(os.path.join(args.out, f"env{e:02d}_head.mp4"), S.HEAD_CAM_W, S.HEAD_CAM_H, args.fps)
              for e in range(min(args.overview_envs, n))]
        sig = torch.rand(n, 1, device=dev) * args.act_noise * (torch.rand(n, 1, device=dev) < CFG.randomization.noise_fraction)
        ou, a_ou = torch.zeros(n, 14, device=dev), math.exp(-1.0 / (0.4 * args.fps))
        truth = [{"env": e, "variant": int(spec.var[e]), "faces": []} for e in range(n)]
        start_xy = R.box_pose()[:, :2].clone()
        Kh = np.array(S.HEAD_CAM_K, dtype=np.float64).reshape(3, 3) * S.HIRES_SCALE
        Kh[2, 2] = 1.0
        hs = spec.size.cpu().numpy() / 2

        def snap(face, rgb, p_now, envs):
            """Save the read of `face` for `envs`: the frame, which face was in front and its image box."""
            Tc = R.cam_T_base().cpu().numpy().astype(np.float64)  # base <- camera (optical frame)
            Rb = quat_xyzw_to_mat(p_now[:, 3:].cpu().numpy().astype(np.float64))
            pb = p_now[:, :3].cpu().numpy().astype(np.float64)
            yw = yaw_of(p_now[:, 3:]).cpu().numpy()
            tilt = torch.rad2deg(tilt_of(p_now[:, 3:])).cpu().numpy()
            for e in envs:
                cv2.imwrite(os.path.join(args.out, f"env{e:02d}_face{face}.png"), cv2.cvtColor(rgb[e], cv2.COLOR_RGB2BGR))
                j = int(round((math.pi - yw[e]) / (math.pi / 2))) % 4
                al = math.degrees((yw[e] + j * math.pi / 2) % (2 * math.pi) - math.pi)
                # image box of the shown face (+2 cm): the OCR reads only there (tags on the table also carry a 品番)
                ax, sg = [(0, 1), (1, 1), (0, -1), (1, -1)][j]
                u_ax = 1 - ax
                pts = []
                for a in (-1, 1):
                    for c in (-1, 1):
                        loc = np.zeros(3)
                        loc[ax], loc[u_ax], loc[2] = sg * hs[e, ax], a * (hs[e, u_ax] + 0.02), c * (hs[e, 2] + 0.02)
                        pc = Tc[e, :3, :3].T @ (pb[e] + Rb[e] @ loc - Tc[e, :3, 3])
                        pts.append((Kh[0, 0] * pc[0] / pc[2] + Kh[0, 2], Kh[1, 1] * pc[1] / pc[2] + Kh[1, 2]))
                pts = np.array(pts)
                crop = [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]
                rec = {"face": face, "shown": ["px", "py", "nx", "ny"][j], "align_deg": al, "crop": crop,
                       "tilt_deg": float(tilt[e]), "x": float(p_now[e, 0]), "y": float(p_now[e, 1])}
                if truth[e]["faces"] and truth[e]["faces"][-1]["face"] == face:
                    truth[e]["faces"][-1] = rec
                else:
                    truth[e]["faces"].append(rec)

        client = None
        if args.executor == "policy":
            from g1_box_flip.policy_io import PolicyClient, exec_steps_for
            from g1_box_flip.sim.constants import SHOW_INSTRUCTIONS

            client = PolicyClient(args.server, timeout_ms=120000)
            exec_n = exec_steps_for("show", args.exec_steps)
            from g1_box_flip.sim.show_expert import SHOW_TILT as _TILT

            flat = _TILT == 0  # fingertip pinch: the box is read flat (the data's timeline: 0.5 s dwell, no lowering)
            if flat:
                tl = ShowTimeline(tilt=0.5, lower=0.05)
            steps = int(math.ceil((tl.total + args.policy_extra_s) * args.fps))
        q_rec = []  # applied arm commands, every step
        if args.guard_m:
            from g1_box_flip.sim.clearance_guard import ClearanceGuard

            guard = ClearanceGuard(R.kin, side, args.guard_m)
            stopped = np.zeros(n, dtype=bool)
            if not all(guard.safe(q) for q in R.q_all[:, R.arm_ids].cpu().numpy()):
                raise RuntimeError("Initial joint target violates clearance margin")
        for face in range(4):
            bp = R.box_pose()
            if args.guard_m:
                # Refuse a new approach when the previous turn sent the box out of reach.
                outside = (bp[:, 0] > (args.home_x if args.home_x is not None else SHOW_HOME[0]) + 0.05).cpu().numpy()
                for e in np.flatnonzero(outside & ~stopped):
                    stopped[e] = True
                    truth[e].update(stop_step=len(q_rec), stop_reason="outside_workspace")
            if client is not None:
                # the policy runs the show from the head image; the read is the frame with the box tilted most
                tasks = [SHOW_INSTRUCTIONS[face == 3]] * n
                chunk, chunk_i = None, 0
                best = torch.full((n,), 8.0, device=dev)  # a read needs the box tilted at least this much [deg]
                max_tilt = torch.zeros(n, device=dev)
                snap(face, R.rgb().cpu().numpy().astype(np.uint8), bp, range(n))  # placeholder: no tilt seen
                q_pol = np.array(q_cmd, copy=True)
                mis_hist, best_mis, k_used = [], torch.full((n,), 1e9, device=dev), steps
                # Each box ends its face as robot/routine.py does: once the arms have left the ready pose, are back near
                # it and still for 10 frames. From then on it is held at the ready pose: a policy that is asked again
                # with the box turned out starts the next show by itself and the fixed horizon then cuts it mid-reach.
                from g1_box_flip.policy_io import LEFT_TOL, READY_TOL, STILL_SPEED
                left, still, done_k = np.zeros(n, bool), np.zeros(n, int), np.full(n, -1)
                st_hist = []
                q_last = np.array(q_ready, dtype=np.float64)
                end_why, best_k = np.zeros(n, int), np.full(n, -1)  # 0 time limit, 1 ready, 2 resting, 3 step cap
                prev_state = None
                dv_hist, yaw_hist = [], []
                for k in range(steps):
                    rgb_t = R.rgb()
                    if ovw:
                        o, h = R.overview_rgb().cpu().numpy(), rgb_t.cpu().numpy()
                        for e, w in enumerate(ovw):
                            w.write(o[e])
                            hw[e].write(cv2.resize(h[e].astype(np.uint8), (S.HEAD_CAM_W, S.HEAD_CAM_H), interpolation=cv2.INTER_AREA))
                    if chunk is None or chunk_i >= (exec_n or chunk.shape[1]):
                        img = rgb_t.cpu().numpy().astype(np.uint8)
                        small = np.stack([cv2.resize(im, (S.HEAD_CAM_W, S.HEAD_CAM_H), interpolation=cv2.INTER_AREA) for im in img])
                        rep = client.infer(R.arm_q().cpu().numpy(), small, tasks)
                        if "error" in rep:
                            raise RuntimeError(rep["error"])
                        chunk, chunk_i = np.array(rep["actions"], dtype=np.float64), 0
                        if flat and args.kick_samples > 1 and not left.all():
                            # A box that has not started: ask again (new noise) and take the sample that leaves the
                            # ready pose most. The ready pose with the box turned out is both the first and the last
                            # frame of a demonstration, so some samples say "stay".
                            dep = np.abs(chunk[:, :15] - q_ready[:, None]).max((1, 2))
                            for _ in range(args.kick_samples - 1):
                                alt = np.array(client.infer(R.arm_q().cpu().numpy(), small, tasks)["actions"], dtype=np.float64)
                                d2 = np.abs(alt[:, :15] - q_ready[:, None]).max((1, 2))
                                take = (~left) & (d2 > dep)
                                chunk[take], dep[take] = alt[take], d2[take]
                    q_pol = np.array(chunk[:, min(chunk_i, chunk.shape[1] - 1)], dtype=np.float64)
                    chunk_i += 1
                    if flat:
                        state = R.arm_q().cpu().numpy().astype(np.float64)
                        dv = np.abs(state - q_ready).max(-1)
                        left |= dv > LEFT_TOL
                        slow = np.zeros(n, bool) if prev_state is None else np.abs(state - prev_state).max(-1) * args.fps < STILL_SPEED
                        prev_state = state
                        dv_hist.append(dv.copy())
                        yaw_hist.append(yaw_of(R.box_pose()[:, 3:]).cpu().numpy())
                        # --end still: for a policy trained on episodes that stop with the hands just off the box
                        still = np.where(left & ((dv < READY_TOL) | ((args.end == "still") & (k >= args.end_min_step))) & slow, still + 1, 0)
                        newly = (done_k < 0) & (still >= 10)
                        end_why[newly] = 1  # back at ready and still
                        if args.end == "still":
                            # the hands rest just off the box and drift a little (round E: under 0.1 rad/s, but with
                            # jitter between steps): still = moved less than --end_still_rad in the last 10 steps
                            st_hist.append(state.copy())
                            if len(st_hist) > 10:
                                rest = (done_k < 0) & left & (k >= args.end_min_step) & (np.abs(state - st_hist[-11]).max(-1) < args.end_still_rad)
                                end_why[rest & ~newly] = 2  # resting off the box
                                newly |= rest
                            # ... and in any case at a fixed step: a show from trimmed, static-free data takes 130-135 steps
                            capd = (done_k < 0) & left & (k >= args.end_max_step) & ~newly
                            end_why[capd] = 3  # cut at --end_max_step
                            newly |= capd
                        done_k[newly] = k
                        q_last[newly] = q_pol[newly]
                        for i in np.nonzero(done_k >= 0)[0]:  # each arm returns from its own last target, over 21 steps
                            sm = min((k - done_k[i]) / 21.0, 1.0)
                            q_pol[i] = q_last[i] + sm * sm * (3 - 2 * sm) * (q_ready[i] - q_last[i])
                    p_now = R.box_pose()
                    t_now = torch.rad2deg(tilt_of(p_now[:, 3:]))
                    max_tilt = torch.maximum(max_tilt, t_now)
                    up = (t_now > best + 0.5) & (t_now < 60.0)
                    if flat:
                        # the read of a flat box: the moment the nearest face has stayed most square to the robot
                        # for 8 frames, after the hands reached out (box truth decides when; on the robot the
                        # routine has to take that from its own box estimate or from the OCR)
                        yw_t = yaw_of(p_now[:, 3:])
                        mis_hist.append(torch.rad2deg(torch.remainder(yw_t + math.pi / 4, math.pi / 2) - math.pi / 4).abs())
                        sus = torch.stack(mis_hist[-8:], 0).max(0).values
                        up = (sus < best_mis - 0.5) if (k >= 45 and k % 2 == 0) else torch.zeros_like(up)
                        up &= torch.as_tensor(done_k < 0, device=up.device)
                        best_k[up.cpu().numpy()] = k
                        best_mis = torch.where(up, sus, best_mis)
                    if k % 2 == 0 and bool(up.any()):
                        snap(face, rgb_t.cpu().numpy().astype(np.uint8), p_now, torch.nonzero(up).squeeze(-1).tolist())
                        best = torch.where(up, t_now, best)
                    q_rec.append(R.step(torch.as_tensor(q_pol, device=dev).float()).cpu().numpy())
                    # the face is done when every arm is back near the ready pose (the policy ends its motion there)
                    if flat and bool((done_k >= 0).all()):
                        k_used = k + 1
                        break
                if flat:
                    np.savez(os.path.join(args.out, f"trace_face{face}.npz"), dv=np.stack(dv_hist, 1), yaw=np.stack(yaw_hist, 1), done_k=done_k, end_why=end_why, best_k=best_k)
                q0 = np.asarray(q_pol, dtype=np.float64)
                for k in range(1, 22):  # back to the ready pose, as robot/routine.py does between primitives
                    sm = k / 21
                    q_cmd = q0 + sm * sm * (3 - 2 * sm) * (q_ready - q0)
                    q_rec.append(R.step(torch.as_tensor(q_cmd, device=dev).float()).cpu().numpy())
                end = R.box_pose()
                for e in range(n):
                    truth[e]["faces"][-1]["face_s"] = float((done_k[e] if done_k[e] >= 0 else steps) + 15) / args.fps
                    truth[e]["faces"][-1]["ended"] = bool(done_k[e] >= 0)
                    truth[e]["faces"][-1].update({"max_tilt_deg": float(max_tilt[e]), "end_tilt_deg": float(torch.rad2deg(tilt_of(end[e:e + 1, 3:]))[0]),
                                                  "end_x": float(end[e, 0]), "end_y": float(end[e, 1]),
                                                  "end_yaw_deg": float(torch.rad2deg(yaw_of(end[e:e + 1, 3:]))[0])})
                print(f"FACE {face}: end reason: ready {int((end_why == 1).sum())}, resting {int((end_why == 2).sum())}, step cap {int((end_why == 3).sum())}, time limit {int((done_k < 0).sum())}", flush=True)
                print(f"FACE {face}: ended by itself {int((done_k >= 0).sum())}/{n}, median {float(np.median(np.where(done_k >= 0, done_k, steps))) / args.fps:.1f} s", flush=True)
                print(f"FACE {face}: {k_used} steps, read misalignment median {float(best_mis.median()):.1f} deg", flush=True)
                print(f"FACE {face}: tilt at the read median {np.median([t['faces'][-1]['tilt_deg'] for t in truth]):.0f} deg; "
                      f"fallen over {sum(t['faces'][-1]['end_tilt_deg'] > 8 for t in truth)}/{n}", flush=True)
                continue
            if args.mode != "show":
                from g1_box_flip.sim.couple_expert import CoupleExpert, CoupleTimeline
                from g1_box_flip.sim.dial_expert import DialExpert, DialTimeline

                from g1_box_flip.sim.poke_expert import PokeExpert, PokeTimeline, SweepExpert

                dtl = DialTimeline(sweep=args.dial_sweep_s) if args.mode == "dial" else PokeTimeline() if args.mode in ("poke", "sweep") else CoupleTimeline()

                def dial(turn):
                    """One dial turn of every box by turn (N,) [rad]; the arms end at the ready pose."""
                    nonlocal q_cmd
                    p0 = R.box_pose()
                    ex = SweepExpert(p0[:, :3], yaw_of(p0[:, 3:]), spec.size, R.table_z_b, spec.ready_pos, spec.ready_quat, dtl, lever=args.poke_lat, travel=args.poke_len) if args.mode == "sweep" else PokeExpert(p0[:, :3], yaw_of(p0[:, 3:]), spec.size, R.table_z_b, spec.ready_pos, spec.ready_quat, dtl, length=args.poke_len, lateral=args.poke_lat) if args.mode == "poke" else CoupleExpert(p0[:, :3], yaw_of(p0[:, 3:]), spec.size, turn, R.table_z_b, spec.ready_pos, spec.ready_quat, dtl) if args.mode == "couple" else DialExpert(p0[:, :3], spec.size, turn, R.table_z_b, spec.ready_pos, spec.ready_quat, dtl, radius=args.dial_radius,
                                    press=args.dial_press, pitch=math.radians(args.dial_pitch), overshoot=args.dial_over)
                    pl = ExpertJointPlan(ex, dtl, lambda p, qu, q: R.solve_ik(p, qu, q, iters=30, track=True, slide=False)[0], q_cmd, args.fps,
                                         solve_reach=lambda p, qu, q: R.solve_ik(p, qu, q, iters=300, track=False, slide=False)[0])
                    pl.q_ready = q_ready
                    for k in range(int(math.ceil(dtl.total * args.fps))):
                        if ovw:
                            o, h = R.overview_rgb().cpu().numpy(), R.rgb().cpu().numpy()
                            for e, w in enumerate(ovw):
                                w.write(o[e])
                                hw[e].write(cv2.resize(h[e].astype(np.uint8), (S.HEAD_CAM_W, S.HEAD_CAM_H), interpolation=cv2.INTER_AREA))
                        q_cmd, _, _, ph = pl.command(k / args.fps, q_cmd)
                        q_rec.append(R.step(R.limit_arm(q_cmd).float()).cpu().numpy())
                    p1 = R.box_pose()
                    w180 = lambda a: torch.remainder(a + math.pi, 2 * math.pi) - math.pi  # noqa: E731
                    return torch.rad2deg(w180(yaw_of(p1[:, 3:]) - yaw_of(p0[:, 3:]))), (p1[:, :2] - p0[:, :2]).norm(dim=-1) * 100

                w180 = lambda a: torch.remainder(a + math.pi, 2 * math.pi) - math.pi  # noqa: E731
                yaw = yaw_of(bp[:, 3:])
                goal = yaw - wrap90(yaw) if face == 0 else goal + d * math.pi / 2  # noqa: F821
                y0, xy0, n_str = yaw.clone(), bp[:, :2].clone(), 0
                if args.mode in ("poke", "sweep"):  # measure one poke: how far it turns and moves the box
                    got, drift = dial(torch.zeros(n, device=dev))
                    g = (got * d).cpu().numpy()
                    print(f"POKE {face}: start yaw (wrap90) median {np.median(torch.rad2deg(wrap90(yaw)).cpu().numpy()):+.0f}; turned median {np.median(g):+.0f} deg "
                          f"(p10 {np.percentile(g, 10):+.0f}, p90 {np.percentile(g, 90):+.0f}); moved median {np.median(drift.cpu().numpy()):.1f} cm max {drift.max():.1f}", flush=True)
                for _ in range(0 if args.mode in ("poke", "sweep") else 1 if args.mode == "dial" else 4):
                    rem = w180(goal - yaw_of(R.box_pose()[:, 3:]))
                    if rem.abs().max() < math.radians(4.0):
                        break
                    lim = math.pi if args.mode == "dial" else math.radians(45.0)
                    dial(torch.where(rem.abs() < math.radians(4.0), torch.zeros_like(rem), rem.clamp(-lim, lim)))
                    n_str += 1
                pn = R.box_pose()
                left = torch.rad2deg(w180(goal - yaw_of(pn[:, 3:]))).abs().cpu().numpy()
                drift = ((pn[:, :2] - xy0).norm(dim=-1) * 100).cpu().numpy()
                print(f"TURN {face}: {n_str} stroke(s); left to go median {np.median(left):.1f} deg (max {left.max():.0f}, >10 deg: {(left > 10).sum()}/{n}); "
                      f"drift median {np.median(drift):.1f} cm max {drift.max():.1f}", flush=True)
                for _ in range(6):
                    R.step(torch.as_tensor(q_ready, device=dev).float())
                p_now = R.box_pose()
                snap(face, R.rgb().cpu().numpy().astype(np.uint8), p_now, range(n))
                for e in range(n):
                    truth[e]["faces"][-1].update({"end_tilt_deg": float(torch.rad2deg(tilt_of(p_now[e:e + 1, 3:]))[0]), "end_x": float(p_now[e, 0]),
                                                  "end_y": float(p_now[e, 1]), "end_yaw_deg": float(torch.rad2deg(yaw_of(p_now[e:e + 1, 3:]))[0])})
                print(f"FACE {face}: off square median {np.median([abs(t['faces'][-1]['align_deg']) for t in truth]):.0f} deg; box x median "
                      f"{np.median([t['faces'][-1]['x'] for t in truth]):.3f}; fallen over {sum(t['faces'][-1]['end_tilt_deg'] > 8 for t in truth)}/{n}", flush=True)
                continue
            yaw = yaw_of(bp[:, 3:])
            W = math.radians(args.window)
            turn_out = torch.full((n,), d * W if face < 3 else 0.0, device=dev)
            phi0 = wrap90(yaw) if (face == 0 or args.window < 45) else wrap90(yaw + d * math.pi / 4) - d * math.pi / 4
            turn_in = -phi0
            ratchet = bool(args.ratchet) and args.window >= 45 and args.executor == "expert"
            tlf = tl
            if ratchet or args.tilt == 0:  # per-face timeline: no tilt -> no tilt / lower time; ratchet -> no retreat between faces
                kw_t = dict(json.loads(args.tl))
                if args.tilt == 0:
                    kw_t.update(tilt=0.05, lower=0.05)
                if ratchet and face < 3:
                    kw_t.update(retreat=0.05)
                if ratchet and face > 0:
                    kw_t.setdefault("pre", 1.2)  # up, round the box, down
                tlf = ShowTimeline(**kw_t)
            steps = int(math.ceil(tlf.total * args.fps))
            bf = tlf.bounds()
            k_hold = int((bf[HOLD] + bf[HOLD + 1]) / 2 * args.fps)
            pre_phi = prev_end if (ratchet and face > 0) else None
            expert = ShowFaceExpert(bp[:, :3], yaw, spec.size, turn_in, turn_out, R.table_z_b, spec.ready_pos, spec.ready_quat, tlf,
                                    pre_phi=pre_phi, keep=ratchet and face < 3, recenter=args.recenter,
                                    tilt=math.radians(args.tilt), grip_up=args.grip_up, pitch_follow=args.pitch_follow, squeeze=args.squeeze,
                                    **{k: v for k, v in (("read_x", args.read_x), ("grip_back", args.grip_back), ("home_x", args.home_x)) if v is not None})

            def solve(p, qu, q):
                return R.solve_ik(p, qu, q, iters=30, track=True, slide=getattr(expert, "last_phase", 0) not in TILTED)[0]

            def solve_reach(p, qu, q):  # the first contact pose: converged, as robot/routine.plan_show does
                return R.solve_ik(p, qu, q, iters=300, track=False)[0]
            plan = ExpertJointPlan(expert, tlf, solve, q_cmd, args.fps, solve_reach=solve_reach)
            plan.q_ready = q_ready
            prev_end = expert.phi0 + turn_in + turn_out  # where the hands are left (orbit angle, world)
            max_tilt = torch.zeros(n, device=dev)
            for k in range(steps):
                if ovw:
                    o = R.overview_rgb().cpu().numpy()
                    h = R.rgb().cpu().numpy()
                    for e, w in enumerate(ovw):
                        w.write(o[e])
                        hw[e].write(cv2.resize(h[e].astype(np.uint8), (S.HEAD_CAM_W, S.HEAD_CAM_H), interpolation=cv2.INTER_AREA))
                q_cmd, _, _, ph = plan.command(k / args.fps, q_cmd)
                q_lab = R.limit_arm(q_cmd).float()
                p_now = R.box_pose()
                max_tilt = torch.maximum(max_tilt, torch.rad2deg(tilt_of(p_now[:, 3:])))
                if k == k_hold:
                    snap(face, R.rgb().cpu().numpy().astype(np.uint8), p_now, range(n))
                ou = a_ou * ou + math.sqrt(1 - a_ou * a_ou) * torch.randn_like(ou)
                noisy = q_lab + sig * (0.3 if 0 < ph < plan.ret_ph else 1.0) * ou
                if args.guard_m:
                    candidate = R.limit_arm(noisy).cpu().numpy()
                    for e in np.flatnonzero(~stopped):
                        if not guard.safe(candidate[e]):
                            stopped[e] = True
                            truth[e].update(stop_step=len(q_rec), stop_reason="clearance")
                    mask = torch.as_tensor(stopped, device=dev)
                    noisy = torch.where(mask[:, None], R.q_all[:, R.arm_ids], noisy)
                q_rec.append(R.step(noisy).cpu().numpy())
            end = R.box_pose()
            for e in range(n):
                truth[e]["faces"][-1].update({"max_tilt_deg": float(max_tilt[e]), "end_tilt_deg": float(torch.rad2deg(tilt_of(end[e:e + 1, 3:]))[0]),
                                              "end_x": float(end[e, 0]), "end_y": float(end[e, 1]),
                                              "end_yaw_deg": float(torch.rad2deg(yaw_of(end[e:e + 1, 3:]))[0])})
            if args.window < 45 and face < 3:  # carry the box the other 45 deg, held across its diagonal (hands on two edges)
                bp2 = R.box_pose()
                yaw_d = yaw_of(bp2[:, 3:]) - math.pi / 4  # the square through the two edges, as a wider box in line with the hands
                ph0 = wrap90(yaw_d)
                tl2 = ShowTimeline(**{**json.loads(args.tl), "tilt": 0.05, "hold": 0.05, "lower": 0.05})
                ex2 = ShowFaceExpert(bp2[:, :3], yaw_d, spec.size * torch.tensor([math.sqrt(2.0), math.sqrt(2.0), 1.0], device=dev), -ph0, torch.full((n,), d * W, device=dev),
                                     R.table_z_b, spec.ready_pos, spec.ready_quat, tl2, tilt=0.0, grip_up=args.grip_up, pitch_follow=args.pitch_follow,
                                     squeeze=args.squeeze, home_x=None, grip_back=0.0)
                plan2 = ExpertJointPlan(ex2, tl2, lambda p, qu, q: R.solve_ik(p, qu, q, iters=30, track=True, slide=False)[0], q_cmd, args.fps,
                                        solve_reach=lambda p, qu, q: R.solve_ik(p, qu, q, iters=300, track=False, slide=False)[0])
                plan2.q_ready = q_ready
                for k in range(int(math.ceil(tl2.total * args.fps))):
                    if ovw:
                        o, h = R.overview_rgb().cpu().numpy(), R.rgb().cpu().numpy()
                        for e, w in enumerate(ovw):
                            w.write(o[e])
                            hw[e].write(cv2.resize(h[e].astype(np.uint8), (S.HEAD_CAM_W, S.HEAD_CAM_H), interpolation=cv2.INTER_AREA))
                    q_cmd, _, _, ph = plan2.command(k / args.fps, q_cmd)
                    q_rec.append(R.step(R.limit_arm(q_cmd).float()).cpu().numpy())
                e2 = R.box_pose()
                w180 = lambda a: torch.remainder(a + math.pi, 2 * math.pi) - math.pi  # noqa: E731
                got = (torch.rad2deg(w180(yaw_of(e2[:, 3:]) - yaw_of(bp2[:, 3:]))) * d).cpu().numpy()
                tot = (torch.rad2deg(w180(yaw_of(e2[:, 3:]) - yaw)) * d).cpu().numpy()
                print(f"DIAG {face}: edge grasp started {np.median(torch.rad2deg(ph0).cpu().numpy() * d):+.0f} deg from the diagonal; turned median {np.median(got):+.0f} deg "
                      f"(p10 {np.percentile(got, 10):+.0f}); this face in all median {np.median(tot):+.0f} deg (p10 {np.percentile(tot, 10):+.0f}, p90 {np.percentile(tot, 90):+.0f}); "
                      f"moved median {np.median(((e2[:, :2] - bp2[:, :2]).norm(dim=-1) * 100).cpu().numpy()):.1f} cm; fallen {int((torch.rad2deg(tilt_of(e2[:, 3:])) > 8).sum())}/{n}", flush=True)
            print(f"FACE {face}: tilt at the hold median {np.median([t['faces'][-1]['tilt_deg'] for t in truth]):.0f} deg; "
                  f"fallen over {sum(t['faces'][-1]['end_tilt_deg'] > 8 for t in truth)}/{n}", flush=True)
        for w in ovw + hw:
            w.close()
        np.save(os.path.join(args.out, "arm_cmd.npy"), np.stack(q_rec, 1).astype(np.float32))  # (envs, steps, 14): for collision.py
        end = R.box_pose()
        for e in range(n):
            truth[e].update({"start_xy": start_xy[e].tolist(), "end_xy": end[e, :2].tolist(), "hand_side": side,
                             "seconds": len(q_rec) / args.fps, "table_z": float(R.table_z_b[e]), "table_front": float(R.table_front_b[e]), "mass": float(spec.dyn["mass"][e]), "mu_s": float(spec.dyn["mu_s"][e])})
        json.dump({"args": vars(args), "seconds_per_box": len(q_rec) / args.fps, "labels": labels, "envs": truth},
                  open(os.path.join(args.out, "truth.json"), "w"), indent=1, ensure_ascii=False, default=str)
        print(f"DONE {n} boxes, {4 * tl.total:.1f} s per box (4 x {tl.total:.1f} s)", flush=True)


main()
