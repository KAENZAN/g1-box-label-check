"""Run the whole label-check routine in sim with the scripted experts (privileged box pose).

This is the rule-based baseline for the high-level loop, a check that each primitive ends where the
next one can start, and the source of the demo video. Per env:

  4x: straighten (if > 3 deg off square) -> push away -> snapshot of the face toward the robot -> pull back
      -> rotate counter-clockwise twice (not after the last face)

  source scripts/isaac_env.sh
  python scripts/faces_sim.py --num_envs 16 --overview_envs 2 --out outputs/faces
  # with the VLA running every primitive (start scripts/policy_server.py first):
  python scripts/faces_sim.py --executor policy --num_envs 16 --out outputs/faces_vla
Writes envXX_head.mp4 (all envs), envXX_overview.mp4 (first K), snapshots envXX_faceN.png and
results.json (which faces were seen, per-step box poses).
"""
import argparse

from g1_box_flip.sim_config import CFG

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seed", type=int, default=5)
parser.add_argument("--out", default="outputs/faces")
parser.add_argument("--overview_envs", type=int, default=2)
parser.add_argument("--eye", type=float, nargs=3, default=[1.05, 0.80, 1.30])
parser.add_argument("--target", type=float, nargs=3, default=[0.30, 0.0, 0.84])
parser.add_argument("--stroke_deg", type=float, default=40.0)
parser.add_argument("--dyn_randomize", action=argparse.BooleanOptionalAction, default=CFG.randomization.dynamics, help="per-episode box mass and friction")
parser.add_argument("--mass_range", type=float, nargs=2, default=CFG.randomization.box_mass)
parser.add_argument("--hand_friction", type=float, default=CFG.randomization.hand_friction, help="robot surface friction")
parser.add_argument("--cam_jitter", type=float, nargs=2, default=[CFG.randomization.camera_jitter_pos, CFG.randomization.camera_jitter_rot], metavar=("POS_M", "ROT_RAD"))
parser.add_argument("--executor", choices=["expert", "policy", "mixed"], default="expert",
                    help="expert: scripted primitives (privileged pose); policy: the served VLA runs every primitive; "
                         "mixed: each primitive is run by the VLA with probability --vla_frac, else by the expert")
parser.add_argument("--vla_frac", type=float, default=0.5, help="mixed: share of primitives the VLA runs")
parser.add_argument("--record", default=None,
                    help="save each successful expert primitive as a training episode (gen_demos format) in this "
                         "folder. With --executor mixed the expert starts from the states the VLA left behind "
                         "(DAgger-style data: recovery from the policy's own mistakes)")
parser.add_argument("--server", default="tcp://127.0.0.1:5555")
parser.add_argument("--exec_steps", type=int, default=None, help="steps run per chunk; 0 = the whole chunk; default: configs/sim.yaml policy.exec_steps per primitive")
parser.add_argument("--table_dz", type=float, default=CFG.randomization.table_dz, help="+- table height change vs. the pelvis [m]")
parser.add_argument("--lateral", type=float, default=CFG.randomization.lateral, help="+- box lateral placement [m]")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from g1_box_flip.video import VideoWriter  # noqa: E402

FPS = 30
ROT_SPEED = math.radians(25)  # rad/s
PUSH_V, PULL_V = 0.08, 0.06  # m/s
HOLD_S = 0.4


def main():
    torch.manual_seed(args.seed)
    from g1_box_flip.sim.constants import PHYSICS_HZ

    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / PHYSICS_HZ, render_interval=PHYSICS_HZ // FPS, device=args.device)
    with launch_simulation(sim_cfg, args):
        from g1_box_flip.sim import scene as S
        from g1_box_flip.sim.planar_expert import PlanarTimeline, PullExpert, PushExpert
        from g1_box_flip.policy_io import exec_steps_for
        from g1_box_flip.sim.constants import INSTRUCTIONS
        from g1_box_flip.sim.runner import NEAR_ZONE, VIEW_NEAR_FACE, BoxSimRunner, tilt_of
        from g1_box_flip.sim.yaw_expert import Timeline, YawExpert, wrap90, yaw_of

        K = min(args.overview_envs, args.num_envs)
        R = BoxSimRunner(sim_cfg, args.num_envs, fps=FPS, seed=args.seed, dyn_randomize=args.dyn_randomize,
                         cam_jitter=tuple(args.cam_jitter), overview=K > 0, mass_range=tuple(args.mass_range),
                         hand_friction=args.hand_friction, table_dz=args.table_dz,
                         lateral=args.lateral)
        if K:
            R.set_overview_view(args.eye, args.target)
        os.makedirs(args.out, exist_ok=True)
        spec, q_cmd = R.reset("straighten")
        n, dev = R.n, R.dev
        if K:  # hide the parked box variants behind the robot
            import omni.usd
            from pxr import UsdGeom

            stage = omni.usd.get_context().get_stage()
            for e in range(n):
                for i in range(S.NUM_BOX_VARIANTS):
                    if i != int(spec.var[e]):
                        UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/envs/env_{e}/Box{i}")).MakeInvisible()

        size, rp, rq, tz = spec.size, spec.ready_pos, spec.ready_quat, R.table_z_b
        head_w = [VideoWriter(os.path.join(args.out, f"env{e:02d}_head.mp4"), S.HEAD_CAM_W, S.HEAD_CAM_H, FPS) for e in range(n)]
        over_w = [VideoWriter(os.path.join(args.out, f"env{e:02d}_overview.mp4"), S.OVERVIEW_W, S.OVERVIEW_H, FPS)
                  for e in range(K)]
        timeline = []  # (frame, label) for captions
        frame = [0]
        q = [q_cmd]
        q_ready = np.array(q_cmd, copy=True)

        def record():
            img = R.rgb().cpu().numpy()
            for e in range(n):
                head_w[e].write(img[e])
            if seg_rec is not None:
                for e in range(n):
                    seg_rec["writers"][e].write(img[e])
            if K:
                o = R.overview_rgb().cpu().numpy()
                for e in range(K):
                    over_w[e].write(o[e])
            frame[0] += 1

        def hold(sec):
            for _ in range(int(sec * FPS)):
                record()
                R.step(q[0])

        seg_rec = None
        seg_count = [0]
        seg_stats = []
        if args.record:
            import yaml

            os.makedirs(args.record, exist_ok=True)
            with open(os.path.join(args.record, "sim_config.yaml"), "w") as f:  # read by to_lerobot.py
                yaml.safe_dump(CFG.raw, f, sort_keys=False)

        def run(expert, total_s, label, seg=None):
            """seg: {"prim", "active", "delta" | "target"}; with --record the primitive is saved per env."""
            nonlocal seg_rec
            timeline.append((frame[0], label))
            # envs the primitive is not for keep their arms where they are
            hold_mask = (~seg["active"]).cpu().numpy() if seg is not None and not bool(seg["active"].all()) else None
            q_hold = np.array(q[0], copy=True)
            if args.record and seg is not None:
                seg_rec = {"writers": [VideoWriter(os.path.join(args.record, f"tmp_env{e:02d}.mp4"), S.HEAD_CAM_W,
                                                   S.HEAD_CAM_H, FPS) for e in range(n)],
                           "start": R.box_pose().clone(), "st": [], "ac": [], "bp": []}
            for k in range(int(math.ceil(total_s * FPS))):
                if seg_rec is not None:
                    seg_rec["st"].append(R.arm_q().cpu().numpy())
                    seg_rec["bp"].append(R.box_pose().cpu().numpy())
                record()
                if hasattr(expert, "observe"):  # closed-loop push (privileged box pose), as in gen_demos
                    expert.observe(R.box_pose())
                tp, tq, _ = expert.targets(k / FPS)
                q_ik, _ = R.solve_ik(tp, tq, q[0], iters=30)
                q[0] = np.where(hold_mask[:, None], q_hold, q_ik) if hold_mask is not None else q_ik
                applied = R.step(q[0])  # rate-limited (robot.max_joint_speed): the label is what was applied
                if seg_rec is not None:
                    seg_rec["ac"].append(applied.cpu().numpy().astype(np.float32))
            if seg_rec is not None:
                rec, seg_rec = seg_rec, None
                save_segment(seg, rec)
            hold(HOLD_S)
            log_box(label)

        def save_segment(seg, rec):
            from g1_box_flip.sim.runner import EpisodeSpec

            for w in rec["writers"]:
                w.close()
            d = seg.get("delta", torch.zeros(n, device=dev))
            direction = torch.where(d >= 0, 1.0, -1.0)
            sp = EpisodeSpec(spec.var, size, direction, d.abs(), rp, rq, rec["start"], {}, {}, seg["prim"], seg.get("target"))
            ok = R.evaluate(sp)["success"] & seg["active"]
            instr = sp.instructions()
            st, ac, bp = (np.stack(rec[k], 1) for k in ("st", "ac", "bp"))  # (N, T, ...)
            for e in range(n):
                tmp = os.path.join(args.record, f"tmp_env{e:02d}.mp4")
                seg_stats.append({"prim": seg["prim"], "env": e, "active": bool(seg["active"][e]), "success": bool(ok[e]),
                                  "frame": frame[0]})
                if not bool(ok[e]):
                    os.remove(tmp)
                    continue
                name = f"ep{args.seed:04d}{seg_count[0]:05d}"
                os.replace(tmp, os.path.join(args.record, name + ".mp4"))
                np.savez_compressed(os.path.join(args.record, name + ".npz"), state=st[e], action=ac[e], box_pose=bp[e],
                                    phase=np.zeros(st.shape[1], dtype=np.int64), success=True,
                                    size=size[e].cpu().numpy(), delta=float(d[e]), instruction=instr[e], fps=FPS,
                                    first_frame_valid=True, table_z=float(tz[e]))
                seg_count[0] += 1

        def pull_back(active, label="pull the box back"):
            _, c, yaw = box()
            target = torch.full_like(c[:, 0], sum(NEAR_ZONE) / 2)
            dist = torch.where(active, (target - c[:, 0]).abs(), torch.zeros_like(target))
            tl = PlanarTimeline(move=max(float(dist.max()), 0.02) / (PULL_V * (1 + 0.25 * torch.rand(1).item())),
                                approach=1.0)
            if use_vla():
                run_policy(label, "pull", active)
            else:
                run(PullExpert(c, yaw, size, target, tz, rp, rq, tl), tl.bounds()[-1], label,
                    seg={"prim": "pull", "active": active, "target": target})

        def use_vla() -> bool:
            if client is None:
                return False
            return args.executor == "policy" or torch.rand(1).item() < args.vla_frac

        prim_log = []

        def log_box(label):
            """Box state after each primitive: shows which step of the chain went wrong."""
            bp = R.box_pose()
            arm_dev = np.abs(R.arm_q().cpu().numpy() - q_ready).max(1)  # [rad] max joint offset from the ready pose
            prim_log.append({"frame": frame[0], "label": label, "x": bp[:, 0].tolist(), "y": bp[:, 1].tolist(),
                             "yaw_deg": torch.rad2deg(yaw_of(bp[:, 3:])).tolist(), "arm_dev_rad": arm_dev.tolist(),
                             # VLA primitives: when each env alone would have been done (s; None = never), as on
                             # the robot, where no other env holds the primitive open
                             "done_s": last_done[0]})
            last_done[0] = None

        last_done = [None]

        client = None
        if args.executor in ("policy", "mixed"):
            from g1_box_flip.policy_io import PolicyClient

            client = PolicyClient(args.server, timeout_ms=300000)
        from g1_box_flip.policy_io import LEFT_TOL, READY_TOL, STILL_SPEED, horizon_s

        def go_ready(sec=1.0):
            """As robot.move_to(q_ready, 1.0) after every primitive on the robot: a smooth joint-space move."""
            q0 = R.arm_q().cpu().numpy().astype(np.float64)
            m = int(sec * FPS)
            for k in range(1, m + 1):
                s_ = k / m
                s_ = s_ * s_ * (3 - 2 * s_)
                record()
                q[0] = q0 + (q_ready - q0) * s_
                R.step(q[0])

        def run_policy(instruction, kind, active):
            """Closed loop: the VLA gets the head image + arm state; inactive envs hold their arms."""
            timeline.append((frame[0], instruction))
            q_hold = torch.as_tensor(q[0], device=dev, dtype=torch.float32).clone()
            chunk, ci = None, 0
            tasks = [instruction] * n
            exec_n = exec_steps_for(kind, args.exec_steps)
            act_np = active.cpu().numpy()
            q_prev = None
            env_still, env_left, done_s = np.zeros(n, dtype=int), np.zeros(n, dtype=bool), [None] * n
            for k in range(int(horizon_s(kind) * FPS)):
                # as robot/routine.py run_vla, per env: done once the arms have left the ready pose, are back
                # near it and still; the primitive ends when every active env is done
                q_now = R.arm_q().cpu().numpy()
                off = np.abs(q_now - q_ready).max(1)
                env_left |= off > LEFT_TOL
                if q_prev is not None:
                    ok_e = env_left & (off < READY_TOL) & (np.abs(q_now - q_prev).max(1) * FPS < STILL_SPEED)
                    env_still = np.where(ok_e, env_still + 1, 0)
                    for e in np.nonzero((env_still >= 10) & act_np)[0]:
                        done_s[e] = done_s[e] if done_s[e] is not None else round(k / FPS, 2)
                last_done[0] = done_s
                q_prev = q_now
                still = 10 if all(done_s[e] is not None for e in np.nonzero(act_np)[0]) else 0
                if still >= 10:
                    break
                record()
                if chunk is None or ci >= (exec_n or chunk.shape[1]):
                    rep = client.infer(R.arm_q().cpu().numpy(), R.rgb().cpu().numpy(), tasks)
                    if "error" in rep:
                        raise RuntimeError(rep["error"])
                    chunk, ci = torch.as_tensor(rep["actions"], device=dev), 0
                cmd = torch.where(active[:, None], chunk[:, min(ci, chunk.shape[1] - 1)], q_hold)
                ci += 1
                q[0] = cmd.cpu().numpy().astype(np.float64)
                R.step(q[0])
            log_box(instruction)  # arm_dev_rad: where the policy left the arms
            go_ready()
            hold(HOLD_S)

        def box():
            bp = R.box_pose()
            return bp, bp[:, :3].clone(), yaw_of(bp[:, 3:])

        def rotate(delta, label):
            """delta (N,): straighten = the turn back to square; rotation = which envs turn (sign = direction);
            with rotate.to_landmark the expert turns each box to its next 45 deg landmark."""
            active = delta.abs() > 1e-6
            straighten = label.startswith("straighten")
            if use_vla():
                run_policy(label, "straighten" if straighten else "rotate", active)
                return
            _, c, yaw = box()
            if not straighten and getattr(CFG.primitives.rotate, "to_landmark", False):
                d = torch.sign(delta)
                u = d * torch.rad2deg(wrap90(yaw))
                u = torch.where(u >= 38.0, u - 90.0, u)  # same rule as robot/routine.py landmark_stroke_deg
                delta = torch.where(active, d * torch.deg2rad(torch.where(u < -8.0, -u, 45.0 - u)), torch.zeros_like(delta))
            speed = math.radians(20 + 10 * torch.rand(1).item())  # as gen_demos
            tl = Timeline(rotate=max(float(delta.abs().max()) / speed, 0.3))
            run(YawExpert(c, yaw, size, delta, tz, rp, rq, tl), tl.bounds()[-1], label,
                seg={"prim": "straighten" if straighten else "yaw", "active": active, "delta": delta})

        # the routine turns the box the way that works best for the gripper's side (configs/sim.yaml)
        TURN = 1.0 if getattr(CFG.primitives.rotate.routine_turn, CFG.robot.hand_side) == "ccw" else -1.0
        TURN_TEXT = INSTRUCTIONS[TURN]
        bp0, _, yaw0 = box()
        hold(0.5)
        steps_log, seen = [], torch.full((n, 4), -1, dtype=torch.long, device=dev)
        ok_view = torch.zeros(n, 4, dtype=torch.bool, device=dev)
        retries = torch.zeros(n, dtype=torch.long, device=dev)
        for i in range(4):
            _, c, yaw = box()
            phi = wrap90(yaw)
            if float(phi.abs().max()) > math.radians(3):
                # on the robot the yaw comes from the depth box estimate (perception/box_pose.py)
                rotate(torch.where(phi.abs() > math.radians(3), -phi, torch.zeros_like(phi)), "straighten the box")
            _, c, yaw = box()
            hd = PushExpert(c, yaw, size, c[:, 0], tz, rp, rq, PlanarTimeline()).hd
            target = sum(VIEW_NEAR_FACE) / 2 + hd
            tl = PlanarTimeline(move=float((target - c[:, 0]).abs().max()) / (PUSH_V * (1 + 0.25 * torch.rand(1).item())))
            all_on = torch.ones(n, dtype=torch.bool, device=dev)
            if use_vla():
                run_policy("push the box away", "push", all_on)
            else:
                run(PushExpert(c, yaw, size, target, tz, rp, rq, tl), tl.bounds()[-1], "push the box away",
                    seg={"prim": "push", "active": all_on, "target": target})
            # as robot/routine.py: a box the push turned by more than 10 deg is squared up before reading
            _, _, yaw = box()
            phi = wrap90(yaw)
            turned_push = phi.abs() > math.radians(10)
            if bool(turned_push.any()):
                rotate(torch.where(turned_push, -phi, torch.zeros_like(phi)), "straighten the box")
            bp, c, yaw = box()
            near_x = c[:, 0] - hd
            align = torch.rad2deg(wrap90(yaw).abs())
            tilt = torch.rad2deg(tilt_of(bp[:, 3:]))
            seen[:, i] = torch.remainder(torch.round((yaw - yaw0) / (math.pi / 2)).long(), 4)
            ok_view[:, i] = (near_x > VIEW_NEAR_FACE[0] - 0.03) & (near_x < VIEW_NEAR_FACE[1] + 0.03) & (align < 10) & (tilt < 5)
            timeline.append((frame[0], f"read face {i + 1}"))
            img = R.rgb().cpu().numpy()
            for e in range(n):
                Image.fromarray(img[e]).save(os.path.join(args.out, f"env{e:02d}_face{i + 1}.png"))
            hold(0.8)
            steps_log.append({"face": i + 1, "near_x": near_x.tolist(), "align_deg": align.tolist(), "tilt_deg": tilt.tolist()})
            pull_back(all_on)
            if i < 3:  # as robot/routine.py recentre(): a box left out of the rotation zone is pulled again
                for _ in range(2):
                    _, c, _ = box()
                    far = (c[:, 0] > NEAR_ZONE[1] + 0.03) | (c[:, 1].abs() > 0.06)
                    if not bool(far.any()):
                        break
                    pull_back(far)
                    retries[far] += 1
            if i < 3:
                face_before = torch.remainder(torch.round((yaw - yaw0) / (math.pi / 2)).long(), 4)
                for _ in range(2):
                    rotate(torch.full((n,), TURN * math.radians(args.stroke_deg), device=dev), TURN_TEXT)
                # On the robot, OCR tells us when the same face comes round again; here the box pose does.
                # If the turn fell short (the next straighten would turn it back), give one more stroke.
                _, _, yaw_r = box()
                face_after = torch.remainder(torch.round((yaw_r - yaw0) / (math.pi / 2)).long(), 4)
                short = face_after == face_before
                if bool(short.any()):
                    extra = torch.where(short, TURN * math.radians(args.stroke_deg), 0.0).to(dev)
                    rotate(extra, TURN_TEXT)
                    retries[short] += 1
        hold(0.5)
        for w in head_w + over_w:
            w.close()

        all_faces = torch.stack([torch.sort(seen[e]).values.eq(torch.arange(4, device=dev)).all() for e in range(n)])
        success = all_faces & ok_view.all(1)
        bp, _, _ = box()
        res = {"success": f"{int(success.sum())}/{n}", "per_env": [
            {"env": e, "success": bool(success[e]), "faces_seen": seen[e].tolist(), "view_ok": ok_view[e].tolist(),
             "size": size[e].tolist(), "extra_strokes": int(retries[e]), "mass": float(spec.dyn["mass"][e]) if "mass" in spec.dyn else None,
             "end_x": float(bp[e, 0])} for e in range(n)],
               "steps": steps_log, "timeline": timeline, "prim_log": prim_log, "frames": frame[0], "executor": args.executor}
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(res, f, indent=1)
        if args.record:
            with open(os.path.join(args.record, f"segments_{args.seed}.json"), "w") as f:
                json.dump(seg_stats, f)
            print("RECORDED", seg_count[0], "successful expert primitives of", sum(s["active"] for s in seg_stats), flush=True)
        print("ALL FACES success", res["success"], "frames", frame[0], flush=True)


if __name__ == "__main__":
    main()
