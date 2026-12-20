"""Closed-loop evaluation of a served policy in the Isaac box scene.

Start the policy server first (training venv), then:
  source scripts/isaac_env.sh
  python scripts/eval_policy_sim.py --num_envs 16 --episodes 3 --primitives yaw push pull --exec_steps 8 \
      --dyn_randomize --out outputs/eval/<run>

Every `exec_steps` control steps the client sends all envs' head images + arm states and executes
the first `exec_steps` actions of the returned chunks. Optional observation latency and held-out
visual randomisation stress the policy the way the real robot will.
"""
import argparse

from g1_box_flip.sim_config import CFG

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--episodes", type=int, default=2, help="batches of num_envs episodes")
parser.add_argument("--exec_steps", type=int, default=None, help="steps run per chunk; 0 = the whole chunk; default: configs/sim.yaml policy.exec_steps per primitive")
parser.add_argument("--horizon_s", type=float, default=8.0)
parser.add_argument("--server", default="tcp://127.0.0.1:5555")
parser.add_argument("--latency_steps", type=int, default=0, help="act on observations this many steps old")
parser.add_argument("--seed", type=int, default=1000, help="use a seed range not used for training data")
parser.add_argument("--out", default="outputs/eval/latest")
parser.add_argument("--video_envs", type=int, default=4)
parser.add_argument("--primitives", nargs="+", default=["yaw"], choices=["yaw", "straighten", "push", "pull", "show"],
                    help="batches cycle through these primitives")
parser.add_argument("--yaw_dir", choices=["both", "ccw", "cw"], default="both",
                    help="rotation direction of the yaw batches (the label-check routine only turns ccw)")
parser.add_argument("--dyn_randomize", action=argparse.BooleanOptionalAction, default=CFG.randomization.dynamics, help="per-episode box mass and friction")
parser.add_argument("--cam_jitter", type=float, nargs=2, default=[CFG.randomization.camera_jitter_pos, CFG.randomization.camera_jitter_rot], metavar=("POS_M", "ROT_RAD"))
parser.add_argument("--mass_range", type=float, nargs=2, default=CFG.randomization.box_mass)
parser.add_argument("--hand_friction", type=float, default=CFG.randomization.hand_friction, help="robot surface friction")
parser.add_argument("--table_dz", type=float, default=CFG.randomization.table_dz, help="+- table height change vs. the pelvis [m]")
parser.add_argument("--lateral", type=float, default=CFG.randomization.lateral, help="+- box lateral placement [m]")
parser.add_argument("--random_labels", action=argparse.BooleanOptionalAction, default=CFG.randomization.random_labels, help="random product-label layouts (seeded by --seed)")
parser.add_argument("--clutter", type=int, default=CFG.randomization.clutter, help="flat sheets on the table + floor backdrop")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402


def write_video(path, frames, fps=30):
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r",
           str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", path]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for f in frames:
            p.stdin.write(np.ascontiguousarray(f).tobytes())
        p.stdin.close()


def main():
    torch.manual_seed(args.seed)
    from g1_box_flip.policy_io import PolicyClient, exec_steps_for
    from g1_box_flip.sim.constants import PHYSICS_HZ
    from g1_box_flip.sim.yaw_expert import yaw_of

    decim = PHYSICS_HZ // 30
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / PHYSICS_HZ, render_interval=decim, device=args.device)
    with launch_simulation(sim_cfg, args):
        from g1_box_flip.sim.runner import BoxSimRunner

        R = BoxSimRunner(sim_cfg, args.num_envs, fps=30, seed=args.seed, dyn_randomize=args.dyn_randomize,
                         cam_jitter=tuple(args.cam_jitter), mass_range=tuple(args.mass_range),
                         hand_friction=args.hand_friction, table_dz=args.table_dz,
                         lateral=args.lateral, label_seed=args.seed if args.random_labels else None,
                         clutter=args.clutter)
        client = PolicyClient(args.server, timeout_ms=120000)
        os.makedirs(args.out, exist_ok=True)
        results, infer_ms = [], []
        steps = int(args.horizon_s * 30)
        w90 = lambda a: torch.remainder(a + math.pi / 4, math.pi / 2) - math.pi / 4  # noqa: E731
        w180 = lambda a: torch.remainder(a + math.pi, 2 * math.pi) - math.pi  # noqa: E731
        for ep_batch in range(args.episodes):
            primitive = args.primitives[ep_batch % len(args.primitives)]
            spec, q_cmd = R.reset(primitive, yaw_dir=args.yaw_dir) if primitive == "yaw" else R.reset(primitive)
            tasks = spec.instructions()
            hist_img, hist_state = [], []
            chunk, chunk_i = None, 0
            frames = [[] for _ in range(min(args.video_envs, R.n))]
            exec_n = exec_steps_for(primitive, args.exec_steps)
            yaw_t, q0 = [], R.arm_q().clone()
            reach = torch.zeros(R.n, device=q0.device)
            for k in range(steps):
                img = R.rgb().cpu().numpy()
                st = R.arm_q().cpu().numpy()
                hist_img.append(img)
                hist_state.append(st)
                for e in range(len(frames)):
                    frames[e].append(img[e])
                if chunk is None or chunk_i >= (exec_n or chunk.shape[1]):
                    j = max(0, len(hist_img) - 1 - args.latency_steps)
                    t0 = time.perf_counter()
                    rep = client.infer(hist_state[j], hist_img[j], tasks)
                    if "error" in rep:
                        raise RuntimeError(rep["error"])
                    infer_ms.append((time.perf_counter() - t0) * 1000)
                    chunk, chunk_i = rep["actions"], 0
                q_cmd = chunk[:, min(chunk_i, chunk.shape[1] - 1)]
                chunk_i += 1
                R.step(q_cmd)
                if primitive == "show":
                    yaw_t.append(yaw_of(R.box_pose()[:, 3:]))
                    reach = torch.maximum(reach, (R.arm_q() - q0).abs().max(-1).values)
            if primitive == "show":
                # as robot/routine.py does after every primitive: the arms go back to the ready pose by rule
                # (the tag attach starts from there); the box is judged after that
                back_before = (R.arm_q() - q0).abs().max(-1).values
                qa, qb = torch.as_tensor(q_cmd, device=R.dev).float(), R.arm_q() * 0 + q0
                for k in range(1, 16):
                    sm = k / 15
                    R.step(qa + sm * sm * (3 - 2 * sm) * (qb - qa))
            ev = R.evaluate(spec)
            if primitive == "show":
                # Shown: at some time after the reach the nearest face stays square to the robot for 8 frames
                # (0.27 s, enough for a read). Then: turned on by the turn out, flat, back at the reading spot,
                # arms back at the ready pose. A policy that does not move fails (reach, turn out).
                from g1_box_flip.sim.show_expert import SHOW_HOME

                Y = torch.stack(yaw_t, 1)
                mis = torch.rad2deg(w90(Y)).abs()
                sus = mis.unfold(1, 8, 1).max(-1).values[:, 45:max(46, mis.shape[1] - 30)]
                hold, k_show = sus.min(1)
                show_yaw = Y[torch.arange(R.n), k_show + 45 + 4]
                end = R.box_pose()
                ev["hold_align_deg"] = hold
                ev["out_err_deg"] = torch.rad2deg(w180(yaw_of(end[:, 3:]) - show_yaw - spec.delta)).abs()
                ev["home_err_cm"] = (end[:, :2] - torch.tensor(SHOW_HOME, device=end.device)).norm(dim=-1) * 100
                ev["reach_rad"] = reach
                ev["back_rad"] = back_before  # how far from ready the policy left the arms (informative only)
                ev["shown"] = (hold <= 12.0) & (reach > 0.3)
                # Faces 1-3 ("next"): shown, turned on for the next show, box flat and still within reach.
                # Face 4 ("last"): the tag attach follows, which presses a card on the 20 mm fastener in the middle of
                # the box top: the box has to end square within 5 deg and within 2 cm of the spot.
                last = spec.show_last.bool()
                ok_next = (ev["out_err_deg"] <= 12.0) & (ev["home_err_cm"] <= 4.0)
                ok_last = (ev["out_err_deg"] <= 5.0) & (ev["home_err_cm"] <= 2.0)
                ev["tag_ready"] = last & ev["shown"] & ok_last & (ev["tilt_deg"] < 8.0)
                ev["success"] = ev["shown"] & torch.where(last, ok_last, ok_next) & (ev["tilt_deg"] < 8.0)
            for e in range(R.n):
                start_yaw = float(torch.rad2deg(yaw_of(spec.start[e:e + 1, 3:]))[0])
                results.append({"batch": ep_batch, "env": e, "primitive": primitive, "task": tasks[e],
                                "start_yaw_deg": start_yaw, "target_turn_deg": float(torch.rad2deg(spec.delta[e])),
                                "mass_kg": float(spec.dyn["mass"][e]) if spec.dyn and "mass" in spec.dyn else None,
                                **{k: (bool(v[e]) if k in ("success", "task_ok", "shown", "tag_ready") else float(v[e])) for k, v in ev.items()}})
            for e, fr in enumerate(frames):
                write_video(os.path.join(args.out, f"b{ep_batch:02d}_env{e:02d}.mp4"), fr)
            print(f"EVAL batch {ep_batch} ({primitive}): success {int(ev['success'].sum())}/{R.n}", flush=True)
        ok = sum(r["success"] for r in results)
        summary = {"success_rate": ok / len(results), "n": len(results), "exec_steps": args.exec_steps if args.exec_steps is not None else "config",
                   "latency_steps": args.latency_steps, "infer_ms_mean": float(np.mean(infer_ms))}
        for prim in args.primitives:
            rs = [r for r in results if r["primitive"] == prim]
            if rs:
                summary[f"success_{prim}"] = f"{sum(r['success'] for r in rs)}/{len(rs)}"
                if "shown" in rs[0]:
                    summary[f"shown_{prim}"] = f"{sum(r['shown'] for r in rs)}/{len(rs)}"
                if "tag_ready" in rs[0]:
                    la = [r for r in rs if "last" in r["task"]]
                    summary[f"next_ok_{prim}"] = f"{sum(r['success'] for r in rs if 'last' not in r['task'])}/{len(rs) - len(la)}"
                    summary[f"last_tag_ready_{prim}"] = f"{sum(r['tag_ready'] for r in la)}/{len(la)}"
                if "task_ok" in rs[0]:  # rotations: turned 25-55 deg the right way (what the routine needs)
                    summary[f"task_ok_{prim}"] = f"{sum(r['task_ok'] for r in rs)}/{len(rs)}"
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump({"summary": summary, "episodes": results}, f, indent=1)
        print("EVAL SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
