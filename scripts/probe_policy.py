"""Before the motors are enabled: what would the policy do on the venue's camera images?

Feeds head-camera photos (real D435 frames, or sim frames for a baseline) with the arms at the ready
pose to the policy server, once per instruction, and checks each predicted action chunk without moving
anything: speed, first-step jump, joint limits, palm height above the table (FK), and whether the
instructions change the motion (rotate left vs right, push vs pull). Prints one line per (image,
instruction) and a verdict; writes JSON with --out.

  python scripts/probe_policy.py --server tcp://laptop:5555 --table_z -0.02 frames/*.png
  python scripts/probe_policy.py --server tcp://127.0.0.1:5596 --sim_video outputs/d4r_yaw/ep00000.mp4

Idea from the teammate's isaac_sim_vla_studio/evaluation/s4_real_image_probe.py.
"""
import argparse
import json
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("images", nargs="*", help="head-camera photos (RGB), any size: resized to the camera stream")
ap.add_argument("--sim_video", nargs="*", default=[], help="also use the first frame of these sim videos")
ap.add_argument("--server", default="tcp://127.0.0.1:5555")
ap.add_argument("--table_z", type=float, default=None, help="table top vs the pelvis [m] (default: the sim's)")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--max_speed", type=float, default=3.0, help="joint speed limit for SAFE [rad/s]")
ap.add_argument("--out", default=None)
args = ap.parse_args()

import cv2  # noqa: E402

from g1_box_flip.kinematics import NOMINAL_ARM_Q, G1ArmKinematics  # noqa: E402
from g1_box_flip.policy_io import PolicyClient  # noqa: E402
from g1_box_flip.robot.routine import INSTRUCTION, ik, ready_pose  # noqa: E402
from g1_box_flip.sim_config import CFG  # noqa: E402

CAM_W, CAM_H = CFG.camera.width, CFG.camera.height
table_z = args.table_z if args.table_z is not None else CFG.table.top_height - CFG.robot.pelvis_height
kin = G1ArmKinematics()
q_ready, _ = ik(kin, *ready_pose(table_z), NOMINAL_ARM_Q, iters=300, body=False)
q_ready = np.asarray(q_ready, np.float32).reshape(-1)[:14]

frames = []
for p in args.images:
    im = cv2.imread(p)
    if im is None:
        sys.exit(f"cannot read {p}")
    frames.append((p, im[..., ::-1]))
for p in args.sim_video:  # first frame via ffmpeg (OpenCV builds without a video backend read nothing)
    import subprocess

    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", p, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                       capture_output=True)
    im = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR) if r.returncode == 0 else None
    if im is not None:
        frames.append((p, im[..., ::-1]))
if not frames:
    sys.exit("no images")

client = PolicyClient(args.server)
rows, verdict = [], "SAFE"
for path, rgb in frames:
    rgb = np.ascontiguousarray(cv2.resize(rgb, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA))
    chunks = {}
    for prim, text in INSTRUCTION.items():
        rep = client.infer(q_ready[None], rgb[None], [text])
        if "error" in rep:
            sys.exit(f"server error: {rep['error']}")
        a = np.asarray(rep["actions"])[0][:, :14]
        chunks[prim] = a
        steps = np.abs(np.diff(np.vstack([q_ready, a]), axis=0))
        speed = float(steps[1:].max() * args.fps) if len(a) > 1 else 0.0
        jump0 = float(steps[0].max())
        out_lim = int(((a < kin.q_lo) | (a > kin.q_hi)).any(1).sum())
        palms = np.array([[pp.translation for pp in kin.palm_poses(q.astype(np.float64))] for q in a])  # (H,2,3)
        min_z = float(palms[..., 2].min() - table_z)
        moved = (palms[-1] - palms[0]).mean(0)  # mean palm displacement over the chunk [m]
        flags = []
        if speed > args.max_speed:
            flags.append(f"speed {speed:.1f} rad/s")
        if jump0 > 0.3:
            flags.append(f"first step {jump0:.2f} rad")
        if out_lim:
            flags.append(f"{out_lim} steps past joint limits")
        if min_z < 0.0:
            flags.append(f"palm {min_z * 100:.1f} cm below the table top")
        row = {"image": path, "primitive": prim, "steps": len(a), "max_speed": speed, "first_jump": jump0,
               "max_excursion": float(np.abs(a - q_ready).max()), "limit_steps": out_lim,
               "min_palm_above_table": min_z, "palm_shift_xyz": moved.round(3).tolist(), "flags": flags,
               "infer_ms": float(rep.get("infer_ms", 0.0))}
        rows.append(row)
        if flags:
            verdict = "UNSAFE"
        print(f"{path[-40:]:40s} {prim:10s} speed {speed:4.1f} rad/s  first {jump0:.2f}  excursion "
              f"{row['max_excursion']:.2f}  palm>table {min_z * 100:5.1f} cm  shift {np.round(moved * 100, 1)} cm"
              f"  {'; '.join(flags) or 'ok'}", flush=True)
    # the instruction must matter: mirrored rotations and push vs pull should not give the same motion
    d_rot = float(np.abs(chunks["rotate_ccw"] - chunks["rotate_cw"]).mean())
    d_pp = float(np.abs(chunks["push"] - chunks["pull"]).mean())
    push_x = float(np.mean([r["palm_shift_xyz"][0] for r in rows[-5:] if r["primitive"] == "push"]))
    pull_x = float(np.mean([r["palm_shift_xyz"][0] for r in rows[-5:] if r["primitive"] == "pull"]))
    note = []
    if d_rot < 0.01:
        note.append("rotate left/right nearly identical")
    if d_pp < 0.01:
        note.append("push/pull nearly identical")
    print(f"{'':40s} instruction effect: rotate ccw vs cw {d_rot:.3f} rad, push vs pull {d_pp:.3f} rad, "
          f"palm x shift push {push_x * 100:+.1f} cm / pull {pull_x * 100:+.1f} cm  {'; '.join(note) or 'ok'}")
    if note and verdict == "SAFE":
        verdict = "CHECK"
print(f"VERDICT {verdict}: {len(frames)} images x {len(INSTRUCTION)} instructions")
if args.out:
    with open(args.out, "w") as f:
        json.dump({"verdict": verdict, "rows": rows, "q_ready": q_ready.tolist(), "table_z": table_z}, f, indent=1)
