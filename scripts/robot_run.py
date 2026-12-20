"""Run the box primitives / the label-check routine on the real G1, optionally recording episodes in the
sim data format (real demonstrations without teleoperation).

Modes
  calib     fit the head camera's pitch/roll/height to the table plane (needs the tape-measured
            table height vs the pelvis as --table_z); writes a json for --calib
  estimate  print the head-depth box estimate (check calibration and the table height)
  expert    one scripted primitive (same code as the sim) on a box at a given or estimated pose: the
            rule-based fallback, and our way to collect real demos without teleoperation
  replay    open-loop replay of a sim episode's joint targets (box must sit where it was in sim)
  policy    one primitive closed loop with a policy server (scripts/policy_server.py)
  tags      read the shipping tags in view of the head camera (or from --image) and write tags.json:
            which card (slot, picture position) carries which 品番 / destination; several cards of a
            kind are fine (officially 3 kinds x 6 cards in a basket). `faces --tags tags.json` then picks
            the tag by the box's 品番, instead of configs/catalog.yaml
  faces     the whole label-check routine (robot/routine.py) with --executor vla | expert | auto

Frames: positions are in the pelvis frame (x forward, y left, z up), as in the sim. Measure the
table height relative to the pelvis on site and pass it with --table_z (sim: -0.02).

Examples
  python scripts/robot_run.py --iface eth0 --table_z -0.02 calib --out calib.json   # table clear
  python scripts/robot_run.py --iface eth0 --calib calib.json estimate
  python scripts/robot_run.py --iface eth0 expert --prim rotate_ccw --record data/real          # box from depth
  python scripts/robot_run.py --dry_run expert --prim push --box 0.25 0 5 --size 0.20 0.16 0.10
  python scripts/robot_run.py --iface eth0 policy --task "rotate the box clockwise" --server tcp://laptop:5555
  python scripts/robot_run.py --iface eth0 faces --executor auto --server tcp://laptop:5555 --ocr_cmd "python ocr.py"
Ctrl-C at any time stops the motion and returns the arms to the ready pose.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from g1_box_flip.kinematics import NOMINAL_ARM_Q, G1ArmKinematics  # noqa: E402
from g1_box_flip.sim_config import CFG  # noqa: E402
from g1_box_flip.perception.box_pose import BoxEstimate  # noqa: E402
from g1_box_flip.robot.routine import (  # noqa: E402
    FPS,
    INSTRUCTION,
    LabelCheckRoutine,
    head_cam_T_nominal,
    ik,
    plan_expert,
    ready_pose,
    city_clip,
    follow_point,
)


TABLE_Z_OK = (-0.03, 0.02)  # table top vs pelvis [m] where every primitive works in sim (v2 data)


def check_table_height(table_z: float):
    """Sim (table height randomized +-3 cm): the pull-back drops from 100% to 84% at -3..-4 cm and to 22%
    below -4 cm (the arms cannot reach far enough down and out); the other primitives do not care."""
    lo, hi = TABLE_Z_OK
    if table_z < lo:
        print(f"WARNING: table top {table_z * 100:+.1f} cm vs pelvis is too low (pull-back fails below "
              f"{lo * 100:+.0f} cm): lower the robot on the gantry by {(lo + 0.01 - table_z) * 100:.0f} cm", flush=True)
    elif table_z > hi:
        print(f"WARNING: table top {table_z * 100:+.1f} cm vs pelvis is above the tested range: raise the robot by "
              f"{(table_z - hi + 0.01) * 100:.0f} cm", flush=True)
    else:
        print(f"table height {table_z * 100:+.1f} cm vs pelvis: OK (tested {lo * 100:+.0f}..{hi * 100:+.0f} cm, "
              "best about -1 cm)", flush=True)


class Recorder:
    def __init__(self, out_dir: str, instruction: str, cam_w=640, cam_h=480):
        from g1_box_flip.video import VideoWriter

        os.makedirs(out_dir, exist_ok=True)
        idx = len([f for f in os.listdir(out_dir) if f.endswith(".npz")])
        self.base = os.path.join(out_dir, f"real{idx:05d}")
        self.video = VideoWriter(self.base + ".mp4", cam_w, cam_h, FPS)
        self.instruction = instruction
        self.state, self.action = [], []

    def add(self, img, state, action):
        self.video.write(img)
        self.state.append(state)
        self.action.append(action)

    def close(self, success: bool, **extra):
        self.video.close()
        np.savez_compressed(self.base + ".npz", state=np.array(self.state, np.float32),
                            action=np.array(self.action, np.float32), success=success,
                            instruction=self.instruction, fps=FPS, first_frame_valid=True, real=True, **extra)
        if not success:
            os.rename(self.base + ".mp4", self.base + "_failed.mp4")
        print(f"saved {self.base}.npz success={success}", flush=True)


class HandOverFromHold:
    """hand_over_cb for the routine (robot_run --on_reject hand_over): the labels disagree while a policy show holds the box.

    A planner process (g1_box_flip.turn_release.planner_process, spawn: the control loop keeps its time) plans the tail of
    the hand-over at the start (about 20 s on the Jetson, while the robot does other things). When the labels disagree,
    the arms go on from where the policy left them: first the box straight up (planned in about 0.2 s), and while that
    runs the carry is planned from its end (about 1.3 s), then the carry blends into the waist turn. Planning the carry
    ahead while the box is held does not work: the policy moves the arms 0.1-0.2 rad per 10 steps in the hold (12/20).
    Asks before it moves unless --yes. Ctrl-C while holding: the robot stops and keeps holding until Enter."""

    def __init__(self, args, robot, kin, routine):
        import multiprocessing as mp

        from g1_box_flip.turn_release import planner_process

        self.args, self.robot, self.kin, self.routine = args, robot, kin, routine
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=planner_process, args=(child, args.reject_side, args.table_z, None if args.reject_cups else {}), daemon=True)
        self.proc.start()
        self.ready, self.error, self.got = None, None, {}

    def _poll(self, wait_s: float = 0.0):
        if self.conn.poll(wait_s):
            while True:
                m = self.conn.recv()
                if m[0] == "ready":
                    self.ready = m
                elif m[0] == "error":
                    self.error = m[1]
                else:
                    self.got[(m[0], m[1])] = m
                if not self.conn.poll():
                    break

    def _wait(self, key, seconds):
        t0 = time.time()
        while key not in self.got and time.time() - t0 < seconds:
            self._poll(0.02)
        return self.got.get(key)

    def __call__(self, q_hold) -> bool:
        import turn_release as tr  # scripts/turn_release.py
        from g1_box_flip.turn_release import Move

        t_call = time.time()
        q_hold = np.asarray(q_hold, np.float64)
        t0 = time.time()
        while self.ready is None and self.error is None and time.time() - t0 < 90:
            self._poll(0.2)
        if self.ready is None:
            print(f"hand over: no plan ({self.error or 'still planning'})", flush=True)
            return False
        _, landing, q_ready, tail = self.ready
        tag = time.time()
        self.conn.send(("plan", tag, q_hold))
        rise = self._wait(("rise", tag), 5.0)
        if rise is None or rise[3] is None:
            print(f"hand over: refused, nothing moved: {rise[4] if rise else 'no answer from the planner'}", flush=True)
            return False
        sp = self.args.reject_speed
        if not self.routine._ask(f"hand the box over to the {self.args.reject_side} at {sp:.2f} x speed"):
            return False
        self.routine.say("mismatch")
        print(f"hand over: rise planned in {1000 * (time.time() - t_call):.0f} ms; the larger box at x {landing[0] * 100:+.0f} cm, "
              f"y {landing[1] * 100:+.0f} cm", flush=True)
        r = tr.Runner(self.robot, self.kin, sp, False)
        r.q, r.holding = q_hold.copy(), True
        try:
            r.segment(Move("rise", rise[3], 0.0, holding=True))
            carry = self._wait(("carry", tag), 10.0)
            if carry is None or carry[3] is None:
                # the box is up in the hands and the hand-over cannot go on: stop holding it (Enter after support)
                raise RuntimeError(f"carry not planned: {carry[4] if carry else 'no answer from the planner'}")
            segs = [Move("carry", carry[3], 0.0, holding=True)] + [Move(n, q, 0.0, hold=h, holding=hd) for n, q, h, hd in tail]
            print("hand over (" + carry[4] + "): " + ", ".join(f"{s.name} {s.seconds / sp:.1f}s" for s in segs), flush=True)
            for seg in segs:
                r.segment(seg)
        except (KeyboardInterrupt, Exception) as e:  # stopping here would let go of the box and the waist
            print(f"hand over interrupted: {type(e).__name__} {e}", flush=True)
            r.recover(q_ready)
            raise KeyboardInterrupt
        return True


def make_hand_over_from_hold(args, robot, kin, routine):
    return HandOverFromHold(args, robot, kin, routine)


def prepare_pointer(pointer, table_z: float, q_ready) -> None:
    """Pointer.prepare() takes about 30 s on the Jetson (three paths with collision checks) and gives the same plans every
    time for the same table height, ready pose, reading spot, `point` settings and code: they are kept in
    outputs/point_cache/ and read back on the next start (12/20: the robot waited 30 s at every start)."""
    import hashlib
    import json
    import inspect
    import pickle

    import g1_box_flip.point_tag as PT

    home = (float(CFG.primitives.show.home_x), 0.0)
    key = hashlib.sha1(repr((round(float(table_z), 4), np.round(np.asarray(q_ready, float), 5).tolist(), home,
                             json.dumps(CFG.raw["point"], sort_keys=True), inspect.getsource(PT))).encode()).hexdigest()[:16]
    path = os.path.join(os.path.dirname(__file__), "..", "outputs", "point_cache", f"{key}.pkl")
    if os.path.isfile(path):
        try:
            with open(path, "rb") as f:
                pointer.ready_plans = pickle.load(f)
            print("\n".join(p.report() for p, _ in pointer.ready_plans.values()) + f"\n(pointing plans from {os.path.relpath(path)})", flush=True)
            return
        except Exception as e:  # noqa: BLE001  an unreadable cache: plan again
            print(f"pointing plans cache not read ({e}): planning", flush=True)
    print("planning the pointing motions (about 30 s, once for this table height)", flush=True)
    print("\n".join(pointer.prepare(home)), flush=True)
    if pointer.ready_plans:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(pointer.ready_plans, f)


def hand_over_rejected(args, kin):
    """The routine found labels that disagree: hand the box over with scripts/turn_release.py (PR #33). The routine has ended
    (arms lowered, arm_sdk released); turn_release opens its own robot connection, finds the box with the depth camera, plans and
    checks the whole motion, and asks before it moves (also with --yes: it has not run on the robot before 12/20)."""
    import argparse as _ap

    import turn_release as tr  # scripts/turn_release.py

    ns = _ap.Namespace(cmd="run", side=args.reject_side, box=None, estimate=True, no_cups=not args.reject_cups, angle=CFG.release.angle,
                       empty=False, speed=args.reject_speed, step=True, iface=args.iface, camera=args.camera, calib=args.calib,
                       table_z=args.table_z)
    print(f"labels disagree: handing the box over to the larger box on the {args.reject_side} (scripts/turn_release.py)", flush=True)
    try:
        tr.run(ns, kin, args.table_z)
    except SystemExit as e:  # refused before anything moved, or declined at the question
        print(f"hand over: {e}" if e.code not in (None, 0) else "hand over: not done", flush=True)


def plan_points(args, kin, q_ready, estimate) -> list:
    """Plans for `point`; leaves with a message when one is refused (nothing has moved)."""
    from g1_box_flip.point_tag import Pointer, PointError

    if args.box is not None:
        box = args.box
    elif args.dry_run:
        box = (float(CFG.primitives.show.home_x), 0.0)
    else:
        est = estimate()
        if not est.ok:
            raise SystemExit(f"no box estimate: {est.reason}; put the box down or give --box X Y")
        box = est.center[:2]
    parts = ["P-303", "P-202", "P-101"] if args.part == "all" else [args.part]
    try:
        pointer = Pointer(kin, args.table_z, q_ready)
        plans = [pointer.plan(p, box) for p in parts]
    except PointError as e:
        raise SystemExit(f"refused, nothing moved: {e}")
    for p in plans:
        print(p.report(), flush=True)
    return plans


def stream_steps(rec, step_fn, n_steps):
    t_next = time.perf_counter()
    for k in range(n_steps):
        step_fn(k)
        t_next = rate_sleep(t_next)


class DryRobot:
    """Stand-in for G1Arms: prints and integrates commands perfectly."""

    def __init__(self):
        self.q = NOMINAL_ARM_Q.copy()

    def start(self):
        pass

    def arm_q(self):
        return self.q.copy()

    def set_arm_target(self, q):
        self.q = np.asarray(q, dtype=np.float64).copy()

    def move_to(self, q, duration):
        self.q = np.asarray(q, dtype=np.float64).copy()

    def fold_thumbs(self):
        pass

    def stop(self):
        pass


def rate_sleep(t_next: float) -> float:
    now = time.perf_counter()
    if t_next > now:
        time.sleep(t_next - now)
    return t_next + 1.0 / FPS


def camera_model(args, cam=None):
    """Head colour camera intrinsics and pose in the pelvis frame: K from the camera if it reports one
    (RealSense), the pose from the URDF; a --calib json overrides both."""
    K = np.array([[615.0, 0, 320.0], [0, 615.0, 240.0], [0, 0, 1]])
    if cam is not None and getattr(cam, "K", None) is not None:
        K = np.asarray(cam.K, dtype=np.float64)
    T = head_cam_T_nominal()
    if args.calib:
        import json

        c = json.load(open(args.calib))
        K = np.array(c.get("K", K.tolist()))
        T = np.array(c.get("T_base_cam", T.tolist()))
    T = np.array(T, dtype=np.float64)
    T[1, 3] += float(getattr(args, "cam_dy", 0.0))  # every measured y moves by this much
    return K, T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iface", default="eth0", help="network interface connected to the robot")
    ap.add_argument("--mode", default="debug", choices=["debug", "motion"])
    ap.add_argument("--hand", choices=["dex1", "dex3", "none"], default=None,
                    help="hands to command (default: robot.hand in configs/sim.yaml; none = do not command hands)")
    ap.add_argument("--no_gravity_ff", action="store_true",
                    help="no gravity feed-forward (it assumes Dex3 hands: too much at a bare wrist)")
    ap.add_argument("--hand_side", choices=["left", "right"], default=None,
                    help="dex1: the arm with the gripper (default: robot.hand_side in configs/sim.yaml)")
    ap.add_argument("--camera", default="realsense", help="realsense[:serial] | teleimager:host:port | opencv:dev | none")
    ap.add_argument("--table_z", type=float, default=-0.02, help="table top height in the pelvis frame [m]")
    ap.add_argument("--record", default=None, help="directory to save npz+mp4 episodes")
    ap.add_argument("--dry_run", action="store_true", help="no robot: check IK and timing only")
    ap.add_argument("--no_voice", action="store_true", help="faces, point: no announcements on the robot's speaker")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation before moving")
    ap.add_argument("--slow_rise", action="store_true",
                    help="raise and lower the arms with the old durations (3-4 s per move) instead of the quick ones (~1 s)")
    ap.add_argument("--no_table_guard", action="store_true",
                    help="switch off the vertical speed limit of the hands over the table (robot/zguard.py)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ap.add_argument("--calib", default=None, help="json with K and T_base_cam (head camera calibration)")
    ap.add_argument("--cam_dy", type=float, default=0.0, help="added to every y the head camera measures [m]. On the venue robot the camera saw things 3.5 cm more to the right than the right arm reached them (12/19, docs/yolo_tag.md): 0.035 corrects that; measured on the right arm only, so check with 'estimate' and a box on the centre line first")
    sub.add_parser("estimate")
    c = sub.add_parser("calib", help="fit camera pitch/roll/height to the table plane (table clear)")
    c.add_argument("--out", default="calib.json")
    e = sub.add_parser("expert")
    e.add_argument("--prim", default="rotate_ccw", choices=list(INSTRUCTION))
    e.add_argument("--box", type=float, nargs=3, default=None, metavar=("X", "Y", "YAW_DEG"),
                   help="box pose; default: estimate it from the head depth camera")
    e.add_argument("--size", type=float, nargs=3, default=None, metavar=("LX", "LY", "LZ"))
    e.add_argument("--stroke", type=float, default=45.0, help="rotation stroke [deg]")
    t = sub.add_parser("tags", help="scan the shipping tags on the table into tags.json (no motion)")
    t.add_argument("--out", default="tags.json")
    t.add_argument("--image", default=None, help="scan this picture instead of the head camera (works with --dry_run)")
    t.add_argument("--ocr_cmd", required=True, help="the OCR command, e.g. '.venv-ocr/bin/python scripts/read_label.py'")
    f = sub.add_parser("faces")
    f.add_argument("--routine", default="show", choices=["show", "pushpull"],
                   help="show: one grasp per face, scripted (docs/show_face.md); pushpull: push / read / pull / rotate (--executor)")
    f.add_argument("--executor", default="auto", choices=["vla", "expert", "auto"])
    f.add_argument("--vla_prims", nargs="+", default=None,
                     choices=["rotate_ccw", "rotate_cw", "straighten", "push", "pull", "show"],
                     help="primitives the VLA runs (default: all); the others run the expert")
    f.add_argument("--server", default="tcp://127.0.0.1:5555")
    f.add_argument("--exec_steps", type=int, default=None, help="steps run per chunk; 0 = the whole chunk; default: configs/sim.yaml policy.exec_steps")
    f.add_argument("--out", default="outputs/robot_faces")
    f.add_argument("--ocr_cmd", default=None, help="command run on each face image (path appended)")
    f.add_argument("--catalog", default=None, help="products and shipping tags (default configs/catalog.yaml)")
    f.add_argument("--tags", default=None, help="tags.json from the `tags` mode: the tags on the table replace the catalog's")
    f.add_argument("--blind", action="store_true", help="four policy shows in a row without the depth box estimate (no camera calibration needed); needs --executor vla --vla_prims show")
    f.add_argument("--no_early_reject", action="store_true", help="look at all four faces even after two labels disagreed")
    f.add_argument("--footprint", type=float, nargs=2, default=None, help="box LX LY if known (organizers' spec)")
    f.add_argument("--on_reject", choices=["set_aside", "hand_over"], default="set_aside",
                   help="a box whose labels disagree: set_aside = slide it to the side of the table (default); hand_over = after the "
                        "routine, scripts/turn_release.py (PR #33): both hands lift it, the waist turns 90 deg, it is let go into the "
                        "larger box. Needs --reject_side and --calib; asks before it moves, also with --yes")
    f.add_argument("--reject_side", choices=["left", "right"], default=None, help="where the larger box for rejected boxes stands, seen from the robot")
    f.add_argument("--reject_speed", type=float, default=0.33, help="hand_over: fraction of the planned speed (docs/turn_release.md: 1/3 for the first trials)")
    f.add_argument("--ocr_live", default=None, help="OCR servers for the reads while the box is held, comma separated (one frame each at a time, "
                   "in parallel); default: the --server of --ocr_cmd")
    f.add_argument("--reject_cups", action="store_true", help="hand_over: paper cups stand on the table (checked in the plan); default: none")
    pt = sub.add_parser("point", help="point at one shipping tag without the label check (try-out of the last step of `faces`)")
    pt.add_argument("--part", required=True, choices=["P-101", "P-202", "P-303", "all"])
    pt.add_argument("--box", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="where the box stands; default: the depth camera (with --dry_run: the reading spot)")
    r = sub.add_parser("replay")
    r.add_argument("npz")
    p = sub.add_parser("policy")
    p.add_argument("--task", required=True)
    p.add_argument("--server", default="tcp://127.0.0.1:5555")
    p.add_argument("--exec_steps", type=int, default=None, help="steps run per chunk; 0 = the whole chunk; default: configs/sim.yaml policy.exec_steps")
    p.add_argument("--seconds", type=float, default=8.0)
    args = ap.parse_args()
    # --hand / --hand_side override configs/sim.yaml everywhere: expert contact geometry, gravity
    # model, gripper command and the task strings sent to the VLA all read CFG.robot.
    if args.hand:
        CFG.robot.hand = args.hand
    if args.hand_side:
        CFG.robot.hand_side = args.hand_side

    if args.cmd == "faces" and args.on_reject == "hand_over":
        if not args.reject_side:
            raise SystemExit("--on_reject hand_over needs --reject_side left|right")
        if not args.calib:
            raise SystemExit("--on_reject hand_over needs --calib (the hand-over finds the box with the depth camera)")
        if args.mode != "motion":
            raise SystemExit("--on_reject hand_over needs --mode motion (the waist turns over rt/arm_sdk)")

    kin = G1ArmKinematics()
    K, T_cam = camera_model(args)
    cam = None
    if args.dry_run:
        robot = DryRobot()
    else:
        from g1_box_flip.robot.g1 import G1Arms

        hand = CFG.robot.hand
        robot = G1Arms(args.iface, mode=args.mode, dex3=hand == "dex3", gravity_ff=not args.no_gravity_ff,
                       dex1_side=CFG.robot.hand_side if hand == "dex1" else None,
                       waist=args.cmd == "faces" and getattr(args, "on_reject", "") == "hand_over")
    if args.camera != "none" and not args.dry_run:
        from g1_box_flip.robot.camera import make_camera

        cam = make_camera(args.camera)
        K, T_cam = camera_model(args, cam)  # the camera's own intrinsics, unless --calib says otherwise

    def estimate():
        from g1_box_flip.perception.box_pose import estimate_box

        _, depth = cam.read_rgbd()
        return estimate_box(depth, K, T_cam)

    rpos, rquat = ready_pose(args.table_z)
    q_ready, _ = ik(kin, rpos, rquat, NOMINAL_ARM_Q, iters=300, body=False)
    if args.cmd == "calib":
        import json

        from g1_box_flip.perception.box_pose import refine_extrinsics_from_table

        _, depth = cam.read_rgbd()
        T_fit, info = refine_extrinsics_from_table(depth, K, T_cam, args.table_z)
        json.dump({"K": K.tolist(), "T_base_cam": T_fit.tolist(), "table_z": args.table_z, **info},
                  open(args.out, "w"), indent=1)
        check_table_height(args.table_z)
        print(f"tilt correction {info['tilt_correction_deg']:.2f} deg, height {info['dz'] * 100:+.1f} cm -> {args.out}"
              " (use with --calib; --table_z is the tape-measured table top minus pelvis height)")
        z_depth = args.table_z - info["dz"]  # table plane as the depth camera sees it from the model's camera mount
        print(f"TABLE: the depth camera puts the table {z_depth * 100:+.1f} cm from the pelvis (you gave {args.table_z * 100:+.1f}). "
              + ("Use --table_z %.3f and run calib again." % z_depth if abs(info["dz"]) > 0.01 else "Fine."))
        cam.close()
        return
    if args.cmd == "tags":
        import json
        import subprocess

        path = args.image
        if path is None:
            from PIL import Image

            if cam is None:
                raise SystemExit("tags: no camera (--dry_run or --camera none); give --image")
            for _ in range(10):  # let the exposure settle
                rgb = cam.read()
            hires = getattr(cam, "last_hires", None)
            path = os.path.splitext(args.out)[0] + ".png"
            Image.fromarray(rgb if hires is None else hires).save(path)
            cam.close()
        r = subprocess.run(args.ocr_cmd.split() + ["--tags", path], capture_output=True, text=True, timeout=180)
        try:
            tags = json.loads(r.stdout.strip().splitlines()[-1])["tags"]
        except (IndexError, ValueError, KeyError):
            raise SystemExit(f"tags: the OCR command gave no result\n{r.stdout}\n{r.stderr[-2000:]}")
        with open(args.out, "w") as fh:
            json.dump({"image": path, "tags": tags}, fh, ensure_ascii=False, indent=1)
        for tg in tags:
            print(f"  {tg['id']} (slot {tg['slot']}, {tg['order']}): 品番 {tg['part_no']} -> {tg['destination']}"
                  + ("   AT THE PICTURE'S BORDER: the 品番 may be cut short, move the tag into view and scan again" if tg.get("at_edge") else ""),
                  flush=True)
        kinds = {}
        for tg in tags:
            kinds[tg["part_no"]] = kinds.get(tg["part_no"], 0) + 1
        # official (condition sheet, 12/18): 3 kinds x 6 cards, in a shallow basket
        print(f"{len(tags)} card(s), {len(kinds)} kind(s) -> {args.out}: " + ", ".join(f"{k} x{n}" for k, n in sorted(kinds.items()))
              + ("" if len(kinds) == 3 else "  (the task has 3 kinds: check the picture, or edit the json)"), flush=True)
        return
    if args.cmd == "estimate":
        est = estimate()
        print(f"box ok={est.ok} centre={np.round(est.center, 3).tolist()} yaw={math.degrees(est.yaw):.1f} deg "
              f"size={np.round(est.size, 3).tolist()} table_z={est.table_z:.3f} (--table_z now {args.table_z}) {est.reason}")
        check_table_height(est.table_z)
        if cam:
            cam.close()
        return
    traj = None
    if args.cmd == "point":
        point_plans = plan_points(args, kin, q_ready, estimate)
        instruction = "point at " + ", ".join(p.part_no for p in point_plans)
    elif args.cmd == "expert":
        if args.box is not None:
            sz = np.array(args.size)
            est = BoxEstimate(True, np.array([args.box[0], args.box[1], args.table_z + sz[2] / 2]),
                              math.radians(args.box[2]), sz, args.table_z, 0)
        else:
            est = estimate()
            if not est.ok:
                raise SystemExit(f"no box estimate: {est.reason}")
        try:
            traj = plan_expert(args.prim, est, args.table_z, kin, q_ready, stroke_deg=args.stroke)
        except RuntimeError as err:
            raise SystemExit(f"{err}; nothing moved")
        instruction = INSTRUCTION[args.prim]
        print(f"{instruction}: {len(traj)} steps, {len(traj) / FPS:.1f}s", flush=True)
    elif args.cmd == "replay":
        ep = np.load(args.npz)
        traj, instruction = list(ep["action"].astype(np.float64)), str(ep["instruction"])
        q_ready = traj[0]
    elif args.cmd == "policy":
        instruction = args.task
    else:
        instruction = f"label-check routine ({args.executor})"

    pointer = None
    if args.cmd == "faces" and args.ocr_cmd:  # an accepted box: point at its tag. Planned now, so that nobody waits later
        from g1_box_flip.point_tag import Pointer, PointError

        try:
            pointer = Pointer(kin, args.table_z, q_ready)
            prepare_pointer(pointer, args.table_z, q_ready)
        except PointError as e:
            print(f"no pointing at the tags: {e}", flush=True)
    if args.dry_run:
        print("dry run OK", flush=True)
        return
    if not args.yes and input(f"move to the ready pose and run '{instruction}'? [y/N] ").strip().lower() != "y":
        return

    from g1_box_flip.robot.rise import lower_from_ready, raise_to_ready

    voice = None
    if args.cmd in ("faces", "point") and not args.no_voice:
        from g1_box_flip.robot.voice import Voice

        voice = Voice(args.iface)
    robot.start()
    if not args.no_table_guard:
        g = robot.set_table_guard(args.table_z)
        print(f"table guard on: hands over the table move down at most {g.v_near:.1f}-{g.v_far:.1f} m/s (slower when "
              f"near it), up at most {g.v_up:.1f} m/s, never pushed below table {args.table_z * 100:+.1f} cm - 1 cm", flush=True)
    robot.fold_thumbs()
    # hanging arms at a table 22 cm ahead: a straight move to ready takes the fingertips through the table edge
    q_rest = raise_to_ready(robot, kin, q_ready, args.table_z, slow=args.slow_rise)
    if args.cmd == "point":
        try:
            for p in point_plans:
                if args.yes or input(f"point at {p.part_no}? [Y/n] ").strip().lower() in ("", "y"):
                    follow_point(robot, p, stream_steps, lambda: voice and voice.say(city_clip(p.part_no)))
        except KeyboardInterrupt:
            print("interrupted", flush=True)
        finally:
            lower_from_ready(robot, q_ready, q_rest, slow=args.slow_rise)
            robot.stop()
            if cam:
                cam.close()
        return
    client = None
    if args.cmd == "faces" and args.routine == "show":
        if "show" not in (args.vla_prims or []):
            args.executor = "expert"  # the policy runs the show only when asked: --executor vla --vla_prims show
    if args.cmd in ("policy", "faces") and getattr(args, "executor", "vla") != "expert":
        from g1_box_flip.policy_io import PolicyClient

        client = PolicyClient(args.server)
    if args.cmd == "faces":
        routine = LabelCheckRoutine(robot, cam, kin, args.table_z, T_cam, K, args.executor, client=client, vla_prims=args.vla_prims,
                                  out_dir=args.out, confirm=not args.yes, exec_steps=args.exec_steps,
                                  ocr_cmd=args.ocr_cmd, footprint=args.footprint, record=args.record, catalog=args.catalog,
                                  tags=args.tags, early_reject=not args.no_early_reject,
                                  set_aside_on_reject=args.on_reject == "set_aside",
                                  recorder_cls=Recorder)
        routine.blind = bool(args.blind)
        routine._pointer = pointer
        routine.voice = voice
        routine.ocr_live = args.ocr_live
        if args.on_reject == "hand_over" and not args.dry_run:
            routine.hand_over_cb = make_hand_over_from_hold(args, robot, kin, routine)
        try:
            faces = routine.run(args.routine)
            print("faces:", [f["face"] for f in faces], flush=True)
        except KeyboardInterrupt:
            print("interrupted", flush=True)
        finally:
            lower_from_ready(robot, q_ready, q_rest, slow=args.slow_rise)
            robot.stop()
            cam.close()
        if args.on_reject == "hand_over" and routine.decision and routine.decision["decision"] == "reject" and routine.acted != "hand_over":
            hand_over_rejected(args, kin)  # rejected after the box was put down (the read after the show): grasp it again
        return
    rec = Recorder(args.record, instruction) if args.record else None
    t_next = time.perf_counter()
    try:
        if traj is not None:
            for q in traj:
                img = cam.read() if cam else None
                state = robot.arm_q()
                robot.set_arm_target(q)
                if rec and img is not None:
                    rec.add(img, state, q)
                t_next = rate_sleep(t_next)
        else:
            from g1_box_flip.policy_io import AsyncChunkExecutor, exec_steps_for

            prim = next((k for k in ("push", "pull", "straighten", "rotate") if k in instruction), "rotate")
            ex = AsyncChunkExecutor(client, instruction, exec_steps=exec_steps_for(prim, getattr(args, "exec_steps", None)))
            for k in range(int(args.seconds * FPS)):
                img = cam.read()
                state = robot.arm_q()
                q = ex.step(state, img)
                if k == 0:
                    t_next = time.perf_counter()  # the first chunk blocks; start the clock after it
                robot.set_arm_target(q)
                if rec:
                    rec.add(img, state, q)
                t_next = rate_sleep(t_next)
    except KeyboardInterrupt:
        print("interrupted", flush=True)
    finally:
        lower_from_ready(robot, q_ready, q_rest, slow=args.slow_rise)
        if rec:
            ok = input("did the primitive do its job? [y/N] ").strip().lower() == "y"
            rec.close(ok)
        robot.stop()
        if cam:
            cam.close()


if __name__ == "__main__":
    main()
