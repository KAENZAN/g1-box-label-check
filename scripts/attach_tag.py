"""Attach a shipping tag to the box on the real G1 (docs/attach_tag.md): tag from its paper cup -> centre of
the box top -> pressed on. Needs no torch. The whole motion is planned and checked before anything moves.

Examples
  python scripts/attach_tag.py plan --tag 1                                  # no robot, no camera: tags as nominal
  python scripts/attach_tag.py --calib calib.json look                       # what the head camera makes of the cups
  python scripts/attach_tag.py --iface eth0 gripper --open_mm 20             # gripper only, the arms stay
  python scripts/attach_tag.py --iface eth0 --calib calib.json run --tag 1 --step   # 1/3 speed, asks before each segment
  python scripts/attach_tag.py --iface eth0 --calib calib.json run --tag 1 --only pick
  python scripts/attach_tag.py --iface eth0 --calib calib.json run --tag 1 --estimate --speed 1.0
--tag: number of the cup to take from, 1, 2, 3 from left to right as the robot sees them; nothing on the tags is read.
The cups may stand anywhere the head camera sees and the arm reaches, as long as they keep that order; `run` needs the camera (--calib: scripts/robot_run.py calib) to find them and the tags in them before anything moves. --marks: the cups stand on the
marks of configs/sim.yaml (within 1 cm), no search; for tests with fewer than three cups.
Ctrl-C: the hands go up 8 cm and the arms return to the ready pose; the gripper keeps its state.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from g1_box_flip.attach_tag import FPS, UP, AttachError, default_table_z, plan_attach, ready_q, turning_clearance  # noqa: E402
from g1_box_flip.kinematics import G1ArmKinematics  # noqa: E402
from g1_box_flip.sim_config import CFG  # noqa: E402

CUPS = list(CFG.raw["attach"]["find"]["order"])  # --tag n takes from CUPS[n - 1]: the name of that cup in configs/sim.yaml
RAD_PER_MM = float(CFG.attach.gripper_rad_per_mm)
# --only: the segments run (first, last). Before the first one the arms go to its start.
PARTS = {"pick": ("approach", "lift"), "place": ("lower", "left_home"), "press": ("press_over", "up")}


def retime(q_start: np.ndarray, q: np.ndarray, speed: float) -> np.ndarray:
    """The same path at `speed` x the planned pace, sampled at FPS."""
    n = max(1, int(math.ceil(len(q) / speed)))
    path = np.vstack([q_start, q])
    u = np.arange(1, n + 1) * len(q) / n
    i = np.minimum(u.astype(int), len(q) - 1)
    return path[i] + (u - i)[:, None] * (path[i + 1] - path[i])


class Runner:
    def __init__(self, robot, kin, speed: float, step: bool):
        self.robot, self.kin, self.speed, self.step = robot, kin, speed, step
        self.open_mm, self.q = 0.0, None

    def wait(self, seconds: float):
        """The gripper command is repeated while waiting and moving: one lost message must not matter."""
        for _ in range(int(math.ceil(seconds * FPS))):
            self.robot.set_gripper_mm(self.open_mm, RAD_PER_MM)
            time.sleep(1.0 / FPS)

    def follow(self, q: np.ndarray):
        t = time.perf_counter()
        for x in retime(self.q, q, self.speed):
            self.robot.set_arm_target(x)
            self.q = x
            self.robot.set_gripper_mm(self.open_mm, RAD_PER_MM)
            t += 1.0 / FPS
            time.sleep(max(0.0, t - time.perf_counter()))

    def grip_state(self) -> str:
        st = self.robot.gripper_state()
        return "no gripper state" if st is None else f"gripper {st[0] / RAD_PER_MM:.1f} mm, torque {st[1]:.2f}"

    def segment(self, seg):
        if self.step and input(f"  {seg.name} ({seg.seconds:.1f} s at full speed)? [Enter / q] ").strip().lower() == "q":
            raise KeyboardInterrupt
        self.open_mm = seg.open_mm
        self.wait(seg.settle)
        self.follow(seg.q)
        self.wait(seg.hold)
        print(f"  {seg.name}: done, {self.grip_state()}", flush=True)

    def raise_and_home(self, q_ready: np.ndarray):
        """From anywhere on the way: both hands 8 cm up first, then the ready pose."""
        M, q, up = self.kin.palm_poses(self.q), self.q.copy(), []
        R = np.array([m.rotation for m in M])
        for k in range(1, FPS + 1):
            P = np.array([m.translation + UP * 0.08 * k / FPS for m in M])
            q, _ = self.kin.solve(P, R, q, iters=30, max_dq=float(CFG.robot.max_joint_speed) / FPS)
            up.append(q.copy())
        self.follow(np.array(up))
        self.home(q_ready)

    def home(self, q_goal: np.ndarray, seconds: float = 2.5):
        s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, int(seconds * FPS) + 1) / int(seconds * FPS))
        self.follow(self.q + s[:, None] * (q_goal - self.q))


SIDE_DEG = (40.0, 15.0, 60.0, 20.0)  # shoulder pitch, roll, yaw and elbow of the left arm (mirrored on the right)


def side_pose(q_ready: np.ndarray) -> np.ndarray:
    """Arms out at the sides, hands above the table top and behind its edge: the pose between hanging and ready.
    Checked for the arms hanging in the robot's standing mode at a table 7 cm below the pelvis: on both legs the
    hands stay within 6 cm ahead of the pelvis until they are 4 cm above the table, and 22 cm from the body."""
    q, (p, r, y, e) = q_ready.copy(), np.radians(SIDE_DEG)
    q[0:4], q[7:11] = (p, r, y, e), (p, -r, -y, e)
    return q


def hands_low(kin, q: np.ndarray, table_z: float) -> bool:
    """True when a palm or a fingertip is lower than 4 cm above the table top."""
    return any(min(m.translation[2], (m.translation + m.rotation[:, 0] * 0.16)[2]) < table_z + 0.04 for m in kin.palm_poses(q))


def head_picture(args):
    """(depth, whole colour frame, calibration) from the head camera."""
    from g1_box_flip.robot.camera import make_camera

    if not args.calib:
        raise SystemExit("the head camera needs --calib (scripts/robot_run.py calib): a few mm decide here")
    c = json.load(open(args.calib))
    cam = make_camera(args.camera)
    try:
        for _ in range(10):  # let the exposure settle
            _, depth = cam.read_rgbd()
    finally:
        cam.close()
    full = getattr(cam, "last_full", None)
    if full is None or full.shape[1] * 9 != full.shape[0] * 16:
        raise SystemExit("the cups need the whole 16:9 colour frame of the head camera (--camera realsense)")
    return depth, full, shifted_calib(c, getattr(args, "cam_dy", 0.0))


def shifted_calib(c: dict, cam_dy: float) -> dict:
    """The calibration with every measured y moved by cam_dy [m] (a new dict; `c` is left alone)."""
    T = np.array(c["T_base_cam"], dtype=np.float64)
    T[1, 3] += cam_dy
    return {**c, "T_base_cam": T.tolist()}


def raised(tag: np.ndarray, dz: float) -> np.ndarray:
    """A copy of the (4,4) tag pose, dz [m] higher."""
    out = np.array(tag, dtype=np.float64)
    out[2, 3] += dz
    return out


def look_at_cups(args, table_z: float, full, c, parts, box=None):
    """(tags seen in the cups `parts`, all cups {name: {xy, heading}} where they were seen); writes the picture with
    the outlines for the operator. box: (xy, yaw) of the box, which may hide a part of a cup (default: the marked spot)."""
    import cv2

    from g1_box_flip.perception.tag_pose import box_mask, draw_cups, draw_tags, find_cups, find_tags, full_frame_K, name_cups

    K, T = full_frame_K(c["K"], full.shape[1], full.shape[0]), np.array(c["T_base_cam"])
    a, seen, view = CFG.raw["attach"], {}, full
    cups = {k: dict(v) for k, v in a["cups"].items()}
    xy, yaw = box or (a["box_xy"], 0.0)
    hidden = box_mask(full.shape, K, T, xy, yaw, table_z)
    if not args.marks:
        found = find_cups(full, K, T, a["cup"], table_z, a["find"]["x"], a["find"]["y"], hidden=hidden)
        view = draw_cups(view, K, T, a["cup"], found, table_z)
        try:
            if getattr(args, "single", False):  # one cup on the table: it is the one asked for, whatever its place
                if len(found) != 1 or len(parts) != 1:
                    raise ValueError(f"{len(found)} cup(s) found, --single needs exactly one on the table")
                cups = {parts[0]: {**cups[parts[0]], "xy": [float(v) for v in found[0]]}}
            else:
                for k, xy in name_cups(found, CUPS, by=a["find"].get("by", "left")).items():
                    cups[k]["xy"] = [float(v) for v in xy]
        except ValueError as e:
            cv2.imwrite(args.picture, view[..., ::-1])
            raise SystemExit(f"refused, nothing moved: {e}; see {args.picture}")
        view = draw_cups(view, K, T, a["cup"], [cups[k]["xy"] for k in CUPS if k in cups], table_z, [str(n + 1) for n, k in enumerate(CUPS) if k in cups])
    for k in parts:
        cup = cups[k]
        f = seen[k] = find_tags(full, K, T, {**a["cup"], "heading": cup["heading"]}, cup["xy"], table_z, hidden=hidden)
        view = draw_tags(view, K, T, f)
        if f.cup_xy is not None:
            cup["xy"] = [float(v) for v in f.cup_xy]
        mark = np.linalg.norm(np.subtract(cup["xy"], a["cups"][k]["xy"])) * 1000
        off = f", at ({cup['xy'][0]:.3f}, {cup['xy'][1]:.3f}), {mark:.0f} mm from its mark"
        print(f"cup {CUPS.index(k) + 1}: {f'{len(f.tags)} tag(s), overlap {f.overlap:.2f}' if f.ok else 'NO: ' + f.reason}{off}", flush=True)
    cv2.imwrite(args.picture, view[..., ::-1])
    print(f"outlines drawn in {args.picture}", flush=True)
    return seen, cups


def estimate_box_pose(table_z: float, depth, c):
    """Box centre and yaw from the head depth camera."""
    from g1_box_flip.perception.box_pose import estimate_box

    size = CFG.boxes.sizes[0]
    e = estimate_box(depth, np.array(c["K"]), np.array(c["T_base_cam"]), known_footprint=(size[0], size[1]))
    if not e.ok:
        raise SystemExit(f"no box estimate: {e.reason}")
    print(f"box at ({e.center[0]:.3f}, {e.center[1]:.3f}), {math.degrees(e.yaw):.1f} deg, table {e.table_z * 100:+.1f} cm", flush=True)
    if abs(e.table_z - table_z) > 0.015:
        raise SystemExit(f"the camera sees the table at {e.table_z * 100:+.1f} cm, --table_z says {table_z * 100:+.1f}: "
                         "measure again before moving")
    return e.center[:2], e.yaw


def make_robot(args, kin):
    from g1_box_flip.robot.g1 import G1Arms

    return G1Arms(args.iface, mode=args.mode, dex1_side=CFG.robot.hand_side)


def run(args, kin, table_z):
    part = CUPS[args.tag - 1]
    fit, cups = None, CFG.raw["attach"]["cups"]
    xy, yaw = None, 0.0  # the marked spot (attach.box_xy)
    if args.box:
        xy, yaw = args.box[:2], math.radians(args.box[2])
    if args.cmd == "run" or args.calib:
        depth, full, c = head_picture(args)
        if args.estimate:  # first the box: it may hide a part of a cup
            xy, yaw = estimate_box_pose(table_z, depth, c)
        seen, cups = look_at_cups(args, table_z, full, c, [part], None if xy is None else (xy, yaw))
        fit = seen[part]
        if not fit.ok:
            raise SystemExit(f"refused, nothing moved: {fit.reason}")
    elif args.estimate:
        raise SystemExit("--estimate needs --calib")
    plan, why = None, []
    for i, tag in enumerate(fit.tags if fit else [None]):  # the tag that stands out most first
        try:
            plan = plan_attach(part, kin, table_z, xy, yaw, tack=False if args.no_left_tack else None, cups=cups, tag_pose=None if tag is None else raised(tag, getattr(args, "dz", 0.0)),
                               others=[t for j, t in enumerate(fit.tags) if j != i] if fit else ())
            break
        except AttachError as e:
            why.append(str(e))
    if plan is None:
        raise SystemExit("refused, nothing moved: " + "; ".join(why))
    print(plan.report(), flush=True)
    c = turning_clearance(kin, table_z, cups)
    print(f"cups vs the right hand while turning the box: {c * 100:.1f} cm" + ("  WARNING: in the way of the label check" if c < 0.01 else ""))
    names = [s.name for s in plan.segments]
    first, last = PARTS[args.only] if args.only else (names[0], names[-1])
    if last not in names:  # no left hand
        last = "raise"
    i, j = names.index(first), names.index(last)
    to_start = None
    if i:
        try:
            to_start = plan.goto(first, float(CFG.attach.open_mm.pick) if args.only == "place" else 0.0)
        except AttachError as e:
            raise SystemExit(f"refused, nothing moved: {e}")
    if args.cmd == "plan" or args.dry_run:
        print("dry run OK", flush=True)
        return
    print(f"tag from cup {args.tag}: check in {args.picture} that the outlines lie on the tags, that the cups are "
          "numbered 1, 2, 3 from left to right, that the dots of the tag face the box, and that the box stands where the plan has it; move nothing from now on")
    if input(f"move at {args.speed:.2f} x speed? [y/N] ").strip().lower() != "y":
        return
    robot = make_robot(args, kin)
    r = Runner(robot, kin, args.speed, args.step)
    q_rest = None
    robot.start()
    try:
        r.q = robot.shaper.q_cmd.copy()
        q_rest = r.q.copy() if hands_low(kin, r.q, table_z) else None
        if q_rest is not None:  # arms hanging at a table: straight to the ready pose the fingers pass under its edge
            print("  the hands are below the table top: raising them at the sides first (keep 60 cm clear on both sides)", flush=True)
            r.home(side_pose(plan.q_ready), 4.0)
        r.home(plan.q_ready, 4.0)
        if to_start:
            r.segment(to_start)
        if args.only == "place":
            r.open_mm = float(CFG.attach.open_mm.pick)
            r.wait(0.5)
            input("  hold the tag between the fingers as in the docs, then Enter: the gripper closes ")
            r.open_mm = 0.0
            r.wait(0.6)
        for seg in plan.segments[i:j + 1]:
            r.segment(seg)
        if args.only == "pick":
            input("  take hold of the tag, then Enter: the gripper opens ")
            r.open_mm = float(CFG.attach.open_mm.pick)
            r.wait(0.5)
        if args.only:
            r.raise_and_home(plan.q_ready)
    except KeyboardInterrupt:
        print("interrupted: hands up, back to the ready pose", flush=True)
        r.raise_and_home(plan.q_ready)
    finally:
        try:
            if q_rest is not None:  # back the way the hands came, so that the release does not move them
                print("  back to the hanging pose by the sides", flush=True)
                r.home(side_pose(plan.q_ready), 3.0)
                r.home(q_rest, 4.0)
        finally:
            robot.stop()


def gripper(args, kin):
    """Open or close the gripper; the arms hold where they are."""
    robot = make_robot(args, kin)
    robot.wait_state()
    r = Runner(robot, kin, 1.0, False)
    r.open_mm = args.open_mm
    for _ in range(6):
        r.wait(0.5)
        print(f"  commanded {args.open_mm:.0f} mm: {r.grip_state()}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iface", default="eth0", help="network interface connected to the robot")
    ap.add_argument("--mode", default="debug", choices=["debug", "motion"])
    ap.add_argument("--table_z", type=float, default=None, help="table top vs pelvis [m] (default: configs/sim.yaml)")
    ap.add_argument("--camera", default="realsense")
    ap.add_argument("--calib", default=None, help="json of scripts/robot_run.py calib")
    ap.add_argument("--picture", default="/tmp/attach_tag.png", help="where to write the camera picture with the found tags")
    # measured on the venue robot 12/19 (docs/yolo_tag.md), the same defaults as scripts/yolo_tag/pinch_tag.py
    ap.add_argument("--cam_dy", type=float, default=0.035, help="added to every y the head camera measures [m]: it saw things 3.5 cm more to the right than the right arm reached them")
    ap.add_argument("--dz", type=float, default=0.005, help="raise the grasp by this much [m]: the arm hangs lower than commanded")
    ap.add_argument("--marks", action="store_true", help="the cups stand on their marks (attach.cups): do not search for them")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("plan", "plan and check only"), ("run", "plan, check, then move the robot")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--tag", required=True, type=int, choices=range(1, len(CUPS) + 1), help="which cup, counted from the left")
        p.add_argument("--box", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"), help="default: the marked spot (attach.box_xy)")
        p.add_argument("--estimate", action="store_true", help="box pose from the head depth camera (needs --calib)")
        p.add_argument("--single", action="store_true", help="only one cup stands on the table: take the tag from it (the other cups are not planned around)")
        p.add_argument("--no_left_tack", action="store_true", help="do not hold the tag with the left hand")
        p.add_argument("--dry_run", action="store_true", help="no robot")
        p.add_argument("--speed", type=float, default=0.33, help="fraction of the planned speed, 0.05 .. 1")
        p.add_argument("--step", action="store_true", help="ask before every segment")
        p.add_argument("--only", choices=list(PARTS), help="run one part")
    g = sub.add_parser("gripper", help="move the gripper only")
    g.add_argument("--open_mm", type=float, required=True)
    sub.add_parser("look", help="only find the tags in all cups with the head camera; nothing moves")
    args = ap.parse_args()
    kin = G1ArmKinematics()
    if args.cmd == "gripper":
        gripper(args, kin)
        return
    if args.cmd == "look":
        tz = default_table_z() if args.table_z is None else args.table_z
        _, full, c = head_picture(args)
        look_at_cups(args, tz, full, c, CUPS)
        return
    if not 0.05 <= args.speed <= 1.0:
        raise SystemExit("--speed must be between 0.05 and 1")
    run(args, kin, default_table_z() if args.table_z is None else args.table_z)


if __name__ == "__main__":
    main()
