"""Hand the box over on the real G1 (docs/turn_release.md): both hands pinch it, lift it, the waist turns 90 deg to the
left or right, and the hands let go above the larger box standing there. The feet stay where they are. The whole
motion is planned and checked before anything moves. Needs no torch.

Examples
  python scripts/turn_release.py plan --side left                                          # no robot, no camera
  python scripts/turn_release.py --iface eth0 run --side left --empty --angle 30 --no_cups # no box: first trial of the waist
  python scripts/turn_release.py --iface eth0 run --side left --step                       # 1/3 speed, asks before each segment
  python scripts/turn_release.py --iface eth0 --calib calib.json run --side right --estimate --speed 1.0
The larger box is not looked for: its middle must stand 0.33 m to the left or right of the pelvis, its rim at most as
high as the table. Ctrl-C without the box: hands up, waist to the front, ready pose. Ctrl-C with the box: the robot
stops and KEEPS HOLDING it until someone supports the box and presses Enter.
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
sys.path.insert(0, os.path.dirname(__file__))
from attach_tag import retime  # noqa: E402
from g1_box_flip.attach_tag import UP  # noqa: E402
from g1_box_flip.kinematics import G1ArmKinematics  # noqa: E402
from g1_box_flip.sim_config import CFG  # noqa: E402
from g1_box_flip.turn_release import FPS, AttachError, default_table_z, plan_turned  # noqa: E402

SIZE_TOL = 0.015  # the camera's box may differ this much from the real size [m]
WAIST_START = math.radians(3.0)  # the waist must face the front this well before the start


def wait_enter(text: str):
    """Only Enter goes on: neither Ctrl-C nor a closed terminal may let the box drop."""
    while True:
        try:
            input(text)
            return
        except KeyboardInterrupt:
            print("\nstill holding", flush=True)
        except EOFError:
            time.sleep(1.0)


class Runner:
    def __init__(self, robot, kin, speed: float, step: bool, empty: bool = False):
        self.robot, self.kin, self.speed, self.step, self.empty = robot, kin, speed, step, empty
        self.q, self.holding, self.raised = None, False, False

    def send(self, x: np.ndarray):
        self.robot.set_arm_target(x[:14])
        self.robot.set_waist_target(x[14])
        self.robot.set_gripper(0.0)  # closed; repeated, because one lost message must not matter
        self.q = x

    def wait(self, seconds: float):
        for _ in range(int(math.ceil(seconds * FPS))):
            self.robot.set_gripper(0.0)
            time.sleep(1.0 / FPS)

    def follow(self, q: np.ndarray):
        t = time.perf_counter()
        for x in retime(self.q, q, self.speed):
            self.send(x)
            t += 1.0 / FPS
            time.sleep(max(0.0, t - time.perf_counter()))

    def segment(self, seg):
        if self.step and input(f"  {seg.name} ({seg.seconds / self.speed:.1f} s)? [Enter / q] ").strip().lower() == "q":
            raise KeyboardInterrupt
        self.holding = seg.holding and not self.empty
        self.follow(seg.q)
        self.wait(seg.hold)
        if seg.name == "open":
            self.holding = False
        print(f"  {seg.name}: done", flush=True)

    def smooth(self, q_goal: np.ndarray, seconds: float):
        n = int(seconds * FPS)
        s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)
        self.follow(self.q + s[:, None] * (q_goal - self.q))

    def hands(self, shift: np.ndarray, seconds: float):
        """Move the left / right hand by shift[0] / shift[1] (torso frame) from where they are."""
        M, q, out = self.kin.palm_poses(self.q[:14]), self.q.copy(), []
        n = int(seconds * FPS)
        for k in range(1, n + 1):
            P = np.array([m.translation + d * k / n for m, d in zip(M, shift)])
            q[:14], _ = self.kin.solve(P, np.array([m.rotation for m in M]), q[:14], iters=30, max_dq=float(CFG.robot.max_joint_speed) / FPS)
            out.append(q.copy())
        self.follow(np.array(out))

    def recover(self, q_ready: np.ndarray):
        """From anywhere on the way back to the ready pose, waist to the front. Ctrl-C stops this too, until Enter."""
        stopped = False
        while True:
            try:
                if self.holding:
                    wait_enter("STOPPED, still holding the box. Support it with your hands, then Enter: the hands open ")
                    side = np.array([0.0, CFG.release.gap + CFG.release.squeeze, 0.0])
                    self.hands(np.array([side, -side]), 1.0)
                    self.holding = False
                elif stopped:
                    wait_enter("STOPPED. Enter: hands up, then the waist turns back to the front ")
                if not self.raised:
                    self.hands(np.array([UP, UP]) * 0.08, 1.0)
                    self.raised = True
                if abs(self.q[14]) > 1e-3:
                    self.smooth(np.r_[self.q[:14], 0.0], CFG.release.turn_seconds)
                self.smooth(q_ready, 2.5)
                return
            except KeyboardInterrupt:
                stopped = True


from g1_box_flip.robot.rise import SIDE_DEG  # noqa: E402  the forward side pose of PR #67 (the old one swung the arms back, the robot leaned back)


def side_pose(q_ready: np.ndarray) -> np.ndarray:
    """Arms out at the sides, hands above the table top and behind its edge: the pose between hanging and ready.
    Straight from hanging to the ready pose the fingertips pass under the table's edge (seen offline 12/19, table
    7 cm below the pelvis); this way they stay within 6 cm ahead of the pelvis until they are above the table."""
    q, (p, r, y, e) = q_ready.copy(), np.radians(SIDE_DEG)
    q[0:4], q[7:11] = (p, r, y, e), (p, -r, -y, e)
    return q


def hands_low(kin, q: np.ndarray, table_z: float) -> bool:
    """True when a palm or a fingertip is lower than 4 cm above the table top."""
    return any(min(m.translation[2], (m.translation + m.rotation[:, 0] * 0.16)[2]) < table_z + 0.04 for m in kin.palm_poses(q[:14]))


def box_from_camera(args, table_z: float):
    """Box centre and yaw from the head depth camera."""
    from g1_box_flip.perception.box_pose import estimate_box
    from g1_box_flip.robot.camera import make_camera

    if not args.calib:
        raise SystemExit("--estimate needs --calib (scripts/robot_run.py calib)")
    with open(args.calib) as f:
        c = json.load(f)
    cam = make_camera(args.camera)
    try:
        for _ in range(10):  # let the exposure settle
            _, depth = cam.read_rgbd()
    finally:
        cam.close()
    T = np.array(c["T_base_cam"], float)
    T[2, 3] += table_z - float(c.get("table_z", table_z))  # calibrated with another table height
    size = CFG.boxes.sizes[0]
    e = estimate_box(depth, np.array(c["K"], float), T, known_footprint=(size[0], size[1]))
    if not e.ok:
        raise SystemExit(f"refused, nothing moved: no box estimate: {e.reason}")
    print(f"box at ({e.center[0]:.3f}, {e.center[1]:.3f}), {math.degrees(e.yaw):.1f} deg, table {e.table_z * 100:+.1f} cm", flush=True)
    if np.abs(e.size - size).max() > SIZE_TOL:  # something else, or the box together with a thing next to it
        raise SystemExit(f"refused, nothing moved: what the camera sees measures {np.round(e.size * 100, 1).tolist()} cm, not the box; "
                         "clear the space around it")
    if abs(e.table_z - table_z) > 0.015:
        raise SystemExit(f"refused, nothing moved: the camera sees the table at {e.table_z * 100:+.1f} cm, --table_z says {table_z * 100:+.1f}")
    return e.center[:2], (float(e.yaw) + math.pi / 4) % (math.pi / 2) - math.pi / 4  # a cube: the nearest of its four ways


def make_robot(args):
    from g1_box_flip.robot.g1 import G1Arms

    return G1Arms(args.iface, mode="motion", dex1_side=CFG.robot.hand_side, waist=True)


def run(args, kin, table_z: float):
    if args.angle != CFG.release.angle and not args.empty and args.cmd == "run":
        raise SystemExit("refused: other angles than 90 deg only with --empty, the box would miss the larger box")
    xy, yaw = None, 0.0  # the marked spot (release.box_xy)
    if args.box:
        xy, yaw = args.box[:2], math.radians(args.box[2])
    if args.estimate:
        xy, yaw = box_from_camera(args, table_z)
    try:
        plan, line, skew = plan_turned(args.side, kin, table_z, xy, yaw, {} if args.no_cups else None, args.angle)
    except AttachError as e:
        raise SystemExit(f"refused, nothing moved: {e}")
    print(plan.report(), flush=True)
    print(f"box {math.degrees(yaw):+.0f} deg off square: the two hands pinch along a line turned {line:+.0f} deg, {abs(skew):.0f} deg askew to the faces", flush=True)
    if args.cmd == "plan":
        return
    x, y, _ = plan.landing
    if args.empty:
        print("trial without a box: take the box off the table")
    else:
        print(f"check: the middle of the larger box stands at x {x * 100:+.0f} cm, y {y * 100:+.0f} cm from the middle of the pelvis, its rim is "
              "not higher than the table, and the box stands where the plan has it")
    print("check: nobody and nothing (chairs, cables, gantry straps) within 0.6 m on that side; a hand on the emergency stop")
    if input(f"move at {args.speed:.2f} x speed? [y/N] ").strip().lower() != "y":
        return
    robot = make_robot(args)
    robot.wait_state()
    waist = robot.motor_q()[12:15]
    if np.abs(waist).max() > WAIST_START:
        raise SystemExit(f"refused, nothing moved: the waist stands at {np.degrees(waist).round(1).tolist()} deg (yaw, roll, pitch), not at 0")
    r = Runner(robot, kin, args.speed, args.step, args.empty)
    robot.start()
    try:
        r.q = np.r_[robot.shaper.q_cmd, robot.waist_shaper.q_cmd]
        q_rest = r.q.copy() if hands_low(kin, r.q, table_z) else None
        try:
            if q_rest is not None:  # arms hanging at the table: out at the sides first
                r.smooth(side_pose(plan.q_ready), 4.0)
            r.smooth(plan.q_ready, 4.0)
            for seg in plan.segments:
                r.segment(seg)
        except (KeyboardInterrupt, Exception) as e:  # whatever it was: stopping here would let go of the box and the waist
            print(f"interrupted: {type(e).__name__} {e}", flush=True)
            r.recover(plan.q_ready)
        if q_rest is not None and not r.holding and abs(r.q[14]) < 1e-3:
            # back the way the hands came: letting go at the ready pose would drop them onto the table
            r.smooth(side_pose(plan.q_ready), 3.0)
            r.smooth(q_rest, 4.0)
        r.wait(0.3)
        turned = math.degrees(robot.motor_q()[12])
        if abs(turned) > 5:  # handing over now would let the built-in controller pull it back
            print(f"WARNING: the waist is still at {turned:.0f} deg", flush=True)
    finally:
        robot.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iface", default="eth0", help="network interface connected to the robot")
    ap.add_argument("--table_z", type=float, default=None, help="table top vs pelvis [m] (default: configs/sim.yaml)")
    ap.add_argument("--camera", default="realsense")
    ap.add_argument("--calib", default=None, help="json of scripts/robot_run.py calib")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("plan", "plan and check only"), ("run", "plan, check, then move the robot (motion mode)")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--side", required=True, choices=["left", "right"], help="where the larger box stands, seen from the robot")
        where = p.add_mutually_exclusive_group()
        where.add_argument("--box", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"), help="default: the marked spot (release.box_xy)")
        where.add_argument("--estimate", action="store_true", help="box pose from the head depth camera (needs --calib)")
        p.add_argument("--no_cups", action="store_true", help="no paper cups stand on the table")
        p.add_argument("--angle", type=float, default=CFG.release.angle, help="smaller turns, only with --empty [deg]")
        p.add_argument("--empty", action="store_true", help="trial without a box")
        p.add_argument("--speed", type=float, default=0.33, help="fraction of the planned speed, 0.05 .. 1")
        p.add_argument("--step", action="store_true", help="ask before every segment")
    args = ap.parse_args()
    if not 0.05 <= args.speed <= 1.0:
        raise SystemExit("--speed must be between 0.05 and 1")
    run(args, G1ArmKinematics(), default_table_z() if args.table_z is None else args.table_z)


if __name__ == "__main__":
    main()
