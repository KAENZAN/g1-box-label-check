"""Take the shipping tag that lies loose on an upturned paper cup, lay it on the middle of the box top and press it on.
docs/tag_layout.md. The YOLO measurement (tag_measure.py) says where the tag and the box are; the whole motion is planned
and checked for reach and collisions before anything moves; after a lift of 15 mm it waits until the tag is seen to hang
in the gripper.

  python scripts/yolo_tag/attach.py                     # measure and plan, nothing moves
  python scripts/yolo_tag/attach.py --no_measure        # plan from the last tags.json
  python scripts/yolo_tag/attach.py --run               # 1/3 speed; asks before every segment
Settings (G1_CAMERA, G1_CALIB, YOLO_ENGINE, YOLO_TAG_OUT, G1_TABLE_Z): docs/yolo_tag.md.
Ctrl-C or q: the hands go up 8 cm and the arms return to the ready pose (that way back is not checked for collisions)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from types import SimpleNamespace

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(REPO, "scripts"), os.path.join(REPO, "src")]
import attach_tag as at  # noqa: E402  (scripts/attach_tag.py)
from g1_box_flip.attach_tag import AttachError  # noqa: E402
from g1_box_flip.kinematics import G1ArmKinematics  # noqa: E402
from g1_box_flip.tag_layout import layout_from_measurement, placing_hint, plan_layout  # noqa: E402

OUT = os.environ.get("YOLO_TAG_OUT", os.path.join(REPO, "outputs", "yolo_tag"))


def back_out(r, plan):
    """The way the hand came, gripper open: the tag, if it is there, stays on the cup."""
    r.follow(plan["test_lift"].q[::-1])
    r.open_mm = plan["insert"].open_mm
    r.wait(0.8)
    r.follow(plan["insert"].q[::-1])
    r.follow(plan["approach"].q[::-1])
    r.home(plan.q_ready)


def execute(r, plan, ask=input) -> bool:
    """Run the plan from the ready pose. False: the tag was not confirmed in the gripper and the hand went back without it."""
    for s in plan.segments:
        r.segment(s)
        if s.name == "test_lift":
            if r.robot.gripper_state() is None:
                print("  no fresh state from the gripper: going back", flush=True)
                back_out(r, plan)
                return False
            # A sheet of card and an empty gripper differ by a fraction of a millimetre: until that is measured on the
            # robot, a person decides.
            if ask(f"  {r.grip_state()}. Does the tag hang in the gripper, free of the cup? [y/N] ").strip().lower() != "y":
                print("  not confirmed: putting it down and going back", flush=True)
                back_out(r, plan)
                return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="move the robot (asks first)")
    ap.add_argument("--no_measure", action="store_true", help="use the last tags.json")
    ap.add_argument("--tag", type=int, default=None, help="1 = the leftmost complete tag (default: the one with the most air under its end)")
    ap.add_argument("--speed", type=float, default=0.33, help="fraction of the planned speed, 0.05 .. 1")
    ap.add_argument("--iface", default="end0")
    ap.add_argument("--no_left_tack", action="store_true", help="do not hold the tag down with the left hand")
    ap.add_argument("--open_mm", type=float, default=None, help="opening for the pick (default: attach.flat.open_mm)")
    ap.add_argument("--close_rad", type=float, default=0.05, help="motor angle when closed on the tag [rad]; 0.05 is the organizers' lower limit")
    ap.add_argument("--cam_dy", type=float, default=0.035, help="added to every y the camera measures [m] (docs/yolo_tag.md)")
    ap.add_argument("--dz", type=float, default=0.005, help="added to the height of the tag [m]: the arm hangs lower than commanded")
    args = ap.parse_args()
    if not 0.05 <= args.speed <= 1.0 or not 0.0 <= args.close_rad <= 0.5 or (args.open_mm is not None and not 0 < args.open_mm * at.RAD_PER_MM <= 5.2):
        raise SystemExit("--speed must be in 0.05 .. 1, --close_rad in 0 .. 0.5, and --open_mm at most 85")
    if not args.no_measure:
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tag_measure.py")], check=True)
    with open(os.path.join(OUT, "tags.json")) as f:
        m = json.load(f)
    kin, lay = G1ArmKinematics(), None
    try:
        lay = layout_from_measurement(m, args.tag, args.cam_dy, args.dz)
        print(f"tag: near edge ({lay.edge[0] * 100:.1f}, {lay.edge[1] * 100:+.1f}) cm, {lay.edge[2] * 100:.1f} cm above the table, turned {lay.heading:.0f} deg; "
              f"box ({lay.box_xy[0] * 100:.1f}, {lay.box_xy[1] * 100:+.1f}) cm, {lay.box_yaw:+.0f} deg", flush=True)
        plan = plan_layout(lay, kin, m["table_z"], tack=False if args.no_left_tack else None, **({} if args.open_mm is None else {"open_mm": args.open_mm}))
    except AttachError as e:
        raise SystemExit(f"refused, nothing moved: {e}" + (f"\nto get closer to the recommended layout: {h}" if lay and (h := placing_hint(lay)) else ""))
    for s in plan.segments:
        if s.open_mm <= 0:
            s.open_mm = args.close_rad / at.RAD_PER_MM
    print(plan.report(), flush=True)
    if not args.run:
        print("plan only: nothing moved")
        return
    print("Check: nobody within 60 cm of the robot's sides, e-stop in hand, nothing moved on the table since the picture.")
    if input(f"move at {args.speed:.2f} x speed? [y/N] ").strip().lower() != "y":
        return
    robot = at.make_robot(SimpleNamespace(iface=args.iface, mode="motion"), kin)
    r, q_rest = at.Runner(robot, kin, args.speed, True), None
    robot.start()
    try:
        r.q = robot.shaper.q_cmd.copy()
        q_rest = r.q.copy() if at.hands_low(kin, r.q, m["table_z"]) else None
        if q_rest is not None:
            print("  raising the hands at the sides first", flush=True)
            r.home(at.side_pose(plan.q_ready), 4.0)
        r.home(plan.q_ready, 4.0)
        print("done" if execute(r, plan) else "stopped: no tag was carried", flush=True)
    except KeyboardInterrupt:
        print("interrupted: hands up, back to the ready pose; the gripper keeps its state", flush=True)
        r.raise_and_home(plan.q_ready)
    finally:
        try:
            if q_rest is not None:
                print("  back to the hanging pose by the sides", flush=True)
                r.home(at.side_pose(plan.q_ready), 3.0)
                r.home(q_rest, 4.0)
        finally:
            robot.stop()


if __name__ == "__main__":
    main()
