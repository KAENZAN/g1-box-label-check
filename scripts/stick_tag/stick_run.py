"""Play one sticky-stick plan on the real G1: take the stick, stamp the tag, lay it on the box, hold it with the left hand, lift the
stick off, put the stick back. The plan is a file of the library (scripts/stick_tag/lib, chosen by stick_pick.py) or one of stick_plan.py.

    python scripts/stick_tag/stick_run.py --iface end0 --plan outputs/stick_tag/pick_1.npz --step

Arms only, through rt/arm_sdk (--mode motion: the robot's own controller keeps the legs). Asks before moving; --step asks before every
segment; Ctrl-C stops where it is, waits for the stick to be taken out of the gripper, then goes back to the ready pose.
Two people, the emergency stop in hand. Nothing here is planned on line: the stick, the box and the table must stand where the plan has
them (scripts/stick_tag/stick_guide.py shows that on the camera picture).
"""
import argparse, os, sys, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src")); sys.path.insert(0, os.path.join(REPO, "scripts"))
import attach_tag as at  # noqa: E402  (Runner, the side pose, the robot)
from g1_box_flip.attach_tag import FPS, ready_q  # noqa: E402
from g1_box_flip.kinematics import G1ArmKinematics  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--plan", required=True); ap.add_argument("--iface", default="end0"); ap.add_argument("--mode", default="motion", choices=["motion"])
ap.add_argument("--table_z", type=float, default=None, help="default: the height the plan was made for"); ap.add_argument("--speed", type=float, default=0.5); ap.add_argument("--step", action="store_true")
ap.add_argument("--until", default=None, help="stop after this segment (e.g. lift_stick: only take the stick and hold it)")
ap.add_argument("--hold_mm", type=float, default=None, help="finger opening on the stick instead of the plan's 18 mm (the stick is 24 mm)")
ap.add_argument("--dry", action="store_true", help="print the segments, move nothing")
args = ap.parse_args()
if not 0.05 <= args.speed <= 1.0: sys.exit("--speed 0.05 .. 1.0")
Z = np.load(args.plan, allow_pickle=False); q, mm, seg, names = Z["q"].astype(float), Z["mm"].astype(float), Z["seg"], [str(n) for n in Z["names"]]
if "ok" in Z.files and not bool(Z["ok"]): sys.exit("this plan was refused by the planner")
if args.table_z is None: args.table_z = float(Z["table_z"]) if "table_z" in Z.files else -0.0727
print(f"plan made for a table {args.table_z * 100:+.1f} cm from the pelvis" + (f", box top {float(Z['box_top']) * 100:+.1f} cm" if "box_top" in Z.files else ""))
kin = G1ArmKinematics(); q_ready = ready_q(kin, args.table_z)
if np.abs(q[0] - q_ready).max() > 0.05: sys.exit("the plan does not start at the ready pose of this table height: was it made for another --table_z?")
if (q < kin.q_lo - 1e-3).any() or (q > kin.q_hi + 1e-3).any(): sys.exit("the plan leaves the joint limits")
if np.degrees(np.abs(np.diff(q, axis=0)).max()) * FPS > 160: sys.exit("the plan has a joint jump")
segs = []
for i, n in enumerate(names):
    s = q[seg == i]; m = float(mm[seg == i][0])
    if args.hold_mm is not None and 5 < m < 40: m = args.hold_mm
    segs.append(types.SimpleNamespace(name=n, q=s, open_mm=m, settle=0.0, hold=0.3, seconds=len(s) / FPS))
    if n == args.until: break
print(f"{os.path.basename(args.plan)}: {len(segs)} segments, {sum(s.seconds for s in segs) / args.speed:.0f} s at {args.speed:.2f} x speed")
for s in segs: print(f"   {s.name:10s} {s.seconds / args.speed:5.1f} s   fingers {s.open_mm:.0f} mm")
if args.dry: sys.exit(0)
print("check: the box and the tag where the picture of stick_pick.py has them (and, with a stick plan, the stick on its supports where stick_guide.py draws it),\n"
      "nothing else within the arms' reach, the emergency stop in a second person's hand")
if input(f"move at {args.speed:.2f} x speed? [y/N] ").strip().lower() != "y": sys.exit(0)
robot = at.make_robot(types.SimpleNamespace(iface=args.iface, mode=args.mode), kin); r = at.Runner(robot, kin, args.speed, args.step); q_rest = None; holding = False
robot.start()
try:
    r.q = robot.shaper.q_cmd.copy(); r.open_mm = segs[0].open_mm
    q_rest = r.q.copy() if at.hands_low(kin, r.q, args.table_z) else None
    if q_rest is not None:
        print("  the hands are below the table top: raising them at the sides first (keep 60 cm clear on both sides)", flush=True); r.home(at.side_pose(q_ready), 4.0)
    r.home(q_ready, 4.0)
    for s in segs:
        r.segment(s); holding = {"grip": True, "release": False}.get(s.name, holding)
    if holding:
        input("  the stick is still in the gripper: take hold of it, then Enter: the gripper opens "); r.open_mm = 50.0; r.wait(0.8); holding = False
    r.home(q_ready, 3.0)
except KeyboardInterrupt:
    print("\ninterrupted: the arms stay where they are", flush=True)
    try:
        if holding: input("  take hold of the stick, then Enter: the gripper opens "); r.open_mm = 50.0; r.wait(0.8)
        if input("  back to the ready pose from here, straight, joint by joint? Look whether the way is free. [y/N] ").strip().lower() == "y": r.home(q_ready, 5.0)
    except KeyboardInterrupt:
        pass
finally:
    try:
        if q_rest is not None and np.abs(r.q - q_ready).max() < 0.02:
            print("  back to the hanging pose by the sides", flush=True); r.home(at.side_pose(q_ready), 3.0); r.home(q_rest, 4.0)
    finally:
        robot.stop()
