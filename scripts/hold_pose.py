"""Move both arms of the G1 to a fixed joint pose and hold it until Ctrl-C.

The default pose is the team's "default arm pose" (hands beside the body, level, pointing forward;
wrists 8 cm ahead of the pelvis, 24 cm to each side, 9 cm above it). Only the 14 arm joints are
commanded with a target; the gripper is not commanded.

  # look only: print the current arm angles next to the target, send nothing
  python scripts/hold_pose.py --iface end0 --mode motion --show

  # robot standing with Unitree's own controller (Regular Mode): arms only, through rt/arm_sdk
  python scripts/hold_pose.py --iface end0 --mode motion

  # robot hanging on the gantry in Debug Mode (L2+R2): rt/lowcmd, every other joint holds its angle
  python scripts/hold_pose.py --iface end0 --mode debug

Safety: the move starts from the measured arm angles and takes --seconds (cosine profile, joint speed
also capped by configs/sim.yaml). Ctrl-C moves the arms back to where they were, then stops. In motion
mode the arms are then handed back to the built-in controller; in debug mode the motors go limp when
the program ends, so the gantry must hold the robot. Never use --mode debug on a robot standing in
Regular Mode: it collapses.
"""
import argparse
import sys
import time

import numpy as np

from g1_box_flip.kinematics import ARM_JOINTS, G1ArmKinematics

# rad, in ARM_JOINTS order: left shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw, then right (motors 15..28)
POSES = {
    "default": [0.5609, 0.2579, 0.1491, -0.2360, -0.3505, -0.2659, -0.2413,
                0.5609, -0.2579, -0.1492, -0.2359, 0.3506, -0.2659, 0.2414],
}
MAX_START_SPEED = 0.6  # rad/s: the slowest allowed ramp is chosen so that no joint moves faster than this


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iface", required=True, help="network interface connected to the robot")
    ap.add_argument("--mode", required=True, choices=["debug", "motion"])
    ap.add_argument("--pose", default="default", choices=list(POSES))
    ap.add_argument("--q", type=float, nargs=14, default=None, help="14 arm joint angles [rad] instead of --pose")
    ap.add_argument("--seconds", type=float, default=4.0, help="time of the move to the pose")
    ap.add_argument("--show", action="store_true", help="print current and target angles, send nothing")
    ap.add_argument("--no_gravity_ff", action="store_true")
    ap.add_argument("--yes", action="store_true", help="do not ask before moving")
    args = ap.parse_args()

    kin = G1ArmKinematics(limit_margin=0.02)
    q_goal = np.array(args.q if args.q else POSES[args.pose], dtype=np.float64)
    bad = [ARM_JOINTS[i] for i in range(14) if not kin.q_lo[i] <= q_goal[i] <= kin.q_hi[i]]
    if bad:
        sys.exit(f"NG: target outside the joint limits: {bad}")

    from g1_box_flip.robot.g1 import G1Arms

    robot = G1Arms(args.iface, mode=args.mode, gravity_ff=not args.no_gravity_ff)  # no gripper, no Dex3
    robot.wait_state()
    q_now = robot.arm_q()
    print(f"{'joint':28s} {'now':>8s} {'target':>8s} {'move':>8s}  [deg]")
    for name, a, b in zip(ARM_JOINTS, q_now, q_goal):
        print(f"{name:28s} {np.degrees(a):8.1f} {np.degrees(b):8.1f} {np.degrees(b - a):+8.1f}")
    biggest = float(np.abs(q_goal - q_now).max())
    seconds = max(args.seconds, 1.57 * biggest / MAX_START_SPEED)  # cosine profile: peak speed = pi/2 * mean
    print(f"largest move {np.degrees(biggest):.1f} deg, over {seconds:.1f} s, mode {args.mode}")
    if args.show:
        return
    if args.mode == "debug":
        print("debug mode: the robot must hang on the gantry in Debug Mode (L2+R2). It goes limp when this program ends.")
    if not args.yes and input("move the arms to this pose? [y/N] ").strip().lower() != "y":
        return

    robot.start()
    try:
        robot.move_to(q_goal, seconds)
        err = np.degrees(np.abs(robot.arm_q() - q_goal).max())
        print(f"holding the pose (largest error {err:.1f} deg). Ctrl-C: back to the start pose and stop.", flush=True)
        while True:
            time.sleep(0.5)
            if robot.state_age() > 0.5:
                print("WARNING: no joint state from the robot for 0.5 s", flush=True)
    except KeyboardInterrupt:
        print("interrupted: moving back", flush=True)
    finally:
        robot.move_to(q_now, seconds)
        robot.stop()
        print("stopped", flush=True)


if __name__ == "__main__":
    main()
