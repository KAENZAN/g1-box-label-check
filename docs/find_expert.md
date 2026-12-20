# Finding the scripted expert (help wanted)

We need a scripted motion that lets the G1 show all four side faces of the box to its head camera,
reliably and without the arms touching its own body. It is the teacher for the VLA data and the fallback
for the demo. This page is how to search for it in simulation. Conditions and history: [status.md](status.md).

## Goal

| | Target | Now (12/19, 96 boxes, default setting) |
|---|---|---|
| Boxes with the motion right | **>= 90%** | 84% over table heights -9..-3 cm vs the pelvis; **94% (63/67) where the table is no more than 6 cm below the pelvis**, 62% (18/29) at about -8 cm |
| Arms vs own body | never inside, **>= 2 cm** | >= +4 cm in successful episodes; **inside the body (up to 4 cm) in 2 of 16 episodes where the expert chased a box that had been pushed away** |
| Time per box (four faces) | as short as possible | 21.6 s |

The measured robot (pelvis 0.768 m, table 4.8 cm below it) is inside the range that works. What is still
wanted: the same reliability with margin (down to -8 cm), fewer boxes knocked away, and less time.

"Motion right" for one box = each of the four side faces was shown square to the robot (within 15 deg) at
its read, the box never fell, and it stayed within 6 cm of where it was. No OCR is involved.

## Fixed conditions (do not tune these)

Right arm Dex1-1 gripper (closed), left arm rubber hand; table 72 cm, 60 x 118 cm; box 12.5 cm cube, empty,
about 60 g; robot standing, pelvis 0.768 m (measured: hip pitch axis 66.5 cm above the floor + 10.27 cm;
randomized +-3 cm per box via `randomization.table_dz`); table edge 22 cm ahead of the pelvis (from a head-camera
photo; 12 cm closer to 3 cm farther per box via
`randomization.table_dx_closer / table_dx_farther`). All in `configs/sim.yaml`. The robot must turn the box itself: no turntable, no jig.

## Setup

[setup.md](setup.md), section 1 only (Isaac Sim + Isaac Lab, `.venv-isaac`), plus `uv pip install coal trimesh`.
No training or OCR environment is needed. One 16-box run needs about 14 GB of GPU memory and 7 minutes. Six seeds in parallel need about 82 GB. The sweep defaults to three at a time. On a smaller GPU set `MAX_PARALLEL=1`.

## One command

For optional clearance stops, smooth recentering and all-seed checks, see [Guarded fingertip turns](guarded_show.md).

```bash
scripts/motion_sweep.sh <tag> [arguments of scripts/show_chain_sim.py]
# examples
scripts/motion_sweep.sh base                                   # the current default
scripts/motion_sweep.sh sq10 --squeeze 0.010                   # lighter squeeze
SET="primitives.show.home_x=0.31" scripts/motion_sweep.sh x31  # box closer
SET="robot.pelvis_height=0.76" scripts/motion_sweep.sh h76     # another standing height
SEEDS="1 2 3 4 5 6 7 8 9 10 11 12" scripts/motion_sweep.sh big # more boxes (16 per seed, in batches)
```

It prints, for example:

```
outputs/base_31: 12/16
...
MOTION 63/96 boxes (66%): four faces shown 69, fell 4; face misalignment at the read median 4.0 deg, p90 26.2; 19.7 s per box
by table height vs pelvis [cm]: -8: 9/17  -6: 30/41  -4: 24/38
BODY CLEARANCE: 16 episodes; min +4.1 cm, median +6.0 cm; inside the body (< 0): 0; closer than 1 cm: 0
```

- **MOTION**: the score to raise. Use at least 96 boxes before believing a number (16 boxes vary by +-3).
- **by table height**: where it works. The real height is not measured, so a setting should hold from -9 to -3 cm.
- **BODY CLEARANCE**: a setting with any episode below 0 is invalid, whatever its MOTION score. The simulator
  does not stop the arms passing through the torso (self-collision is off in Unitree's robot config).
- Videos of two boxes of the first seed: `outputs/<tag>_<seed>/env00_overview.mp4`, `env00_head.mp4`. Watch
  them: most failures are obvious by eye.
- To list the failed boxes: `python scripts/show_chain_motion.py outputs/<tag>_*`.

## The current motion

`src/g1_box_flip/sim/show_expert.py` (`ShowFaceExpert`), hand targets in `sim/yaw_expert.py` (`pinch_palm`).

Fingertip pinch: each hand keeps a fixed yaw, turned 45 deg inward, and touches the box's left / right face
with its fingertip only. Per side face: fingertips come in beside the box, squeeze, the two contact points
orbit the box centre by 45 deg so a face is square to the robot, hold for the read, orbit another 45 deg,
release. The box stays flat at 0.33 m, where the head camera sees its near face. Between faces the hands
return to the ready pose (`--ratchet 0`, the default). `--ratchet 1` takes them round the box above its top
instead; that is faster but scored worse (77% vs 84%, and two episodes with an elbow inside the torso).

Why this shape: with the palms flat on the faces and the hands turning with the box, the IK rolls the
shoulders inward and the elbows end up 4-17 cm inside the torso. Fixing the hands' yaw keeps the arms in
front of the body over the whole turn.

## Knobs

| Knob | Where | Default | Notes |
|---|---|---|---|
| Box position | `SET="primitives.show.home_x=..."` | 0.33 | 0.31: labels partly out of view; 0.37: boxes fall |
| Squeeze depth | `--squeeze` | 0.015 | fingertips commanded this far inside the faces; the box is 60 g and soft in reality |
| Pinch height | `--grip_up` | 0.0 | relative to the box centre; higher tips the box |
| Pinch point toward the robot | `--grip_back` | 0.0 | |
| Hand yaw / pitch | `robot.pinch_toe_deg` (SET), `pinch_pitch` in `hands.py` | 45 / 20 deg | |
| Which fingertip point touches | `pinch_tip` in `hands.py` (RUBBER, DEX1) | | measured from the meshes, not from the real hands |
| Phase times | `--tl '{"turn_in":1.0,"contact":0.6}'` | `ShowTimeline` | joint speed limit 3 rad/s |
| Between faces | `--ratchet 0/1` | 0 | 1 = round the box above its top: 77% vs 84% |
| Clearance before contact | `CLEAR` in `sim/yaw_expert.py` | 0.06 | |
| Standing height | `SET="robot.pelvis_height=..."` | 0.768 (measured) | lower is better: see the table by height above |
| Friction of the hands | `SET="randomization.hand_friction=..."` | 1.0 | real value unknown |
| Action noise | `--act_noise 0` | config | 0 separates a bad plan from bad luck |

## What fails now

Of 15 failed boxes in the default run: most are knocked away while the hands come in for a grasp after the
first face (ending at x 0.5 m, or pulled back to 0.2 m), a few are left 30-45 deg off after a turn, a few fall.
Failures rise sharply when the table is 8 cm or more below the pelvis.

Open bug: when a box has been pushed out of the working zone (x > 0.38 m) the expert still reaches for it and
the elbow can enter the torso. It should stop (or pull the box back first) instead.

Ideas not tried yet:

1. Closed loop inside a grasp: re-measure the box yaw before `turn_out` and correct the stroke.
2. A second, corrective grasp only when a face is more than 10 deg off after the turn.
3. Approach from above: bring the fingertips down beside the faces instead of sliding in along the table.
4. Lower / softer squeeze with slower `turn_in` and `turn_out` for the 60 g box.
5. A different contact pair: e.g. gripper fingertips on one face and the rubber hand's palm heel on the other.
6. Another standing height or a box position off the centre line (toward the gripper arm).

Already tried and dropped (details in [status.md](status.md)): palms flat on the faces with the hands turning
(arms inside the torso), elbow-out null-space push, one-hand dial from above, two-point couple turn, one-hand
poke, side sweep, waist yaw, tilting the box with the pinch.

## A new motion instead of new parameters

1. Write the expert as a class with `targets(t) -> (palm positions (N,2,3), palm quaternions (N,2,4), phase)`
   in the pelvis frame, like `ShowFaceExpert`; the palm frame is `wrist_yaw_link` + 4.15 cm along x.
2. **Check reach and body clearance off-line first** (seconds, no simulator): solve the targets with
   `G1ArmKinematics.solve` and call `BodyCollision(kin, "right").min_clearance(q14, table=False)` along the
   whole motion, at table heights -9, -6 and -3 cm relative to the pelvis. Several earlier ideas cost hours in
   the simulator and would have failed this check in a minute.
3. Add it as a `--mode` in `scripts/show_chain_sim.py` (see `dial`, `couple`, `poke` for the pattern) and run
   `scripts/motion_sweep.sh`.

## Reporting a result

Open a pull request against `main` (do not push to `main` directly) with the code or the changed defaults,
and paste into the description: the exact command, the `MOTION`, `by table height` and `BODY CLEARANCE`
lines, and the number of boxes. A negative result is worth a line in the "tried and dropped" list too.
A result counts when it is >= 90% on 96 boxes or more with the clearance above 0.

## Troubleshooting (from the first runs)

- `out of memory` / Vulkan errors with several simulations at a time: put `MAX_PARALLEL=1` in front of the command.
- `PermissionError: ... '/tmp/https/omniverse-content-production...'`: Isaac's asset download folder in `/tmp`
  belongs to another user of the machine. Ask them to remove it, or run as that user.
