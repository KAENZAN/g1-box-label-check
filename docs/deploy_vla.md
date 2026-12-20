# First robot trial of the X-VLA pinch policy

**For the demo-day steps go to `docs/demo_runbook.md`, section 0** (no calibration, table height -0.073; way B then way A).
This guide is the background: policy server, scene, single-face trials, models.

One face at a time: the policy looks through the head camera and moves both arms to pinch the box, turn the
nearest side face square to the robot, hold it for the read, turn it on by 45 deg and let go.

**Status 12/20 09:40: no policy run on the robot yet.** Model to use: `xvla_pinch_v3b_001500`. Sim at today's
table height (5.6 cm below the pelvis): way A (policy + corrections) 7 of 8 boxes, way B (scripted) 8 of 8.

On the venue robot (as the YOLO tag route uses it) every `robot_run.py` command starts with
`--iface end0 --mode motion --camera remote:192.168.123.164:5601 --table_z -0.073` (the 12/19 value; no calibration on 12/20), written `$R` below.

## 1. Policy server (a machine with a GPU, the server used 3.1 GB here, on the robot's network)

```bash
git fetch origin && git checkout main && git pull
hf download borisww/g1-box-turn-sim --repo-type dataset \
    --include "models/xvla_pinch_v3b_001500/*" --local-dir data/shared        # 3.5 GB
python scripts/policy_server.py \
    --ckpt data/shared/models/xvla_pinch_v3b_001500 --host 0.0.0.0 --port 5555 --dtype bfloat16 --denoise_steps 5
# wait for: serving on tcp://0.0.0.0:5555
```

One request returns 1 s of motion (30 steps), which the robot side runs while the next request is computed.
Measured here only for 16 boxes at once on a busy GPU (0.45-0.65 s per request, 3.1 GB); a single robot
request should be well under that, not measured.

## 2. Scene, as in the training data

| Item | Value |
|---|---|
| Table top | 72 cm table; 7.3 cm below the pelvis (12/19 value, used without calibration; the depth camera saw 5.6 cm on 12/20 morning). The model was trained on 1.8-10.8 cm below |
| Table edge | 10-25 cm ahead of the hip motor centre |
| Box | centre 33 cm ahead of the hip motor centre (+-3 cm), on the centre line, any yaw, flat on the table |
| Hands | right arm Dex1-1 gripper, left arm rubber hand |
| Camera | head RealSense colour; the code crops 4:3 and scales to 640x480 |

Nothing else within 15 cm of the box sides: the hands come in from the left and the right.

## 3. Robot side

```bash
# a. no motion: checks the camera, the kinematics and the arguments
$R --dry_run policy \
    --task "show the next side face of the box to the camera" --server tcp://<gpu-machine>:5555
# b. one face, recorded (asks before it moves; Ctrl-C stops and returns the arms to the ready pose)
$R --record data/real_policy policy \
    --task "show the next side face of the box to the camera" --server tcp://<gpu-machine>:5555 --seconds 6
```

- `--table_z`: table top in the pelvis frame [m]: -0.073, the 12/19 value. No calibration: the camera pose is the
  robot model's.
- `--seconds 6`: the motion takes 5-6 s; after that the script returns the arms to the ready pose by itself.
- For the fourth face use `--task "show the last side face of the box to the camera"` (no turn on after the read).
- The text ", gripper on the right arm" is added by the code; do not type it.
- Arm joint speed is limited to 3 rad/s by `robot/g1.py`, the same as in simulation.

## 4. What to watch and report (issue #35)

Keep a hand on the emergency stop for the first runs. Please report for each run:

1. Did the arms start within a second, or wait?
2. Did both fingertips reach the left and right side of the box, at about box-centre height?
3. Did the box turn so that a side face is square to the robot, and stay flat on the table?
4. Did it turn on by about 45 deg and did the hands let go?
5. Where it went wrong, with the recording folder (`data/real_policy`): the pictures there are exactly what the
   policy saw, which is what we need to compare with the simulation.

If the arms go to a clearly wrong place (far above or beside the box), stop: that is the picture not matching
the simulation, and the recording tells us how.

## Findings from the first robot trials (12/19 evening)

- Put the box on the **diagonal** (a corner toward the robot) for now. With a square start the policy stands at the
  box for about 3 s before it turns on (recording `real00007`: reach in 2 s, motionless 2-5 s, turn out from 5.2 s),
  because the demonstrations themselves are motionless there. A retrained model (no motionless stretch longer than
  0.3 s in the data) is in training.
- `--seconds 6`, not 7: the first trials were cut off during the turn out.
- The policy server prints `request n: X ms` per request. It has to stay well under 1000 ms; in `real00007` the
  commands changed at every step, so the answers were in time there.
- Always keep the `--record` folder (`.npz` and `.mp4`): it shows what the model saw and commanded.

## Model `xvla_pinch_e_001500` (12/19, 22:45) replaces `xvla_pinch_a_002500`

- Trained on demonstrations without motionless stretches (longer than 0.3 s) and cut before the arms return. One show
  takes about 4.7 s; at its end the **hands rest just off the box** and `robot_run.py` returns the arms to the ready
  pose when `--seconds` is over. Use `--seconds 6`.
- Sim, four faces in a row: 23 of 32 boxes (A-2500: 7 of 16), 20 s per box.
- Still put the box on the **diagonal**: from a square start it turns the box on too little (26-42 deg of 45 in sim).
  A model trained on a set balanced by start angle is in training.

## Model `xvla_pinch_v3b_001500` (12/20, 01:20) is the one to use

- Parent `xvla_pinch_v3a_001500`, 1,500 more steps on 2,258 demonstrations: recipe `pinch_v3` plus two low-table runs
  (`raw/pinch_v3/hostlow_*`: table 4.8-10.8 cm below the pelvis, start within 4.5 cm of the spot, the box slid 2 cm
  toward the robot at the turn out). Same serving command, same `--seconds 6`.
- Sim, policy alone, four faces in a row, table at the venue height (7.3 +- 1.2 cm below the pelvis): **14 of 16**
  (`xvla_pinch_v3a_000750`: 8 of 16, `_001500`: 10 of 16). Usual heights (1.8-7.8 cm below): 29 of 32 (same as v3a).
  After four shows the box ends at x 0.350 m median (v3a: 0.357, started at 0.333).
- Not run on the robot. The previous model `xvla_pinch_v3a_000750` stays on the shared repo as the reference.

### Previous: `xvla_pinch_v3a_000750` (12/20, 00:07)

- Parent `xvla_pinch_e_001500`, 750 more steps on 1,182 demonstrations of recipe `pinch_v3`, in which the box really is
  turned out to 45 deg (in pinch_v1/v2 it stopped at 35-40 deg, the model copied that, and every next show started off
  the diagonal). Same serving command, same `--seconds 6`.
- Sim, policy alone, four faces in a row, table 1.8-7.8 cm below the pelvis: **29 of 32 boxes** (E-1500: 23 of 32),
  20.5 s per box. Balancing by start angle (round G) did not help and was dropped.
- Sim at the table height of the venue (7.3 +- 1.2 cm below the pelvis): **8 of 16** (E-1500: 11 of 16; one seed each).
  Only 7-9% of the training data is that low. With the routine around it (section 5, way a) the first boxes at that
  height all had four faces read; the full result is in issue #35. A round of low-table data is in training.
- On two real head-camera photos its first actions go to the box as on sim frames (joint move 1.4 and 0.8 rad in
  1.5 s; sim frames 1.7). It has not run on the robot.

## 5. All four faces of a box in one run (12/19 night)

Three ways, from the least to the most set-up. All need the policy server of section 1 except (c).

### a. Policy only, no camera calibration (`--blind`)

```bash
$R --record data/real_faces faces \
    --routine show --executor vla --vla_prims show --blind --server tcp://<gpu-machine>:5555 --out outputs/robot_faces \
    [--ocr_cmd "<python> scripts/read_label.py"]
```

Three "next" shows and one "last", back to back. The box must be put at the reading spot by hand: centre 33 cm
ahead of the hip motor centre (+-3 cm), on the centre line, best with a corner toward the robot. The picture of
each face is the frame in which both hands are level; it is saved as `side1.png` .. `side4.png` in `--out`.
Nothing puts the box back if a show pushes it away, and nothing notices a face that was shown twice.

### b. Policy for the turns, depth camera for the box position

The same command without `--blind`. Before every show the
box is measured; when the last turn stopped more than 12 deg short of the diagonal, a scripted turn corrects it;
the box is pulled back when it is off the spot.

### c. Scripted motion only (no policy server)

```bash
$R faces --routine show --out outputs/robot_faces
```

This is the fallback for the demo: in simulation it showed all four faces on 16 of 16 boxes (earlier today, with
the depth estimate and its noise). It has not run on the robot either.
