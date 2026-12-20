# Design

The task itself is in [task_spec.md](task_spec.md). This page is how `main` solves it and what the
model branches plug into.

## 1. What the robot does

```
for each box:
    four times (the four side faces):
        straighten the box        -> a side face points at the robot
        push the box away         -> that face comes into the head camera's view
        read the label            -> 品名 / 品番 / 数量, or "no label on this face"
        pull the box back
        rotate twice (45 deg each)-> the next side face toward the robot
    decide (perception/label_check.decide):
        accept  -> attach the tag whose 品番 matches (3 kinds)
        reject  -> the labels disagree: put the box aside
        unsure / no_tag -> look again or hand over to a person
```

- The box stays on the table. The rules allow lifting (300 g or less), but pushing and turning is enough to
  show all four side faces, and the hand is a two-finger gripper on one arm only.
- The top face is not read (no label there by the rules); it carries the hook-and-loop dot for the tag.
- **Accept needs all four side faces**: the one disagreeing label may be on the last face. Reject can come
  early (two labels that differ are enough).
- Attaching the tag and putting a rejected box aside are keyframe / pick-and-place motions outside this
  repository's rotation skills; `decide` hands them the tag id and destination.

## 2. Layers and who owns what

| Layer | Code | Branch |
|---|---|---|
| Task spec as config | `configs/sim.yaml`, `configs/catalog.yaml`, `docs/task_spec.md` | `main` |
| Scene: robot, table, box, labels, tags, head camera | `sim/scene.py`, `sim/text_labels.py`, `sim/runner.py`, `sim/randomize.py` | `main` |
| Label check: OCR, field parsing, decision, tag choice | `perception/label_check.py`, `scripts/read_label.py` | `main` |
| Box pose from the head depth image | `perception/box_pose.py` | `main` |
| The four primitives as scripted experts (rule-based executor = the VLA's teacher) | `sim/yaw_expert.py`, `sim/planar_expert.py`, `sim/free_motion.py`, `kinematics.py`, `hands.py` | `main` |
| The routine (sim and real robot, same code) | `robot/routine.py`, `scripts/routine_sim.py`, `scripts/robot_run.py` | `main` |
| Data: demonstrations -> LeRobot v3.0 | `scripts/gen_demos.py`, `scripts/gen_data.sh`, `scripts/build_dataset.py` | `main` |
| Policy interface and the shared evaluation | `policy_io.py`, `scripts/policy_server.py`, `scripts/eval_policy_sim.py`, `scripts/faces_sim.py`, `scripts/eval_ckpt.sh`, `scripts/probe_policy.py` | `main` |
| Training recipes, model-specific data (e.g. DAgger rounds), checkpoints, results | `scripts/train.sh`, ... | `model/<name>` |

`main` is the fixed base: the scene, the task, the data format and the evaluation do not depend on the
model. Each person trains on their own `model/*` branch and reports the numbers of the shared evaluation
(section 7), so results are comparable. See the README for the branch rules.

## 3. The four primitives

| Instruction | Motion | Box centre x (from the pelvis) |
|---|---|---|
| "rotate the box clockwise" / "rotate the box counter-clockwise" | squeeze the two lateral faces (gripper / bare wrist), turn the box to the next 45 deg landmark (a face or a corner toward the robot: an end the camera can see), release | 0.22-0.25 m (rotation zone) |
| "straighten the box" | same squeeze; turn the box 3-40 deg back until a face points at the robot | rotation zone |
| "push the box away" | closed fingertips and the bare wrist's end push the near face; the expert corrects the yaw while pushing | rotation zone -> near face at 0.27-0.29 m (view zone) |
| "pull the box back" | squeeze the lateral faces and slide the box back, and sideways toward the centre line | view zone -> rotation zone |

Why push out and pull back: within rotation reach the head camera (looking ~48 deg down) sees the top of
the box, not the side face; the arms are too short to turn the box where the face is readable.

Each primitive takes 3-7 s and ends with the box at rest, so a failed one can be checked (depth estimate)
and redone. The experts are plain geometry + pinocchio IK: with the simulator's box pose they produce the
training demonstrations; with the depth estimate they are the rule-based executor on the robot
(`robot_run.py faces --executor expert`), and `--executor auto` lets a policy act first and the expert
redo what the depth check says failed.

Arm commands are limited to 3 rad/s (`robot.max_joint_speed`), the same in sim and on the robot; the
reach and the retreat are joint-space moves (`sim/free_motion.py`), the contact phases track the palm
path with IK.

On the 12.5 cm box (12/18, 32 episodes each, gripper right, full randomization incl. box nudges and
DART noise): rotate 27/32, straighten 30/32, push 32/32, pull 32/32.

## 4. Hands: one Dex1-1 gripper + one bare wrist

The experts command a "palm frame" per arm, wrist_yaw_link + (0.0415, ±0.003, 0), where the Dex1
gripper base sits; `hands.py` holds where each arm touches the box (from Unitree's G1 + Dex1 USD; the
gripper's numbers are in `configs/sim.yaml`, robot.gripper_geometry, to enter another gripper on site):

| Arm | Squeeze contact | Push contact | Reach of the contact |
|---|---|---|---|
| Dex1-1, closed | side of the housing, 3.6 cm from the frame, 4 cm ahead | the two fingertips, 14.5 cm ahead | squeeze up to 0.37–0.42 m |
| bare wrist | side of the wrist link, 2.8 cm out, near its end | the wrist's end face (at the frame) | squeeze up to 0.28–0.30 m |

The bare wrist reaches ~10 cm less than the gripper and sets the zones. Projecting the near face with
the head camera: it is fully in view from 0.26 m, and at 0.27 m it is only ~10% smaller in the image
than at 0.34 m, so OCR loses little. In sim the gripper is held closed (joint 0.024), as on the robot (`G1Arms(dex1_side=...)`
commands q = 0 on rt/dex1/<side>/cmd).

Which arm carries the gripper is in the task string ("rotate the box clockwise, gripper on the right
arm", `tasks.py`): the squeeze contacts of the two sides sit ~5 cm apart along the hand and the hands
are outside the head camera's view when a primitive starts, so a policy trained on both sides could
not tell them apart and would average the two. Data is generated for both sides (the side is
announced on the day, and the gripper is a left- or right-specific part); the converter adds the
suffix from each run's `sim_config.yaml`, and `PolicyClient` adds it from the robot config.

Lateral drift: with one gripper, every squeeze pushes the box ~0.4 cm toward the bare-wrist side
(1,400 rotation episodes per side, mirror-symmetric). Over four faces this added up to 10 cm and the
last rotation lost reach (larger boxes, 12/17). The pull now also slides the box back toward y = 0
(`PULL_RECENTER_MAX`); pull episodes start up to ±8 cm off centre and end within ±2 cm.

Not modelled: the Manmaru AI gripper on the third robot (geometry unknown); the bare wrist's real end
(flange or cover; asked to the organizers, with whether a team-made plate may be fitted).


## 5. The label check

- **Crop**: the near face is cut out of the 1440x1080 colour frame with the box estimate and rectified
  (`face_crops`), so only the box is read (not the tags on the table) and every read belongs to a face.
- **Read** (`read_label`): RapidOCR 3 with PP-OCRv5 mobile (ONNX, CPU, ~0.5 s per face). PP-OCRv4 cannot
  read katakana. The text-direction classifier is off (it flipped some kana lines), crops are upscaled to
  720 px, CLAHE is a fallback only (it garbles small kana).
- **Parse** (`parse_fields`): 品名 / 品番 / 数量 from "key：value" lines, a ruled table (key left, value
  right), or without keys. The real layout is unknown until the day: three layouts are drawn in sim.
- **Compare** (`decide`): 品番 exactly after normalization (full-width, case, dashes, O/0, I/1): a near-miss
  number is what a wrong label would carry. 品名 as a closed set against `configs/catalog.yaml`, because OCR
  garbles a kana now and then and that must not reject a good box. 数量 as an integer. Which fields count
  is the `compare=` argument.
- **Outcomes**: accept (+ tag id and destination), reject (+ which field differs on which faces), no_tag
  (labels agree, no tag has that 品番), unsure (a face unseen, no label found, or a label unread).

Offline on rendered labels at crop resolution with blur, noise and perspective (three layouts): 品番
166/166, 品名 166/166, 数量 166/166, box decisions 60/60. At half that resolution: 111/112, 111/112,
109/112, 35/36.

## 6. Data interface (sim, real robot and training share it)

| Item | Value |
|---|---|
| Camera | head only, `observation.images.cam_left_high`, 640x480, 30 fps |
| State | 14 arm joint positions (left 7 + right 7, Unitree order), rad |
| Action | 14 absolute arm joint targets, rad (the rate-limited command actually applied) |
| Language | the primitive plus the gripper arm: "rotate the box clockwise, gripper on the right arm" (`tasks.py`) |
| Format | LeRobot v3.0, H.264 |

The gripper is not in the state or the action: it is held closed for the whole routine.

A policy is anything that answers the ZeroMQ request of `policy_io.PolicyClient` (image + state + task ->
a chunk of joint targets). `scripts/policy_server.py` serves LeRobot checkpoints; another framework only
needs its own server speaking the same messages to be evaluated and deployed with the same tools.

## 7. The shared evaluation

Every model branch reports, for both gripper sides (`G1_SIM_SET=robot.hand_side=left`):

| Number | Command | Meaning |
|---|---|---|
| per-primitive success, 64 episodes | `scripts/eval_ckpt.sh` -> `eval_policy_sim.py --seed 1000` | each primitive from its own start distribution |
| boxes with all four side faces shown, 8 boxes | `scripts/eval_ckpt.sh` -> `faces_sim.py --executor policy --seed 77` | the primitives chained; errors compound |
| boxes judged right, 4+ boxes | `routine_sim.py --executor vla\|auto --ocr` | the real-robot routine with depth estimate and OCR: accept + right tag, or reject |

The reference is the rule-based executor (`--executor expert`) on the same seeds.

## 8. Sim to real

1. Sidestep: head camera only, quasi-static motions, gripper held closed, one box size.
2. Randomization (`configs/sim.yaml`): light, colours, clutter, camera mount, label sets; box mass
   0.08-0.30 kg, friction, table height, placement; arm gains and start pose; box nudged during the
   approach (30% of episodes, the expert re-plans); DART action noise.
3. On-site calibration: camera extrinsics from the table plane (`robot_run.py calib`), box of known size.
4. Safety before power: `scripts/probe_policy.py` feeds real photos to the policy and checks the commands.
5. Real data without teleoperation: every expert run on the robot can be recorded (`--record`); co-train
   at about 1 real frame in 10.
6. Fallback: `--executor expert` (rule-based) or `auto` (policy first, expert redoes failures).

## 9. Main risks

| Risk | Mitigation |
|---|---|
| Real label layout / font differs from the three drawn ones | the parser handles keyed, table and key-less layouts; photos from the organizers go straight into `scripts/read_label.py` |
| Real 品番 / names unknown | `configs/catalog.yaml` is filled in on site from the three tags; 品番 comparison needs no catalog |
| A cube gives no hint which face is in front (the depth yaw is known mod 90 deg) | turns are summed stroke by stroke; a label read twice does not change the decision, a face never shown makes it "unsure" |
| Table height differs (arm reach is tight) | gantry so that the table top is -3..+1 cm from the pelvis; data randomizes +-3 cm |
| Gripper arm unknown until the day; third robot has another gripper | data and evals for both sides; `robot.hand_side`; gripper contact geometry in `configs/sim.yaml` |
| What is on the wrist without a hand | asked to the organizers; the bare wrist is modelled |
| Policy fails on the robot | rungs 5 and 6 above |
