# Status (12/20 00:10, read this first)

**For the demo: `docs/demo_runbook.md`** (checks before the run, three ways to show the four faces, what to do
when it goes wrong). Results and reasoning in detail: issue #35. The sections below this block are the history of
12/19 and are partly out of date.

| Topic | State |
|---|---|
| Turning motion | Fingertip pinch "show": turn the next face square, hold for the read, turn out 45 deg. No lift. |
| Scripted routine (way B) | Sim, table 4.8 cm below the pelvis: 16 of 16 boxes with all four faces read (12/19 afternoon). **Sim, table 7.3 cm below the pelvis: the planner refuses the grasp** when the box is 33 cm ahead or more (the left hand's first contact pose is 0.7-3.6 cm out of reach; first two boxes: 1 and 0 faces). Remedies are settings under test (`primitives.show.grip_table_ref`, `late_start`, `home_x`): issue #35. Robot: not run as a whole. |
| Policy (X-VLA 0.9B) | **`models/xvla_pinch_v3a_000750`** on the shared HF repo (12/20 00:07). Sim, four shows in a row, policy alone: **29 of 32 boxes** (14/16 and 15/16), 20.5 s per box. Before it: `xvla_pinch_e_001500`, 23 of 32; with the routine around it (way A) 7 of 8. Robot: only an older model (`xvla_pinch_a_002500`) was tried, it reached the box and did not turn it; neither newer model has run on the robot. |
| What fixed the policy | Every demonstration of recipes pinch_v1/v2 turned the box out 35-40 deg instead of 45 (the box slips in the fingers). The policy copied it and each next show started outside the data. Recipe **pinch_v3** commands the turn out further, scaled with the table height (measured on the box: 45 deg at all heights). 1,182 episodes of it on top of the old model were enough. |
| Table height | **Not settled: measure it on the robot.** 7.3 cm below the pelvis by PR #50's calibration value and by the palm heights in a robot recording; 4.8 cm by tape measure. The policy works at both (sim), the scripted routine as it is only at 4.8. |
| Camera | Reads 3.5 cm more to the right than the right arm reaches (PR #50): `robot_run.py --cam_dy 0.035` after checking with `estimate`. |
| Tag | `docs/attach_tag.md`, `docs/yolo_tag.md` (teammates). |

# History of 12/19 (how we got here)

## Conditions confirmed on site (12/19)

| Item | Value | In the repo |
|---|---|---|
| Work table | **72 cm** high, **60 x 118 cm**, colour **#A0A4A4**, no white cloth | `configs/sim.yaml` `table.top_height: 0.72` |
| Hands | **Right arm: Unitree Dex1-1 gripper. Left arm: Unitree's fixed rubber hand** (no motors) | `robot.hand: dex1`, `hand_side: right`, `other_hand: rubber` (`rubber` = rubber hands on both arms, `bare`, `dex3` still selectable) |
| Posture in the demo | Standing upright on its own. **Hip pitch axis measured 66.5 cm above the floor** | `robot.pelvis_height: 0.768` (hip axis + 10.27 cm). Table 4.8 cm below the pelvis |
| Box | **Empty** (about 60 g of cardboard) | `boxes.mass: 0.06`, `randomization.box_mass: [0.04, 0.10]` |
| Labels | Real labels start with a line naming the box and the face, e.g. `箱6・左側面` (from a teammate's photos) | sim labels print it; `label_check.parse_fields` skips it and returns `box_id` / `face` |
| Turning the box | The robot must turn it. No turntable or other jig | |
| Tag | The robot chooses and indicates the tag, a person attaches it (level 2) | `routine.point_at_tag`, untested |

## What is invalid

**Every demo, dataset and model result made before 12/19 has the arms passing through the robot's torso.**
The sim articulation has self-collision off (Unitree's config), so nothing stopped it. This includes
`media/show_face.gif`, the "63 of 64 boxes" result of the show-face primitive, the `show` datasets and
the X-VLA checkpoints trained on them. Elbow and wrist were 2-18 cm inside the torso meshes.

The check is now in the repo:

- `src/g1_box_flip/collision.py`: exact-mesh distance between the arms / hands and the body
  (`BodyCollision.min_clearance(q14)`), meshes in `assets/collision/`.
- `scripts/check_body_clearance.py <episode dir>`: clearance of recorded arm commands.

Any new motion has to pass it before it counts.

## Where the turn stands (rubber hands, table 0.72 m, pelvis 0.76 m)

Motion: `scripts/show_chain_sim.py --window 22.5`. Per side face: flat two-hand squeeze on the left and
right faces, carry the box from -22.5 to +22.5 deg, tilt it on its far bottom edge at 0 deg to read the
near face, lower; then grasp two opposite vertical edges and carry another 45 deg.

| Check | Result |
|---|---|
| Physics, 16 boxes, four faces each | 15/16 boxes fully right, 0 fell, 品番 55/55, all three fields 52/55, 28 s per box |
| Body clearance of the same run | **fails**: -4 to -9 cm median per phase (elbow / wrist roll vs torso) |

Cause: the IK rolls the shoulders inward (up to 0.5 rad) to hold the palms flat on the box faces.

Off-line scan of the standing height (table from 6 cm below to 10 cm above the pelvis, box at 0.22-0.31 m):

- Shoulder roll free: hands on target (0 cm error), arms inside the body at every height (2-17 cm).
- Shoulder roll kept outward (`roll_min` in `G1ArmKinematics.solve`): arms clear by 1-4 cm with the box at
  0.28-0.31 m, but the hands miss the commanded pose by 3-6 cm.
- The height itself matters little (1-2 cm). Least error with the table 0 to 4 cm above the pelvis
  (pelvis 0.68-0.72 m).

So the limit is the commanded hand orientation, not the height.

## What is being tried now: fingertip pinch

Each hand keeps a fixed yaw, turned 45 deg inward, and touches the box's left / right face with its
fingertip only (`pinch_palm` in `sim/yaw_expert.py`, `pinch_*` in `hands.py`). The two contact points orbit
the box centre; the hands do not turn with the box, so the shoulders never roll inward.

| Check | Result |
|---|---|
| Off-line, Dex1 right + rubber left, box at 0.25-0.28 m, table -4 / 0 / +3 cm vs pelvis, full +-45 deg | fingertip error 0 cm, **body clearance +7 to +9 cm** |

Physics, Dex1 right + rubber left, turn in place with the box flat (no tilt, no push / pull), 16 boxes, four
faces each, box mass still 0.08-0.30 kg:

| Box centre x | Boxes fully right | Four faces turned | Fell | 品番 read | Min body clearance |
|---|---|---|---|---|---|
| 0.31 m | 11/16 | 16/16 | 2 | 49/55 | +4 cm |
| 0.34 m | 9/16 | 10/16 | 4 | 45/57 | +4 cm |
| 0.34 m, squeeze 1.5 cm | 11/16 | 12/16 | 4 | 47/55 | +4 cm |
| 0.37 m | 0/16 | 1/16 | 12 | 39/57 | +2 cm |

Command: `scripts/show_chain_sim.py --tilt 0 --home_x 0.31 --read_x 0.31`.

- The arms stay out of the body in every phase: the first motion that turns the box and passes the check.
- Reach off-line: the pinch covers the full +-45 deg with the box anywhere from 0.25 to 0.40 m.

Second round, **empty-box mass (60 g)**, lighter squeeze (1.5 cm), 16 boxes each:

| Box centre x | Pinch height | Boxes fully right | Four faces turned | Fell | 品番 read | All three fields | Min body clearance |
|---|---|---|---|---|---|---|---|
| 0.31 m | box centre | 12/16 | 14/16 | 1 | 44/55 | 38/55 | +4 cm |
| 0.31 m | 2 cm lower | 12/16 | 16/16 | 0 | 45/55 | 41/55 | +5 cm |
| **0.33 m** | **box centre** | **15/16** | 15/16 | **0** | 52/55 | 51/55 | +4 cm |
| 0.33 m | 2 cm lower, squeeze 2.5 cm | 12/16 | 13/16 | 0 | 51/55 | 50/55 | +5 cm |

The 0.33 m / box-centre row is now the default in `configs/sim.yaml` (`primitives.show`):

![fingertip pinch, one box, four faces](../media/pinch_turn.gif)

Left: overview. Right: the head camera. Scripted expert with the box pose from the simulator, real time,
22 s per box (GIF from the 12/19 default run: grey table, labels with the header line, table 4.3 cm below the pelvis).

Confirmation on three more seeds with the same setting (pelvis still 0.76 m): four faces turned 15/16, 16/16,
14/16; fell 0, 0, 1. Over the four runs: **four faces turned for 60 of 64 boxes (94%), 1 of 64 fell.**
"Fully right" (which also needs every label read by OCR and the decision right) was 12, 14, 11 of 16: 52/64
over the four runs. Label reading is handled separately (PR #7); the motion metric is "four faces turned".

**By table height (12/19, 96 boxes, motion-only score, default setting):** table 4 cm below the pelvis 33/34,
6 cm below 30/33, 8 cm below 18/29; overall 81/96 (84%), 63/67 (94%) down to -6 cm. Arms at least 2.6 cm off the
body, 21.6 s per box. The standing height is the main factor; the measured robot (-4.8 cm) is in the good
range. Going round the box between faces instead of returning to the ready pose scored worse (66-77%) and is
off by default. How to continue the search: [find_expert.md](find_expert.md).

**At the measured height with a random standing distance (12/19, 96 boxes):** pelvis 0.768 m +-3 cm, table
edge 8 +-3 cm ahead of the pelvis (`randomization.table_dx`, new): motion right for 90/96 (94%), one box fell,
21.6 s per box. By standing distance: 6 cm 32/35, 8 cm 35/37, 10 cm 23/24. **Body clearance failed in 2 of the
16 episodes checked** (elbow 4.1 cm inside the torso; rubber hand 0.6 cm inside the hip): both are boxes that
had already been pushed away (to 0.38-0.47 m) and the expert kept reaching after them. The successful episodes
stay 4 cm or more off the body. Missing: a reach limit that stops instead of following a box that left the
working zone.

**Scene matched to a photo from the robot's head camera (12/19, PR #16 comment):** the camera pose solved
from the box corners in the photo agrees with the model (54.4 cm above the table vs 52.2; pitch 48.0 deg vs
47.6), and puts the table's near edge about **22 cm** ahead of the pelvis (the sim assumed 8), the table turned
about 10 deg and its centre about 15 cm to the side. Now in `configs/sim.yaml`: `table.front_x: 0.22`; the table
the camera sees is turned +-12 deg and shifted +-18 cm per batch (the collider stays square); grey floor; table
brightness x0.60-1.05 (the camera sees about #788080). A hand measurement of "33 cm" does not fit the photo
(the near edge would be in view); to be re-checked.

![head camera: photo and sim](../media/sim_vs_photo.jpg)

**What the arms can reach (12/19 afternoon, off-line IK with the body-clearance check unless noted):**

- The two-hand pinch works with the box centre 0.27-0.36 m ahead of the pelvis and within about +-0.12 m of the
  centre line. Physics at a reading distance of 0.38 m: 5/48 boxes. At 0.33 m in the photo-matched scene: 42/48.
- So the standing distance is not symmetric: the box must stand on the table, so the table edge can be at most
  about 0.25 m ahead of the pelvis; closer is free until the body meets the table (about 0.10 m).
  `randomization.table_dx_closer: 0.12`, `table_dx_farther: 0.03`. Standing closer than in the photo (edge at
  about 0.15 m) gives the most margin both ways.
- One hand can get its fingertip behind the box and drag it in only for a box centre up to 0.36-0.40 m ahead
  (fingertip reach about 0.48 m at table height). A box farther away cannot be reached by either arm.
- First physics run with the standing range above, the box put down +-6 cm from the reading spot and cw turns:
  75/96 (78%), 15 stopped by the guard, no trend with the standing distance (9-24 cm). Which of the changes
  costs the 10-15 points is not separated yet (compute tasks #19-#21).

**Gather (new, `sim/gather_expert.py`, `scripts/gather_sim.py`, `robot/routine.plan_gather`):** one hand slides
a box that was put down away from the reading spot back to it. 32 boxes put down anywhere in x 0.27-0.39 m,
y +-0.24 m: 21 could be planned and were moved, 17 of them end within 4 cm of the spot (20/32 in all, counting
boxes that started there), none fell, arms at least 6.7 cm from the body. Not solved: boxes 4-9 cm on the
robot's side of the spot, boxes beyond 0.37 m, and 4 sideways pushes where the box slipped forward out of
reach. Pulling with both hands does not reach (off-line). Not chained with the turn yet.

**Real-robot flow in simulation (12/19 evening):** `scripts/routine_sim.py --boxes 16 --depth_noise --table_dz 0.03
--mode show` (pose from the simulated depth camera, the planner and checks of `robot/routine.py`): 16/16 boxes
with all four side faces shown, each within 15 deg of square at the read (median 4, p90 7 deg), about 28 s of
robot time per box. 27 extra turns over the 16 boxes: the turn out often ends near 29 deg instead of 45 and
the routine turns on before the next read. What made it pass: a 0.5 s dwell before the read (the hands follow
the turn in late), a hand may start up to 8 cm late during the turn in, and a plan within 6 cm of tracking is
accepted with a warning; the body clearance of every plan is still checked.

**Colours from the head-camera photo (12/19 evening):** box material #DCB893 so that its lit top renders like
the photo's #DCC5A6 (over 8 lighting batches: R 187-221, G 158-204, B 123-178), no white boxes; table material
0.40-0.65 x #A0A4A4, which renders 1.4-2.2x darker than the box top (photo: 1.8x). Comparison:
`media/box_colour_vs_photo.jpg` (left: photo). The velcro is a round dot without a patch around it, almost
the colour of the box as in the photo (dot 221/200/172, box top 220/197/166 there).

**Teammates' sweeps (12/19, 96 boxes each, issues #19 and #20):** reading distance 0.27 / 0.30 / 0.32 / 0.34 /
0.36 m: ccw 94 / 94 / 91 / 83 / 49 %, cw 97 / 91 / 90 / 85 / 48 %; the face is 2-3 deg off square at the read
with ccw, 7 deg with cw. Box put down within +-3 / 6 / 9 / 12 cm of the spot: ccw 91 / 82 / 66 / 55 %. No
command within 2.2 cm of the body anywhere. Decisions: ccw; reading distance stays 0.33 m (closer turns
better, but below 0.32 m the bottom of the near face leaves the head camera's image: lower image edge 68.9 deg
below the horizontal, face bottom at 67.8 deg for 0.33 m, 70.6 deg for 0.30 m); the box must be put down
within 3 cm of a marked spot or gathered there first.

**Standing height and squeeze (teammate's sweep, issue #21, 96 boxes each):** nominal pelvis height 0.73 / 0.76 /
0.79 / 0.82 m: ccw 95 / 90 / 78 / 42 %, cw 86 / 90 / 67 / 26 %. Pooled by the table's height relative to the
pelvis (ccw): +2 cm 18/18, 0 36/38, -2 58/62, -4 58/65, -6 59/65, -8 43/62, -10 20/47, -12 0/27. So the
motion works with the table 2 cm above to 6 cm below the pelvis (pelvis 0.70-0.78 m with the 72 cm table);
the measured 0.768 m has about 1 cm of margin upward and 7 cm downward: do not stand higher, stand lower if
possible. Squeeze depth 1.0 / 1.5 / 2.0 cm: ccw 90 / 91 / 88 %, cw 57 / 89 / 81 %: stays 1.5 cm, ccw.

**Shared training data:** recipe and upload steps in `docs/shared_data.md` (`scripts/gen_share.sh`).

What this does not show yet:

- The expert uses the simulator's box pose, not the depth-camera estimate; `robot/routine.py`, the data
  generator and the VLA have not been moved to the pinch.
- Nothing has run on the real robot. The real box is 1.1 mm board and soft; the sim box is rigid.
- The box mass (60 g, range 50-80 g) is an estimate; the product page gives no weight.
- At 0.31 m the labels read worse (near face partly below the image).

## Things that were tried and dropped

| Idea | Outcome |
|---|---|
| Elbow-out null-space push (`clear_gain`), face slide | boxes tip over in physics |
| One-hand dial turn from above | clears the body, turned 12 of 83 deg |
| Two-point couple turn, one-hand poke, side sweep | box drifts or falls; 4-15 deg per stroke |
| Waist yaw sharing the turn | no reachable configuration |
| Lowering the robot on the gantry | not allowed in the demo |

## To measure on the robot

1. Standing pelvis height (hip joint centre above the floor) in the mode used for the demo.
2. Real clearance: send the squeeze pose at low speed and look at wrist / elbow against the torso.
