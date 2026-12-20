# Show-face primitive: read the four side faces at the 70 cm desk

> **12/19: the results on this page are invalid.** The arms pass through the robot's torso in this motion
> (self-collision was off in sim), and the venue robots have rubber hands, not the Dex1-1 gripper shown.
> Current state: [status.md](status.md).

One grasp per side face, no push and no pull. The box always keeps one edge on the table.

![one box, four faces](../media/show_face.gif)

Left: overview. Right: the head camera (what the OCR reads). Sim, scripted expert, real time.

## Why

At the venue's desk (about 70 cm, table top 6 cm below the pelvis) the arms do not reach the distance
at which the head camera sees a flat box's near face, so the push / pull routine does not work there
(`docs/task_spec.md`, reach table). The box may be lifted (300 g or less), but carrying it in the air
tipped 2 of 16 boxes in the sim and lost its grip in others. Tilting it on its far bottom edge shows
the near face to the camera from close by, and a slip only drops the near side a few centimetres.

## The motion (`src/g1_box_flip/sim/show_expert.py`)

Per face, both hands squeeze the box's left and right faces (the gripper shell on one side, the bare
wrist on the other):

1. reach, touch, squeeze
2. turn in: turn the box until a face is square to the robot
3. tilt: raise the near side about its far bottom edge (about 30 deg) and slide the box forward on
   that edge until the whole face is in the image
4. hold: the read (one frame, OCR inside the face's image region only)
5. lower: back flat, back to the home position on the centre line
6. turn out: 45 deg on, so the next grasp reaches the next face
7. release, retreat

Four of these read the four side faces; the last one leaves the box square (for the tag).

| Parameter | Value | Why |
|---|---|---|
| tilt (commanded) | 34 deg | the box reaches 25-35 deg; a cube on its edge falls over past 45 deg |
| read_x | 0.29 m | box-centre x while tilted; farther is out of reach when the table is 2-3 cm lower |
| home_x | 0.195 m | where the box is put down (middle of the rotation zone) |
| grip_back | 0.055 m | hands toward the robot from the middle of the side faces: more tilt for the same lift, more reach |
| pitch_follow | 0.5 | the wrists follow half of the tilt: with 1.0 the arms lose reach at a lower table |
| squeeze | 0.025 m | commanded squeeze; 0.015 let the box slip on the way back |
| times | turn 1.0 s, tilt 0.9 s, lower 0.9 s, hold 0.4 s | the fastest the arms track within 3 rad/s (off-line IK); 7.1 s per face |

## Results (sim, 2026-12-18)

`scripts/show_chain_sim.py` (four shows per box, scripted expert with the true box pose, the usual
randomisation: table height +-3 cm, camera mount, box mass 80-300 g and friction, action noise) and
`scripts/show_chain_score.py` (OCR on the 1440x1080 hold frames, decision against the truth).
"Right" = four faces shown, not fallen over, accept / reject correct and, for accept, the right tag.

| Gripper | Scenes | Boxes right | Fallen over | Labels: 品番 | Labels: all three fields | s per box |
|---|---|---|---|---|---|---|
| right | seed 3 | 16/16 | 0 | 55/55 | 53/55 | 28.4 |
| left | seed 3 | 16/16 | 0 | 55/55 | 54/55 | 28.4 |
| right | seed 4 | 15/16 | 0 | 41/41 | 38/41 | 28.4 |
| left | seed 4 | 16/16 | 0 | 41/41 | 39/41 | 28.4 |

The one failure: the second grasp knocked the box out of reach. The 8 incomplete reads lost the 数量
line at the lower image border (label low on the face plus a camera or table offset); none of them
changed a decision.

What these numbers are not: the expert plans from the true box pose (not the depth estimate), it is
not a VLA, and the time does not include attaching the tag or rejecting the box.

What did not work, for the record: closed loop on the box tilt (more slips), tilt above 40 deg (the
box falls over), gripping at the middle of the side faces (less tilt, more slips), wrists following
the full tilt (out of reach at a table 2 cm lower).

## Run

```bash
source scripts/isaac_env.sh
G1_SIM_SET="robot.hand_side=right,primitives.timing_scale=1.0,primitives.timing_scale_free=1.0" \
  python scripts/show_chain_sim.py --num_envs 16 --seed 3 --out outputs/show_chain \
  --tl '{"pre":0.8,"turn_in":1.0,"tilt":0.9,"hold":0.4,"lower":0.9,"turn_out":1.0,"release":0.4,"retreat":0.7}'
python scripts/show_chain_score.py outputs/show_chain      # in the OCR environment
```
