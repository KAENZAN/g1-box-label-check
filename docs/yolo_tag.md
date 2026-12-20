# Shipping tag with a YOLO detector: find it, pinch it, lay it on the box, press it on

Branch `feat/yolo-tag-pinch`, written at the venue on 2026-12-19. Code: `scripts/yolo_tag/`.

This is a second way to handle the tag, next to `scripts/attach_tag.py` (`docs/attach_tag.md`). The two differ in
how the tag is presented and how it is found:

| | `attach_tag.py` | `yolo_tag/pinch_tag.py` |
|---|---|---|
| Tag stands | upright in an upright paper cup, two per cup | sticking out toward the robot with air under it: wedged in a slit in the side of an upturned cup, or lying on a carton |
| Found by | colour picture only: cups by colour, a tag model fitted to the white area | YOLOE segmentation for the tag's outline, the aligned depth for its place, plane and direction |
| Hand | from above into the cup, top edge of the tag | from the robot's side, near edge of the tag, gripper rolled to the tag's slope |
| Planning | checked against collisions (coal) | straight-line hand paths; checked: reach, table, distance between the hands. **No general collision check** |
| Lay and press | left hand holds, gripper backs out, fingertips press | the same steps and the same `attach` values of `configs/sim.yaml` |

**For a tag that lies loose on an upturned cup, use `scripts/yolo_tag/attach.py`** (`docs/tag_layout.md`): the same
measurement, but a collision-checked plan, a stop after a 15 mm lift, and another pose of the left hand. With the pose of
`attach.tack`, which `pinch_tag.py` uses, the roots of the fingers are 28 mm lower than the fingertip: in simulation they
hit the box first and the tag is not held down.

## Status: what has and has not run

- Detector: exported and timed on the Jetson AGX Orin (7 ms in the model, 17 ms a call).
- Pick: ran on the robot several times. After the gripper's zero point was calibrated by the staff, **one tag was
  pinched and pulled out** (12/19 evening). Before the calibration the fingers did not close on the paper.
- In that run the tag was turned over on the way to the box. The cause (the roll of the hand for the carry was
  chosen apart from which finger was on top) is fixed in this code; **the fix has not run on the robot**.
- Lay, hold with the left hand, press: written after that run from `attach_tag.py`; planned offline only.
  **The left hand has never moved in this program.**
- The scripts were run on the Jetson with fixed paths. Here the paths are settings (below). Checked afterwards:
  the six files are identical to the Jetson's apart from those paths; `pinch_tag.py --no_measure` plans all 19
  segments from the venue's last `tags.json`, and `reach_map.py` runs, both on a laptop with nothing connected.
  **`tag_measure.py`, `yolo_detect.py` and `where_hand.py` have not run in this form** (they need the camera, the
  engine or the robot).

## Parts

| File | What it does |
|---|---|
| `yolo_export.py` | YOLOE-11s-seg with the three fixed classes "paper cup", "white paper card", "cardboard box" to a TensorRT FP16 engine (736x1280). About 5.5 min on the Orin |
| `yolo_detect.py` | camera only: every detection with its place on the table, and a picture |
| `tag_measure.py` | camera only: every tag's place, plane, direction, the end toward the robot and the air under it; the box; writes `tags.json` and `tags.jpg` |
| `pinch_tag.py` | measures (runs `tag_measure.py`), plans, prints the plan; with `--run` asks and moves the robot |
| `attach.py` | measures, plans with `tag_layout.py` (reach and collisions), prints the plan; with `--run` asks and moves the robot |
| `reach_map.py` | offline: for which places, heights and slopes of the tag edge the pick plans |
| `where_hand.py` | read-only on the robot: where the right fingertips are by the joint angles, against the last plan |

Settings (environment): `G1_CAMERA` (default `remote:192.168.123.164:5601`, `scripts/head_camera_server.py` on
the robot's PC2), `G1_CALIB` (default `calib.json` in the repository, from `robot_run.py calib`), `YOLO_ENGINE`
(default `yoloe-11s-seg.engine` in the current folder), `YOLO_TAG_OUT` (default `outputs/yolo_tag`), `G1_TABLE_Z`
(table top vs pelvis, default -0.0727, the value of the venue calibration).

## Detector

Zero-shot YOLOE, nothing trained. On the Jetson the robot venv has no pip, so the packages went to a folder:

```bash
python3 -m pip install --target $Y/pkgs --no-deps ultralytics ultralytics-thop ftfy wcwidth onnxslim \
    git+https://github.com/ultralytics/CLIP.git
cd $Y/models                       # yoloe-11s-seg.pt and mobileclip_blt.ts are fetched here on first use
PYTHONPATH=$Y/pkgs YOLO_CONFIG_DIR=$Y/cfg python <repo>/scripts/yolo_tag/yolo_export.py
```

The robot venv supplied torch, torchvision, tensorrt 10.16, onnx and cv2.

What it finds, seen at the venue:

- a card lying flat or facing the camera: confidence 0.5-0.8;
- a card seen edge-on (upright in a cup): not found. This is why this route needs the tag lying or sticking out;
- cards stacked on each other: one box for all;
- cups: 0.1-0.4 and merged boxes. `pinch_tag.py` does not use the cups.

## Measuring a tag (`tag_measure.py`)

1. Detections of "white paper card" with confidence 0.25 or more, on the full 1920x1080 colour frame.
2. Inside the detection's mask, the white pixels (HSV: saturation below 60, value above 150) with depth become
   3-D points in the pelvis frame (`T_base_cam` of the calibration).
3. Principal axes of those points: long axis, width axis, normal. Points more than 6 mm off the plane are dropped.
4. The end toward the robot (smaller x) is the one to pinch. Under it, and 2 cm in from it, the highest thing seen
   that is not the tag gives the air under the tag.
5. The box: `estimate_box` of the repository, on the 640x480 depth.

The depth camera smears a tag's front edge down to about 2 cm under it, so a tag that hangs free reads 1.5-2.5 cm
of air. `pinch_tag.py` therefore asks for 1.2 cm (`--min_gap`), not for the 2 cm the lower finger needs.

## Planning the pick (`pinch_tag.py`)

- Grasp point: of the tag's four edges, the one that faces the robot; its middle; fingertips 1.8 cm in.
- Hand: two ways are tried. In the tag's plane; or level and straight ahead, only rolled to the tag's slope (the
  pads then meet the paper up to about 20 deg askew). A tag tilted less than 15 deg is taken as level. Each way
  also 15 and 30 deg from either side.
- The Dex1-1's fingers slide on a rail across the level hand (hand y axis). For a flat tag the hand is rolled 90 deg.
- Path: 9 cm ahead of the grasp point, in, close, 8 cm straight back out, 5 cm up.
- Gripper opening: 80 mm first, then 60, 45, 30 if the open fingers would touch the table.
- Refused, and nothing moves, when: fingertip error above 4 mm, rotation error above 4 deg, the gripper lower than
  1.2 cm above the table, the left fingertips nearer than 2.5 cm to the gripper, less air under the tag than asked.

Then, as `attach_tag.py` does: tag centre 15 mm above the middle of the box top with the nose 15 deg down; the
left rubber fingers hold it down 1.5 cm ahead and left of the middle; the gripper opens 12 mm, backs out 7 cm and
rises; the left hand leaves; the closed fingertips press the middle 50 deg nose down for 0.5 s.
`--no_left_tack` and `--no_press` leave those parts out.

## Corrections measured on the robot (12/19)

| What | Value | How it was found |
|---|---|---|
| The camera sees things more to the right than the right arm reaches them | 3.5 cm, `--cam_dy 0.035` | the gripper stopped in front of a tag twice: seen at y -25.0 / -25.3 cm, by its joint angles at -21.4 / -21.9 cm |
| The arm hangs lower than commanded | 1.1 cm with the hand 28 cm ahead; the camera reads 0.7 cm higher than the joints; `--dz 0.005` | the same two stops |
| Gripper zero | closed read 0.034 rad with a gap between the fingers; after the staff's calibration 0.001 rad | paper fell out of the closed gripper before, held after |
| Closed command | 0.05 rad, the organizers' lower limit (`--close_rad`) | held the paper once |

The 3.5 cm were measured on the right arm only. The camera's sideways place on the head is nominal, not calibrated.

## Where the tag may be

Offline sweep with `reach_map.py` (480 cases, hand straight ahead, table 7.3 cm below the pelvis). Positions are in
the arm's frame; the camera reads 3.5 cm more to the right.

| Tag edge above the table | Plans |
|---|---|
| 4 cm | nowhere: the gripper's housing touches the table |
| 6 cm | x 28-36 cm ahead, y 14-26 cm to the right |
| 8 cm | x 28-38 cm, y 14-26 cm; at 40 cm up to y 22 cm |
| 10 cm | x 28-40 cm, y 14-26 cm |

The slope of the tag (0, 25, 50 deg) changes little. Height decides: put the edge 8-10 cm above the table.
The box must stand within 36 cm ahead for the left hand to reach its top (33 cm planned with room).

## Running it

```bash
python scripts/yolo_tag/pinch_tag.py                 # measure and plan, nothing moves
python scripts/yolo_tag/pinch_tag.py --run           # asks "move?", then before every segment: Enter, or q to stop
```

With `--run` the robot must stand in its motion mode (`rt/arm_sdk`); the hands are raised by the sides first
and go back that way. The Dex1-1 service must be running. Before answering `y`, compare the printed `box:` line
with the table, and after `to_tag` look whether one finger is above and one below the tag.

## Open

- The lay, hold and press part on the robot.
- Whether 0.05 rad holds a single sheet every time; a stiffer gripper gain is the next thing to try.
- The pull is straight back, not along the tag: a tag turned 20 deg or more comes out of the slit askew and can
  take the cup with it.
- One fixed table height in `tag_measure.py` (`G1_TABLE_Z`); the robot stood up to 1 cm differently after restarts.
