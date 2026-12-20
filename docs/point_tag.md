# Point at the matching shipping tag

Last step of the label check. Labels agree: one hand points at the tag (荷札) with the box's 品番, without touching it.
Labels disagree: the box is put aside or handed over as before (`--on_reject`). Not sure / no such tag: no motion.

**Simulation and offline planning only (12/20); not run on the robot yet.**

## Where the tags lie

Flat on the table, their middle 50 cm from the pelvis axis, seen from the robot from left to right:

| 品番 | angle | x ahead, y to the left | hand |
|---|---|---|---|
| P-303 | +20 deg (left) | 47 cm, +17 cm | left (rubber hand) |
| P-202 | 0 deg | 50 cm, 0 | right (gripper), over the box |
| P-101 | -20 deg (right) | 47 cm, -17 cm | right (gripper) |

The places are measured with a tape and entered in `configs/sim.yaml` `point` (`distance`, `angles`); the camera does not
look for the tags. The distance counts from the **pelvis axis** (as every x in this repository), not from the belly or
the table's edge.

## The motion

- It starts in the ready pose, where every show ends (scripted and policy), and is one curve without a stop: the hand
  rises, goes out, holds 3 s and returns on the same path.
- The three motions are planned before the arms move ("prepare"). After the decision the prepared one is used as it is
  while the box stands within about 2 cm of its spot; otherwise it is planned again (a few seconds).
- The whole path keeps 2.5 cm to the box (any yaw), 2 cm to the table, the body and the other arm; if that is not
  possible nothing moves and the reason is printed. The tags are not obstacles; the finger stops 4 cm or more above them.
- The box hides the middle tag from the robot's side, so the finger aims at P-202 from above the box, about 20 cm away.
- Ctrl-C while pointing: the hand goes back on the path it came.

## Voice

Japanese clips on the robot's own speaker (`src/g1_box_flip/robot/voice.py`, `assets/voice`), no network needed:

- labels agree: 「ラベルを確認しました。内容は、すべて一致しています。」; labels disagree: 「ラベルを確認しました。内容が一致しないため、この箱は、仕分けから外します。」 (at the start of the hand-over when the policy still
  holds the box); not sure: nothing;
- finger at the tag: P-101 「このお荷物は、東京センター行きです。」, P-202 「…大阪センター行きです。」, P-303 「…福岡センター行きです。」 (`point.city_clips`).

Try it without any motion: `python src/g1_box_flip/robot/voice.py --iface end0 match tokyo osaka fukuoka mismatch`. It also
prints the speaker's volume. No sound changes nothing in the motions; `--no_voice` turns it off.

## On the robot

```bash
R="python scripts/robot_run.py --iface end0 --mode motion --camera remote:192.168.123.164:5601 --table_z -0.073"
python scripts/robot_run.py --dry_run --table_z -0.073 point --part all     # plans only, no robot
$R point --part P-303                                                       # one tag, no label check; box on its spot
$R point --part all
$R faces --routine show --ocr_cmd "<python> scripts/read_label.py --server tcp://127.0.0.1:5560"   # the whole pipeline
```

Without `--yes` the routine asks before it points, which is a pause; with `--yes` the hand goes on by itself after the last face
is read.
