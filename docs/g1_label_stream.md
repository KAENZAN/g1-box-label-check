# G1 label reader for Challenge 3

Run from the repository root. This opt-in CPU reader leaves the simulator,
scripts/read_label.py and the controller unchanged. It never sends motion commands.
Use one stationary box per stream, with one face or two adjacent faces visible. The controller owns box identity,
side selection, view quality and the reset between views.

## Install and smoke test

Use a separate environment so the existing team's OCR environment stays intact.

```sh
python3 -m venv .venv-label
. .venv-label/bin/activate
python -m pip install rapidocr==3.10.1 onnxruntime numpy opencv-python PyYAML pytest
python -m pytest -q tests/test_g1_label_stream.py
python scripts/g1_label_stream.py --images face.png other.png
python scripts/g1_label_stream.py --video stationary.mp4
python scripts/g1_label_stream.py --camera 0 --roi 100 80 480 400
```

Use your own image paths and measured pixel ROI. Warm up with an image before
disconnecting the network. Check the RapidOCR logs for PP-OCRv6_det_small.onnx
and PP-OCRv6_rec_small.onnx and repeat with networking off. The wheel or its
cache must contain the model files. To compare with the installed repository
backend use --model repo in the team's original OCR environment.
On Jetson, verify wheels for the actual Python, ARM64 and JetPack versions.
No TensorRT acceleration is assumed. Measure processing_ms on device.

## ROS 2

Source the robot's ROS environment, use its Python version and a venv with
--system-site-packages. Ensure rclpy, sensor_msgs, std_msgs and cv_bridge
import together with cv2 and numpy. Keep the NumPy ABI compatible with cv_bridge.
Use ros2 topic list -t to find the raw sensor_msgs/msg/Image topic.

```sh
python scripts/g1_label_stream.py --ros /camera/color/image_raw --topic /g1/label_ocr
# In a second sourced shell
ros2 topic echo /g1/label_ocr
```

The input topic above is an example. Use increasing header stamps. The subscriber
uses best effort with depth one and skips duplicate/out-of-order stamps.
The output is std_msgs/String containing JSON. Reject stale timestamps upstream.
Start a fresh process for each stable face or reuse the Python API below.
Camera/video timestamps are host read times. For video replay they are not PTS.

## Controller integration

For lower startup cost, load the model once. From the root with scripts on
PYTHONPATH, call the following for each physical face after settling. Supply
fresh BGR arrays cropped to that face using the robot's box geometry.

```python
import g1_label_stream as reader

ocr = reader.engine("v6")
catalog = reader.lc.load_catalog("configs/catalog.yaml")
table = reader.table_color()  # venue table from configs/sim.yaml, None to ignore

def read_face(frames):
    votes = reader.Votes(3)
    for frame in frames:  # bounded sequence, reset on motion or tracking loss
        record = votes.push(reader.inspect(frame, ocr, catalog, table=table))
        if record["confirmed"]:
            return record
    return {"status": "retry"}

# New dictionary for each box, filled by the controller.
records = {}
# records["front"] = read_face(front_frames)
# Repeat for right, back and left, with independent observations.
print(reader.check_box(records, catalog))  # unsure until all four are verified
```

- The white rectangle heuristic assumes white paper on cardboard. More than two
  candidates require a tighter ROI. Without a rectangle the entire ROI is read.
  Never pass an unsegmented multi-box scene. quad is relative to the ROI.
- rotation_cw describes the patch correction. conf gives per-field scores.
  quantity is numeric, with the original counter available in lines.
  A name_only result such as iPhone is useful for display only.
- Still images are independent. Streams require --votes 3 consecutive agreeing
  candidates by default, with all three fields and --threshold 0.8.
  A missing detection or retry clears the streak for that face. Identical labels
  cannot distinguish faces. Reset votes at every view change.
- Only use {"status":"verified_blank"} when an independent full-face visibility
  check positively confirms a bare side. OCR silence alone never certifies blank.
  Without that evidence, leave the face missing and reacquire.
- Save one trusted record per physical face under front/right/back/left in one
  JSON object. Run python scripts/g1_label_stream.py --box records.json.
  The shared label_check.decide returns accept with a tag, reject, no_tag or
  unsure. Validate the physical tag separately with scripts/read_label.py --tags.
  Never actuate from a single frame, name_only or a stale decision.

## Table colour

The venue table is grey (#A0A4A4, visual.table_color in configs/sim.yaml), not
covered by a white cloth. It is as unsaturated as label paper, so it passes the
white threshold and a label that reaches the table merges with it and is lost.
The command line therefore removes table-coloured regions that reach the ROI
border before looking for rectangles. Brightness within 25 % of the table colour
counts, which covers the simulator's 0.85 to 1.15 gain.

```sh
python scripts/g1_label_stream.py --images face.png --table-color "#A0A4A4"
python scripts/g1_label_stream.py --images face.png --table-color none
```

Without the option the colour comes from configs/sim.yaml. The Python API
ignores the table unless inspect or patches receives table=reader.table_color().
White paper that the table surrounds on most of its outline is a shipping card
lying on the table, not a box label, and is skipped. Read cards with --tags.
Even so, prefer a --roi that covers the box face only: it keeps table, cards
and background text out of the frame. A shaded label enclosed by its box face is kept even when it is as dark as the
table. A label darker than 1.25 times the table that touches it is still lost,
and so is one on a white box. Measure the colour on the robot's camera under
venue lighting and pass it if it differs. Shipping cards (--tags) are unchanged.

## Two visible faces

One label retains the original flat result. Two quadrilaterals produce
status=multiple with two independent entries in labels. Each has its own
quad, box_id (string), face, lines and field scores. More than two returns
empty labels. Crop to a single box before calling inspect.

The reader corrects paper crops to 600 by 400, excluding long strips. It
removes 箱 headers before field parsing. A matching original crop can recover
a faint header. Only P- followed by three ASCII digits is eligible. Unknown
well-formed numbers remain unchanged for disagreement and no_tag decisions.
No quantity is replaced with a catalogue value.

In streaming mode read confirmed on each child, never on the multiple parent.
Children vote only for distinct adjacent faces with a common printed box ID.
With missing headers use separate physical ROIs and the single-face API.
Keep a fresh records dictionary per tracked box and use physical face keys.
After a view change reset Votes, retaining previously verified records.
When an existing face changes, reacquire it before replacing its record.
Use the printed face names as cross-checks against the controller's pose.
Do not infer that an unseen face is blank.

The sharpness field is Laplacian variance on the original crop. Calibrate
--min-sharpness on actual camera frames. Default zero rejects flat patches.
A rejected patch returns retry with reason=blur. It cannot confirm a face.

For face-up shipping cards run:

```sh
python scripts/g1_label_stream.py --tags --images cards.png
```

The raw_tags list contains all scan_tags results. The tags list requires a matching catalogue destination, sufficient confidence and no edge flag. Check
at_edge, destination and part number before selecting a card. Coordinates
are relative to the ROI. Overlapping cards in cups need a clearer view.

## Validation scope

CPU smoke test on two supplied photos at four right-angle orientations each:
緑茶ティーバッグ / P-101 / 20袋 and iPhone (name_only). Photos are excluded.
These eight transformations are not eight independent scenes. Before deployment
verify glare, blur, partial labels, all catalogue entries, blank sides, distractors,
camera timestamps, throughput and ROS 2 transport on the actual G1.

Additional CPU checks on four real photos included a two-face view of
box 6 (left and front, both P-303 / 10本), two single views of its left
face and box 5 (back, P-202 / 50個). These are still-image checks only.
