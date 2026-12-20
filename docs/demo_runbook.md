# Demo day runbook: turning the box and reading its four faces

Written in the night of 12/19 from simulation results. **Nothing in the "sim" column has been confirmed on the
robot.** Results and reasoning: issue #35. Tag attaching: `docs/attach_tag.md`, `docs/yolo_tag.md`.

## 0. First test on the robot, step by step

Everything from the repository folder on the Jetson, on `main` (`git pull`). The robot answers each move with a
question; press Enter to go on, Ctrl+C to stop. Keep the staff with the e-stop next to it.

```bash
R="python scripts/robot_run.py --iface end0 --mode motion --camera remote:192.168.123.164:5601 --table_z -0.073"   # 12/19 value, no calibration on 12/20
```

(`end0` and the camera address are the ones the YOLO tag route uses on this robot; `scripts/head_camera_server.py`
has to run on PC2 as for that route.) **`--mode motion` is required on a standing robot**: the default `debug` mode
(`rt/lowcmd`, for the gantry) shook the arms on 12/20 (PR #64, `docs/jetson_trt_calib_1220.md`). The policy server can also
run on the Jetson itself with TensorRT (83 ms per request, same document).

1. **Robot standing, arms hanging.** No calibration: the table height is the 12/19 value, -0.073, and the camera
   pose is the robot model's. (The depth camera saw the table at -5.6 to -6.9 cm on 12/20. Sim with the table really at
   -5.6 and -0.073 given: way A 8/8, way B 8/8.)
2. **Camera sideways check and box place**: one box on the centre line, a corner toward the robot, placed so that
   `$R estimate` prints **x about 0.33** (pelvis frame, not the hip motor) and y within 1.5 cm of 0; about -0.035: add
   `--cam_dy 0.035` to `R`.
3. **Scripted turn (way B), one box**: `$R --record data/real_b faces --routine show`.
   No model involved: this checks the arms, the gripper and the table height.
4. **Policy server** on the GPU machine (section 3), then **way A, one box**:
   `$R --record data/real_a faces --routine show --executor vla --vla_prims show --server tcp://<gpu-ip>:5555`
5. Send the printed output and the `data/real_a`, `data/real_b` folders (zip) to issue #35, also when it worked.
   Then run 3-4 boxes in a row with the way that worked.

## 1. Before anything moves

| Check | Value | Why |
|---|---|---|
| `--table_z` | **-0.073** (12/19 value; no calibration on 12/20) | The scripted motion plans the hands from this number. At -0.073 the left hand reaches the box only up to about 34 cm ahead: keep the box at 31-33 cm. The robot stood up to 1 cm differently after restarts. The tape measure of 12/19 gave -0.048; the policy was trained mostly around that height, a round of low-table data is in training (issue #35). |
| Box at the start | centre 33 cm ahead of the hip motor centre (**31 cm if the table is 6 cm or more below the pelvis**), on the centre line, **a corner toward the robot** | The policy turns a box that starts square on too little (26-42 deg of 45). From the diagonal it is at its best. |
| Free space | nothing within 15 cm of the box's left and right side | The hands come in from the sides. |
| Camera sideways offset | put the box on the centre line, run `estimate`: the printed centre y should be within 1.5 cm of 0. If it reads about -0.035, add `--cam_dy 0.035` to every command | PR #50 measured the camera 3.5 cm to the right of where the right arm reaches. Uncorrected, ways A and B push the box sideways before every show. |
| Gripper | zero point calibrated (staff did it on 12/19) | Before it the fingers did not close (PR #50). |
| Arms at the start | hanging is fine | `robot_run.py` raises hands that are below the table top at the sides first, then to ready (a straight move took the fingertips through the table edge, computed 12/20), and lowers them the same way at the end. Keep 60 cm free on both sides. |

## 2. Three ways to show the four faces, best first

| | Command (after `$R`, step 0) | Needs | Sim result |
|---|---|---|---|
| A | `faces --routine show --executor vla --vla_prims show --server tcp://<gpu>:5555` | policy server | **15 of 16 boxes at the venue height** with `xvla_pinch_v3b_001500` (12/20, two seeds), 26-29 s per box |
| B | `faces --routine show` | nothing else | **8 of 8 boxes at the venue height** (12/20, depth noise on, 30 s per box; settings now the defaults) |
| C | `faces --routine show --executor vla --vla_prims show --blind --server tcp://<gpu>:5555` | policy server only | 6 of 8 boxes at the venue height in the routine (`xvla_pinch_v3b_001500`, 23-27 s per box; 29 of 32 in the chained test). A face is repeated when a turn stops short |

A: the policy does every show; before each one the depth camera measures the box. A turn that stopped more than
12 deg short of the diagonal is finished by the scripted motion, and a box more than 3.5 cm off the spot is put
back first. The picture of a face is the frame in which both hands are level and as close together as on a square
box. If a show gives no picture and the box then stands square, the scripted motion reads that face; if the box
was turned on, a fifth show brings the missed face round again.

B is the fallback if the policy misbehaves on the robot. C does not use the depth camera at all.

Add `--ocr_cmd "<python> scripts/read_label.py"` (or the team's reader) to read the labels and decide, and
`--record data/real_faces` to keep recordings (on the Jetson the frames are saved as jpg: no libx264).

**Faster OCR (12/20, Jetson):** the command above starts Python and loads the OCR models for every face (1.6 s, of which
the reading is 0.2 s). Start the resident reader once, in the OCR venv, and give the routine the light client:

```bash
<ocr-venv>/bin/python scripts/ocr_server.py --port 5560 &                         # once; "ocr ready in ~1 s"
--ocr_cmd "<python with pyzmq> scripts/read_label.py --server tcp://127.0.0.1:5560"   # per face: 0.27 s
```

**Key frames during the show (12/20).** The policy path no longer depends on one frame. From step 40 to 150 after the arms
leave ready, every step where both hands hold the box is offered to a frame bank (`perception/show_frames.py`): the 3
most level frames (palm-line yaw within 12 deg, smallest hand-level error) and, per 10 deg of yaw up to 55 deg, the stillest
oblique frame. The box yaw comes from the palms (`box_yaw_from_palms`; checked on the 12/20 recordings: 0 +- 3 deg while
held, 5 -> 24 deg in the last 25 steps of the turn out). What changes:

- no level frame in the read window (before: the show was dropped and repeated): the least turned key frame is read, cut out with its own yaw;
- first read incomplete (no label, or 品番 / 品名 / 数量 missing): up to 4 more frames of the same face (level first, oblique up to 30 deg)
  are read and merged: the 品番 most reads agree on, then the most complete read; `routine.json` keeps them in `key_frames`;
- the face beside the shown one, on the oblique frame with two faces in view, is read as an attempt (`reads_adj`). The head camera
  looks down ~60 deg, so both faces are very oblique (cos 0.22 / 0.27 at 45 deg; a flat near face is 0.40) and the text is
  squeezed 4x: expect few reads. It joins the decision only when its header names a face no near read has and its 品番 agrees with
  the near reads, so it can complete the set of faces but cannot make labels disagree.

**Labels disagree: hand the box over (PR #33, 12/20).** `faces ... --on_reject hand_over --reject_side left|right --reject_speed 0.5`
(`--mode motion` and `--calib`, which `$R` has). While a policy show holds the box, its face is read on level frames through the
OCR server (back to back, up to 8, printed as `live read sideN #i`); when 2 reads agree on the 品番 (and more than half of them)
and `decide()` says reject, the policy stops and the box goes straight on from the hands: up 5 cm at once (planned in ~0.3 s by
a planner process), the carry to 10 cm above the table in front planned meanwhile and blended into the waist turn (90 deg), lowered
into the larger box at 0.33 m to that side, let go, waist back, ready. The tail of the motion is planned once at the start (~20 s,
in the background). Robot 12/20: done twice, first command 0.7-0.9 s after the decision. `--yes` does not ask; without it one
question. Ctrl-C with the box in the hands: it stops and keeps holding until Enter. A reject found only after the box is put down
falls back to `scripts/turn_release.py` (grasp again; often out of reach after a turn out). Default `--on_reject set_aside`.

**Labels agree: point at the matching tag (12/20).** One hand points at the tag with the box's 品番 (left to right: P-303, P-202,
P-101, 50 cm ahead, +20 / 0 / -20 deg). Try it alone first: `$R point --part all` (`docs/point_tag.md`). Not run on the robot.

Without a server the client waits 5 s, then reads in its own process (it needs the OCR venv for that). The OCR input is also
smaller now (`OCR_MIN_SIDE` 520, detector 544: 25% faster, same reads on 28 rendered labels at three view qualities).

## 3. Policy server

```bash
hf download borisww/g1-box-turn-sim --repo-type dataset --include "models/<model>/*" --local-dir data/shared
python scripts/policy_server.py --ckpt data/shared/models/<model> --host 0.0.0.0 --port 5555 --dtype bfloat16 --denoise_steps 5
```

`<model>`: **`xvla_pinch_v3b_001500`** (uploaded 12/20 01:20; pinch_v3 data plus low-table runs, table 4.8-10.8 cm
below the pelvis). Sim, policy alone, four faces in a row: **14 of 16 at the venue height** (7.3 cm below the pelvis;
`xvla_pinch_v3a_000750`: 8 of 16), 29 of 32 at the usual heights. Not run on the robot. Keep `xvla_pinch_v3a_000750`
as the reference.
The server prints `request n: X ms`; one request must come back within about 0.6 s.

## 4. If it goes wrong

| Seen | Likely cause | Do |
|---|---|---|
| Arms reach the box and stand there | old model (`xvla_pinch_a_002500`) | use `xvla_pinch_v3b_001500` (or `xvla_pinch_e_001500`) |
| Hands turn, the box does not follow | too little squeeze | scripted routine: `G1_SIM_SET=primitives.show.squeeze=0.03`; the policy cannot be adjusted |
| A face is read twice or skipped | the turn out stopped short | way A corrects it; in C put the box on the diagonal by hand between shows |
| "outside the working zone" | box too far or too near | put it back at 33 cm |
| Hands too high or too low on the box | wrong `--table_z` | measure the table top against the hip motor centre again |
| Arms jerk or pause between chunks | slow answers from the policy server | the routine prints `show (policy): answers after N control steps` (1 step = 33 ms). Sim with answers 10 steps late: 7 of 8 boxes; keep the server on the GPU machine, not on the Jetson, if N goes above 15 |
| "box not found" | depth estimate failed | the routine now looks at two more frames; with the policy (A) that show goes on without the estimate |
