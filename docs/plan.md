# Execution plan

## Before the event

**12/17 - done (on placeholder boxes)**: Isaac scene with the venue robot, the four scripted experts, the
rule-based routine with depth estimate and OCR, LeRobot data pipeline, X-VLA fine-tune and closed-loop
evaluation, DAgger-style data.

**12/18 - the official spec arrived** ([task_spec.md](task_spec.md)): 12.5 cm cube of 300 g or less, labels
(品名 / 品番 / 数量) on 1-4 side faces only, three tags chosen by 品番, hook-and-loop dot on the top.
- Done: `main` reworked to the spec (scene, labels, tags, label check, routine over four side faces,
  catalog); experts re-validated on the new box; `main` / `model/*` branch split.
- Done: base dataset on the new box, both gripper sides, plus a rotation / straighten top-up
  (5,631 episodes). Model bake-off (`model/bakeoff`, `docs/models/bakeoff.md`): X-VLA chosen.
- X-VLA long run (30k steps, `model/xvla`): 80% per primitive (right), 70-80% at 20k on both sides;
  chained four-face run 2/8. The misses are rotations where the hands hesitate and back off.
- Running: DAgger data from that policy on both sides, then a fine-tune round (v2).
- Next, shared: when the organizers post the photos of the tag and the box top, match the sim look
  and test `scripts/read_label.py` on them; dry run of the on-site tools (`robot_run.py --dry_run`,
  policy server over SSH, `probe_policy.py` on photos).
- Pack: workstation reachable remotely, laptop with a GPU as backup, rubber pads for the gripper and wrist.

## On site (~16 thirty-minute slots)

| Slots | Content |
|---|---|
| 1 | Confirm which robot we get (Dex1-1 or Manmaru gripper), **which arm has the gripper** (set `robot.hand_side` in `configs/sim.yaml` or pass `robot_run.py --hand_side`: it selects the expert contact geometry, the gravity model, the gripper topic and the task string the VLA gets; the VLA is trained on both sides) and the camera model. Close the Dex1 (`fold_thumbs` sends q = 0; check the gains in `G1Arms.set_gripper`). Check that the arms hold still at the ready pose: the gravity feed-forward models the Dex1 (0.19 kg, from Unitree's USD) and the bare wrist (`kinematics.py`); if an arm drifts, the real masses differ (`--no_gravity_ff` turns it off). Set the gantry so the table top is −3..+1 cm from the pelvis (best −1 cm; with the bare wrist the pull-back is weakest on low tables). `robot_run.py calib` with the table clear (pitch/roll/height from the table plane), then `estimate` with a box of known size at a marked spot (checks the rest). E-stop and speed-limit check |
| 2 | `robot_run.py --dry_run expert --prim ...` then real `expert` runs of each primitive on the estimated box: reach, contact, friction (gloves?) |
| 3 | Fill `configs/catalog.yaml` from the three real tags; photograph real labels and run `scripts/read_label.py` on them. `faces --executor expert --ocr_cmd ...`: the whole check rule-based; this is the guaranteed demo path |
| 4–6 | `faces --executor vla` / `policy` per primitive: zero-shot VLA; every run is recorded (`--record`) |
| 4–9 | Record real expert demos with `--record` (each primitive run on the depth estimate is one episode, no teleop needed); co-fine-tune remotely at ~9:1 sim:real |
| 10–13 | Evaluate the co-fine-tuned model; `faces --executor auto` (VLA with expert fallback) |
| 14–16 | Integrate the tag-attach and reject motions (they get the tag id from the decision); full-flow rehearsal |

**Hand-over (12/19, `feat/turn-release`)**: both hands lift the box, the waist turns 90 deg left or right, the box drops
into a larger box. Plan, decisions and on-site steps: [turn_release.md](turn_release.md).

## Needed from other team members

- **Orin owner**: the policy runs on a GPU laptop or this workstation; the Orin can run the robot-side client (`robot_run.py`). Please confirm who brings a laptop with a discrete GPU and whether the workstation is reachable remotely.
- **Tag attach / reject owner**: the decision (`routine.json`: accept + tag id and destination, reject,
  unsure) is the hand-over; the box is left pulled back in the rotation zone, squared to the robot.
  The hook-and-loop dots are 20 mm across: the tag has to land within about 1 cm of the top centre
  (a teammate's sim run missed by 1.8-2.6 cm in 2 of 6 trials), so locate the box top before pressing.
- **Model branches**: see the README (Branches) for the interface and the numbers to report.

## Inference on site (no GPU at the venue)

- The policy server (`scripts/policy_server.py`) runs on this workstation or a team
  laptop with a GPU. Measure one request (1 image + 14 joint angles) on the laptop before the event.
- Serve X-VLA with `--dtype bfloat16 --denoise_steps 5`. Measured on the workstation (GPU shared with
  other jobs, one request): fp32 / 10 steps 301 ms, bf16 / 5 steps 98 ms, bf16 / 3 steps 58 ms. The
  64-episode eval does not drop: 80%, 83% and 81%. The checkpoints hold fp32 weights; the precision is
  only an inference setting, no retraining.
- The robot side talks ZeroMQ to `tcp://HOST:5555`. From the venue, forward the port over SSH
  (`ssh -N -L 5555:127.0.0.1:5555 user@workstation`, via a jump host or Tailscale), so the server keeps
  listening on 127.0.0.1 only.
- The robot never waits for inference after the first chunk (`policy_io.AsyncChunkExecutor`): the next
  chunk is requested 4 steps before the current one runs out and aligned to the steps that passed
  since its observation; X-VLA chunks are 30 steps (1 s) and are run whole.
- If the link is down, `faces --executor expert` runs everything rule-based on the robot side.
