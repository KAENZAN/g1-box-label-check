# Deployment: what runs where, and how the TensorRT engines are made

The robot program and the policy server are separate processes that talk over the network. This page maps them to
files. For the day-of procedure (commands, order, what to check) see `docs/demo_runbook.md` and `docs/deploy_vla.md`.

## The processes

| Process | Runs on | File | Talks to |
|---|---|---|---|
| **Robot program** (the only one that moves the robot) | the Jetson AGX Orin, or any computer on the robot's network | `scripts/robot_run.py` | the robot (DDS), the camera, the policy server, the label reader |
| Robot interface: 250 Hz command thread, speed and joint limits, vertical guard over the table | inside the robot program | `src/g1_box_flip/robot/g1.py` (`G1Arms`, `ArmCommandShaper`), `robot/zguard.py` | `rt/lowstate` in, `rt/arm_sdk` (standing robot, `--mode motion`) or `rt/lowcmd` (gantry, `--mode debug`) out, through `unitree_sdk2py` (CycloneDDS) |
| Routine: arm raise and lower, the four faces, depth check, recovery, decision | inside the robot program | `src/g1_box_flip/robot/routine.py`, `robot/rise.py` | |
| **Policy server**, PyTorch | a computer with a GPU | `scripts/policy_server.py` | ZeroMQ REP, `tcp://<host>:5555` |
| **Policy server**, TensorRT (on the Jetson) | the Jetson | `deploy/jetson/xvla/policy_server_trt.py` | same ZeroMQ protocol, drop-in for the one above |
| Head camera server | the robot's own computer (PC2), which has the camera | `scripts/head_camera_server.py` | TCP port 5601; the robot program reads it with `--camera remote:<PC2 address>:5601` (`robot/camera.py`, `RemoteCamera`) |
| Label reader (OCR) | the Jetson, CPU | `scripts/read_label.py` (one run per face), `src/g1_box_flip/perception/label_check.py` | called by the robot program (`--ocr_cmd`) |

Camera sources of `robot_run.py --camera`: `realsense` (camera plugged into this computer), `remote:<host>:<port>`,
`teleimager:<host>:<port>`, `opencv:<device>`, `none`.

### Is there a ROS node?

No node controls the robot or serves the policy: the robot is commanded directly over DDS by `G1Arms`, and the policy
server is a ZeroMQ socket. The one ROS 2 node in the repository is optional and only reads labels:
`scripts/g1_label_stream.py --ros <sensor_msgs/Image topic> --topic /g1/label_ocr` subscribes to a camera image and
publishes the OCR result as `std_msgs/String` (see `docs/g1_label_stream.md`). It is not on the demonstration path.

## Making the TensorRT engines for the final model

Measured on a Jetson AGX Orin 32 GB (JetPack 7.2.2, MAXN, `jetson_clocks` on): **83 ms per request** for the final
checkpoint `xvla_pinch_v3b_001500` with TensorRT FP16, 5 denoising steps and one camera (PyTorch bf16: 181 ms).
The policy asks for the next chunk 133 ms before the current one ends, so 83 ms keeps the arms from waiting.
Full table and method: `deploy/jetson/results/benchmarks.md`.

The checkpoint's config lists three camera slots (inherited from the X-VLA base model) but the robot sends one image.
The export has to know that, or the server rejects every request; `build_1cam.sh` does it with a one-camera sample.

On the Jetson, in a LeRobot 0.7.1 environment (setup: `deploy/jetson/docs/setup.md`), from `deploy/jetson`:

```bash
cd deploy/jetson
# 1. checkpoint: hf download borisww/g1-box-turn-sim --repo-type dataset --include "models/xvla_pinch_v3b_001500/*" --local-dir <dir>
# 2. one-camera sample -> ONNX export -> TensorRT build -> benchmark (the engines are written to OUT)
CKPT=<dir>/models/xvla_pinch_v3b_001500 OUT=<engine dir> PY=<lerobot-0.7.1 venv>/bin/python xvla/build_1cam.sh
# 3. serve (the checkpoint is still read for its tokenizer, image resize and normalization)
python xvla/policy_server_trt.py --ckpt <checkpoint> --engines <engine dir> --denoise_steps 5 --host 127.0.0.1 --port 5555
# 4. check: reply of shape (1, 30, 14), finite, timing
python xvla/ping_server.py --port 5555 --n 5
```

Then run the robot program against it (`--executor vla --server tcp://127.0.0.1:5555`, `docs/demo_runbook.md`).
`.onnx` and `.engine` files are not in the repository; they are built on the device.

## What else is in `deploy/jetson/`

Benchmarks of GR00T N1.7 and pi0.5 on the same board (`groot/`, `pi05/`), the power-supply problem found on the way
(`docs/power.md`: a 45 W adapter hard-resets the board under MAXN; use 90 W or more), and
`docs/system_design.md`, a time-ordered design of the Jetson side as it was planned on 12/18 (its timings are for the
earlier box-turning primitives, not the current fingertip-pinch show).
