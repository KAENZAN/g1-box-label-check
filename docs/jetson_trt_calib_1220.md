# Jetson: TensorRT policy server, head-camera calibration, recording (12/20)

What was done on the Jetson AGX Orin on 12/20, and what to change in the commands of `docs/demo_runbook.md`.
Nothing here has been confirmed on a full demo run; way A was started and stopped by hand after two shows.

## 1. Policy on the Jetson (TensorRT, from `vla-jetson-deployment`)

`xvla_pinch_v3b_001500` converted with `xvla/xvla_trt.py` (LeRobot 0.7.1 venv), **one real camera view, the other two
zero-padded** (the checkpoint's config lists `image`, `image2`, `image3` and an 8-d state, as the pretrained base does; the
robot sends the head camera and 14 arm angles). Export with a one-camera sample (`--samples`), else the engine expects 3 real views
and the server answers `number of camera views differs from the engine's`.

| | |
|---|---|
| engines | `vlm_ctx_fp16` 1.1 GB, `denoise_fp16` 0.58 GB |
| latency, 5 denoising steps | 72 ms (vlm 16 ms + 5 x 11.3 ms); 83 ms per request through the ZeroMQ server |
| accuracy vs PyTorch fp32 | action cosine 0.963 (reference is 10 steps, engine 5) |
| in a run | `show (policy): answers after 1.0 control steps on average (max 1)` |

Serve on the Jetson itself: `policy_server_trt.py --ckpt <model> --engines <dir> --denoise_steps 5`, then `--server tcp://127.0.0.1:5555`.

## 2. Table / camera calibration (`robot_run.py calib`, table clear)

`configs/calib_jetson_1220.json`, fitted with `--table_z -0.073`:

| | |
|---|---|
| tilt correction | **4.05 deg** (4.92 deg on the first run) |
| height correction `dz` | -0.4 cm |
| table from the depth camera | -6.9 cm vs pelvis (given -7.3): "Fine" |
| plane inliers | 46839 |
| `T_base_cam` translation | (0.0537, 0.0175, 0.4696) m |
| K | fx 606.2, fy 605.3, cx 329.3, cy 247.7 (640x480) |

Use it with `--calib configs/calib_jetson_1220.json`; `--table_z` stays -0.073 (the fit was made with it). Without it the
box centre is computed with the model's nominal camera pose, which is about 4 deg off.
With the box on the table, `estimate` then read the table at -7.5/-7.6 cm.

## 3. Things that went wrong on the Jetson, and the fixes

| Seen | Cause | Fix |
|---|---|---|
| Arms shake from the first move (`raise_to_ready`) | `robot_run.py` defaults to `--mode debug` (`rt/lowcmd`, for a robot hanging on the gantry); a standing robot needs `--mode motion` (`rt/arm_sdk`) | add `--mode motion` to `$R` |
| `Unrecognized option 'crf'` / `BrokenPipeError` at the first recorded frame | the Jetson's ffmpeg is a stripped build: no libx264, no `scale` filter | `video.py`: without libx264 `VideoWriter` writes jpg frames into a folder named like the mp4 (so the recorder's rename to `_failed.mp4` still works) |
| "outside the working zone x 0.27-0.38" | the runbook's "33 cm" is from the hip motor centre; the printed x is in the pelvis frame | put the box where `estimate` prints x about 0.33, y within 1.5 cm of 0, a corner toward the robot |

`$R` for the Jetson, from 12/20:

```bash
R="python scripts/robot_run.py --iface end0 --mode motion --camera remote:192.168.123.164:5601 --calib configs/calib_jetson_1220.json --table_z -0.073"
```
