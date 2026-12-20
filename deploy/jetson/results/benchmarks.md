# Benchmark results

Measured 2026-12-18.

## Test platform

| | |
|---|---|
| Board | Jetson AGX Orin Developer Kit, 32 GB (P3701-0000) |
| Software | JetPack 7.2.2 (L4T R39.2.2), Ubuntu 24.04, Python 3.12, CUDA 13.2 |
| PyTorch | 2.13.0+cu132 (wheel index `download.pytorch.org/whl/cu132`) |
| TensorRT | `tensorrt-cu13` 10.16.1.11 |
| Power mode | MAXN, `sudo jetson_clocks` unless stated otherwise |
| Storage | checkpoints and engines on a USB SSD |
| Power supply | 45 W (undersized, see [../docs/power.md](../docs/power.md)) |

## GR00T N1.7

Isaac-GR00T `main` at `83485ee`. Checkpoint `GR00T-N1.7-LIBERO/libero_10`, dataset `demo_data/libero_demo`,
embodiment `LIBERO_PANDA`, trajectories 0–2 (72 inference steps), `--execution-horizon 8`.
MSE/MAE are unnormalized action error against the demonstration data.

| Configuration | Avg | P90 | Rate | MSE | MAE | Model load |
|---|---|---|---|---|---|---|
| PyTorch | 395.1 ms | 399.6 ms | 2.5 Hz | 0.001621 | 0.013366 | 174 s |
| TensorRT baseline (bf16 full pipeline, 7 engines) | 161.1 ms | 166.9 ms | 6.2 Hz | 0.001503 | 0.013254 | 236 s |
| TensorRT `--execution-profile optimized` (8 engines) | 136.0 ms | 139.5 ms | 7.4 Hz | 0.001491 | 0.013243 | 416 s |
| optimized + `--quantization fp8` | engine build fails | | | | | |
| optimized + `--quantization mixed_nvfp4` | engine build fails | | | | | |

Notes:

- **`jetson_clocks` matters for TensorRT.** The same baseline engines ran at 203 ms without it and 161 ms with it
  (single trajectory for the 203 ms figure). PyTorch was unaffected (392 ms vs 395 ms). It does not persist across
  reboots.
- **Quantization is not available on Orin.** Export and calibration succeed, then 5 of 8 engines fail with
  `Networks with FP8 Q/DQ layers require hardware with FP8 support`. This is a hardware limit of the Orin GPU.
- **Load time.** The optimized pipeline takes about 7 minutes to load. Keep the process resident.
- **Verification step.** `build_trt_pipeline.py --steps ...,verify` reset the board three times (it runs the PyTorch
  reference at full load, which exceeds the 45 W supply). The sweep was run with the ONNX Runtime check skipped
  (`groot/skip_ort_verify.patch`) and the accuracy check above was done with the inference script instead.
  The baseline pipeline's own verify step passed once: end-to-end cosine 0.999991.
- NVIDIA's published Orin reference for the TensorRT full pipeline is 149 ms.

## X-VLA

LeRobot at `11f9967b2`, checkpoint `lerobot/xvla-libero` (879 M parameters), 10 flow-matching steps,
action chunk 30 x 20, `action_mode=ee6d`. Inputs: 2 camera views at 224x224 (plus 2 zero-padded views), 50 text
tokens. **Synthetic (random) images** — these numbers measure latency and numerical agreement, not task success.

| Configuration | Avg | P90 | Rate | Peak GPU rail | GPU memory | Notes |
|---|---|---|---|---|---|---|
| PyTorch float32 (cuDNN off) | ~930 ms | – | 1.1 Hz | 44 W | – | board reset after 3 iterations |
| PyTorch bfloat16, no `jetson_clocks` | 271.1 ms | 272.3 ms | 3.7 Hz | 27.7 W | 3.3 GB | |
| PyTorch bfloat16 | 267.7 ms | 267.9 ms | 3.7 Hz | – | 3.3 GB | |
| TensorRT FP16 (this repo) | 153.5 ms | 153.6 ms | 6.5 Hz | 42.4 W | – | |
| TensorRT FP16, 5 denoising steps (`--steps 5`) | 90.4 ms | 90.5 ms | 11.1 Hz | 42.1 W | – | |

TensorRT breakdown: `vlm_ctx` 26.2 ms (once) + `denoise` 12.7 ms x 10 steps = 127.3 ms.

With 5 steps: `vlm_ctx` 26.2 ms + 12.8 ms x 5 = 64.2 ms. Against the same 10-step PyTorch reference the 5-step
output has cosine 0.999998 and max abs diff 0.0051. This is on synthetic images; task success with fewer steps still
has to be checked in simulation or on the robot. Peak power is unchanged.

TensorRT accuracy (10 steps), same inputs and same initial noise as a PyTorch float32 CPU reference:
action cosine similarity 1.000000, max abs diff 0.0022, mean abs diff 0.00019 (mean action magnitude 0.177).
The export wrappers reproduce LeRobot's own `generate_actions` exactly (max abs diff 0 in float32).

Engine build time: `vlm_ctx` 221 s (1.1 GB), `denoise` 83 s (0.6 GB, built with the GPU capped at 714 MHz).

### How the X-VLA TensorRT split works

LeRobot ships no TensorRT path for X-VLA. `xvla/xvla_trt.py` exports two fixed-shape engines:

- `vlm_ctx`: Florence-2 vision tower + BART encoder, followed by the policy's `vlm_proj` / `aux_visual_proj`,
  positional embeddings and the domain's soft prompt. It outputs the full context token sequence and runs once per
  inference.
- `denoise`: action/proprio/time embedding and the 24-layer transformer over `[action tokens | context]`. Runs once
  per flow-matching step. The domain-conditioned linear layers are baked in for one domain id.

GR00T's main "optimized" trick (hoisting cross-attention K/V out of the denoising loop) does not apply: X-VLA runs
plain self-attention over the concatenated sequence, so the context states change every step. The remaining lever is
fewer denoising steps (measured: 90 ms at 5 steps), which needs validation on the real task.

Limitations of the current export: batch size 1, a fixed number of valid camera views, a fixed domain id, and
`use_hetero_proj=False`. Re-export after changing the checkpoint or camera setup (about 6 minutes).

## X-VLA, team checkpoint for the G1 box task

Checkpoint `xvla_v1` at 30,000 steps from KAENZAN/g1-box-flip-vla (GitHub release `xvla-v1-30k`; LeRobot 0.7.1,
`action_mode=auto`, 14 arm joint targets, chunk 30, one head camera 640x480, 50 text tokens). Checked with that
repository's `deploy/jetson_check`: 8 stored samples with fixed noise and the workstation's chunks. `cos_delta` is the
cosine similarity of the motion (chunk minus current joint angles); their pass level is `cos_delta >= 0.998` and
about 0.01 rad. 65 W supply, full GPU clock. "Per request" includes the CPU preprocessing (image resize, tokenizer).

| Runtime | Steps | Per request | vs workstation, same setting | Notes |
|---|---|---|---|---|
| PyTorch float32 | 10 | 807.9 ms | cos_delta 1.000000, max diff 0.0000 rad | identical to the workstation |
| PyTorch bfloat16 | 5 | 180.9 ms | min cos_delta 0.999558, max diff 0.0078 rad | |
| TensorRT FP16 | 10 | 149.8 ms | min cos_delta 0.998706, max diff 0.0087 rad (vs fp32: 0.999966, 0.0017 rad) | |
| **TensorRT FP16** | **5** | **96.5 ms** | min cos_delta 0.998325, max diff 0.0114 rad | engines alone 73.5 ms: `vlm_ctx` 16.5 + 11.4 x 5 |
| TensorRT FP16 through `xvla/policy_server_trt.py` | 5 | 97.5 ms round trip | same | ZeroMQ on localhost, server `infer_ms` 81 |

Peak GPU rail 41.5 W, no over-current events. Engine build: `vlm_ctx` 220 s, `denoise` 42 s (GPU capped at 714 MHz).

- **The LeRobot version must match the training one.** With the 0.6.2 checkout used for the rows above this
  section, the same checkpoint gave min cos_delta 0.957 and up to 0.12 rad (7 deg) of difference, in float32 too.
  With 0.7.1 (transformers 5.22.2) float32 is bit-identical to the workstation.
- This checkpoint uses one camera view (the other two slots are zero-padded), so `vlm_ctx` is faster than for the
  LIBERO checkpoint (16.5 ms vs 26 ms).
- The robot side of g1-box-flip-vla asks for the next 1 s chunk about 130 ms before the current one runs out;
  97.5 ms stays under that, PyTorch bf16 (181 ms) does not.
- Not done: a run on the robot, and the closed-loop sim evaluation with the engines.

## X-VLA, team checkpoint with one camera of three (`xvla_pinch_v3b_001500`, 12/20)

Checkpoint `xvla_pinch_v3b_001500` (HF dataset `borisww/g1-box-turn-sim`, `models/xvla_pinch_v3b_001500`; LeRobot
0.7.1, chunk 30, 14 arm joint targets). Its config lists three camera keys (`image`, `image2`, `image3`) and an 8-d
state, as the pretrained base does; the robot sends one head camera (`cam_left_high`, renamed to `image` by the
checkpoint's preprocessor) and 14 joint angles.

**Export with a one-camera sample.** Without `--samples`, `xvla_trt.py` traces with a random image for every camera
key of the config: image mask `[True, True, True]`, engines for 3 views, and the server then answers every robot
request with `number of camera views differs from the engine's`. `xvla/make_samples_1cam.py` writes a sample with
the head image only; the export then logs `mask [[True, False, False]]` and the engines take 1 view (the other two
are zero-padded, as in training). `xvla/build_1cam.sh` runs sample, export, build and bench in one go.

Jetson AGX Orin, same setup as above, TensorRT FP16:

| | |
|---|---|
| engines | `vlm_ctx_fp16` 1097 MB (built in 197 s), `denoise_fp16` 579 MB (41 s) |
| engines alone, 5 denoising steps | avg 72.3 ms, p90 72.4 ms: `vlm_ctx` 16.0 ms + 11.3 ms x 5 |
| per request through `policy_server_trt.py` | 83 ms |
| vs PyTorch float32, same input and noise | action cosine 0.963, max abs diff 0.68, mean abs diff 0.14 (mean abs action 0.63); context cosine 1.000 |

- The accuracy row compares the 5-step engines with a **10-step** float32 reference (`bench` computes the reference
  with the checkpoint's 10 steps), so it mixes the step-count change with the FP16 error; the context cosine of 1.000
  says the vision/text part is exact. There are no workstation chunks for this checkpoint, so `check` was not run.
- The sample is random (seeded) pixels and zero joint angles: fine for tracing fixed shapes, not a realistic input.
- `xvla/ping_server.py` sends random requests to a running server (no samples file needed). In a run on the robot the
  policy answered after 1.0 control steps on average (g1-box-flip-vla `docs/jetson_trt_calib_1220.md`).

## pi0.5

LeRobot at `11f9967b2`, checkpoint `lerobot/pi05_libero_finetuned_v044` (4143 M parameters: PaliGemma 3B +
300M action expert), 10 flow-matching steps, action chunk 50 x 7 (padded to 32 internally). Inputs: 2 camera views
at 224x224 (the checkpoint's third, empty camera slot is fully masked), 200 language token slots of which 80 are
valid. **Synthetic inputs**: random images and random token ids (the PaliGemma tokenizer is a gated repo and was not
needed for a latency measurement). These numbers measure latency and numerical agreement, not task success.

| Configuration | GPU clock cap | Avg | P90 | Rate | Peak GPU rail | GPU memory |
|---|---|---|---|---|---|---|
| PyTorch bfloat16, `torch.compile` off | 1300 MHz (none) | 956.1 ms | 958.8 ms | 1.05 Hz | 27.3 W | 8.9 GB |
| TensorRT (this repo) | 714 MHz | 343.3 ms | 343.5 ms | 2.9 Hz | ~21 W (pure-FP16 build) | ~10 GB |
| TensorRT (this repo) | 918 MHz | 280.4 ms | 281.6 ms | 3.6 Hz | 28.6 W | ~10 GB |
| TensorRT (this repo) | 1020 MHz | 261.0 ms | 261.6 ms | 3.8 Hz | 32.6 W | ~10 GB |
| TensorRT (this repo), 5 denoising steps | 918 MHz | 220.4 ms | 221.0 ms | 4.5 Hz | – | ~10 GB |
| TensorRT (this repo), 45 W supply | 1300 MHz (none) | not measured | | | board reset | |
| **TensorRT (this repo), 65 W USB-C supply** | 1300 MHz (none) | **227.8 ms** | 229.2 ms | **4.4 Hz** | 46.5 W | ~8 GB |
| TensorRT (this repo), 65 W USB-C supply, 5 denoising steps | 1300 MHz (none) | 176.5 ms | 177.5 ms | 5.7 Hz | 48.7 W | ~8 GB |

The two 65 W rows (50 timed iterations each, about 10 s) completed without a reset, but tegrastats'
`oc3_event_cnt` rose from 0 to about 2000 during them: the board was signalling over-current the whole time, so
these figures may be throttled and a 65 W supply has no margin. Full-clock breakdown: `vision` 20.8 ms + `prefix`
104.3 ms + `denoise` 10.3 ms x 10 steps. Board input at the peak was roughly 61 W (GPU/SoC 46.5 + CPU 3.1 +
5 V system 11.5).

TensorRT breakdown at 1020 MHz: `vision` 25.6 ms + `prefix` 120.9 ms (both once) + `denoise` 11.5 ms x 10 steps.
The 714 MHz row was measured with 5 timed iterations, the others with 20.

TensorRT accuracy (10 steps), same inputs and same initial noise as LeRobot's `sample_actions` in float32 on CPU:
action cosine similarity 0.999999, max abs diff 0.0015, mean abs diff 0.00051 (mean action magnitude 0.307).
With 5 steps against the same 10-step reference: cosine 0.999698, max abs diff 0.038.
The export wrappers themselves reproduce LeRobot in float32 to 7e-7.

Notes:

- **`torch.compile`.** The checkpoint config has `compile_model=True`, `compile_mode=max-autotune`. On the Jetson the
  first call did not finish compiling after several minutes, so the PyTorch row is with compilation disabled.
- **Load time.** PyTorch: about 5 minutes. TensorRT: 135 s cold from the USB SSD, a few seconds once the files are in
  the page cache; the PyTorch policy is not loaded at all at run time.
- **Power.** PyTorch bf16 stays under the 45 W supply's limit at full clock. The TensorRT engines do not: the first
  full-clock run reset the board, hence the clock caps above.
- **Sizes and build time** (GPU capped at 714 MHz): `vision` 0.8 GB, `prefix` 3.6 GB in 117 s, `denoise` 0.8 GB in
  about 60 s. ONNX export needs about 20 GB of RAM and 10 minutes, most of it loading the float32 model.

### How the pi0.5 TensorRT split works

LeRobot ships no TensorRT path for pi0.5. `pi05/pi05_trt.py` unrolls the joint PaliGemma / action-expert layers by
hand and exports three fixed-shape engines:

- `vision`: SigLIP + projector, all valid cameras in one batch.
- `prefix`: the PaliGemma language model over `[image tokens | language embeddings]`. It outputs the per-layer
  key/value cache (rotary already applied to the keys). The last layer stops after its keys/values, since its
  output is never used.
- `denoise`: time MLP, action projection and the 18 action-expert layers attending to the cache. Runs once per step.

Design points:

- The empty camera slot is dropped. Its 256 tokens are masked for every query and position ids skip them, so the
  result is unchanged and the prefix is 712 tokens instead of 968.
- The 257k x 2048 token embedding table stays outside the engines (`embed_tokens_fp16.npy`, memory-mapped).
- Rotary angles and the sinusoidal time embedding are computed in float64 outside the engines: their arguments reach
  ~1000 rad, where FP16 has a resolution of 0.5.
- RMSNorm is rewritten to divide by `max|x|` before squaring, the attention scale is split across q and k, and the
  MLP product is rescaled, so no intermediate can overflow FP16 (measured ranges: residual 1.6e3, MLP product 3.2e3).
- **The denoise engine is mixed precision.** In pure FP16 the action is wrong (cosine -0.47 after 10 steps, 0.91-0.99
  per step) although everything is finite. Bisecting with TensorRT layer precisions showed that pinning the
  normalisation / elementwise ops or the MLP projections to FP32 does not help, while pinning the attention
  projections (`q/k/v/o_proj`) does: cosine 0.999999 for +1.7 ms per step. A fully FP32 denoise engine costs
  23 ms per step. `vision` and `prefix` are fine in pure FP16 (per-layer K/V cosine >= 0.9999).

Limitations: batch size 1, a fixed number of valid cameras, a fixed number of language token slots with padding on
the right, no RTC guidance and no MEM history inputs. Re-export after changing the checkpoint or camera setup.
The prefix is almost half of the latency; exporting with fewer language slots (`--max-tokens`) than the config's 200
would shorten it if the real prompts allow (not tried).

## Re-run on a 65 W USB-C supply

Same day, same engines, MAXN + `jetson_clocks`, GPU at full clock. `oc3` is the change in tegrastats'
`oc3_event_cnt` (over-current events) during the run.

| Model | Configuration | Avg | P90 | Rate | Peak GPU rail | `oc3` events | On the 45 W supply |
|---|---|---|---|---|---|---|---|
| GR00T N1.7 | TensorRT optimized (72 steps) | 134.4 ms | 136.6 ms | 7.4 Hz | 33.5 W | 0 | 136.0 ms |
| X-VLA | TensorRT FP16, 10 steps (100 iterations) | 156.1 ms | 160.6 ms | 6.4 Hz | 42.2 W | 0 | 153.5 ms |
| X-VLA | TensorRT FP16, 5 steps (100 iterations) | 91.1 ms | 91.1 ms | 11.0 Hz | 41.8 W | 0 | 90.4 ms |
| pi0.5 | TensorRT, 10 steps (50 iterations) | 227.8 ms | 229.2 ms | 4.4 Hz | 46.5 W | ~990 | reset |
| pi0.5 | TensorRT, 5 steps (50 iterations) | 176.5 ms | 177.5 ms | 5.7 Hz | 48.7 W | ~1100 | not run |

GR00T and X-VLA are unchanged within noise: the 45 W supply was not slowing them down, it only left no margin.
GR00T accuracy is identical (MSE 0.001491, MAE 0.013243). GR00T model load was 46 s here because the engines were
already in the page cache (416 s cold). pi0.5 is the only one that trips the over-current counter on 65 W.

## Side by side

| | GR00T N1.7 TRT optimized | X-VLA TRT FP16 |
|---|---|---|
| Latency | 136 ms | 154 ms |
| Peak GPU rail power | ~31 W | 42 W |
| Model load | 416 s | under 1 minute |
| Actions per inference | chunk, horizon 8 used | chunk of 30 |
| Validated against | LIBERO demo trajectories | PyTorch output on synthetic input |

## Not done yet

- No model has been benchmarked with the team's G1 fine-tuned weights.
- pi0.5 TensorRT at full GPU clock on a 90 W supply without over-current events, and pi0.5 with a real tokenized prompt.
- X-VLA task accuracy on real observations.
- X-VLA task success with fewer denoising steps; a strongly-typed bf16 engine to cut power.
- A sustained (minutes-long) run of either TensorRT pipeline on an adequate power supply.
