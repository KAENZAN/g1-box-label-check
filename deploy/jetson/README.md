# vla-jetson-deployment

> Merged on 12/20 from the repository `vla-jetson-deployment` into `deploy/jetson/` of this repository. Run the commands
> below from this folder (`cd deploy/jetson`). How the pieces fit together on the robot: [../README.md](../README.md).

Deployment scripts and inference benchmarks for VLA models on a **Jetson AGX Orin** (the on-board computer that
drives the Unitree G1 through `unitree_sdk2`).

Models covered so far:

| Model | Source | Status |
|---|---|---|
| GR00T N1.7 | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | PyTorch, TensorRT baseline, TensorRT optimized |
| X-VLA (0.9B) | [huggingface/lerobot](https://github.com/huggingface/lerobot) `policies/xvla` | PyTorch bf16, TensorRT FP16 (custom export in this repo) |
| pi0.5 (4.1B) | [huggingface/lerobot](https://github.com/huggingface/lerobot) `policies/pi05` | PyTorch bf16, TensorRT FP16 / mixed precision (custom export in this repo) |

## Headline numbers

Jetson AGX Orin 32GB, JetPack 7.2.2, MAXN, `jetson_clocks` on. One inference = one action chunk.
Full tables, method and caveats: [results/benchmarks.md](results/benchmarks.md).

| Model | Runtime | Latency | Rate | Peak GPU rail power |
|---|---|---|---|---|
| GR00T N1.7 | PyTorch | 395 ms | 2.5 Hz | – |
| GR00T N1.7 | TensorRT baseline | 161 ms | 6.2 Hz | ~31 W |
| GR00T N1.7 | **TensorRT optimized** | **136 ms** | **7.4 Hz** | ~31 W |
| X-VLA | PyTorch bfloat16 | 268 ms | 3.7 Hz | ~28 W |
| X-VLA | **TensorRT FP16** | **154 ms** | **6.5 Hz** | 42 W |
| X-VLA | TensorRT FP16, 5 denoising steps | 90 ms | 11.1 Hz | 42 W |
| X-VLA, team G1 checkpoint | PyTorch bfloat16, 5 denoising steps | 181 ms | 5.5 Hz | – |
| X-VLA, team G1 checkpoint | **TensorRT FP16, 5 denoising steps, per request** | **97 ms** | **10.3 Hz** | 41 W |
| X-VLA, team G1 `xvla_pinch_v3b`, 1 of 3 cameras | TensorRT FP16, 5 denoising steps, per request | 83 ms | 12 Hz | – |
| pi0.5 | PyTorch bfloat16 | 956 ms | 1.0 Hz | 27 W |
| pi0.5 | TensorRT, GPU capped at 1020 MHz | 261 ms | 3.8 Hz | 33 W |
| pi0.5 | **TensorRT, full clock (65 W supply)** | **228 ms** | **4.4 Hz** | 47 W |
| pi0.5 | TensorRT, full clock (65 W supply), 5 denoising steps | 177 ms | 5.7 Hz | 49 W |

Measured with the public LIBERO checkpoints, except the two "team G1 checkpoint" rows (KAENZAN/g1-box-flip-vla,
`xvla-v1-30k`), which are end-to-end request times checked against the training workstation's outputs. pi0.5 TensorRT at full GPU clock
resets the board on the 45 W supply; the full-clock rows were taken on a 65 W USB-C supply, which survived but logged
continuous over-current events.

## Read this first: power supply

The board used for these tests was powered by a **45 W** adapter and hard-reset (`SYS_RESET_N`, no kernel message)
whenever the GPU rail went above roughly 40 W. The AGX Orin dev kit needs a **90 W or larger** supply for MAXN.
Details and the list of workloads that trigger it: [docs/power.md](docs/power.md).

## Layout

```
docs/system_design.md    how VLA, OCR, the rule-based parts and the G1 link fit together in time (Mermaid), and what is done
docs/setup.md            environment setup on the Jetson (JetPack, GR00T, LeRobot, storage)
docs/power.md            the reset problem and how it was diagnosed
groot/sweep.sh           resumable benchmark sweep for GR00T N1.7 (PyTorch / TRT baseline / optimized / FP8 / NVFP4)
groot/skip_ort_verify.patch   small patch to Isaac-GR00T used by the sweep
xvla/xvla_bench.py       X-VLA PyTorch latency benchmark (float32 / bfloat16)
xvla/xvla_trt.py         X-VLA -> ONNX -> TensorRT export, build, benchmark and check against workstation samples
xvla/policy_server_trt.py  serves the engines over the ZeroMQ interface of g1-box-flip-vla's policy server
xvla/make_samples_1cam.py  one-camera sample for the export, for checkpoints whose config lists more cameras than the robot sends
xvla/build_1cam.sh       sample -> export -> build -> bench for such a checkpoint
xvla/ping_server.py      random requests to a running policy server: reply shape, finite, timing
pi05/pi05_bench.py       pi0.5 PyTorch latency benchmark
pi05/pi05_trt.py         pi0.5 -> ONNX -> TensorRT export, build and benchmark (3 engines, mixed precision)
results/benchmarks.md    all results
results/logs/            result lines extracted from the raw logs
```

## Quick start

GR00T N1.7 (inside the Isaac-GR00T checkout on the Jetson, see [docs/setup.md](docs/setup.md)):

```bash
sudo jetson_clocks
python scripts/deployment/build_trt_pipeline.py --model-path <ckpt> --dataset-path <dataset> \
    --embodiment-tag <tag> --output-dir <out> --steps export,build --execution-profile optimized
python scripts/deployment/standalone_inference_script.py --model-path <ckpt> --dataset-path <dataset> \
    --embodiment-tag <tag> --inference-mode trt_full_pipeline --trt-engine-path <out>/engines
```

X-VLA (inside the LeRobot checkout, with its venv):

```bash
python xvla/xvla_bench.py --path lerobot/xvla-libero --dtype bfloat16     # PyTorch
python xvla/xvla_trt.py export --path lerobot/xvla-libero --out <dir>      # ONNX (runs on CPU)
python xvla/xvla_trt.py build  --path lerobot/xvla-libero --out <dir>      # TensorRT FP16 engines
python xvla/xvla_trt.py bench  --path lerobot/xvla-libero --out <dir>      # accuracy vs PyTorch + latency
python xvla/xvla_trt.py bench  --path lerobot/xvla-libero --out <dir> --steps 5   # fewer denoising steps
```

pi0.5 (same LeRobot venv, with the `pi` extra):

```bash
python pi05/pi05_bench.py --path lerobot/pi05_libero_finetuned_v044                 # PyTorch bf16
python pi05/pi05_trt.py export --path lerobot/pi05_libero_finetuned_v044 --out <dir>  # ONNX (CPU, ~10 min, ~20 GB RAM)
python pi05/pi05_trt.py build  --out <dir>                                           # 3 engines (~6 min)
echo 1020000000 | sudo tee /sys/class/devfreq/17000000.gpu/max_freq                  # needed on a 45 W supply
python pi05/pi05_trt.py bench  --out <dir>                                           # accuracy vs PyTorch + latency
```

X-VLA team checkpoint for the G1 box task (LeRobot **0.7.1** venv; `S` = g1-box-flip-vla `deploy/jetson_check/samples.npz`):

```bash
python xvla/xvla_trt.py export --path <xvla_v1_30k> --out <dir> --samples $S
python xvla/xvla_trt.py build  --path <xvla_v1_30k> --out <dir> --samples $S
python xvla/xvla_trt.py check  --path <xvla_v1_30k> --out <dir> --samples $S        # vs the workstation, 5 and 10 steps
python xvla/policy_server_trt.py --ckpt <xvla_v1_30k> --engines <dir> --denoise_steps 5   # then robot_run.py --server tcp://127.0.0.1:5555
python xvla/policy_server_trt.py --selftest $S --denoise_steps 5                     # client-side check of a running server
```

X-VLA checkpoint whose config lists more cameras than the robot sends (e.g. `xvla_pinch_v3b_001500`: 3 listed, 1
sent). Export with a one-camera sample, else the server rejects every request
(details: [results/benchmarks.md](results/benchmarks.md)):

```bash
CKPT=<xvla_pinch_v3b_001500> OUT=<dir> PY=<lerobot071-venv>/bin/python xvla/build_1cam.sh   # sample, export, build, bench (5 steps)
python xvla/policy_server_trt.py --ckpt $CKPT --engines $OUT --denoise_steps 5 --host 127.0.0.1 --port 5555
python xvla/ping_server.py --port 5555 --n 5                                                # reply (1, 30, 14), timing
```
