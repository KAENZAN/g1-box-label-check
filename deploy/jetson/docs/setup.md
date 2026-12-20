# Jetson setup

## Base system

- Jetson AGX Orin Developer Kit, JetPack 7.2.2 (L4T R39.2.2) flashed with NVIDIA SDK Manager.
- Isaac-GR00T `main` supports only JetPack 7.x on Orin. (The `n1.7-release` tag still works on JetPack 6.2.)
- The internal eMMC is 59 GB, which is not enough for checkpoints plus engines. Everything large lives on an external
  SSD mounted at `/mnt/ssd` (fstab entry with `nofail`), with `~/.cache/huggingface/hub` symlinked onto it.

## GR00T N1.7

```bash
git clone https://github.com/NVIDIA/Isaac-GR00T && cd Isaac-GR00T
git lfs pull --include "scripts/deployment/orin/wheels/*"     # flash-attn wheel is stored in LFS
bash scripts/deployment/orin/install_deps.sh
sudo apt install libavdevice60 libavfilter9                    # torchcodec needs the FFmpeg 6 libraries
source .venv/bin/activate && source scripts/activate_orin.sh
```

- The backbone `nvidia/Cosmos-Reason2-2B` is a gated Hugging Face repo: accept the licence and run `hf auth login`.
- Optional: `git apply <this repo>/groot/skip_ort_verify.patch`, then export `GR00T_SKIP_ORT_VERIFY=1` to skip the
  CPU ONNX Runtime check during export (see [power.md](power.md)).
- `groot/sweep.sh` runs the whole comparison and is resumable; edit the paths at the top first.

## LeRobot / X-VLA

LeRobot pins `torch<2.12` and a cu128 index, neither of which exists for this board, so install the same cu132 torch
that GR00T uses and override the pin:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu132
printf "torch==2.13.0\ntorchvision==0.28.0\n" > overrides.txt
uv pip install --no-sources -e ".[xvla]" --override overrides.txt \
    --extra-index-url https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match
uv pip install tensorrt-cu13==10.16.1.11 onnx onnxscript \
    --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
```

PyTorch prints a warning that the cu132 build does not list compute capability 8.7 (Orin). Inference works.

## LeRobot 0.7.1 (team X-VLA checkpoint)

A checkpoint must be run with the LeRobot version it was trained with (see results). Separate venv, same torch:

```bash
uv venv --python 3.12 <venv> && uv pip install --python <venv>/bin/python torch==2.13.0 torchvision==0.28.0 \
    --index-url https://download.pytorch.org/whl/cu132
uv pip install --python <venv>/bin/python "lerobot[xvla]==0.7.1" pyzmq --override overrides.txt \
    --extra-index-url https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match
uv pip install --python <venv>/bin/python tensorrt-cu13==10.16.1.11 onnx onnxscript \
    --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
```

## LeRobot / pi0.5

Same venv, plus the `pi` extra (`uv pip install --no-sources -e ".[pi]" --override overrides.txt ...` as above).

- The tokenizer `google/paligemma-3b-pt-224` is a gated Hugging Face repo: accept the licence and run
  `hf auth login` before running a real prompt. The benchmark scripts use synthetic token ids and do not need it.
- Set `compile_model=False` when loading `lerobot/pi05_libero_finetuned_v044` (the scripts do); its config asks for
  `torch.compile` in `max-autotune` mode, which stalls the first inference for many minutes on the Jetson.
- `PI05Config.dtype` is a `torch.dtype`, not a string.

Run X-VLA in `bfloat16` (or TensorRT). float32 is about 3.5x slower and draws the most power.
