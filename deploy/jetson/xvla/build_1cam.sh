#!/bin/bash
# One-camera X-VLA engines: sample -> export -> build -> bench. Run from the repository root.
#   CKPT=<pretrained_model dir> OUT=<engine dir> xvla/build_1cam.sh
# Optional: PY (python of the LeRobot 0.7.1 venv), SAMPLES (npz path, default $OUT/samples_1cam.npz), STEPS (bench, 5).
# 12/20 values: PY=/mnt/ssd/jetson-groot/lerobot071-venv/bin/python
#               CKPT=/mnt/ssd/jetson-groot/shared/models/xvla_pinch_v3b_001500 OUT=/mnt/ssd/jetson-groot/exp_1220_trt_v3b_1cam
set -euo pipefail
: "${CKPT:?set CKPT to the pretrained_model dir of the checkpoint}" "${OUT:?set OUT to the engine dir}"
PY=${PY:-python}; STEPS=${STEPS:-5}; SAMPLES=${SAMPLES:-$OUT/samples_1cam.npz}
mkdir -p "$OUT"
$PY xvla/make_samples_1cam.py --ckpt "$CKPT" --out "$SAMPLES"
for cmd in export build; do $PY xvla/xvla_trt.py $cmd --path "$CKPT" --out "$OUT" --samples "$SAMPLES"; done
$PY xvla/xvla_trt.py bench --path "$CKPT" --out "$OUT" --samples "$SAMPLES" --steps "$STEPS"
echo ALL_DONE
