#!/bin/bash
# Overnight GR00T N1.7 optimization sweep on Jetson AGX Orin. Resumable: each stage leaves a marker in $N.
# A stage that was started twice without finishing (e.g. the board reset under it) is skipped.
cd ~/robot/Isaac-GR00T || exit 1
N=~/robot/night; mkdir -p "$N"
SSD=/mnt/ssd/jetson-groot
mountpoint -q /mnt/ssd || { echo "SSD not mounted" >> "$N/driver.log"; exit 1; }
source .venv/bin/activate
source scripts/activate_orin.sh >/dev/null 2>&1
export GR00T_SKIP_ORT_VERIFY=1 PYTHONUNBUFFERED=1
sudo nvpmodel -q | head -1 >> "$N/driver.log"
sudo jetson_clocks && echo "$(date +%T) jetson_clocks applied" >> "$N/driver.log"

CKPT=checkpoints/GR00T-N1.7-LIBERO/libero_10
COMMON="--model-path $CKPT --dataset-path demo_data/libero_demo --embodiment-tag LIBERO_PANDA"

stage() {  # stage <name> <timeout_s> <cmd...>
    local name=$1 to=$2; shift 2
    [ -f "$N/$name.done" ] && return 0
    [ -f "$N/$name.fail" ] && return 1
    local tries=$(cat "$N/$name.tries" 2>/dev/null || echo 0)
    if [ "$tries" -ge 2 ]; then echo "$(date +%T) $name: abandoned after $tries interrupted attempts" >> "$N/driver.log"; touch "$N/$name.fail"; return 1; fi
    echo $((tries + 1)) > "$N/$name.tries"; sync
    echo "$(date +%T) $name: start (attempt $((tries + 1)))" >> "$N/driver.log"; sync
    local t0=$(date +%s)
    timeout "$to" "$@" > "$N/$name.log" 2>&1
    local rc=$?
    echo "$(date +%T) $name: exit=$rc after $(( $(date +%s) - t0 ))s" >> "$N/driver.log"
    if [ $rc -eq 0 ]; then touch "$N/$name.done"; else touch "$N/$name.fail"; fi
    sync; return $rc
}

infer() {  # infer <name> <mode> [engine_dir]
    local name=$1 mode=$2 eng=$3
    local extra=""; [ -n "$eng" ] && extra="--trt-engine-path $eng"
    stage "$name" 1500 python -u scripts/deployment/standalone_inference_script.py $COMMON \
        --traj-ids 0 1 2 --inference-mode "$mode" $extra --execution-horizon 8
}

build() {  # build <name> <outdir> <extra args...>
    local name=$1 out=$2; shift 2
    stage "$name" 5400 python -u scripts/deployment/build_trt_pipeline.py $COMMON \
        --output-dir "$out" --steps export,build,verify "$@"
}

infer infer_pytorch pytorch
infer infer_trt_baseline trt_full_pipeline $SSD/trt_libero10/engines

build build_opt $SSD/trt_opt --execution-profile optimized \
    && infer infer_trt_opt trt_full_pipeline $SSD/trt_opt/engines

build build_opt_fp8 $SSD/trt_opt_fp8 --execution-profile optimized --quantization fp8 \
        --calib-dataset-path demo_data/libero_demo --calib-size 10 \
    && infer infer_trt_opt_fp8 trt_full_pipeline $SSD/trt_opt_fp8/engines

build build_opt_nvfp4 $SSD/trt_opt_nvfp4 --execution-profile optimized --quantization mixed_nvfp4 \
        --calib-dataset-path demo_data/libero_demo --calib-size 10 \
    && infer infer_trt_opt_nvfp4 trt_full_pipeline $SSD/trt_opt_nvfp4/engines

echo "$(date +%T) ALL STAGES FINISHED" >> "$N/driver.log"; sync
