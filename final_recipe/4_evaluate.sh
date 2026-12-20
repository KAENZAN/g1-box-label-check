#!/usr/bin/env bash
# Stage 4: closed-loop test in simulation: four faces of one box in a row with the policy alone (16 boxes per seed).
#   final_recipe/4_evaluate.sh [CHECKPOINT [NAME]]
# CHECKPOINT: a folder with config.json + model.safetensors. Default: the checkpoint of stage 3. To test the published
# one: data/shared/models/xvla_pinch_v3b_001500 (README).
# Runs scripts/chain_eval.sh twice: seeds 2001 and 2002 at the usual table heights, and seed 2001 at the venue height
# (table 7.3 cm below the pelvis: pelvis_height 0.793, table_dz 0.012). Prints one "MOTION n/16 boxes" line per seed.
# Needs both environments of docs/setup.md and about 20 GB of GPU memory.
set -euo pipefail
cd "$(dirname "$0")/.."
CK=${1:-outputs/train/xvla_pinch_v3b/checkpoints/001500/pretrained_model}
NAME=${2:-final}
scripts/chain_eval.sh "$CK" "$NAME" "2001 2002"
G1_SIM_SET="robot.pelvis_height=0.793,randomization.table_dz=0.012" scripts/chain_eval.sh "$CK" "${NAME}_venue" "2001"
