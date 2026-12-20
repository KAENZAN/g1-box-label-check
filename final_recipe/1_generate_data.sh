#!/usr/bin/env bash
# Stage 1: simulation data. Four runs of the scripted expert in Isaac Sim (about 2,300 successful episodes in all).
# You can skip this stage: the same four runs are on Hugging Face (README, "Download instead of generating").
#
#   final_recipe/1_generate_data.sh
#   BATCHES=1 NUM_ENVS=8 final_recipe/1_generate_data.sh        # smoke test: 8 attempts per run
#
# Needs the Isaac environment of docs/setup.md and about 30 GB of GPU memory (NUM_ENVS=32 BATCHES=20: 16 GB).
# Output: outputs/pinch_v3_<name>_<seed>/ per run (epNNNNN.npz + .mp4, stats.json, summary.txt, sim_config.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
source final_recipe/recipe.env
for r in $NORMAL_RUNS; do
  RECIPE=$DATA_RECIPE scripts/gen_share.sh "${r%%:*}" "${r##*:}" 1
done
for r in $LOW_RUNS; do
  SIM_EXTRA="$LOW_SIM_EXTRA" RECIPE=$DATA_RECIPE scripts/gen_share.sh "${r%%:*}" "${r##*:}" 1
done
