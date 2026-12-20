#!/usr/bin/env bash
# Stage 2: LeRobot v3.0 datasets for the two training stages.
#   datasets/g1_pinch_v3a  <- host_50000, host_50002                          (1,182 episodes, 156,479 frames)
#   datasets/g1_pinch_v3b  <- host_50000, host_50002, hostlow_50020, hostlow_50030  (2,258 episodes, 302,849 frames)
#
#   final_recipe/2_build_dataset.sh [RUN_DIR [PREFIX]]
#     RUN_DIR  folder that holds the run folders. Default data/shared/raw/pinch_v3 (as downloaded from Hugging Face).
#              For runs of your own stage 1 give "outputs": the run folders are then outputs/pinch_v3_<name>_<seed>.
#     PREFIX   prefix of the run folder names ("" for Hugging Face, pinch_v3_ for outputs).
#   SHARDS=<n>  CPU processes (default: all cores, at most 40).
# Refuses to overwrite: delete datasets/g1_pinch_v3a(_shards) and g1_pinch_v3b(_shards) first if they exist.
set -euo pipefail
cd "$(dirname "$0")/.."
source final_recipe/recipe.env
SRC=${1:-data/shared/raw/pinch_v3}
if [ "$SRC" = outputs ]; then PFX=${2:-pinch_v3_}; else PFX=${2:-}; fi
HHT3_ROOT="${HHT3_ROOT:-$(cd "$PWD/.." && pwd)/hht3}"
SHARDS=${SHARDS:-$(( $(nproc) < 40 ? $(nproc) : 40 ))}
unset PYTHONPATH AMENT_PREFIX_PATH
export HF_HUB_OFFLINE=1

build() {  # build <dataset name> <run folder name>...
  local name=$1; shift
  local root=datasets/$name srcs=()
  for run in "$@"; do
    [ -s "$SRC/$PFX$run/stats.json" ] || { echo "missing run folder $SRC/$PFX$run (see README)" >&2; exit 1; }
    srcs+=("$SRC/$PFX$run")
  done
  [ ! -e "$root" ] && [ ! -e "${root}_shards" ] || { echo "$root exists: delete it (and ${root}_shards) first" >&2; exit 1; }
  # shellcheck disable=SC2086
  "$HHT3_ROOT/.venv-train/bin/python" scripts/build_dataset.py --src "${srcs[@]}" --root "$root" \
      --repo_id "local/$name" --shards "$SHARDS" $BUILD_ARGS
}
build g1_pinch_v3a host_50000 host_50002
build g1_pinch_v3b host_50000 host_50002 hostlow_50020 hostlow_50030
