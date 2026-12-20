#!/usr/bin/env bash
# Stage 3: two continued fine-tuning stages of X-VLA-0.9B (scripts/train.sh xvla).
#   xvla_pinch_e_001500 --(1,500 steps on g1_pinch_v3a)--> xvla_pinch_v3a --(1,500 steps on g1_pinch_v3b)--> xvla_pinch_v3b
# The final checkpoint is outputs/train/xvla_pinch_v3b/checkpoints/001500/pretrained_model.
#
#   final_recipe/3_train.sh
#   INIT_CKPT=<folder with config.json + model.safetensors>   start from another checkpoint than the downloaded E-1500
#   STAGE_STEPS=10 STAGE_SAVE_FREQ=10 final_recipe/3_train.sh   smoke test (writes the same output folders)
#
# Needs .venv-train of docs/setup.md and one GPU with about 22-35 GB free (batch 32; BS=16 for less, not tried).
# Refuses to overwrite outputs/train/xvla_pinch_v3a and xvla_pinch_v3b: move them away first.
set -euo pipefail
cd "$(dirname "$0")/.."
source final_recipe/recipe.env
HHT3_ROOT="${HHT3_ROOT:-$(cd "$PWD/.." && pwd)/hht3}"
INIT=${INIT_CKPT:-data/shared/$INIT_MODEL}
if [ ! -f "$INIT/model.safetensors" ]; then
  [ -z "${INIT_CKPT:-}" ] || { echo "no model.safetensors in $INIT" >&2; exit 1; }
  HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" "$HHT3_ROOT/.venv-train/bin/hf" download "$HF_REPO" --repo-type dataset \
      --include "$INIT_MODEL/*" --local-dir data/shared
fi
LAST=$(printf '%06d' "$STAGE_STEPS")
for stage in v3a v3b; do
  run=xvla_pinch_$stage
  [ ! -e "outputs/train/$run" ] || { echo "outputs/train/$run exists: move it away first" >&2; exit 1; }
  [ -d "datasets/g1_pinch_$stage" ] || { echo "datasets/g1_pinch_$stage missing: run final_recipe/2_build_dataset.sh" >&2; exit 1; }
  mkdir -p outputs/logs
  echo "$(date +%H:%M) training $run from $INIT"
  INIT_CKPT="$INIT" STEPS=$STAGE_STEPS SAVE_FREQ=$STAGE_SAVE_FREQ scripts/train.sh xvla "datasets/g1_pinch_$stage" "$run" \
      --policy.optimizer_lr="$LR" --policy.scheduler_warmup_steps="$WARMUP" --policy.scheduler_decay_lr="$DECAY_LR" \
      > "outputs/logs/train_$run.log" 2>&1
  INIT=outputs/train/$run/checkpoints/$LAST/pretrained_model
  [ -f "$INIT/model.safetensors" ] || { echo "no checkpoint $INIT: see outputs/logs/train_$run.log" >&2; exit 1; }
done
echo "$(date +%H:%M) done: $INIT"
