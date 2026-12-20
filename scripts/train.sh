#!/usr/bin/env bash
# Fine-tune on a local LeRobot dataset. Remote logging off (trackio disabled, no hub push).
#
#   scripts/train.sh xvla  datasets/g1_box_base xvla_base [extra lerobot-train args...]
#   scripts/train.sh groot datasets/g1_box_base groot_base
#   scripts/train.sh act   datasets/g1_box_base act_base
#   INIT_CKPT=outputs/train/groot_v1/checkpoints/005000/pretrained_model scripts/train.sh groot DATA RUN
#       (start from a fine-tuned checkpoint; its config keeps chunk size, relative actions, ...)
#   NO_AFFINE=1 ...  (no RandomAffine image augmentation; see lerobot_train_fast.py; default for xvla)
#   INIT_CKPT=<pretrained_model> STEPS=10000 SAVE_FREQ=2500 scripts/train.sh xvla DATA RUN   (xvla: continue)
set -euo pipefail
POLICY=$1; DATA=$2; RUN=$3; shift 3
REPO="$(cd "$(dirname "$0")/.." && pwd)"
HHT3_ROOT="${HHT3_ROOT:-$(cd "$REPO/.." && pwd)/hht3}"
unset PYTHONPATH AMENT_PREFIX_PATH
export HF_HOME="${HF_HOME_OVERRIDE:-$HOME/.cache/huggingface}"
cd "$REPO"

COMMON=(
  --dataset.repo_id=local/$(basename "$DATA") --dataset.root="$DATA"
  --dataset.image_transforms.enable=true
  --policy.device=cuda --policy.push_to_hub=false
  --trackio.enable=false --trackio.push_to_hub=false
  --env_eval_freq=0 --eval_steps=0 --log_freq=100
  --output_dir="outputs/train/$RUN" --job_name="$RUN"
)

case "$POLICY" in
  groot)
    # GR00T N1.7: frozen VLM backbone, tune projector + diffusion action head.
    # Relative (state-anchored) action chunks transfer better to a robot whose joint
    # offsets differ from the sim model.
    if [ -n "${INIT_CKPT:-}" ]; then
      ARGS=(--policy.path="$INIT_CKPT" --batch_size=64 --steps=10000 --save_freq=2500 --num_workers=8)
    else
      ARGS=(
        --policy.type=groot --policy.base_model_path=nvidia/GR00T-N1.7-3B
        --policy.embodiment_tag=new_embodiment
        --policy.chunk_size=16 --policy.n_action_steps=16
        --policy.use_relative_actions=true '--policy.relative_exclude_joints=[]'
        --policy.use_bf16=true
        --batch_size=64 --steps=10000 --save_freq=2500 --num_workers=8
      )
    fi ;;
  xvla)
    # X-VLA-0.9B (Florence-2 backbone): full fine-tune incl. the vision encoder, joint actions via
    # action_mode=auto (padded to 20, loss on the real 14 dims); our single head camera is its first view.
    # Weights in fp32, compute in bf16 autocast: with bf16 weights most AdamW updates round away.
    # The v1 run (30k steps, batch 32, no RandomAffine) is this recipe; INIT_CKPT continues from a checkpoint.
    STEPS=${STEPS:-30000}
    ARGS=(
      --policy.path="${INIT_CKPT:-lerobot/xvla-base}" --policy.dtype=float32 --accelerator.mixed_precision=bf16
      --policy.action_mode=auto --policy.max_action_dim=20
      --policy.freeze_vision_encoder=false --policy.freeze_language_encoder=false
      --policy.train_policy_transformer=true --policy.train_soft_prompts=true
      --policy.scheduler_decay_steps=$STEPS
      '--rename_map={"observation.images.cam_left_high": "observation.images.image"}'
      --batch_size=${BS:-32} --steps=$STEPS --save_freq=${SAVE_FREQ:-10000} --num_workers=10
    )
    NO_AFFINE=${NO_AFFINE:-1} ;;
  act)
    ARGS=(
      --policy.type=act --policy.chunk_size=30 --policy.n_action_steps=30
      --batch_size=64 --steps=30000 --save_freq=10000 --num_workers=8
    ) ;;
  *) echo "unknown policy $POLICY" >&2; exit 1 ;;
esac

# lerobot_train_fast.py = lerobot-train with GR00T's relative-action stats vectorized (same numbers,
# minutes instead of an hour of idle GPU on ~1M frames)
export HF_HUB_OFFLINE=1
EXTRA=()
[ -n "${NO_AFFINE:-}" ] && EXTRA+=(--no_affine)
exec "$HHT3_ROOT/.venv-train/bin/python" "$REPO/scripts/lerobot_train_fast.py" ${EXTRA[@]+"${EXTRA[@]}"} "${COMMON[@]}" "${ARGS[@]}" "$@"
