#!/usr/bin/env bash
# Usage: eval_ckpt.sh <run name> <step dir, e.g. 005000> <port>
# The shared evaluation protocol: every model branch reports these numbers (fixed seeds, the randomization of
# configs/sim.yaml). Waits for the checkpoint, serves it (scripts/policy_server.py, any LeRobot policy), and runs
# the per-primitive closed-loop eval (64 episodes, seed 1000) and, from 60% up, the chained four-face run (seed 77).
# EVAL_TAG=<tag> suffixes the output names (e.g. with G1_SIM_SET=robot.hand_side=left for the other side).
# EVAL_ONLY=faces skips the per-primitive eval and runs the chained run whatever the rate; EVAL_ONLY=prims
# skips the chained run. SERVER_ARGS passes options to the policy server (e.g. "--dtype bfloat16 --denoise_steps 5").
RUN=$1; STEP=$2; PORT=${3:-5555}
REPO="$(cd "$(dirname "$0")/.." && pwd)"
HHT3_ROOT="${HHT3_ROOT:-$(cd "$REPO/.." && pwd)/hht3}"
mkdir -p "$REPO/outputs/logs"
# the policy server loads processors from the local model cache (HF_HOME may point at an unmounted drive)
export HF_HOME="${HF_HOME_OVERRIDE:-$HOME/.cache/huggingface}"
CK=$REPO/outputs/train/$RUN/checkpoints/$STEP/pretrained_model
TAG=${EVAL_TAG:+_$EVAL_TAG}
LOG=$REPO/outputs/logs/eval_${RUN}_${STEP}${TAG}
while [ ! -f $CK/model.safetensors ] && [ ! -f $CK/config.json ]; do sleep 60; done
sleep 90  # let the save finish
cd $REPO
HF_HUB_OFFLINE=1 $HHT3_ROOT/.venv-train/bin/python scripts/policy_server.py \
  --ckpt $CK --port $PORT ${SERVER_ARGS:-} > ${LOG}_server.log 2>&1 &
SERVER=$!
for i in $(seq 1 60); do grep -q -i "listening\|serving\|ready" ${LOG}_server.log && break; sleep 10; done
source scripts/isaac_env.sh
[ "${EVAL_ONLY:-}" = faces ] || python scripts/eval_policy_sim.py --num_envs 16 --episodes 4 --primitives yaw straighten push pull --seed 1000 \
  --dyn_randomize ${EVAL_EXTRA:-} --server tcp://127.0.0.1:$PORT \
  --out outputs/eval/${RUN}_${STEP}${TAG} > ${LOG}_prims.log 2>&1
RATE=$(grep -oE '"success_rate": [0-9.]+' ${LOG}_prims.log | tail -1 | grep -oE '[0-9.]+$')
if [ "${EVAL_ONLY:-}" != prims ] && { [ "${EVAL_ONLY:-}" = faces ] || python3 -c "import sys; sys.exit(0 if float('${RATE:-0}') >= 0.6 else 1)"; }; then
python scripts/faces_sim.py --executor policy --num_envs 8 --overview_envs 1 --dyn_randomize --seed 77 \
  --server tcp://127.0.0.1:$PORT --out outputs/eval/${RUN}_${STEP}${TAG}_faces > ${LOG}_faces.log 2>&1
fi
kill $SERVER
echo EVAL_DONE > ${LOG}.done
