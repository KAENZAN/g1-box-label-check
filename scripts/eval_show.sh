#!/usr/bin/env bash
# Closed-loop evaluation of a checkpoint on the pinch ("show") primitive in simulation: serves the checkpoint
# and runs 48 episodes with seeds that are not in the training data.
#   scripts/eval_show.sh outputs/train/xvla_pinch/checkpoints/010000/pretrained_model [port=5901]
# Result: the EVAL SUMMARY line and outputs/eval/<run>_<step>/results.json (+ a few videos).
CK=$(realpath "$1"); PORT=${2:-5901}
REPO="$(cd "$(dirname "$0")/.." && pwd)"; HHT3_ROOT="${HHT3_ROOT:-$(cd "$REPO/.." && pwd)/hht3}"
NAME=$(basename "$(dirname "$(dirname "$(dirname "$CK")")")")_$(basename "$(dirname "$CK")")
cd "$REPO"; mkdir -p outputs/logs
HF_HOME="${HF_HOME_OVERRIDE:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 "$HHT3_ROOT/.venv-train/bin/python" scripts/policy_server.py \
  --ckpt "$CK" --port "$PORT" --dtype bfloat16 --denoise_steps 5 > "outputs/logs/eval_${NAME}_server.log" 2>&1 &
SERVER=$!
for i in $(seq 1 60); do grep -q -i "listening\|serving\|ready" "outputs/logs/eval_${NAME}_server.log" && break; sleep 10; done
source scripts/isaac_env.sh
python scripts/eval_policy_sim.py --num_envs 16 --episodes 3 --primitives show --horizon_s 6.6 --seed 1000 --dyn_randomize \
  --server "tcp://127.0.0.1:$PORT" --out "outputs/eval/$NAME" > "outputs/logs/eval_$NAME.log" 2>&1
kill $SERVER
grep "EVAL" "outputs/logs/eval_$NAME.log"
