#!/usr/bin/env bash
# The test that decides which checkpoint goes to the robot: four faces in a row with the policy, 16 boxes per seed.
#   scripts/chain_eval.sh <checkpoint .../pretrained_model> <name> [seeds, default "2001 2002"] [extra show_chain_sim args]
# Needs both environments of docs/setup.md (.venv-train for the policy server, Isaac for the sim) and about 20 GB of
# GPU memory per seed; the seeds run one after the other. Set GPU=<index> to choose the card. Prints one line per seed:
#   chain <name> seed <seed>: MOTION ... (boxes with four different faces read square and the box kept in place)
set -u
cd "$(dirname "$0")/.."
CK=$1; NAME=$2; SEEDS=${3:-"2001 2002"}; EXTRA=${4:-"--policy_extra_s 1.5"}
TRAIN_PY=${TRAIN_PY:-$(dirname "$PWD")/hht3/.venv-train/bin/python}
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p outputs/logs
PORT=$((6000 + RANDOM % 2000))
HF_HUB_OFFLINE=1 $TRAIN_PY scripts/policy_server.py --ckpt "$CK" --port $PORT --dtype bfloat16 --denoise_steps 5 --seed $SEED > outputs/logs/chain_${NAME}_server.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for i in $(seq 1 90); do grep -q "serving" outputs/logs/chain_${NAME}_server.log && break; sleep 10; done
source scripts/isaac_env.sh
for SEED in $SEEDS; do
  OUT=outputs/chain_${NAME}_s$SEED
  python scripts/show_chain_sim.py --end ${END:-still} --num_envs 16 --seed $SEED --executor policy --server tcp://127.0.0.1:$PORT --out $OUT $EXTRA > outputs/logs/chain_${NAME}_s$SEED.log 2>&1
  echo "$(date +%H:%M) chain $NAME seed $SEED: $(python scripts/show_chain_motion.py $OUT 2>&1 | grep -E 'MOTION|TAG-READY|by table' | tr '\n' ' ' | cut -c1-420)"
done
