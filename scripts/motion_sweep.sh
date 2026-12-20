#!/usr/bin/env bash
# Try one setting of the scripted box-turning expert on many boxes and score the motion only (no OCR).
#
#   scripts/motion_sweep.sh <tag> [show_chain_sim.py arguments...]
#   SEEDS="1 2 3 4 5 6" NENV=16 SET="robot.pelvis_height=0.76" scripts/motion_sweep.sh try1 --squeeze 0.01
#
# Runs up to MAX_PARALLEL simulations at once (each NENV boxes, four faces per box), then prints
#   MOTION ok/total ...        scripts/show_chain_motion.py: four faces shown square, no fall, box stays in place
#   BODY CLEARANCE ...         scripts/check_body_clearance.py on the first seed: must stay above 0 (aim: >= 2 cm)
# Outputs: outputs/<tag>_<seed>/ (truth.json, arm_cmd.npy; overview + head video of 2 boxes for the first seed),
# logs in outputs/logs/. SET: comma-separated configs/sim.yaml overrides (scalars only); G1_SIM_CONFIG: another yaml.
# Use AUDIT_ALL=1 to check all commands against the 2 cm margin. Always use a fresh tag.
set -uo pipefail
cd "$(dirname "$0")/.." && source scripts/isaac_env.sh || exit 1
tag=${1:?Provide a fresh run tag}; shift
SEEDS=${SEEDS:-"31 32 33 34 35 36"}
NENV=${NENV:-16}
MAX_PARALLEL=${MAX_PARALLEL:-3}
[[ $MAX_PARALLEL =~ ^[1-9][0-9]*$ && $tag =~ ^[[:alnum:]_.-]+$ ]] || exit 2
read -ra seeds <<< "$SEEDS"
first=${seeds[0]}
mkdir -p outputs/logs || exit 1
runs=()
pids=()
wait_batch() {
  local rc=0 pid
  for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
  pids=()
  return "$rc"
}
for seed in "${seeds[@]}"; do
  n=${tag}_$seed
  [[ $seed =~ ^[0-9]+$ && ! -e outputs/logs/$n.log ]] && mkdir "outputs/$n" || {
    echo "Invalid seed or existing output for $n. Use a fresh tag." >&2
    exit 2
  }
  runs+=("outputs/$n")
done
for seed in "${seeds[@]}"; do
  n=${tag}_$seed
  overview=0
  if [[ $seed == "$first" ]]; then overview=2; fi
  G1_SIM_SET="${SET:-}" timeout 3000 python scripts/show_chain_sim.py --num_envs "$NENV" --seed "$seed" \
    --out "outputs/$n" --overview_envs "$overview" "$@" > "outputs/logs/$n.log" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} >= MAX_PARALLEL )); then
    wait_batch || exit 1
  elif [[ $seed != "${seeds[${#seeds[@]}-1]}" ]]; then
    sleep "${STAGGER:-35}"
  fi
done
if (( ${#pids[@]} )); then wait_batch || exit 1; fi
echo "== $tag $* ${SET:+[$SET]}"
python scripts/show_chain_motion.py "${runs[@]}" | grep -E "^outputs|^MOTION|^by table" || exit 1
python scripts/check_body_clearance.py "outputs/${tag}_$first" --every 6 || exit 1
if [[ ${AUDIT_ALL:-0} == 1 ]]; then
  python scripts/audit_show.py "${runs[@]}"
fi
