#!/usr/bin/env bash
# Shared training data, recipe "pinch_v2" (pinch_v1 + the wider head-camera range): scripted-expert demonstrations of "show the next side face"
# (fingertip pinch, box read flat) with the randomization of configs/sim.yaml. Successful episodes only,
# none with an arm within 2 cm of the body. Everybody runs this with their own seed range and uploads the
# output folder to the shared Hugging Face dataset (docs/shared_data.md).
#
#   scripts/gen_share.sh <your-name> <first-seed> [runs=4]
#   e.g. scripts/gen_share.sh alice 31000        # -> outputs/pinch_v2_alice_31000 .. _31003
#
# One run = BATCHES (default 10) x NUM_ENVS (default 64) episodes, about 30 GB of
# GPU memory. Smaller GPU: NUM_ENVS=32 BATCHES=20 (same episodes per run, about 16 GB).
# SIM_EXTRA="key=value,...": extra sim settings for a variant of the recipe; give the variant its own name. In use:
#   lower table (4.8-10.8 cm below the pelvis) and a wider start (box up to 4.5 cm from the reading spot):
#   and a 2 cm slide toward the robot during the turn out (the box rested 2 cm beyond the reading spot at low tables):
#   SIM_EXTRA="robot.pelvis_height=0.798,primitives.show.start_scatter=0.045,primitives.show.rest_back=0.02" ... gen_share.sh <name>low <seed>
# UPLOAD=1 uploads each finished run (needs `hf auth login` once).
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/isaac_env.sh
NAME=${1:?your name}; SEED=${2:?first seed}; RUNS=${3:-4}
if ! [[ $NAME =~ ^[a-zA-Z0-9_-]+$ && $SEED =~ ^[1-9][0-9]*$ && $RUNS =~ ^[1-9][0-9]*$ ]]; then
  echo "Expected a simple name and positive decimal seed and run count" >&2
  exit 2
fi
REPO=borisww/g1-box-turn-sim; RECIPE=${RECIPE:-pinch_v2}  # v2 = v1 + the wider camera range (12/19 19:00)
# pinch_v3 = v2 + the turn out commanded 10 deg larger (the box follows the hands about 10 deg short), so the box
# comes to rest on the diagonal: RECIPE=pinch_v3 scripts/gen_share.sh <name> <seed>
GEN_EXTRA=(); [[ $RECIPE == pinch_v3 ]] && GEN_EXTRA=(--turn_out_extra_deg "${TURN_OUT_EXTRA:-10}")
mkdir -p outputs/logs
for ((i=0; i<RUNS; i++)); do
  S=$((SEED + i)); TAG=${RECIPE}_${NAME}_$S
  out=outputs/$TAG
  if [[ ! -d "$out" ]]; then
    echo "$(date +%H:%M) generating $TAG ..."
    work=$(mktemp -d "$out.partial.XXXXXX")
    log=outputs/logs/gen_${work##*/}.log
    git rev-parse HEAD > "$work/code_revision.txt"
    if ! G1_SIM_SET="robot.hand_side=right${SIM_EXTRA:+,$SIM_EXTRA}" python scripts/gen_demos.py --primitive show --seed "$S" \
        --batches "${BATCHES:-10}" --num_envs "${NUM_ENVS:-64}" --success_only "${GEN_EXTRA[@]}" --out "$work" > "$log" 2>&1 ||
        ! grep '^TOTAL success [1-9][0-9]*/' "$log" > "$work/summary.txt" || [[ ! -s "$work/stats.json" ]]; then
      echo "FAILED $TAG: last lines of $log:" >&2
      tail -n 20 "$log" >&2
      exit 1
    fi
    mv "$work" "$out"
  fi
  if [[ ! -s "$out/summary.txt" || ! -s "$out/stats.json" || ! -s "$out/code_revision.txt" ]]; then
    echo "FAILED $TAG: incomplete or legacy output. Preserve it and choose a fresh tag." >&2
    exit 1
  fi
  echo "$TAG: $(cat "$out/summary.txt")"
  if [[ ${UPLOAD:-0} = 1 && ! -f "$out/.uploaded" ]]; then
    if ! hf upload "$REPO" "$out" "raw/$RECIPE/${NAME}_$S" --repo-type dataset --create-pr \
        --commit-message "$RECIPE ${NAME}_$S"; then
      echo "FAILED $TAG upload. Run the same command again to retry." >&2
      exit 1
    fi
    touch "$out/.uploaded"
  fi
done
echo "DONE. Paste the lines above into the GitHub issue."
