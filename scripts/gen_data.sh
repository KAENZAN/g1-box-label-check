#!/usr/bin/env bash
# The base dataset of the official task (12.5 cm box, spec labels): scripted-expert demonstrations of the
# four primitives for one gripper side, with the randomization of configs/sim.yaml. Fixed seeds: everybody
# who runs this gets the same scenes (up to GPU physics noise), so models trained by different people on it
# are comparable.
#
#   scripts/gen_data.sh right            # -> outputs/base_r_{yaw,push,pull,straighten}   (~45 min, 96 GB GPU)
#   scripts/gen_data.sh left             # -> outputs/base_l_...
#   python scripts/build_dataset.py ...  # -> LeRobot v3.0 (docs/setup.md)
#
# Episodes per run = batches x 64 envs, successes only.
# Top-up sets: SET=<name> SEED_OFF=<n> N_YAW=.. N_PUSH=.. N_PULL=.. N_STR=.. (0 skips a primitive), e.g. the
# close-range rotations: SET=close SEED_OFF=300 N_YAW=6 N_PUSH=0 N_PULL=0 N_STR=0 \
#   G1_SIM_CONFIG=configs/sim_close_rotate.yaml scripts/gen_data.sh right
# and the rotations from 8-37 deg past square: SET=gap SEED_OFF=400 N_YAW=8 ... G1_SIM_CONFIG=configs/sim_rotate_gap.yaml
# SIM_SET=<key=value,...> adds config overrides, e.g. SIM_SET=primitives.timing_scale_free=1.0 (faster reach/retreat).
cd "$(dirname "$0")/.." && source scripts/isaac_env.sh
SIDE=${1:?right|left}; B=$([ "$SIDE" = right ] && echo 11000 || echo 12000)
B=$((B + ${SEED_OFF:-0}))  # SEED_OFF=<n> with SET=<name>: a top-up set with new seeds
LOG=${2:-outputs/logs}; mkdir -p "$LOG"
T=${SET:-base}_${SIDE:0:1}
run() {  # primitive seed batches name
  [ "$3" -gt 0 ] || return 0
  echo 700 > /proc/self/oom_score_adj
  G1_SIM_SET="robot.hand_side=$SIDE${SIM_SET:+,$SIM_SET}" python scripts/gen_demos.py --primitive $1 --seed $2 --batches $3 --num_envs 64 \
    --out outputs/$4 > "$LOG/gen_$4.log" 2>&1
}
run yaw $((B+1)) ${N_YAW:-12} ${T}_yaw &
run push $((B+2)) ${N_PUSH:-8} ${T}_push &
wait
run pull $((B+3)) ${N_PULL:-6} ${T}_pull &
run straighten $((B+4)) ${N_STR:-6} ${T}_straighten &
wait
echo DONE > "$LOG/gen_data_${SET:-base}_$SIDE.done"
