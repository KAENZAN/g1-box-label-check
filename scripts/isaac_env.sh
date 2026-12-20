# Source this to run Isaac scripts: clears ROS python paths and activates the Isaac venv.
# Usage: source scripts/isaac_env.sh
_REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export HHT3_ROOT="${HHT3_ROOT:-$(cd "$_REPO/.." && pwd)/hht3}"
unset PYTHONPATH AMENT_PREFIX_PATH
source "$HHT3_ROOT/.venv-isaac/bin/activate"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export UNITREE_SIM_ROOT="${UNITREE_SIM_ROOT:-$HHT3_ROOT/unitree_sim_isaaclab}"
export PYTHONPATH="$_REPO/src"
