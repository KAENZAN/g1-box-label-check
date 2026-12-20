# Setup

What was installed on the dev machine (Ubuntu 22.04, RTX PRO 6000 96 GB, driver 595.71), so a
teammate can reproduce it. Three Python environments live next to this repo in `../hht3/` (override
with `HHT3_ROOT`), because Isaac Sim, LeRobot and RapidOCR pin conflicting packages.

```
<parent>/
  g1-box-flip-vla/          this repo
  hht3/
    .venv-isaac/            Isaac Sim 6.2 + Isaac Lab 3.0 (sim, data generation, sim evals)
    .venv-train/            LeRobot 0.7.1 (dataset conversion, training, policy server)
    .venv-ocr/              RapidOCR (PP-OCRv5) (label reading, called as a subprocess)
    IsaacLab/               Isaac Lab v3.0.0 checkout
    unitree_sim_isaaclab/   Unitree's G1 USD assets and robot configs
```

Always `unset PYTHONPATH` first if a ROS environment is sourced: ROS injects its own Python paths.

## 1. Isaac Sim + Isaac Lab (`.venv-isaac`)

```bash
mkdir -p ../hht3 && cd ../hht3
uv venv --python 3.12.12 .venv-isaac && source .venv-isaac/bin/activate
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git
(cd IsaacLab && OMNI_KIT_ACCEPT_EULA=YES ./isaaclab.sh -i core)
git clone --recurse-submodules https://github.com/unitreerobotics/unitree_sim_isaaclab.git
(cd unitree_sim_isaaclab && git checkout b09314565e771999d6c2741611a3aaf28e70e14f && ./fetch_assets.sh)
# -> assets/robots/g1-29dof-dex1-base-fix-usd/ (G1 + Dex1-1; the sim deactivates the bare arm's gripper)
uv pip install pin pyzmq pytest pillow pyyaml coal trimesh
```

Check: `source ../g1-box-flip-vla/scripts/isaac_env.sh && python -c "import isaaclab, pinocchio"`.
The first Isaac Sim start compiles shaders for several minutes.

## 2. LeRobot (`.venv-train`)

```bash
cd ../hht3
uv venv --python 3.12.12 .venv-train
uv pip install --python .venv-train/bin/python torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv-train/bin/python "lerobot[groot,training]==0.7.1" pyzmq \
    --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
```

Base weights (`lerobot/xvla-base`) are downloaded once into `~/.cache/huggingface`; training then
runs with `HF_HUB_OFFLINE=1`.

## 3. OCR (`.venv-ocr`)

```bash
cd ../hht3
uv venv --python 3.12 .venv-ocr
VIRTUAL_ENV=$PWD/.venv-ocr uv pip install "rapidocr>=3.10" rapidocr_onnxruntime opencv-python-headless pillow pyyaml
# the PP-OCRv5 models download on first use: run once while online
.venv-ocr/bin/python -c "import sys; sys.path.insert(0, '../g1-box-flip-vla/src'); from g1_box_flip.perception.label_check import make_ocr; make_ocr()"
```

The venue labels are Japanese: the reader uses PP-OCRv5 (Chinese / English / Japanese incl. katakana)
and matches names against **`configs/catalog.yaml`** (the organizers' three products and tags). Japanese fonts for the sim labels: `fonts-noto-cjk`. The same venv runs on the Orin
(aarch64 wheels exist for onnxruntime and rapidocr).

## 4. Reproduce the simulation

Everything about the scene is in **`configs/sim.yaml`** (robot and gripper side, gripper contact
geometry, table, the box, labels and tags, camera, workspace, randomization, visuals); edit it or point
`G1_SIM_CONFIG` at a copy. Every output directory gets the `sim_config.yaml` it was made with.

```bash
source scripts/isaac_env.sh
# smoke test: 4 rotation episodes, ~3 min with shader compile on the first start
python scripts/gen_demos.py --primitive yaw --num_envs 4 --batches 1 --out outputs/smoke
# gripper on the other arm, without editing the file
G1_SIM_SET="robot.hand_side=left" python scripts/gen_demos.py --primitive push --num_envs 4 --batches 1 --out outputs/smoke_left
# the base dataset: four primitives, fixed seeds, one gripper side per call (~45 min each on a 96 GB GPU)
scripts/gen_data.sh right && scripts/gen_data.sh left
# LeRobot v3.0 dataset (the task string gets the gripper arm from each run's sim_config.yaml)
../hht3/.venv-train/bin/python scripts/build_dataset.py --src outputs/base_r_* outputs/base_l_* --root datasets/g1_box_base --shards 8
# serve and evaluate a checkpoint closed-loop in sim (per primitive + four faces chained); training itself is on the model/* branches
scripts/eval_ckpt.sh <run name> 005000 5570
# the real-robot routine, unchanged, in sim: depth box estimate, experts or a policy, OCR label check
python scripts/routine_sim.py --boxes 4 --executor expert --depth_noise --known_footprint --clutter 4 --ocr \
    --record_video --out outputs/routine
```

Running two GPU jobs at once (training + a sim eval) works on 96 GB but each slows the other.
Converting datasets while four generators run needs more than 62 GB of RAM: run them one after another.
