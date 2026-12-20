# G1 box label check: a simulation-trained X-VLA policy and a scripted routine

Our entry for Humanoid Hack Tokyo 3 (2026-12-19/20), challenge 3 "荷札貼り前のチェック" (check before the shipping tag
is attached). A Unitree G1 turns a 12.5 cm box on a table so that each of its four side faces is read by the head
camera, reads the labels (品名 / 品番 / 数量), accepts the box when they agree and picks the matching shipping tag, or
rejects it when they disagree.

How it is split between learning and rules:

| Part | Method |
|---|---|
| Turning the box to show the next side face (a fingertip pinch turns it in place, the camera reads, it turns 45 deg on) | **X-VLA-0.9B fine-tuned on simulation data only** (no real-robot data, no teleoperation) |
| Raising and lowering the arms, moving the box back to the reading spot, recovery | rules: inverse kinematics and timed joint paths |
| Reading the labels | OCR (PP-OCRv5 through RapidOCR) and a rule-based check against the catalog |
| Accept / reject / which tag | rules on the OCR result |
| Safety on the standing robot | speed and joint limits, a vertical speed limit and floor for the hands over the table |

The simulation scene, the expert that generates the training data, the training recipe, the robot program and the
Jetson deployment are all here.

## Status

- Simulation only for the learned part: with the policy alone, four faces in a row, 16 boxes per seed, the final
  checkpoint `xvla_pinch_v3b_001500` shows all four faces on 14/16 and 15/16 boxes at the usual table heights (29/32)
  and 14/16 at the venue's table height, about 20 s per box.
- The whole routine (shows, depth estimate, corrections, label decision) passed 8 of 8 boxes in simulation at the
  venue height with depth noise, both with the policy doing the shows and fully scripted.
- **On the real robot there is no success rate yet.** The first trials ran the routine twice and were stopped by hand
  after two shows. Treat everything above as simulation.
- With TensorRT on the Jetson AGX Orin, one policy request takes 83 ms (PyTorch bf16: 181 ms).

Current state and open problems: [docs/status.md](docs/status.md).

## More in the repository

Work of the other team members, merged from their branches on 12/20. The robot-side parts have not been run on the
robot; no success rate for them is recorded here.

- **Label check on the robot**: a resident OCR reader (`scripts/ocr_server.py`), key frames taken over the whole show
  (`perception/show_frames.py`), reads made while the policy holds the box, and a box with disagreeing labels handed
  over with both hands (`robot_run.py faces --on_reject hand_over`, `docs/turn_release.md`).
- **Pointing at the matching tag and saying the result**: `src/g1_box_flip/point_tag.py` (checked joint paths,
  [docs/point_tag.md](docs/point_tag.md)), spoken clips in `assets/voice/` played by `robot/voice.py`.
- **Attaching the tag**, three approaches: a sticky stick on the gripper with a library of checked plans
  (`scripts/stick_tag/`), a loose tag on an upturned cup found by a YOLO detector (`scripts/yolo_tag/`,
  [docs/yolo_tag.md](docs/yolo_tag.md), [docs/tag_layout.md](docs/tag_layout.md)), and a simulated jig
  (`scripts/tag_jig_sim.py`).
- **Optional smoothing of the scripted show** (`primitives.show.smooth_steps`, off by default).

## Data and models

All simulation episodes and the checkpoints are in one public Hugging Face repository:
**https://huggingface.co/datasets/borisww/g1-box-turn-sim** (`raw/` episodes, `models/` checkpoints).

## Where to start

| I want to | Go to |
|---|---|
| train the final model again, from the data to the test | [final_recipe/README.md](final_recipe/README.md) |
| run the model on the robot / build the TensorRT engines / see which process runs where | [deploy/README.md](deploy/README.md), [docs/demo_runbook.md](docs/demo_runbook.md), [docs/deploy_vla.md](docs/deploy_vla.md) |
| install the environments (Isaac Sim, LeRobot, OCR) | [docs/setup.md](docs/setup.md) |
| know exactly what the task is | [docs/task_spec.md](docs/task_spec.md) |
| understand the design | [docs/design.md](docs/design.md), [docs/show_face.md](docs/show_face.md) |

## Repository layout

```
final_recipe/   the one training recipe of the final checkpoint: data generation -> LeRobot dataset -> fine-tune -> test
deploy/         what runs on the robot side; deploy/jetson/ = X-VLA -> ONNX -> TensorRT export and server for the Jetson
src/g1_box_flip/
  sim/          Isaac Lab scene, randomization, text labels, scripted experts (the teachers of the training data)
  robot/        robot interface (DDS, 250 Hz command thread), camera, routine, arm raise/lower, table guard
  perception/   box pose from depth, label check (OCR, field parsing, accept / reject)
scripts/        data generation, dataset build, training, evaluation, policy server, robot program, label reader
configs/        scene and task as configuration (sim.yaml), the three products and tags (catalog.yaml)
assets/         robot model and collision geometry used by the kinematics
docs/           task, design, status, runbook, setup, research notes
tests/          unit tests (pytest)
media/          small GIFs and images used in the docs
```

## Quick start

The environments of [docs/setup.md](docs/setup.md) are needed (`.venv-isaac`, `.venv-train`, `.venv-ocr`).

```bash
source scripts/isaac_env.sh
# the task end to end in simulation with the scripted routine: turn, read four faces, decide
python scripts/routine_sim.py --boxes 4 --executor expert --depth_noise --known_footprint --ocr --out outputs/routine
# the final training recipe, stage by stage (details in final_recipe/README.md)
hf download borisww/g1-box-turn-sim --repo-type dataset --include "raw/pinch_v3/*" --local-dir data/shared
final_recipe/2_build_dataset.sh && final_recipe/3_train.sh && final_recipe/4_evaluate.sh
# unit tests
python -m pytest -q tests
```

## Contributors

Team KAENZAN: Max-Bin, arjenou, WANG-Pei777, kalfazed, Giovanni688 (GitHub handles).

## Third-party material

- `assets/urdf/g1_body29_hand14.urdf` and the collision geometry in `assets/collision/` are derived from Unitree's
  G1 model files; see Unitree's repositories (`unitree_ros`, `unitree_sim_isaaclab`) for their terms.
- `assets/voice/*.wav` are short spoken clips for the robot's speaker; the tool that made them is not recorded in this
  repository.
- The simulator is NVIDIA Isaac Sim / Isaac Lab (installed separately, under NVIDIA's terms). The policy is
  X-VLA through Hugging Face LeRobot; the base weights are `lerobot/xvla-base`.
- Benchmarks in `deploy/jetson/` use the public LIBERO checkpoints of GR00T N1.7, X-VLA and pi0.5 from their
  authors' repositories.

## License

See [LICENSE](LICENSE).
