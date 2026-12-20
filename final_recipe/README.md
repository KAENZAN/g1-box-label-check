# Final recipe: X-VLA fine-tune for "show the next side face" (Unitree G1, simulation-only data)

This folder is the one training recipe that produced the checkpoint we deploy, `xvla_pinch_v3b_001500`, from the
simulated demonstrations to the closed-loop test. It holds only that path. Earlier rounds, the comparison with other
models and abandoned variants are left out on purpose (see "Not in this recipe").

The data is **simulation only** (scripted expert in Isaac Sim). No real-robot data and no teleoperation went into
the checkpoint.

## Links

| What | Where |
|---|---|
| Dataset and checkpoints (public) | https://huggingface.co/datasets/borisww/g1-box-turn-sim |
| Episodes of this recipe (4 runs, about 2,300 episodes) | https://huggingface.co/datasets/borisww/g1-box-turn-sim/tree/main/raw/pinch_v3 |
| Final checkpoint | https://huggingface.co/datasets/borisww/g1-box-turn-sim/tree/main/models/xvla_pinch_v3b_001500 |
| Start checkpoint of the recipe | https://huggingface.co/datasets/borisww/g1-box-turn-sim/tree/main/models/xvla_pinch_e_001500 |

Layout of the Hugging Face repo: `raw/<recipe>/<run>/` holds one generation run (`epNNNNN.npz` joint states, commands and
box pose at 30 Hz, `epNNNNN.mp4` head camera, `stats.json` with every attempt, `summary.txt`, `sim_config.yaml`,
`code_revision.txt`); `models/<name>/` holds a checkpoint that `scripts/policy_server.py` can load directly.

## What the policy does

One call of the policy is one *show*: the robot's fingertips (right arm: Dex1-1 gripper, left arm: rubber hand) turn
the box in place at the reading spot until the next side face is square to the head camera, hold still while the camera
reads the label, and then turn the box on by 45 deg so that the next face is ready. Four shows in a row read the four
side faces of a box. The last face is shown without the turn on.

- Input: one head-camera image (640x480), the 14 arm joint angles [rad], and a task text
  (`show the next side face of the box to the camera, gripper on the right arm` or `show the last side face ...`).
- Output: chunks of 30 actions; an action is the commanded position of the 14 arm joints.
- Not done by the policy (scripted, see `docs/demo_runbook.md`): raising and lowering the arms, moving the box back
  to the reading spot, reading the labels (OCR) and the accept/reject decision.

## The recipe at a glance

```
lerobot/xvla-base
  |  earlier rounds on older versions of the task (not reproduced here; the weights of round E are published)
  v
xvla_pinch_e_001500                     <- start of this recipe (Hugging Face: models/xvla_pinch_e_001500)
  |  stage A: 1,500 steps on g1_pinch_v3a = host_50000 + host_50002               (1,182 episodes)
  v
xvla_pinch_v3a
  |  stage B: 1,500 steps on g1_pinch_v3b = the two above + hostlow_50020 + hostlow_50030   (2,258 episodes)
  v
xvla_pinch_v3b_001500                   <- deployed (Hugging Face: models/xvla_pinch_v3b_001500)
```

| Stage | Script | What it does |
|---|---|---|
| 1 | `1_generate_data.sh` | 4 runs of the scripted expert in Isaac Sim (can be replaced by a download) |
| 2 | `2_build_dataset.sh` | episodes -> two LeRobot v3.0 datasets |
| 3 | `3_train.sh` | two continued fine-tuning stages of X-VLA-0.9B |
| 4 | `4_evaluate.sh` | four faces in a row with the policy alone, in simulation |

`recipe.env` pins every value (seeds, scene variants, filters, steps, learning rate). `reference/` holds the
`sim_config.yaml` the runs were generated with.

## Requirements

- The two environments of `docs/setup.md`: `.venv-isaac` (Isaac Sim 6.2, Isaac Lab 3.0) for stages 1 and 4, `.venv-train`
  (LeRobot, X-VLA) for stages 2 and 3. The scripts look for them in `../hht3`; set `HHT3_ROOT=<folder>` if they are elsewhere.
- One NVIDIA GPU. Stage 1: about 30 GB at 64 parallel environments (`NUM_ENVS=32 BATCHES=20`: about 16 GB). Stage 3:
  about 22-35 GB at batch 32 (`BS=16` for less, not tried). Stage 4: about 20 GB.
- About 60 GB of free disk for the data, the datasets and the checkpoints (a checkpoint is 3.5 GB).
- All commands run from the repository root.

## Quick start

Using the published data (no simulation needed):

```bash
hf download borisww/g1-box-turn-sim --repo-type dataset --include "raw/pinch_v3/*" --local-dir data/shared
final_recipe/2_build_dataset.sh            # about 25 minutes with 40 CPU processes
final_recipe/3_train.sh                    # downloads the start checkpoint, then two stages, about 20 minutes each
final_recipe/4_evaluate.sh                 # sim test of outputs/train/xvla_pinch_v3b/checkpoints/001500/pretrained_model
```

Generating the data yourself instead of downloading it:

```bash
final_recipe/1_generate_data.sh            # -> outputs/pinch_v3_<name>_<seed>/
final_recipe/2_build_dataset.sh outputs    # build from those folders
```

Just using the final model (no training): download `models/xvla_pinch_v3b_001500` from the same repo, then
`final_recipe/4_evaluate.sh data/shared/models/xvla_pinch_v3b_001500` to test it, or serve it (section "Serving").

## Stage 1: simulation data

`scripts/gen_share.sh` with `RECIPE=pinch_v3`; one run is `BATCHES x NUM_ENVS` attempts (10 x 64), of which the
successful ones are kept.

**Scene** (`configs/sim.yaml`, saved with every run as `sim_config.yaml`; frozen copies in `reference/`):
72 cm high table, 60 x 118 cm, colour `#A0A4A4`; pelvis height 0.768 m; table height relative to the pelvis randomized
by +-3 cm; standing distance randomized; an empty 12.5 cm cardboard cube with text labels on the side faces (品名,
品番, 数量 of the three catalog products, with matching and disagreeing labels, `configs/catalog.yaml`); head camera
640x480 whose pose is randomized (mount jitter of +-3 cm and +-4.6 deg, plus up to 8 cm higher and 4 deg steeper, because
the venue photos show the camera higher than the robot model); right arm Dex1-1 gripper, left arm rubber hand; noise on
the commanded joints.

**Expert**: the fingertip-pinch "show" primitive. Fixed for the whole recipe: reading distance 0.33 m, turn
counter-clockwise, squeeze 1.5 cm, turn in to square, read, turn out 45 deg. In `pinch_v3` the turn out is
*commanded* 10 deg larger (`--turn_out_extra_deg 10`), because the box follows the hands about 10 deg short and so
came to rest on the diagonal.

**Success filter** (only successful episodes are written): the face was square at the read (within 12 deg), the box
ended turned on at the spot, and every saved label and applied arm target had at least 2 cm of body clearance.

**The four runs.** Two kinds of run, so that the data covers the venue's table height (7.3 cm below the pelvis):

| Run (Hugging Face `raw/pinch_v3/`) | Scene | Kept / attempted |
|---|---|---|
| `host_50000`, `host_50002` | usual: pelvis 0.768 m, table +-3 cm | 589 / 624, 593 / 624 |
| `hostlow_50020`, `hostlow_50030` | table 4.8-10.8 cm below the pelvis (`robot.pelvis_height=0.798`), box put down up to 4.5 cm from the reading spot (usual: 3 cm), the turn out slides the box 2 cm toward the robot (`rest_back=0.02`) | 535 / 640, 541 / 640 |

The low-table runs put the venue's table height into the data. The box is slid 2 cm toward the robot during the turn
out in them because at a low table the box otherwise rested 2 cm beyond the reading spot.

All four runs were generated with repository revision `01a0a95` (also in each run's `code_revision.txt`). The current
`configs/sim.yaml` differs from the saved `sim_config.yaml` only in settings that the scripted real-robot routine reads
(`late_start`, `routine_rest_back`, `turn_out_extra_deg`, `grip_table_*`, `attach.*`, `release.*`), not in anything the
demonstration generator uses.

## Stage 2: LeRobot dataset

`scripts/build_dataset.py` (calls `scripts/to_lerobot.py` in shards) with `--drop_last 16 --max_static 9`:

- `--drop_last 16`: the last 16 frames of every episode are left out. With the full episode, the ready pose with the box
  turned out is both the first frame ("go") and the last frames ("stay"); the policy then hesitated at the start of the
  next face. Now an episode ends with the hands just off the box.
- `--max_static 9`: no stretch longer than 9 steps in which the commanded joints do not move is kept (the middle is
  removed). The camera read is a motionless second in every demonstration; observations in a long static stretch all
  look alike, so the policy could not tell how long was left and stalled there.

Format: LeRobot v3.0, 30 fps. `observation.state` and `action`: the 14 arm joint angles [rad] (left arm 7, right arm 7;
the action is the commanded position). One video, the head camera, stored as `observation.images.cam_left_high`.
Task text per episode: the "next" or the "last" instruction above.

| Dataset | Runs | Episodes | Frames |
|---|---|---|---|
| `datasets/g1_pinch_v3a` | `host_50000`, `host_50002` | 1,182 | 156,479 |
| `datasets/g1_pinch_v3b` | all four | 2,258 | 302,849 |

## Stage 3: fine-tuning

`scripts/train.sh xvla` (a wrapper of `lerobot-train`, `scripts/lerobot_train_fast.py`), run twice with the same settings:

| Setting | Value |
|---|---|
| Model | X-VLA-0.9B (Florence-2 backbone), continued from the previous checkpoint (`INIT_CKPT`) |
| Trained parts | everything: vision encoder, language encoder, policy transformer, soft prompts |
| Precision | weights fp32, compute in bf16 autocast (with bf16 weights most AdamW updates round away) |
| Actions | `action_mode=auto`, padded to 20 dimensions, loss on the 14 real ones; chunk 30 |
| Cameras | one: the head camera goes into the first image slot (`cam_left_high` -> `image`); the config still lists the base model's three slots |
| Batch size | 32 |
| Steps | 1,500 per stage (checkpoints every 750) |
| Learning rate | 5e-5, 100 warmup steps, cosine decay to 1e-6 |
| Augmentation | colour jitter (brightness, contrast, saturation, hue), sharpness; **RandomAffine off** (`NO_AFFINE=1`): a shift of the image of +-5 % moves the box by 2-3 cm, which is the precision the primitive needs; the camera pose randomization in the data already covers the real mount |
| Logging | remote logging off, offline Hugging Face cache |

Measured on the dev machine (GPU shared with simulation jobs): 1,500 steps in about 18 minutes; the training loss went
from 0.033 (step 100) to about 0.019 (step 1,400) in stage B.

Stage A starts from `xvla_pinch_e_001500` and stage B from the 1,500-step checkpoint of stage A.
`INIT_CKPT=<folder> final_recipe/3_train.sh` starts from another checkpoint instead.

## Stage 4: closed-loop test in simulation

`scripts/chain_eval.sh` (policy server + `scripts/show_chain_sim.py --executor policy`): 16 boxes per seed, each box shown
on four faces in a row by the policy alone (inference with 5 denoising steps, bf16), seeds that are not in the training
data. Reported per seed: `MOTION n/16`: boxes on which four different faces were read square and the box stayed in
place; also the face misalignment at the read and the time per box.

`4_evaluate.sh` runs seeds 2001 and 2002 at the usual table heights and seed 2001 at the venue height (table 7.3 cm
below the pelvis).

Results recorded when the checkpoint was made (12/20, simulation, model card on Hugging Face): 14/16 and 15/16 at the
usual heights (29/32), 14/16 at the venue height (seed 2001), about 20 s per box.

The numbers above were not re-measured with these scripts before the release; run `4_evaluate.sh` to measure them again
(one box is 6 points of a 16-box seed, so a difference of one or two boxes is noise).

## Serving

```bash
.venv-train/bin/python scripts/policy_server.py --ckpt <folder with the checkpoint> --dtype bfloat16 --denoise_steps 5
```

bfloat16 is 2.5x faster than fp32 and 5 denoising steps (training used 10) are enough here. The server takes one head
image, the 14 joint angles and the instruction. On the robot it is used by `scripts/robot_run.py ... --executor vla`
(way A of `docs/demo_runbook.md`); on a Jetson the model can run through TensorRT (`docs/jetson_trt_calib_1220.md`).

**Real robot:** there is no real-robot success rate for this checkpoint. The first trials on the robot (12/20) ran the
routine twice and were stopped by hand after two shows. Everything above is simulation.

## Not in this recipe

Left out on purpose, because they are not on the path to the final checkpoint: the rounds before E (earlier versions
of the task), other X-VLA rounds (A-D, G) and other models (GR00T, pi0.5 comparison), the data-aggregation rounds
and `v3c` (1,500 more steps at learning rate 3e-5; in the chained test it was not better than v3b, so it was dropped). Their history is in `docs/status.md`, `docs/research.md` and issue #35.

## Caveats

- One training run per stage, one seed: nothing here measures the run-to-run spread. The test has 16 boxes per seed,
  so one box is 6 points; a difference of one or two boxes is noise.
- The start checkpoint E-1500 is published but its own origin (`lerobot/xvla-base` through earlier rounds) is not
  reproduced here. Training from the base model on `pinch_v3` alone was not tried.
- Simulation only; the camera, the hands and the table colour of the sim follow photos from the venue, but the sim has
  not been checked against recorded real-robot images of the show itself.

## Files

```
final_recipe/
  README.md            this file
  recipe.env           pinned values
  1_generate_data.sh   stage 1
  2_build_dataset.sh   stage 2
  3_train.sh           stage 3
  4_evaluate.sh        stage 4
  reference/           sim_config.yaml of a usual and a low-table run (as generated)
```

The code these scripts call stays in the repository because the robot program shares it:
`scripts/gen_share.sh`, `scripts/gen_demos.py`, `src/g1_box_flip/sim/` (simulator and expert),
`scripts/build_dataset.py`, `scripts/to_lerobot.py`, `scripts/train.sh`, `scripts/lerobot_train_fast.py`,
`scripts/chain_eval.sh`, `scripts/show_chain_sim.py`, `scripts/show_chain_motion.py`, `scripts/policy_server.py`.
