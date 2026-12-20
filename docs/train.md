# Training on the shared data

From the episodes on Hugging Face to a fine-tuned X-VLA checkpoint and its closed-loop score in simulation.
Needs the two environments of `docs/setup.md` (`.venv-train` for steps 1-3, `.venv-isaac` for step 4) and one
GPU with 40 GB or more (training takes 35 GB at batch 32; `BS=16` in front of `scripts/train.sh` for less, not tried). All commands from the repository root.

Status 12/19 18:00: this is what the dev machine is running now. First numbers: continued from an earlier X-VLA
checkpoint of ours, after 2,500 steps on 2,865 episodes the closed-loop score is 12 of the first 32 episodes.
Step 1 was checked on one run; `scripts/eval_show.sh` wraps the commands that produced that score but has not
been run as a script yet.

## 1. Download

```bash
../hht3/.venv-train/bin/hf download borisww/g1-box-turn-sim --repo-type dataset \
    --include "raw/pinch_v1/*" --local-dir data/shared
```

One folder per run under `data/shared/raw/pinch_v1/` (episodes as `epNNNNN.npz` + `epNNNNN.mp4`, the scene
config, statistics). About 110 MB and 450 episodes per run. Your own runs in `outputs/pinch_v1_*` have the
same layout and can be used directly.

## 2. Build the LeRobot dataset

```bash
../hht3/.venv-train/bin/python scripts/build_dataset.py \
    --src data/shared/raw/pinch_v1/* --root datasets/g1_pinch_v1 --repo_id local/g1_pinch_v1 --shards 12
```

LeRobot v3.0: 30 fps, `observation.state` and `action` are the 14 arm joint angles [rad] (left arm 7, right
arm 7; the action is the commanded joint position), one head-camera video, and the task text
(`show the next side face of the box to the camera, gripper on the right arm` / `show the last ...`).
Measured: 20 minutes for 2865 episodes (504,240 frames) with 12 shards; `--shards` = CPU cores to use.
If the target folder exists, delete it first (and `<root>_shards`).

## 3. Train

```bash
STEPS=30000 SAVE_FREQ=5000 scripts/train.sh xvla datasets/g1_pinch_v1 xvla_pinch \
    > outputs/logs/train_xvla_pinch.log 2>&1 &
grep -oE "step:[0-9KM.]+ .*updt_s:[0-9.]+" outputs/logs/train_xvla_pinch.log | tail -n 1     # progress
```

X-VLA-0.9B from `lerobot/xvla-base` (downloaded once), full fine-tune, batch 32, fp32 weights with bf16
autocast, no remote logging. Checkpoints: `outputs/train/xvla_pinch/checkpoints/<step>/pretrained_model`.

- Speed measured on the dev machine: 0.41 s per step while the GPU also generated data, so 10,000 steps in
  about 70 minutes, 30,000 in about 3.5 hours. About 22 GB of GPU memory.
- One step is 32 frames: 10,000 steps see 320,000 frames. With 500,000 frames in the dataset that is less than
  one pass, so within a few hours of training more data than about 1-2 million frames is not used.
- Continue from a checkpoint: `INIT_CKPT=<.../pretrained_model> STEPS=10000 SAVE_FREQ=2500 scripts/train.sh xvla ...`
  with `--policy.optimizer_lr=5e-5 --policy.scheduler_warmup_steps=300 --policy.scheduler_decay_lr=1e-6` appended.
- `scripts/train.sh groot ...` and `act ...` exist as well (settings in the script); only X-VLA has been run
  on this data.

## 4. Evaluate closed-loop in simulation

```bash
scripts/eval_show.sh outputs/train/xvla_pinch/checkpoints/010000/pretrained_model
```

48 episodes on seeds that are not in the training data; the policy gets the head-camera image, the joint
angles and the task text, and its actions drive the simulated arms. About 10 minutes, 11 GB of GPU
memory on top of training. The `EVAL SUMMARY` line reports:

- `success_show`: the box was shown (a side face square to the robot within 12 deg for 0.27 s after the arms
  reached out), then turned on by the commanded 45 deg (within 12 deg; nothing for the last face), flat,
  within 4 cm of the reading spot, and the arms back at the ready pose.
- `shown_show`: only the first condition. An untrained policy already gets some of these by chance (4 of 8
  with a checkpoint from before this task); `success_show` is the number that counts.

The scripted expert passes the same kind of check on about 72% of its attempts when generating (the failed
attempts are not in the dataset), so a policy near that number has learned the motion.

## What is not here yet

The chained run (four faces of one box in a row with the policy) and the run on the robot use
`scripts/policy_server.py` in the same way; the chained evaluation for the pinch is not written yet.
