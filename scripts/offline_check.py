"""Open-loop check of a trained policy on dataset frames: predicted action chunk vs the recorded one.

Separates "the model has not learned the data" from "closed-loop / pipeline problems": if the
predictions match the training data well but closed-loop success is low, look at compounding errors,
latency, or the sim/eval interface; if they do not match, train longer or fix the data/processors.

  .venv-train/bin/python scripts/offline_check.py --ckpt outputs/train/RUN/checkpoints/005000/pretrained_model \
      --dataset datasets/g1_box_multi_v1 --episodes 32
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from policy_server import CAM, infer_batch, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--points", type=int, default=6, help="time steps per episode")
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(f"local/{os.path.basename(args.dataset)}", root=args.dataset)
    cfg, policy, pre, post = load(args.ckpt, "cuda")
    rng = np.random.default_rng(args.seed)
    eps = rng.choice(ds.num_episodes, size=min(args.episodes, ds.num_episodes), replace=False)
    ep_from = ds.meta.episodes["dataset_from_index"]
    ep_to = ds.meta.episodes["dataset_to_index"]
    act_all = np.asarray(ds.hf_dataset["action"])
    by_task, rows = {}, []
    for e in eps:
        a, b = int(ep_from[e]), int(ep_to[e])
        ts = np.linspace(a, b - args.horizon - 1, args.points).astype(int)
        items = [ds[int(t)] for t in ts]
        state = np.stack([it["observation.state"].numpy() for it in items])
        img = np.stack([(it[CAM].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for it in items])
        task = [it["task"] for it in items]
        pred = infer_batch(policy, pre, post, state, img, task)[:, : args.horizon]
        gt = np.stack([act_all[t : t + args.horizon] for t in ts])
        hold = np.repeat(state[:, None], args.horizon, 1)  # baseline: hold the current state
        err = np.abs(pred - gt).mean(axis=(1, 2))
        err_hold = np.abs(hold - gt).mean(axis=(1, 2))
        for k in range(len(ts)):
            rows.append((task[k], err[k], err_hold[k], np.abs(pred[k, -1] - gt[k, -1]).max()))
    for task in sorted({r[0] for r in rows}):
        r = np.array([x[1:] for x in rows if x[0] == task])
        print(f"{task:36s} n={len(r):3d}  |pred-gt| {np.degrees(r[:, 0].mean()):5.2f} deg  "
              f"(hold-state baseline {np.degrees(r[:, 1].mean()):5.2f})  worst joint at chunk end "
              f"{np.degrees(np.median(r[:, 2])):5.1f} deg median")
    r = np.array([x[1:] for x in rows])
    print(f"ALL n={len(r)}  |pred-gt| {np.degrees(r[:, 0].mean()):.2f} deg vs hold {np.degrees(r[:, 1].mean()):.2f} deg")


if __name__ == "__main__":
    main()
