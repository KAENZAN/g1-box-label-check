"""Convert generated episodes (npz + mp4) into a LeRobot v3.0 dataset. Run in the training venv.

Only successful episodes are converted. Frame t holds the image and joint state observed before
the action (joint targets) commanded at t.

Usage:
  /path/to/.venv-train/bin/python scripts/to_lerobot.py --src outputs/yaw_v1 --root datasets/g1_box_yaw_v1
For many episodes use build_dataset.py, which runs shards of this script in parallel and merges them.
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys

import numpy as np
import yaml
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ARM_NAMES = [
    f"{side}_{name}"
    for side in ("left", "right")
    for name in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from g1_box_flip.tasks import task_text  # noqa: E402

CAM = "observation.images.cam_left_high"
W, H = 640, 480


def read_frames(path: str) -> np.ndarray:
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, H, W, 3)


def robot_of(src: str) -> tuple[str, str | None]:
    """(hand, hand_side) the episodes in src were generated with (sim_config.yaml written by
    gen_demos.py; older outputs have none and are Dex3 on both arms)."""
    p = os.path.join(src, "sim_config.yaml")
    if not os.path.exists(p):
        return "dex3", None
    r = yaml.safe_load(open(p))["robot"]
    return r.get("hand", "dex3"), r.get("hand_side")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo_id", default="local/g1_box_yaw")
    ap.add_argument("--max_episodes", type=int, default=0)
    ap.add_argument("--cut", default="", help="A:B removes the steps A..B-1 of every episode. For the pinch show: 90:110 shortens the "
                    "static read (steps 84-113, nothing moves) from 1 s to 0.3 s. Observations in a long static stretch "
                    "all look alike, so the policy cannot tell how long is left and stalls there")
    ap.add_argument("--max_static", type=int, default=0, help="N > 0: no stretch of an episode in which the commanded joints do "
                    "not move (< 0.0005 rad per step) is kept longer than N steps; the middle of longer ones is removed. "
                    "Covers the read and, for a box that starts square, the turn in by 0 deg. Not at the start or end of "
                    "the episode")
    ap.add_argument("--diag_keep", type=float, default=1.0, help="< 1: keep only this share of the episodes that start 30-45 deg "
                    "off square (all others are kept), to balance the start angles; needs stats.json in each --src")
    ap.add_argument("--drop_last", type=int, default=0,
                    help="leave out the last N frames of every episode. For the pinch (show) data: 16, so that an episode "
                         "ends with the hands just off the box and never at the ready pose. With the full episode the "
                         "ready pose with the box turned out is both the first frame (go) and the last ones (stay), and "
                         "the policy then hesitates at the start of the next face")
    ap.add_argument("--shard", type=int, default=0, help="convert only episodes i with i %% num_shards == shard")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--video_file_mb", type=int, default=20,
                    help="max size of one video file; each new episode re-muxes the current file, so keep it small")
    args = ap.parse_args()

    features = {
        "observation.state": {"dtype": "float32", "shape": (14,), "names": ARM_NAMES},
        "action": {"dtype": "float32", "shape": (14,), "names": ARM_NAMES},
        CAM: {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]},
    }
    first = np.load(_episodes(args.src[0])[0])
    robots = {src: robot_of(src) for src in args.src}
    hands = {h for h, _ in robots.values()}
    if len(hands) > 1:
        raise SystemExit(f"mixed hands in one dataset: {robots}")
    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=int(first["fps"]),
        features=features,
        root=args.root,
        robot_type=f"unitree_g1_{hands.pop()}_arms",
        use_videos=True,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=23),
        video_files_size_in_mb=args.video_file_mb,
    )
    n_ok = n_skip = 0
    paths = [(p, src) for src in args.src for p in _episodes(src)]
    if args.diag_keep < 1.0:
        # Balance by the box's start angle. 78% of the pinch demonstrations start 30-45 deg off square (the box rests
        # on the diagonal between faces), 8% within 10 deg: the policy turns a square box on too little (sim and
        # robot, 12/19). Keep every episode that starts under 30 deg off square and this share of the others.
        import hashlib
        import json as _json

        off = {}
        for src in args.src:
            for r in _json.load(open(os.path.join(src, "stats.json"))):
                off[(src, int(r["ep"]))] = abs((float(r["phi0_deg"]) + 45.0) % 90.0 - 45.0)

        def keep(pth, src):
            ep = int(os.path.basename(pth)[2:7])
            o = off[(src, ep)]  # a missing record is an error, not a square start
            # hashed on the run folder's name and the episode: the same selection on every machine
            key = f"{os.path.basename(os.path.normpath(src))}/{ep}"
            return o < 30.0 or int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000 < 1000 * args.diag_keep

        n0 = len(paths)
        paths = [ps for ps in paths if keep(*ps)]
        print(f"balance: kept {len(paths)} of {n0} episodes (diag_keep {args.diag_keep})", flush=True)
        if args.shard == 0:
            os.makedirs(os.path.dirname(os.path.normpath(args.root)) or ".", exist_ok=True)
            with open(os.path.normpath(args.root) + "_balance_manifest.txt", "w") as fh:
                fh.write("".join(f"{os.path.basename(os.path.normpath(sr))}/{os.path.basename(pp)}\n" for pp, sr in paths))
    paths = paths[args.shard::args.num_shards]
    for npz_path, src in paths:
        ep = np.load(npz_path)
        mp4 = npz_path[:-4] + ".mp4"
        if not bool(ep["success"]) or not os.path.exists(mp4):
            n_skip += 1
            continue
        frames = read_frames(mp4)
        state, action = ep["state"].astype(np.float32), ep["action"].astype(np.float32)
        if "first_frame_valid" not in ep.files:
            # Older generator: frame 0 was rendered before the reset (stale scene). Drop step 0.
            frames, state, action = frames[1:], state[1:], action[1:]
        if args.cut:
            ca, cb = (int(v) for v in args.cut.split(":"))
            keep = np.r_[0:ca, cb:min(len(frames), len(state))]
            frames, state, action = frames[keep], state[keep], action[keep]
        if args.max_static > 0:
            n_all = min(len(frames), len(state))
            still = np.r_[False, np.abs(np.diff(action[:n_all], axis=0)).max(1) < 5e-4]
            keep, t = np.ones(n_all, bool), 1
            while t < n_all:
                if still[t]:
                    t1 = t
                    while t1 < n_all and still[t1]:
                        t1 += 1
                    if t1 - t > args.max_static and t > 5 and t1 < n_all - 1:
                        a0 = t + (args.max_static + 1) // 2
                        keep[a0:t1 - args.max_static // 2] = False
                    t = t1
                else:
                    t += 1
            frames, state, action = frames[:n_all][keep], state[:n_all][keep], action[:n_all][keep]
        T = min(len(frames), len(state)) - args.drop_last
        if abs(len(frames) - len(state)) > 1:
            print(f"skip {npz_path}: {len(frames)} frames vs {len(state)} steps")
            n_skip += 1
            continue
        task = task_text(str(ep["instruction"]), *robots[src])
        for t in range(T):
            ds.add_frame({"observation.state": state[t], "action": action[t], CAM: frames[t], "task": task})
        ds.save_episode()
        n_ok += 1
        if n_ok % 50 == 0:
            print(f"{n_ok} episodes written", flush=True)
        if args.max_episodes and n_ok >= args.max_episodes:
            break
    ds.finalize()
    print(f"done: {n_ok} episodes, {n_skip} skipped -> {args.root}")


def _episodes(src: str) -> list[str]:
    """Sim episodes (epNNNNN.npz) and real-robot ones (realNNNNN.npz from robot_run.py --record)."""
    return sorted(glob.glob(os.path.join(src, "ep*.npz")) + glob.glob(os.path.join(src, "real*.npz")))


if __name__ == "__main__":
    main()
