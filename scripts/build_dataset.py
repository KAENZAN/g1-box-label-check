"""Convert generated episodes into one LeRobot v3.0 dataset, in parallel. Run in the training venv.

Each shard runs to_lerobot.py on every K-th episode into <root>_shards/shard_XX; the shards are then
merged with lerobot's aggregate_datasets (videos are copied, not re-encoded).

Usage:
  /path/to/.venv-train/bin/python scripts/build_dataset.py \\
      --src outputs/yaw_v2 outputs/push_v1 outputs/pull_v1 --root datasets/g1_box_planar_v1 --shards 12
  # merge datasets that are already converted:
  ... build_dataset.py --include datasets/a datasets/b --root datasets/ab
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="*", default=[], help="generator output dirs (npz + mp4) to convert")
    ap.add_argument("--include", nargs="*", default=[],
                    help="existing LeRobot dataset roots to merge in as they are; ROOT:N includes it N times "
                         "(to up-weight a small real dataset against the sim data)")
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo_id", default="local/g1_box_planar")
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--drop_last", type=int, default=0, help="see to_lerobot.py")
    ap.add_argument("--cut", default="", help="see to_lerobot.py")
    ap.add_argument("--max_static", type=int, default=0, help="see to_lerobot.py")
    ap.add_argument("--diag_keep", type=float, default=1.0, help="see to_lerobot.py")
    ap.add_argument("--keep_shards", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    shard_dir = Path(str(root) + "_shards")
    if root.exists() or shard_dir.exists():
        sys.exit(f"{root} or {shard_dir} already exists")
    shard_dir.mkdir(parents=True)
    t0 = time.time()
    procs = []
    n_shards = args.shards if args.src else 0
    for i in range(n_shards):
        log = open(shard_dir / f"shard_{i:02d}.log", "w")
        cmd = [sys.executable, str(HERE / "to_lerobot.py"), "--src", *args.src,
               "--root", str(shard_dir / f"shard_{i:02d}"), "--repo_id", f"{args.repo_id}_s{i:02d}",
               "--shard", str(i), "--num_shards", str(args.shards), "--drop_last", str(args.drop_last)] + (["--cut", args.cut] if args.cut else []) + (["--max_static", str(args.max_static)] if args.max_static else []) + (["--diag_keep", str(args.diag_keep)] if args.diag_keep < 1 else [])
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
    failed = [i for i, (p, log) in enumerate(procs) if p.wait() != 0]
    for _, log in procs:
        log.close()
    if failed:
        sys.exit(f"shards {failed} failed; see {shard_dir}/shard_XX.log")
    print(f"converted {n_shards} shards in {time.time() - t0:.0f} s", flush=True)

    from lerobot.datasets.aggregate import aggregate_datasets

    roots = [shard_dir / f"shard_{i:02d}" for i in range(n_shards)]
    repo_ids = [f"{args.repo_id}_s{i:02d}" for i in range(n_shards)]
    for spec in args.include:
        path, _, rep = spec.partition(":")
        for k in range(int(rep or 1)):
            roots.append(Path(path).resolve())
            repo_ids.append(f"local/{Path(path).name}_{k}")
    aggregate_datasets(repo_ids=repo_ids, aggr_repo_id=args.repo_id, roots=roots, aggr_root=root)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(args.repo_id, root=root)
    print(f"merged: {ds.num_episodes} episodes, {ds.num_frames} frames, tasks {list(ds.meta.tasks.index)}")
    print(f"total {time.time() - t0:.0f} s -> {root}")
    if not args.keep_shards:
        shutil.rmtree(shard_dir)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if not os.access(os.environ.get("HF_HOME", os.path.expanduser("~")), os.W_OK):
        os.environ["HF_HOME"] = os.path.expanduser("~/.cache/huggingface")
    main()
