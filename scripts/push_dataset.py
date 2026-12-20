"""Upload a local LeRobot v3.0 dataset to the Hugging Face Hub (private by default). Run in the training venv.

Uses LeRobotDataset.push_to_hub: uploads data, videos and meta, writes the dataset card and tags the
revision with the codebase version (v3.0), so `LeRobotDataset("<repo id>")` loads it anywhere. The
sim_config.yaml of the generator runs (the scene and randomization the data was made with) is uploaded
next to it. The token comes from HF_TOKEN or `hf auth login`; it is never printed.

  HF_HUB_OFFLINE=0 ../hht3/.venv-train/bin/python scripts/push_dataset.py \\
      --root datasets/g1_box_base --repo_id <user or org>/g1-box-base --sim_config outputs/base_r_yaw/sim_config.yaml
"""
from __future__ import annotations

import argparse
import os
import shutil

os.environ["HF_HUB_OFFLINE"] = "0"
# HF_HOME may point at a drive that is not mounted: fall back to the default cache (as scripts/train.sh does)
_hf = os.environ.get("HF_HOME")
if _hf and not os.access(os.path.dirname(_hf.rstrip("/")) or "/", os.W_OK) and not os.access(_hf, os.W_OK):
    os.environ["HF_HOME"] = os.path.expanduser("~/.cache/huggingface")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="local dataset directory (meta/, data/, videos/)")
    ap.add_argument("--repo_id", required=True, help="<user or org>/<name> on the Hub")
    ap.add_argument("--public", action="store_true", help="create the repo public (default: private)")
    ap.add_argument("--sim_config", nargs="*", default=[], help="sim_config.yaml file(s) to upload with the data")
    args = ap.parse_args()

    from huggingface_hub import HfApi
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(args.repo_id, root=args.root)
    print(f"{args.root}: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames, fps {ds.fps}", flush=True)
    ds.push_to_hub(private=not args.public, tags=["unitree-g1", "isaac-sim", "simulation", "box-manipulation"],
                   license="apache-2.0")
    api = HfApi()
    for i, p in enumerate(args.sim_config):
        name = "sim_config.yaml" if len(args.sim_config) == 1 else f"sim_config_{i}_{os.path.basename(os.path.dirname(os.path.abspath(p)))}.yaml"
        api.upload_file(path_or_fileobj=p, path_in_repo=f"sim/{name}", repo_id=args.repo_id, repo_type="dataset")
    info = api.dataset_info(args.repo_id)
    print(f"PUSHED https://huggingface.co/datasets/{args.repo_id} private={info.private} sha={info.sha[:8]}", flush=True)


if __name__ == "__main__":
    main()
