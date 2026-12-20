"""Find (and remove) generated episodes in which the robot's own head shell covers part of the head-camera image.

Before the fix of 12/19 (pull request #31) the simulated camera could sit inside the head shell (camera mount
randomization), which then shows as a black shape that does not move during the episode, in about 3% of the
episodes. Runs generated after that fix do not need this.

  python scripts/filter_head_shell.py outputs/pinch_v1_alice_31000 outputs/pinch_v1_alice_31001      # list only
  python scripts/filter_head_shell.py outputs/pinch_v1_alice_3100* --delete                          # remove npz + mp4
  python scripts/filter_head_shell.py outputs/pinch_v1_alice_3100* --hf_pr                           # pull request on the
        also removes the same episodes from the shared dataset: from your upload pull requests that are still
        open (one more commit on each), and by a new pull request for runs that are already merged (needs `hf auth login`)

How it decides: three frames (start, middle, end) at 160x90; a pixel belongs to the shell when it is black in
all three (the arms and the gripper move, shadows are not that dark); an episode is affected when such pixels
touch the image border and cover more than --min_area of the image. Needs ffmpeg and numpy only.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess

import numpy as np

W, H = 160, 90


def frames(mp4: str, times) -> np.ndarray:
    out = []
    for t in times:
        raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", mp4, "-frames:v", "1", "-vf", f"scale={W}:{H}",
                              "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, stdin=subprocess.DEVNULL).stdout
        if len(raw) == W * H:
            out.append(np.frombuffer(raw, np.uint8).reshape(H, W))
    return np.stack(out) if out else np.zeros((0, H, W), np.uint8)


def shell_area(mp4: str, dark: int = 16) -> float:
    """Fraction of the image covered by black pixels that stay black all episode and touch the border."""
    f = frames(mp4, (0.0, 2.6, 5.2))
    if len(f) < 3:
        return 0.0
    static = (f < dark).all(0)
    seen = np.zeros_like(static)
    stack = [(y, x) for y in range(H) for x in (0, W - 1) if static[y, x]] + [(y, x) for x in range(W) for y in (0, H - 1) if static[y, x]]
    while stack:  # flood fill from the border
        y, x = stack.pop()
        if seen[y, x]:
            continue
        seen[y, x] = True
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W and static[yy, xx] and not seen[yy, xx]:
                stack.append((yy, xx))
    return float(seen.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="generator output folders (outputs/pinch_v1_<name>_<seed>)")
    ap.add_argument("--min_area", type=float, default=0.01, help="affected from this fraction of the image")
    ap.add_argument("--delete", action="store_true", help="remove the affected episodes' npz and mp4 from the folders")
    ap.add_argument("--hf_pr", action="store_true", help="open a pull request on the shared dataset deleting them there")
    ap.add_argument("--repo", default="borisww/g1-box-turn-sim")
    ap.add_argument("--recipe", default="pinch_v1")
    args = ap.parse_args()
    remote, total, bad_total = [], 0, 0
    for run in args.runs:
        run = run.rstrip("/")
        mp4s = sorted(glob.glob(os.path.join(run, "ep[0-9]*.mp4")))
        mp4s = [m for m in mp4s if "_overview" not in m]
        bad = [(m, a) for m in mp4s if (a := shell_area(m)) >= args.min_area]
        total += len(mp4s); bad_total += len(bad)
        print(f"{run}: {len(bad)} of {len(mp4s)} episodes affected" + (": " + " ".join(os.path.basename(m)[:-4] for m, _ in bad) if bad else ""), flush=True)
        name = os.path.basename(run)
        prefix = f"raw/{args.recipe}/" + (name[len(args.recipe) + 1:] if name.startswith(args.recipe + "_") else name)
        for m, a in bad:
            for path in (m, m[:-4] + ".npz"):
                remote.append(f"{prefix}/{os.path.basename(path)}")
                if args.delete and os.path.exists(path):
                    os.remove(path)
        if bad:
            with open(os.path.join(run, "head_shell_removed.json"), "w") as f:
                json.dump({"episodes": [os.path.basename(m)[:-4] for m, _ in bad], "area": [round(a, 4) for _, a in bad],
                           "removed_locally": bool(args.delete)}, f, indent=1)
    print(f"TOTAL {bad_total} of {total} episodes affected" + (" (removed locally)" if args.delete else ""))
    if args.hf_pr and remote:
        from huggingface_hub import CommitOperationDelete, HfApi

        api = HfApi()
        want = set(remote)
        main = set(api.list_repo_files(args.repo, repo_type="dataset"))
        # where each file is: on the main branch, or still in one of the open upload pull requests
        targets = {None: sorted(want & main)}
        for d in api.get_repo_discussions(args.repo, repo_type="dataset", discussion_type="pull_request"):
            if d.status in ("open", "draft") and (want - main):
                files = set(api.list_repo_files(args.repo, repo_type="dataset", revision=f"refs/pr/{d.num}"))
                here = sorted((want - main) & files)
                if here:
                    targets[d.num] = here
        done = False
        for num, paths in targets.items():
            if not paths:
                continue
            done = True
            ops = [CommitOperationDelete(path_in_repo=p) for p in paths]
            msg = f"Remove {len(ops) // 2} episodes with the head shell in view"
            if num is None:  # already merged: a new pull request that deletes them
                info = api.create_commit(args.repo, ops, repo_type="dataset", create_pr=True, commit_message=msg)
                print(f"new pull request deleting {len(ops)} files from main: {info.pr_url}")
            else:  # not merged yet: one more commit on that upload pull request
                api.create_commit(args.repo, ops, repo_type="dataset", revision=f"refs/pr/{num}", commit_message=msg)
                print(f"upload pull request #{num}: {len(ops)} files removed from it")
        if not done:
            print("none of these files are in the shared dataset (not uploaded, or already removed)")

if __name__ == "__main__":
    main()
