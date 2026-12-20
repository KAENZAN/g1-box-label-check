"""Recheck every recorded arm command and score stopped episodes as failures.

Run on saved show_chain_sim.py outputs. Uses the repository's default MOTION
criteria and adds an episode-level clearance check. No OCR or image input.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from g1_box_flip.kinematics import G1ArmKinematics
from g1_box_flip.sim.clearance_guard import ClearanceGuard
from motion_score import score_box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--margin", type=float, default=.02)
    args = parser.parse_args()
    if not np.isfinite(args.margin) or args.margin < .02:
        parser.error("The required clearance is at least .02 m")
    guard = ClearanceGuard(G1ArmKinematics(), "right", args.margin)
    worst = np.inf
    seen = set()
    bins = Counter()
    passed = stops = unsafe = total = 0
    for run in args.runs:
        data = json.loads((run / "truth.json").read_text())
        seed = data["args"]["seed"]
        if seed in seen:
            raise ValueError(f"Repeated seed {seed}")
        seen.add(seed)
        cmds = np.load(run / "arm_cmd.npy")
        if (cmds.shape != (len(data["envs"]), round(data["seconds_per_box"] * data["args"]["fps"]), 14)
                or len(cmds) != data["args"]["num_envs"]):
            raise ValueError(f"Incomplete trajectory in {run}")
        for i, (env, episode) in enumerate(zip(data["envs"], cmds)):
            if env["env"] != i or env["hand_side"] != "right":
                raise ValueError(f"Unexpected environment {run} {i}")
            stop = "stop_step" in env
            if stop:
                k = env["stop_step"]
                if not 0 <= k < len(episode) or not np.all(episode[k:] == episode[max(0, k-1)]):
                    raise ValueError(f"Commands continued after stop in {run} {i}")
            minimum = np.inf
            violation = None
            for k, q in enumerate(episode):
                minimum = guard.minimum(q, minimum)
                if minimum < args.margin and violation is None:
                    violation = k
            worst = min(worst, minimum)
            ok = score_box(env)[0] and violation is None
            if not ok:
                print(f"seed={seed} env={i} stop={env.get('stop_step')} clearance_violation={violation}")
            passed += int(ok)
            stops += int(stop)
            unsafe += int(violation is not None)
            total += 1
            bins[round(env["table_z"] / .02) * 2, ok] += 1
    print(f"Minimum over all recorded commands {100*worst:.3f} cm")
    print(f"Qualified boxes {passed}/{total}, stopped {stops}, below {args.margin:g} m: {unsafe}")
    for h in sorted({h for h, _ in bins}):
        print(f"{h:+d} cm: {bins[h, True]}/{bins[h, True] + bins[h, False]}")
    if unsafe or total < 96 or passed * 10 < total * 9:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
