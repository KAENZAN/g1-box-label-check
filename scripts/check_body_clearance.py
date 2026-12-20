"""Body clearance of recorded arm motions (collision.py): the closest any arm link comes to the robot's
own body or the other arm, per episode.

  python scripts/check_body_clearance.py outputs/<run>/arm_cmd.npy          # show_chain_sim.py output
  python scripts/check_body_clearance.py outputs/<demos dir>                 # gen_demos.py episodes (state)
"""
import argparse
import glob
import os

import numpy as np

from g1_box_flip.collision import BodyCollision
from g1_box_flip.kinematics import G1ArmKinematics
from g1_box_flip.sim_config import CFG

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--every", type=int, default=3, help="check every n-th step")
ap.add_argument("--max", type=int, default=64, help="episodes at most")
args = ap.parse_args()
kin = G1ArmKinematics()
bc = BodyCollision(kin, CFG.robot.hand_side, None)
if os.path.isfile(os.path.join(args.src, "arm_cmd.npy")):  # a show_chain_sim.py run: (envs, steps, 14)
    eps = list(np.load(os.path.join(args.src, "arm_cmd.npy")))[: args.max]
elif os.path.isdir(args.src):
    eps = [np.load(f, allow_pickle=True)["state"] for f in sorted(glob.glob(os.path.join(args.src, "ep*.npz")))[: args.max]]
else:
    eps = list(np.load(args.src))[: args.max]
mins, worst = [], {}
for e, q in enumerate(eps):
    m, key = 9.0, None
    for k in range(0, len(q), args.every):
        v, kk = bc.min_clearance(q[k], table=False)
        if v < m:
            m, key = v, kk
    mins.append(m)
    worst[e] = (m, key)
mins = np.array(mins) * 100
print(f"BODY CLEARANCE: {len(mins)} episodes; min {mins.min():+.1f} cm, median {np.median(mins):+.1f} cm; "
      f"inside the body (< 0): {int((mins < 0).sum())}; closer than 1 cm: {int((mins < 1).sum())}")
for e, (m, key) in sorted(worst.items(), key=lambda kv: kv[1][0])[:4]:
    print(f"   episode {e}: {m * 100:+.1f} cm  {key}")
