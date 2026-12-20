"""Motion-only score of scripts/show_chain_sim.py runs (no OCR): a box counts when its four side faces were
each shown square to the robot (within --align deg at the read), it never fell, and it stayed in place.

    python scripts/show_chain_motion.py outputs/run_a outputs/run_b ...
"""
import argparse
import json

import numpy as np

from motion_score import score_box

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--align", type=float, default=15.0, help="largest face misalignment at the read [deg]")
p.add_argument("--drift", type=float, default=0.06, help="largest box displacement from its first read position [m]")
args = p.parse_args()
tot = ok = fell = four = 0
tag_ok = tag_n = 0
tag_d = []
try:
    from g1_box_flip.sim_config import CFG
    HOME = tuple(CFG.raw["primitives"]["show"]["home"])[:2]
except Exception:
    HOME = (0.33, 0.0)
al, secs, by_h = [], [], {}
for run in args.runs:
    d = json.load(open(f"{run}/truth.json"))
    n_ok = 0
    for e in d["envs"]:
        fs = e["faces"]
        good, f4, up = score_box(e, args.align, args.drift)
        tot, ok, fell, four = tot + 1, ok + good, fell + (not up), four + f4
        n_ok += good
        if "table_z" in e:  # success by table height relative to the pelvis, 2 cm bins
            b = round(e["table_z"] / 0.02) * 2
            by_h.setdefault(b, [0, 0])
            by_h[b][0] += good
            by_h[b][1] += 1
        al += [abs(f["align_deg"]) for f in fs]
        secs.append(sum(f["face_s"] for f in fs) if fs and all("face_s" in f for f in fs) else e["seconds"])
        if len(fs) == 4 and "end_yaw_deg" in fs[-1]:  # ready for the tag attach: the box ends square (5 deg) within 2 cm of the spot
            off = (fs[-1]["end_yaw_deg"] + 45.0) % 90.0 - 45.0
            tag_n += 1
            tag_ok += bool(good and abs(off) <= 5.0 and np.hypot(fs[-1]["end_x"] - HOME[0], fs[-1]["end_y"] - HOME[1]) <= 0.02)
            tag_d.append(100 * np.hypot(fs[-1]["end_x"] - HOME[0], fs[-1]["end_y"] - HOME[1]))
        if not good:
            print(f"  {run} env {e['env']}: faces {[f['shown'] for f in fs]} align {[round(f['align_deg']) for f in fs]} "
                  f"end xy {[(round(f['end_x'], 2), round(f['end_y'], 2)) for f in fs]} tilt {[round(f.get('end_tilt_deg', 0)) for f in fs]}")
    print(f"{run}: {n_ok}/{len(d['envs'])}")
print(f"MOTION {ok}/{tot} boxes ({100 * ok / max(tot, 1):.0f}%): four faces shown {four}, fell {fell}; face misalignment at the read "
      f"median {np.median(al):.1f} deg, p90 {np.percentile(al, 90):.1f}; {np.mean(secs):.1f} s per box")
if tag_n:
    print(f"TAG-READY {tag_ok}/{tag_n} boxes: four faces shown and the box ends square within 5 deg and 2 cm of the spot; end position error median {np.median(tag_d):.1f} cm, p90 {np.percentile(tag_d, 90):.1f}")
if by_h:
    print("by table height vs pelvis [cm]: " + "  ".join(f"{b:+d}: {g}/{n}" for b, (g, n) in sorted(by_h.items())))
