"""Does the pick plan for every slot of the tag jig (src/g1_box_flip/tag_jig.py)? Offline, no robot, no camera.
Runs pinch_tag.py --no_measure once per slot with that slot's tag as the only one, and prints one line per slot.
  python scripts/yolo_tag/jig_check.py [--near_x 0.29 --row_pitch 0.12 ...] [--table_z -0.065] [--box_x 0.33]"""
import argparse, dataclasses, json, os, subprocess, sys, tempfile
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from g1_box_flip.tag_jig import Jig
ap = argparse.ArgumentParser()
for f in dataclasses.fields(Jig):
    ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
ap.add_argument("--table_z", type=float, default=-0.065); ap.add_argument("--box_x", type=float, default=0.33)
ap.add_argument("--verbose", action="store_true")
args = ap.parse_args()
jig = Jig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(Jig)})
ok = 0
for t in jig.measured(args.table_z):
    out = tempfile.mkdtemp()
    json.dump(dict(tags=[t], box=[args.box_x, 0.0, 0.0], table_z=args.table_z), open(os.path.join(out, "tags.json"), "w"))
    r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(REPO, "scripts/yolo_tag/pinch_tag.py"), "--no_measure", "--cam_dy", "0", "--dz", "0"],
                       env=dict(os.environ, YOLO_TAG_OUT=out), capture_output=True, text=True)
    lines = [l for l in r.stdout.strip().split("\n") if l.strip()]
    good = r.returncode == 0 and "plan only" in lines[-1]; ok += good
    why = "" if good else next((l for l in reversed(lines) if "refused" in l), lines[-1] if lines else r.stderr.strip()[-200:])
    low = min([float(l.split("gripper lowest")[1].split("cm")[0]) for l in lines if "gripper lowest" in l], default=float("nan"))
    print(f"{t['name']}: free edge ({t['free'][0] * 100:.1f}, {t['free'][1] * 100:+.1f}) cm, {100 * (t['free'][2] - args.table_z):.1f} cm up: "
          f"{'plans, gripper lowest %.1f cm above the table' % low if good else why.strip()}", flush=True)
    if args.verbose: print("\n".join(lines))
print(f"{ok} of {jig.n_rows * jig.n_cols} slots plan (the planner does not know the jig as an obstacle)")
for r, h in enumerate(jig.hand_room(), 2):
    print(f"row {r}: the row before it is {h * 100:.1f} cm under its tag plane; the open gripper needs about 4 cm")
