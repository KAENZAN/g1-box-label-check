"""Best place for the box and for a tag that lies on an upturned cup (docs/tag_layout.md). No robot, no Isaac.

  python scripts/layout_search.py box --out outputs/layout      # box positions, tag fixed
  python scripts/layout_search.py tag --out outputs/layout      # tag positions, heights and headings, box fixed
  python scripts/layout_search.py best --out outputs/layout     # the tag positions with the most room for error
  python scripts/layout_search.py check [--edge 0.35 -0.29 0.0925 --heading -160] [--samples 100]   # one layout, with placing errors
Every point is a full plan (reach, collisions, limits of attach: in configs/sim.yaml).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # one process per core instead
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from g1_box_flip.attach_tag import AttachError, default_table_z  # noqa: E402
from g1_box_flip.kinematics import G1ArmKinematics  # noqa: E402
from g1_box_flip.tag_layout import BEST, Layout, apart, margin, plan_layout, turning_room, visible  # noqa: E402

# placing errors of `check`, uniform +-: tag [m], height [m], heading, tilt [deg], box [m], box yaw [deg], table height [m]
ERRORS = {"tag": 0.02, "height": 0.01, "heading": 10.0, "tilt": 6.0, "box": 0.02, "yaw": 5.0, "table": 0.01}
KIN = None


def one(job):
    """(result, smallest margin) of one layout; result 'ok' or the reason, without its numbers."""
    global KIN
    KIN = KIN or G1ArmKinematics()
    lay, tz, seeds = job
    if not apart(lay):
        return "holder, tag or box in each other's way or off the table", 0.0
    if not visible(lay, tz):
        return "not in the head camera picture", 0.0
    try:
        return "ok", margin(plan_layout(lay, KIN, tz, seeds=seeds))
    except AttachError as e:
        return str(e).split(" (")[0], 0.0


def sweep(jobs, workers, name=None, out=None):
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for i, (job, r) in enumerate(zip(jobs, ex.map(one, jobs)), 1):
            lay = job[0]
            rows.append({"edge": lay.edge, "heading": lay.heading, "tilt": lay.tilt, "box": [*lay.box_xy, lay.box_yaw], "result": r[0], "margin": round(r[1], 3)})
            if i % 200 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.json").write_text(json.dumps(rows))
    print(Counter(r["result"] for r in rows).most_common(12), flush=True)
    return rows


def rooms(rows, unit=(0.02, 0.02, 15.0)):
    """For every feasible tag position at one height: distance to the nearest refused one, in steps of x, y and heading
    (one step = 2 cm or 15 deg). Outside the grid counts as refused."""
    from scipy.ndimage import distance_transform_edt

    out = []
    for z in sorted({r["edge"][2] for r in rows}):
        R = [r for r in rows if r["edge"][2] == z]
        ax = [sorted({r["edge"][0] for r in R}), sorted({r["edge"][1] for r in R}), sorted({r["heading"] for r in R})]
        G = np.zeros([len(a) + 2 for a in ax], bool)
        at = lambda r: tuple(a.index(v) + 1 for a, v in zip(ax, (*r["edge"][:2], r["heading"])))  # noqa: E731
        for r in R:
            G[at(r)] = r["result"] == "ok"
        D = distance_transform_edt(G, sampling=[(a[1] - a[0]) / u if len(a) > 1 else 1.0 for a, u in zip(ax, unit)])
        out += [{**r, "room": round(float(D[at(r)]), 2)} for r in R if G[at(r)]]
    return sorted(out, key=lambda r: (-r["room"], -r["margin"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["box", "tag", "best", "check"])
    ap.add_argument("--out", type=Path, default=Path("outputs/layout"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--table_z", type=float, default=default_table_z())
    ap.add_argument("--edge", type=float, nargs=3, default=BEST.edge, metavar=("X", "Y", "HEIGHT"))
    ap.add_argument("--heading", type=float, default=BEST.heading)
    ap.add_argument("--tilt", type=float, default=0.0)
    ap.add_argument("--box", type=float, nargs=3, default=(*BEST.box_xy, 0.0), metavar=("X", "Y", "YAW_DEG"))
    ap.add_argument("--heights", type=float, nargs="+", default=[0.0925, 0.11])
    ap.add_argument("--samples", type=int, default=0)
    x = ap.parse_args()
    lay = Layout(tuple(x.edge), x.heading, x.tilt, tuple(x.box[:2]), x.box[2])
    if x.cmd == "box":
        jobs = [(Layout(lay.edge, lay.heading, lay.tilt, (round(a, 3), round(b, 3))), x.table_z, 2)
                for a in np.arange(0.28, 0.401, 0.01) for b in np.arange(-0.08, 0.081, 0.02)]
        rows = sweep(jobs, x.workers, "box", x.out)
        for a in sorted({r["box"][0] for r in rows}):
            print(f"box x {a:.2f}  y -8..+8 cm: " + " ".join("ok" if r["result"] == "ok" else ".." for r in rows if r["box"][0] == a))
    elif x.cmd == "tag":
        jobs = [(Layout((round(a, 3), round(b, 3), z), float(h), 0.0, lay.box_xy, lay.box_yaw), x.table_z, 2) for z in x.heights
                for a in np.arange(0.24, 0.501, 0.02) for b in np.arange(-0.40, -0.099, 0.03) for h in range(-195, -89, 15)]
        sweep(jobs, x.workers, "tag", x.out)
    elif x.cmd == "best":
        R = rooms(json.loads((x.out / "tag.json").read_text()))
        for z, n in Counter(r["edge"][2] for r in R).items():
            print(f"height {z * 100:.1f} cm: {n} layouts possible")
        for r in R[:15]:
            print(r)
    else:
        KIN = G1ArmKinematics()
        try:
            plan = plan_layout(lay, KIN, x.table_z)
        except AttachError as e:
            raise SystemExit(f"{lay}\nrefused: {e}")
        print(f"{lay}\nholder at {lay.cup_xy().round(3)}, hand yaw {lay.hand_yaw:.0f}, margin {margin(plan):.2f}, in view {visible(lay, x.table_z)}, apart {apart(lay)}, "
              f"{turning_room(lay, KIN, x.table_z) * 100:.1f} cm from the hand that turns the box\n{plan.report()}")
        if x.samples:
            rng, E, jobs = np.random.default_rng(0), ERRORS, []
            for _ in range(x.samples):
                u = rng.uniform(-1, 1, 9)
                jobs.append((Layout((lay.edge[0] + u[0] * E["tag"], lay.edge[1] + u[1] * E["tag"], lay.edge[2] + u[2] * E["height"]), lay.heading + u[3] * E["heading"],
                                    lay.tilt + u[4] * E["tilt"], (lay.box_xy[0] + u[5] * E["box"], lay.box_xy[1] + u[6] * E["box"]), lay.box_yaw + u[7] * E["yaw"]), x.table_z + u[8] * E["table"], 6))
            rows = sweep(jobs, x.workers)
            print(f"possible with placing errors: {sum(r['result'] == 'ok' for r in rows)}/{x.samples}")


if __name__ == "__main__":
    main()
