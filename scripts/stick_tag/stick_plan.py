"""Shipping tag by a sticky stick: plan the whole move offline (no robot, no camera).

The tags lie flat on the table right of the box (3 rows x 2 columns). A 30 cm stick lies on two low supports along the table's near edge (the
only place the gripper reaches that the tags do not need; a 20.5 cm plate does not fit there), sticky at one end, a black band where the gripper takes it. The right gripper takes the stick by the band, stands it upright and presses its
sticky END FACE on a tag like a stamp (--level: the side of the sticky end instead), carries the tag to the box top; the left rubber fingers hold the tag down while the stick is lifted off;
the stick goes back on its supports.

The grip is the same all the way: the stick lies `--alpha` degrees from the fingers' direction (90 = straight across
them) and the hand is turned `--rho` degrees about the stick. The stick's direction on the table (az: 0 = the sticky
end straight ahead, 90 = to the left) and its dip are chosen per place: at the box, at each tag, on the plate. When
the direction at a tag differs from the one at the box, the tag lands turned by the difference; `yaw` in layout.json
is how to lay that tag on the table so that it lands square.

  python scripts/stick_tag/stick_plan.py [--tag 1..6 | --all] [--out outputs/stick_tag]
Checked every 0.1 s: reach, joint limits, both arms against the body (the real link shapes), the gripper against
table and box, the whole stick against body, left arm, table and box, the left fingers against the stick.
NOT checked: whether the tag sticks and comes off, the plate's rim, the other tags under the stick.
"""
import argparse, json, math, os, sys, types, warnings
import numpy as np
warnings.filterwarnings("ignore")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, os.path.join(REPO, "src"))
ap = argparse.ArgumentParser()
ap.add_argument("--tag", type=int, default=1); ap.add_argument("--all", action="store_true")
ap.add_argument("--table_z", type=float, default=-0.0727, help="table top in the pelvis frame (the robot's calibration, 12/19)")
ap.add_argument("--front_x", type=float, default=0.295, help="table edge nearest to the robot, ahead of the pelvis centre (from the real pictures: 0.29-0.33)")
ap.add_argument("--box", type=float, nargs=2, default=(0.415, -0.054), help="box centre (from the real pictures)")
ap.add_argument("--plate", type=float, nargs=2, default=None, help="where the band rests (x, y); default: along the table's near edge, right of the box, in front of the tags")
ap.add_argument("--rest_az", type=float, default=-90.0, help="direction of the resting stick: -90 = along the table edge, the sticky end to the right")
ap.add_argument("--approach", type=float, default=0.07, help="the hand comes straight down onto the resting stick from this height (9 cm needs a fast swing of the elbow at some places)")
ap.add_argument("--rest_h", type=float, default=0.034, help="the resting stick's axis above the table (on two supports 2.2 cm high)")
ap.add_argument("--stick", type=float, nargs=2, default=(0.30, 0.024), help="length, diameter")
ap.add_argument("--sticky", type=float, default=0.03, help="length of the sticky part at the end")
ap.add_argument("--band", type=float, default=0.15, help="from the band (where the gripper holds) to the sticky end face (upright) or to the middle of the sticky part (--level)")
ap.add_argument("--level", action="store_true", help="press the SIDE of the sticky end on the tag, the stick nearly level, instead of standing it on its end face")
ap.add_argument("--alpha", type=float, default=60.0); ap.add_argument("--rho", type=float, default=210.0)
ap.add_argument("--tags_x", type=float, nargs="+", default=(0.365, 0.425, 0.485)); ap.add_argument("--tags_y", type=float, nargs="+", default=(-0.19, -0.29))
ap.add_argument("--tag_size", type=float, nargs=2, default=(0.09, 0.06), help="across (y), deep (x): the text is upright for the robot")
ap.add_argument("--touch_dy", type=float, default=-0.020, help="where on the tag the stick touches, from its centre (right of it: the left hand holds the left part)")
ap.add_argument("--left_yaw", type=float, default=-35.0, help="left hand over the box: fingers pointing this far to the right of straight ahead"); ap.add_argument("--left_pitch", type=float, default=20.0)
ap.add_argument("--box_h", type=float, default=0.125, help="height of the box top above the table (measure it: the lid may stand up a little)")
ap.add_argument("--out", default="outputs/stick_tag")
args = ap.parse_args()
os.environ["G1_SIM_SET"] = ",".join(filter(None, [os.environ.get("G1_SIM_SET", ""), f"table.front_x={args.front_x}"]))
from g1_box_flip.kinematics import G1ArmKinematics
from g1_box_flip.attach_tag import ready_q
import g1_box_flip.attach_tag as aat
from g1_box_flip.collision import BodyCollision, _load
from g1_box_flip.sim_config import CFG
from scipy.spatial import ConvexHull

tz, FPS, TIP, BACK, ROLL = args.table_z, 30, 0.145, 0.010, 0.1; APP = args.approach
LEN, RAD = args.stick[0], args.stick[1] / 2; D = args.band; UP = not args.level; V = 89.9; FRONT = D if UP else D + args.sticky / 2; REAR = LEN - FRONT   # stick ahead of / behind the band
ALPHA, RHO = math.radians(args.alpha), math.radians(args.rho); S_HAND = np.array([math.cos(ALPHA), 0, -math.sin(ALPHA)])
TAG_W, TAG_D = args.tag_size; BOXH = args.box_h; top = tz + BOXH; bx, by = args.box
kin = G1ArmKinematics(); qr = ready_q(kin, tz); L, Rr = kin.palm_poses(qr); tip_r = Rr.translation + Rr.rotation[:, 0] * TIP
TK = CFG.attach.tack; up = np.array([0, 0, 1.0]); _t = CFG.table
col = BodyCollision(kin, "right", (tz, args.front_x, _t.size[0], _t.size[1], _t.size[2]))
colbox = BodyCollision(kin, "right", (top, bx - BOXH / 2, BOXH, BOXH, BOXH)); colbox.T_table[1, 3] = by
_B = _load("right")["bodies"]
HULL = {b: ConvexHull(_B[b][0]).equations for b in list(col.static) + [b for b in col.moving if b.startswith("left_")] + ["right_elbow_link"]}

def rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
def frame(az, dip):
    """Hand rotation and stick direction (toward the sticky end) for the stick pointing az in the table plane, its sticky end dipped."""
    az, dip = math.radians(az), math.radians(dip)
    s = np.array([math.cos(az) * math.cos(dip), math.sin(az) * math.cos(dip), -math.sin(dip)])
    h = np.cross(up, s); h /= np.linalg.norm(h); v = np.cross(s, h)
    y = math.cos(RHO) * h + math.sin(RHO) * v; x = math.cos(ALPHA) * s + math.sin(ALPHA) * np.cross(s, y)
    return np.c_[x, y, np.cross(x, y)], s
def band_at(P, az, dip):
    """Where the band is when the underside of the sticky part's middle lies on the point P."""
    return P + up * RAD * math.cos(math.radians(dip)) - frame(az, dip)[1] * D
def stick_of(m):
    """The stick for the right palm pose m: the band, the direction to the sticky end."""
    return m.translation + m.rotation[:, 0] * (TIP - BACK), m.rotation @ S_HAND
def slerp(Ra, Rb, s):
    import pinocchio as pin
    return Ra @ pin.exp3(s * pin.log3(Ra.T @ Rb))
def solve(lp, lR, tip, R, q, **kw):
    """Both arms. The right upper arm is kept out of the torso (roll_min); the left one reaches across to the box and needs
    that freedom: it is solved without the limit and checked against the body like everything else."""
    tp, tr = np.array([lp, tip - R[:, 0] * TIP]), np.array([lR, R])
    return np.r_[kin.solve(tp, tr, q, **kw)[0][:7], kin.solve(tp, tr, q, roll_min=ROLL, **kw)[0][7:]]
def path(q0, P0, Ra, P1, Rb, La, Lb, v=0.14, w=math.radians(50), slow=90.0):
    """Both hands on straight lines (the right one's fingertip from P0 to P1, turning from Ra to Rb). -> joints, worst error.
    Taken slower when a joint would have to move faster than `slow` deg/s (a short move of the hand can need a large one of the elbow)."""
    ang = math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))
    n = max(int(FPS * max(np.linalg.norm(P1 - P0) / v, np.linalg.norm(Lb[0] - La[0]) / v, ang / w, 0.8)), 2)
    for _ in range(2):
        q, out, worst = q0, [], 0.0
        for k in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * k / n); R = slerp(Ra, Rb, s); tip = P0 + s * (P1 - P0); lp, lR = La[0] + s * (Lb[0] - La[0]), slerp(La[1], Lb[1], s)
            q = solve(lp, lR, tip, R, q, iters=80, max_dq=3.0 / FPS); out.append(q.copy())
            ml, m = kin.palm_poses(q); worst = max(worst, float(np.linalg.norm(m.translation + m.rotation[:, 0] * TIP - tip)), float(np.linalg.norm(ml.translation - lp)))
        speed = float(np.degrees(np.abs(np.diff(np.vstack([q0[None], out]), axis=0)).max()) * FPS)
        if speed <= slow: break
        n = int(n * min(speed / (0.8 * slow), 4.0)) + 1
    return np.array(out), worst
def joint_move(q0, q1, speed=1.0):
    n = max(int(FPS * max(np.abs(q1 - q0).max() / speed, 1.2)), 2)
    return np.array([q0 + (0.5 - 0.5 * math.cos(math.pi * k / n)) * (q1 - q0) for k in range(1, n + 1)])
def clear(q, stick=True, left_on_box=False):
    """Clearances [m] of one posture: body (arms vs body and each other), table and box under the right hand, the stick vs
    body / left arm / right forearm, the stick over table and box, the left fingertips to the stick."""
    c = col.check(q); cb = colbox.check(q, table=True)
    out = dict(body=min(v for k, v in c.items() if k[1] != "table"), table=min(v for k, v in c.items() if k[1] == "table" and k[0].startswith("right")),
               box=min(v for k, v in cb.items() if k[1] == "table" and k[0].startswith("right")))
    if stick:
        ml, m = kin.palm_poses(q); g, s = stick_of(m); pts = g[None] + np.linspace(-REAR, FRONT, 31)[:, None] * s[None]; P = col.poses(q); best = 9.0
        for b, eq in HULL.items():
            T = col.static[b] if b in col.static else P[b]; loc = (pts - T[:3, 3]) @ T[:3, :3]
            if b == "right_elbow_link": loc = loc[:12]
            if b.startswith("left_") and left_on_box: continue      # the left hand works next to the stick: checked as `left` below
            best = min(best, float((loc @ eq[:, :3].T + eq[:, 3]).max(axis=1).min()) - RAD)
        on = pts[(pts[:, 0] > args.front_x)]; inbox = pts[(np.abs(pts[:, 0] - bx) < BOXH / 2 + RAD) & (np.abs(pts[:, 1] - by) < BOXH / 2 + RAD)]
        lt = ml.translation + ml.rotation @ np.array(TK.tip); u = np.clip((lt - pts[0]) @ s, 0, LEN)
        out.update(stick_body=best, stick_table=float(on[:, 2].min() - RAD - tz) if len(on) else 9.0, stick_box=float(inbox[:, 2].min() - RAD - top) if len(inbox) else 9.0,
                   left=float(np.linalg.norm(lt - pts[0] - u * s)) - RAD)
    return out
def pose_ok(G, az, dip, lift, Ln, contact=None):
    """Can the band be at G (stick az, dip) and `lift` above it, clear of everything? -> (joint margin deg, posture at G) or None"""
    R, s = frame(az, dip); q = qr; margin = 99.0; qs = []
    for dz in (0.0, lift):
        tip = G + up * dz + R[:, 0] * BACK; q = solve(Ln[0], Ln[1], tip, R, q, iters=300); m = kin.palm_poses(q)[1]
        if np.linalg.norm(m.translation + m.rotation[:, 0] * TIP - tip) > 0.003: return None
        c = clear(q)
        if c["body"] < 0.02 or c["stick_body"] < 0.02 or c["table"] < 0.005 or c["box"] < 0.004: return None
        if dz > 0 and (c["stick_table"] < 0.004 or c["stick_box"] < 0.004): return None
        if dz == 0 and contact == "rest" and c["stick_table"] < 0.004: return None
        margin = min(margin, float(np.degrees(np.minimum(q - kin.q_lo, kin.q_hi - q)).min())); qs.append(q)
    return (margin, qs[0]) if margin >= 5.0 else None
Lr = (L.translation, L.rotation)
def choose(P, azs, dips, lift=0.08):
    """The flattest stick (then the direction listed first) with which the sticky part can be pressed on P and lifted."""
    for dip in dips:
        for az in azs:
            r = pose_ok(band_at(P, az, dip), az, dip, lift, Lr)
            if r: return az, dip, r[0]
    return None
def tags(lay_az):
    out = []
    for i, (x, y) in enumerate((x, y) for x in args.tags_x for y in args.tags_y):
        c = np.array([x, y, tz]); best = None
        for skew in ((0, 15, -15, 30, -30, 45, -45, 60, -60, 90, -90) if UP else (0, 15, -15, 30, -30, 45)):      # the tag lies turned by `skew` on the table so that it lands square on the box
            az = lay_az - skew; P = c + rz(math.radians(-skew)) @ np.array([0, args.touch_dy, 0.0]) - up * 0.003   # 3 mm into the foam
            r = choose(P, (az,), (V,) if UP else (0, 4, 8, 12, 16, 20))
            if r: best = dict(k=i + 1, c=c, yaw=-skew, az=az, dip=r[1], P=P, margin=r[2]); break
        out.append(best or dict(k=i + 1, c=c, yaw=0, az=None, dip=None, P=None, margin=0))
    return out
def find_rest():
    cands = [(0.33, -0.32), (0.33, -0.35), (0.35, -0.32)] if args.plate is None else [tuple(args.plate)]
    best = None
    for x, y in cands:
        for az in (args.rest_az,):
            G = np.array([x, y, tz + args.rest_h]); r = pose_ok(G, az, 0, APP, Lr, contact="rest")
            if r and (best is None or r[0] > best[3]): best = (x, y, az, r[0])
        if best and best[3] > 20: break
    return best

def waypoints(t, lay, rest):
    """(name, band position, stick az, dip, finger gap mm[, left palm pose])"""
    rx_, ry_, raz = rest[:3]; Grest = np.array([rx_, ry_, tz + args.rest_h]); laz, ldip = lay[:2]
    G1 = band_at(t["P"], t["az"], t["dip"]); G2 = band_at(np.array([bx, by + args.touch_dy, top + 0.001]), laz, ldip)
    RL = aat.rpy(args.left_yaw, args.left_pitch, TK.roll); tack = np.array([bx, by + 0.025, top - TK.depth + 0.001]) - RL @ np.array(TK.tip)  # left fingertips on the tag's left part
    Lo, Lt = (tack + up * 0.06, RL), (tack, RL); OPEN, HOLD = 50.0, 18.0
    return [("over_stick", Grest + up * APP, raz, 0, OPEN), ("to_stick", Grest, raz, 0, OPEN), ("grip", None, None, None, HOLD), ("lift_stick", Grest + up * APP, raz, 0, HOLD),
            ("over_tag", G1 + up * 0.07, t["az"], t["dip"], HOLD), ("touch", G1, t["az"], t["dip"], HOLD), ("lift_tag", G1 + up * 0.09, t["az"], t["dip"], HOLD),
            ("over_box", G2 + up * 0.06, laz, ldip, HOLD), ("lay", G2, laz, ldip, HOLD), ("hold_over", G2, laz, ldip, HOLD, Lo), ("hold", G2, laz, ldip, HOLD, Lt),
            ("peel", G2 + up * 0.07, laz, ldip, HOLD, Lt), ("left_up", G2 + up * 0.07, laz, ldip, HOLD, Lo), ("left_home", G2 + up * 0.07, laz, ldip, HOLD, "ready"),
            ("over_plate", Grest + up * APP, raz, 0, HOLD), ("put_back", Grest + up * 0.002, raz, 0, HOLD), ("release", None, None, None, OPEN), ("leave", Grest + up * APP, raz, 0, OPEN),
            ("back", None, "ready", None, OPEN)]
TRANSIT = ("over_stick", "over_tag", "over_box", "over_plate")
def plan(t, lay, rest, show=True):
    q, P, R, Lc, segs, bad, holding = qr.copy(), tip_r, Rr.rotation, Lr, [], None, False
    for name, G, az, dip, mm, *left in waypoints(t, lay, rest):
        if G is None and az is None:
            holding = name == "grip"; segs.append(types.SimpleNamespace(name=name, q=np.repeat(q[None], int(0.8 * FPS), 0), mm=mm, holding=holding)); continue
        Ln = Lc if not left else Lr if left[0] == "ready" else left[0]; e = 0.0; q_from = q
        if az == "ready":
            qs, target, Rt = joint_move(q, qr), tip_r, Rr.rotation
        else:
            Rt, _ = frame(az, dip); target = G + Rt[:, 0] * BACK
            if name in TRANSIT and holding:   # up, straight across at a safe height (over the box top when the box is on the way), down
                SAFE = tz + BOXH + 0.07; LOW = tz + args.rest_h + 0.10; g0 = P - R[:, 0] * BACK; parts = []     # carries pass above the box top; over its rest the level stick cannot be held that high
                S0, S1 = (LOW if name == "over_tag" else SAFE), (LOW if name == "over_plate" else SAFE); g0 = P - R[:, 0] * BACK; parts = []
                if g0[2] < S0:
                    qa, e1 = path(q, P, R, P + up * (S0 - g0[2]), R, Lc, Lc); parts.append(qa); q, P, e = qa[-1], P + up * (S0 - g0[2]), max(e, e1)
                hi = target + up * max(0.0, S1 - G[2]); qa, e1 = path(q, P, R, hi, Rt, Lc, Ln)
                if e1 > 0.004 or float(np.degrees(np.abs(np.diff(np.vstack([q[None], qa]), axis=0)).max()) * FPS) > 150:
                    # the straight carry passes through hand angles the wrist cannot take: go joint by joint to the posture above the goal
                    # (the hand's path is then a curve; every check below still runs on it)
                    q1 = solve(Ln[0], Ln[1], hi, Rt, qr, iters=300); m1 = kin.palm_poses(q1)[1]; e1 = float(np.linalg.norm(m1.translation + m1.rotation[:, 0] * TIP - hi)); qa = joint_move(q, q1, speed=0.8)
                parts.append(qa); e = max(e, e1)
                if hi[2] > target[2] + 1e-6:
                    qb, e2 = path(qa[-1], hi, Rt, target, Rt, Ln, Ln); parts.append(qb); e = max(e, e2)
                qs = np.vstack(parts)
            elif name == "over_stick":        # from the ready posture: joint by joint to the posture over the stick
                q1 = solve(Ln[0], Ln[1], target, Rt, qr, iters=300); m = kin.palm_poses(q1)[1]; e = float(np.linalg.norm(m.translation + m.rotation[:, 0] * TIP - target)); qs = joint_move(q, q1)
            elif name == "lift_stick":        # back up the way the hand came down (the solver would otherwise swing the elbow)
                down = next(x for x in segs if x.name == "to_stick").q; qs = np.vstack([down[::-1][1:], segs[0].q[-1:]])
            else:
                qs, e = path(q, P, R, target, Rt, Lc, Ln)
        cs = [clear(x, stick=holding or name == "to_stick", left_on_box=bool(left) or name in ("hold_over", "hold", "peel", "left_up", "left_home")) for x in list(qs[::3]) + [qs[-1]]]
        w = {k: min(c[k] for c in cs if k in c) for k in ("body", "table", "box", "stick_body", "stick_table", "stick_box", "left") if any(k in c for c in cs)}
        margin = float(np.degrees(min((qs - kin.q_lo).min(), (kin.q_hi - qs).min()))); st = holding or name == "to_stick"
        why = None
        speed = float(np.degrees(np.abs(np.diff(np.vstack([q_from[None], qs]), axis=0)).max()) * FPS)
        if e > 0.004: why = "an arm does not reach"
        elif speed > 150: why = f"a joint would jump ({speed:.0f} deg/s)"
        elif w["body"] < 0.015: why = "an arm would touch the body"
        elif w["table"] < 0.004: why = "the gripper would touch the table"
        elif w["box"] < 0.003: why = "the gripper would touch the box"
        elif st and w["stick_body"] < 0.015: why = "the stick would touch the body or an arm"
        elif holding and name not in ("touch", "lift_tag", "over_tag", "put_back", "lift_stick", "over_plate") and w["stick_table"] < 0.003: why = "the stick would touch the table"
        elif holding and name not in ("lay", "hold_over", "hold", "peel", "over_box") and w["stick_box"] < 0.003: why = "the stick would pass through the box"
        elif holding and name in ("hold_over", "hold", "peel", "left_up") and w["left"] < 0.012: why = "the left fingers would touch the stick"
        if show:
            f = lambda k: f"{w[k] * 100:5.1f}" if k in w and w[k] < 8 else "    -"
            print(f"   {name:10s} {len(qs) / FPS:4.1f} s  error {e * 1000:4.1f} mm, joint margin {margin:5.1f} deg, fastest joint {speed:3.0f} deg/s | cm clear: arms-body {f('body')}, gripper-table {f('table')}, gripper-box {f('box')}, stick-body {f('stick_body')}, stick-table {f('stick_table')}, stick-box {f('stick_box')}, left-stick {f('left')}{'   <-- ' + why if why else ''}")
        q, P, R, Lc = qs[-1], target, Rt, Ln
        segs.append(types.SimpleNamespace(name=name, q=qs, mm=mm, holding=holding)); bad = bad or (f"{name}: {why}" if why else None)
    return segs, bad
if __name__ == "__main__":
    os.makedirs(args.out, exist_ok=True)
    best = None     # the stick's direction on the box with which the tags lie least turned on the table
    for az in (range(-180, 180, 30) if UP else (-30, -15, -45, 0, 15)):
        lay_ = choose(np.array([bx, by + args.touch_dy, top + 0.001]), (az,), (V,) if UP else (0, 5, 10, 15))
        if lay_ is None or lay_[2] < 10: continue
        T_ = tags(az); sc = (sum(t["az"] is None for t in T_), max(abs(t["yaw"]) for t in T_), sum(abs(t["yaw"]) for t in T_), sum(t["dip"] or 0 for t in T_))
        if best is None or sc < best[0]: best = (sc, lay_, T_)
        if sc[:2] == (0, 0): break
    if best is None: sys.exit("no way to lay the sticky end on the box top with this grip")
    lay, T = best[1], best[2]; ok = 0
    rest = find_rest()
    if rest is None: sys.exit("no place found where the stick can be taken from the plate with this grip")
    print(f"table {tz * 100:+.1f} cm, its near edge {args.front_x * 100:.1f} cm ahead; box at ({bx * 100:.1f}, {by * 100:+.1f}) cm; stick {LEN * 100:.0f} x {RAD * 200:.1f} cm, band {D * 100:.1f} cm from the middle of the sticky part ({REAR * 100:.1f} cm of stick behind it)")
    print(f"grip: stick {args.alpha:.0f} deg from the fingers, hand turned {args.rho:.0f} deg about it. On the box: " + (f"stick upright, hand turned {lay[0]:+.0f} deg" if UP else f"stick pointing {lay[0]:+.0f} deg, dipped {lay[1]:.0f} deg") + f" (joint margin {lay[2]:.0f} deg)")
    print(f"rest: band at ({rest[0] * 100:.0f}, {rest[1] * 100:+.0f}) cm, stick pointing {rest[2]:+.0f} deg, axis {args.rest_h * 100:.1f} cm above the table (joint margin {rest[3]:.0f} deg)")
    for t in (T if args.all else [T[args.tag - 1]]):
        if t["az"] is None:
            print(f"tag {t['k']} at ({t['c'][0] * 100:.0f}, {t['c'][1] * 100:+.0f}) cm: REFUSED, the sticky end cannot be pressed on it clear of everything", flush=True); continue
        segs, bad = plan(t, lay, rest, show=not args.all); ok += bad is None
        print(f"tag {t['k']} at ({t['c'][0] * 100:.0f}, {t['c'][1] * 100:+.0f}) cm, laid turned {t['yaw']:+d} deg" + ("" if UP else f", stick dipped {t['dip']} deg on it") + ": " + (f"plans, {sum(len(s.q) for s in segs) / FPS:.0f} s" if bad is None else "REFUSED, " + bad), flush=True)
        names = [s.name for s in segs]; n = [len(s.q) for s in segs]
        np.savez(os.path.join(args.out, f"plan_tag{t['k']}.npz"), q=np.vstack([s.q for s in segs]), mm=np.concatenate([np.full(len(s.q), s.mm) for s in segs]),
                 holding=np.concatenate([np.full(len(s.q), s.holding) for s in segs]), seg=np.concatenate([np.full(k, i) for i, k in enumerate(n)]), names=np.array(names), ok=bad is None)
    json.dump(dict(table_z=tz, front_x=args.front_x, box=list(args.box), plate=list(rest[:2]), rest_az=rest[2], rest_h=args.rest_h, stick=list(args.stick), sticky=args.sticky, band=D, alpha=args.alpha, rho=args.rho,
                   lay_az=lay[0], lay_dip=lay[1], upright=UP, front=FRONT, touch_dy=args.touch_dy, tip=TIP, back=BACK,
                   tags=[dict(k=t["k"], centre=t["c"].tolist(), w=TAG_W, d=TAG_D, yaw=t["yaw"], az=t["az"], dip=t["dip"]) for t in T]), open(os.path.join(args.out, "layout.json"), "w"), indent=1)
    if args.all: print(f"{ok} of {len(T)} tags plan")
