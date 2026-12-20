"""Take one shipping tag that sticks out toward the robot with air under it (wedged in a slit of an upturned paper cup,
lying on a carton, ...), lay it on the middle of the box top and press it on. docs/yolo_tag.md.
Right arm with the Dex1-1 gripper rolled to the tag's slope (one finger above the tag, one below). Straight-line hand
paths; checked are reach, the table and the distance between the hands, NOT collisions in general: read the printed
numbers and watch every segment (it asks before each).
  pinch_tag.py [--tag N] [--speed 1.0] [--run]        (without --run: measure and plan only, nothing moves)"""
import argparse, importlib.util, json, math, subprocess, sys, types, numpy as np
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.environ.get("YOLO_TAG_OUT", os.path.join(REPO, "outputs", "yolo_tag")); os.makedirs(OUT, exist_ok=True)  # tags.json, pictures
CAMERA = os.environ.get("G1_CAMERA", "remote:192.168.123.164:5601")  # scripts/head_camera_server.py on the robot's PC2
CALIB = os.environ.get("G1_CALIB", os.path.join(REPO, "calib.json"))  # scripts/robot_run.py calib
ENGINE = os.environ.get("YOLO_ENGINE", "yoloe-11s-seg.engine")  # scripts/yolo_tag/yolo_export.py
import warnings; warnings.filterwarnings("ignore")  # the prompts go to stderr: keep it readable instead of hiding it
R0 = REPO; sys.path.insert(0, R0 + "/src")
spec = importlib.util.spec_from_file_location("at", R0 + "/scripts/attach_tag.py"); at = importlib.util.module_from_spec(spec); spec.loader.exec_module(at)
from g1_box_flip.kinematics import G1ArmKinematics
from g1_box_flip.attach_tag import ready_q
import g1_box_flip.attach_tag as aat
ap = argparse.ArgumentParser(); ap.add_argument("--tag", type=int, default=None, help="1 = the leftmost usable tag"); ap.add_argument("--speed", type=float, default=1.0)
ap.add_argument("--run", action="store_true"); ap.add_argument("--iface", default="end0"); ap.add_argument("--no_measure", action="store_true")
ap.add_argument("--open_mm", type=float, default=80.0)  # 80 mm = 4.86 rad; the organizers allow 0.05 .. 5.2 rad, never more
ap.add_argument("--dz", type=float, default=0.005, help="raise the grasp by this much [m]: the arm hangs 1.1 cm lower than commanded, the camera sees it 0.7 cm higher than its joint angles say (12/19)")
ap.add_argument("--finger_axis", default="y", choices=["y", "z"], help="hand axis along which the fingers open (y: they slide on a rail across the level hand, seen 12/19)")
# The head camera sees things 3.5 cm more to the right than the arm reaches them (12/19: gripper seen at y -25.0 / -25.3 cm,
# -21.4 / -21.9 cm by its joint angles, in two poses). The camera's sideways place on the head is nominal, not calibrated.
ap.add_argument("--close_rad", type=float, default=0.05, help="motor angle when closed on the tag [rad]")
ap.add_argument("--no_left_tack", action="store_true", help="do not hold the tag down with the left hand")
ap.add_argument("--no_press", action="store_true", help="lay the tag on the box only")
ap.add_argument("--cam_dy", type=float, default=0.035, help="added to every y the camera measures [m]")
# air needed under the free end. The depth camera smears the tag's front edge down to about 2 cm under it, so a tag that hangs free reads 1.5 .. 2.5 cm
ap.add_argument("--min_gap", type=float, default=0.012)
args = ap.parse_args()
def refuse(msg):
    print(msg, flush=True); sys.exit(1)
if not args.no_measure:
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tag_measure.py")], check=True, stderr=subprocess.DEVNULL)
assert args.open_mm * 0.0607 <= 5.2, "opening beyond the organizers' 5.2 rad"
M = json.load(open(os.path.join(OUT, "tags.json"))); tz = M["table_z"]
for t_ in M["tags"]:
    t_["free"][1] += args.cam_dy; t_["centre"][1] += args.cam_dy
if M["box"] is not None: M["box"][1] += args.cam_dy
tags = sorted([t for t in M["tags"] if not t["cut"]], key=lambda t: -t["centre"][1])
if not tags: refuse("refused, nothing moved: no complete tag in the picture")
if M["box"] is None: refuse("refused, nothing moved: the box was not found")
bx, by, _ = M["box"]; top = tz + 0.125
kin = G1ArmKinematics(); qr = ready_q(kin, tz); L, Rr = kin.palm_poses(qr)
FPS, TIP = at.FPS, 0.145
def rx(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def slerp(Ra, Rb, s):
    import pinocchio as pin
    return Ra @ pin.exp3(s * pin.log3(Ra.T @ Rb))
def path(q, P0, Ra, P1, Rb, La=None, Lb=None, v=0.10):
    """Joint path that takes the right fingertip centre from P0 (rotation Ra) to P1 (Rb) on a straight line, and the
    left palm from pose La to Lb ((position, rotation); default: it stays at the ready pose)."""
    La = La or (L.translation, L.rotation); Lb = Lb or La
    n = max(int(FPS * max(np.linalg.norm(P1 - P0) / v, np.linalg.norm(Lb[0] - La[0]) / v, 1.2)), 2); out, worst = [], 0.0
    for k in range(1, n + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * k / n); R = slerp(Ra, Rb, s); tip = P0 + s * (P1 - P0)
        lp, lR = La[0] + s * (Lb[0] - La[0]), slerp(La[1], Lb[1], s)
        q, res = kin.solve(np.array([lp, tip - R[:, 0] * TIP]), np.array([lR, R]), q, iters=40, max_dq=3.0 / FPS)
        out.append(q.copy()); ml, m = kin.palm_poses(q)
        worst = max(worst, float(np.linalg.norm(m.translation + m.rotation[:, 0] * TIP - tip)), float(np.linalg.norm(ml.translation - lp)))
    return np.array(out), worst, float(np.degrees(np.arccos(np.clip((np.trace(kin.palm_poses(q)[1].rotation.T @ Rb) - 1) / 2, -1, 1))))
tip_r = Rr.translation + Rr.rotation[:, 0] * TIP
def low_point(tip, R):
    """Lowest point of the gripper (housing and open fingers) for the fingertip centre at `tip`, hand rotation R."""
    palm = tip - R[:, 0] * TIP
    pts = [palm + R[:, 0] * x + R[:, 1] * y + R[:, 2] * z for x in (0.0, 0.074) for y in (-0.036, 0.036) for z in (-0.036, 0.036)]
    half = min(args.open_mm, 85.0) / 2000 + 0.012; pts += [palm + R[:, 0] * 0.145 + R[:, 1] * y for y in (-half, half)]  # the open fingers' tips
    pts += [tip + R[:, 1] * y for y in (-0.022, 0.022)]
    return min(p[2] for p in pts)
CLOSED = args.close_rad / 0.0607  # mm; the organizers' lower limit is 0.05 rad (0.8 mm between the fingers), 0 only when the staff allow it
assert 0.0 <= args.close_rad <= 0.5
def grasp(t, s1):
    """Fingertip target, hand rotation and the two approach points for tag t; s1: which finger is above."""
    # The tag may lie turned: take its edge that faces the robot (the one nearest parallel to the picture's lower
    # side), grasp at that edge's middle and come straight from the robot's side, in the tag's plane.
    al, n0 = np.array(t["a_in"]), np.array(t["n"]); w = np.cross(n0, al); c = np.array(t["centre"])
    edges = [(-al, np.array(t["free"])), (al, c + al * t["length"] / 2), (-w, c - w * t["width"] / 2), (w, c + w * t["width"] / 2)]
    out, E = max(edges, key=lambda e: -e[0][0])
    # a tag tilted less than 15 deg is taken level: 1.8 cm in, the tilt moves it 5 mm at most inside the 25 mm opening,
    # and the level hand reaches farther
    nn = n0 if abs(t["tilt"]) >= 15 else np.array([0, 0, 1.0]) * np.sign(n0[2] or 1.0)
    a = np.array([1.0, 0, 0]) - nn * nn[0]; a /= np.linalg.norm(a); n = nn * s1; n0 = nn
    cy, sy = math.cos(YAW), math.sin(YAW); a = a * cy + np.cross(n0, a) * sy  # come in a little from one side, still in the tag's plane
    if STRAIGHT:  # hand level and straight ahead, only rolled to the tag's slope: the pads meet the paper a little askew, it bends
        a = np.array([math.cos(YAW), math.sin(YAW), 0.0]); n = nn - a * (nn @ a); n = n / np.linalg.norm(n) * s1
    t["edge"] = E.tolist(); t["turn"] = float(np.degrees(np.arccos(np.clip(-out @ a, -1, 1))))
    # Dex1-1: with the hand level its two fingers are one above the other (hand z), configs/sim.yaml push_tip_z;
    # seen on the robot 12/19: turned 90 deg about the hand axis, both fingers passed under the tag
    R = np.c_[a, np.cross(n, a), n] if args.finger_axis == "z" else np.c_[a, n, np.cross(a, n)]
    G = E + a * 0.018 + [0, 0, args.dz]
    return G, R, G - a * 0.09
# Laying the tag on the box and pressing it on follows the team's attach_tag (PR 23, configs/sim.yaml attach): tag
# centre 15 mm above the middle of the box top, nose 15 deg down so its far edge lands first; the left rubber fingers
# hold it down while the gripper opens 12 mm and backs out 7 cm; then the closed fingertips press the middle, 50 deg
# nose down, for 0.5 s. Differences: the tag lies ahead of the fingertips here (it was pinched at its near edge),
# so the hand points straight at the box, and the left fingers come down 1.5 cm ahead and left of the middle.
ATT = at.CFG.attach; TK = ATT.tack; YD = math.degrees(M["box"][2]) if abs(M["box"][2]) < math.radians(20) else 0.0
def ry(deg): c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(deg): c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def waypoints(t, s1, dx, dy):
    G, R, pre = grasp(t, s1); a = R[:, 0]; up = np.array([0, 0, 1.0])
    B = rz(YD) @ np.c_[[1.0, 0, 0], [0, 0, s1], np.cross([1.0, 0, 0], [0, 0, s1])]  # hand level, the finger that was above stays above: the tag is not turned over
    Rp, Rs = rz(YD) @ ry(ATT.place.pitch) @ rz(-YD) @ B, rz(YD) @ ry(ATT.press.pitch) @ rz(-YD) @ B
    c = np.array([bx + ATT.bias[0] + dx, by + ATT.bias[1] + dy, top])
    place = c + up * ATT.place.height - Rp[:, 0] * (0.045 - 0.018)  # fingertips 1.8 cm in from the edge of a 9 cm tag
    RL = aat.rpy(TK.yaw + YD, TK.pitch, TK.roll); tack = c + rz(YD) @ [0.015, 0.015, 0] + up * (aat.TAG_THICK - TK.depth) - RL @ np.array(TK.tip)
    Lr, Lo, Lt = (L.translation, L.rotation), (tack + up * 0.06, RL), (tack, RL); rel = float(ATT.open_mm.release)
    W = [("to_tag", pre, R, args.open_mm), ("insert", G, R, args.open_mm), ("close", None, None, CLOSED),
         ("pull", G - a * 0.08, R, CLOSED), ("lift", G - a * 0.08 + [0, 0, 0.05], R, CLOSED),  # straight out of the slit first, then up
         ("carry", place + up * 0.07, Rp, CLOSED), ("lower", place, Rp, CLOSED)]
    if not args.no_left_tack: W += [("tack_over", place, Rp, CLOSED, Lo), ("tack", place, Rp, CLOSED, Lt)]
    W += [("open", None, None, rel), ("retreat", place - Rp[:, 0] * 0.07, Rp, rel), ("raise", place - Rp[:, 0] * 0.07 + up * 0.05, Rp, rel)]
    if not args.no_left_tack: W += [("tack_up", place - Rp[:, 0] * 0.07 + up * 0.05, Rp, rel, Lo), ("left_home", place - Rp[:, 0] * 0.07 + up * 0.05, Rp, rel, Lr)]
    if not args.no_press:
        W += [("shut", None, None, CLOSED), ("press_over", c + up * 0.05, Rs, CLOSED), ("press", c - up * ATT.press.depth, Rs, CLOSED), ("up", c + up * 0.06, Rs, CLOSED)]
    return W + [("back", np.array([c[0] - 0.10, c[1], top + 0.08]), Rr.rotation, CLOSED if not args.no_press else rel)]
def plan(W, show):
    q, P, R, Lc, segs, err, rot = qr.copy(), tip_r, Rr.rotation, (L.translation, L.rotation), [], 0.0, 0.0
    for name, target, Rt, mm, *left in W:
        if target is None:
            segs.append(types.SimpleNamespace(name=name, seconds=0.8, open_mm=mm, settle=0.0, hold=1.6 if name == "close" else 0.5, q=np.array([q]))); continue
        Ln = left[0] if left else Lc
        qs, e, r = path(q, P, R, target, Rt, Lc, Ln); q, P, R, Lc = qs[-1], target, Rt, Ln; err, rot = max(err, e), max(rot, r)
        low = min(low_point(m.translation + m.rotation[:, 0] * TIP, m.rotation) for m in (kin.palm_poses(x)[1] for x in qs[::5])) - tz
        # the left fingertips and the gripper: never nearer than 2.5 cm (fingertip point to the gripper's centre line)
        near = 9.0
        for x in qs[::5]:
            ml, mr = kin.palm_poses(x); lt = ml.translation + ml.rotation @ np.array(TK.tip); u = np.clip((lt - mr.translation) @ mr.rotation[:, 0], 0, TIP)
            near = min(near, float(np.linalg.norm(lt - mr.translation - mr.rotation[:, 0] * u)))
        if show: print(f"      {name:10s} error {e * 1000:5.1f} mm, rotation {r:4.1f} deg, joint limit margin {float(np.degrees(min((qs - kin.q_lo).min(), (kin.q_hi - qs).min()))):5.1f} deg, gripper lowest {low * 100:4.1f} cm above the table, left fingertips to gripper {near * 100:4.1f} cm")
        segs.append(types.SimpleNamespace(name=name, seconds=len(qs) / FPS, open_mm=mm, settle=0.3, hold=float(ATT.press.hold) if name == "press" else 0.2, q=qs))
        if err > 0.004 or rot > 4: return "reach"
        if low < 0.012: return "table"
        if near < 0.025: return "hands"
    allq = np.vstack([s.q for s in segs]); return float(np.degrees(min((allq - kin.q_lo).min(), (kin.q_hi - allq).min()))), segs
# which tag, which finger on top, how the gripper is turned for the carry, and where on the box top the tag is laid
best, why, YAW, STRAIGHT = None, {}, 0.0, False
order = [tags[args.tag - 1]] if args.tag else sorted(tags, key=lambda t: -t["gap"])
# the widest opening whose fingers stay clear of the table: a low or steep tag leaves less room under it
for om in [o for o in (args.open_mm, 60.0, 45.0, 30.0) if o <= args.open_mm]:
  args.open_mm = om
  for t in order:
      k = tags.index(t) + 1
      if t["gap"] < args.min_gap: why[k] = f"only {t['gap'] * 100:.1f} cm of air under its free end ({args.min_gap * 100:.1f} needed for the lower finger)"; continue
      for STRAIGHT, YAW, s1 in [(m, math.radians(y), s) for m in (False, True) for y in (0, -15, 15, -30, 30) for s in (1, -1)]:
          for dy in (0.0, -0.02, -0.04):
              for dx in (0.0, -0.02, -0.04):
                  for sign in (s1,):
                      p = plan(waypoints(t, s1, dx, dy), False)
                      if isinstance(p, tuple): best = (p[0], p[1], sign, dx, dy, t, s1, k); break
                      why[k] = "the gripper would touch the table" if p == "table" else "the left fingers would come too near the gripper" if p == "hands" else "an arm does not reach a point of the path"
                  if best or p == "table": break
              if best or p == "table": break
          if best: break
      if best: break
  if best: break
if best is None: refuse("refused, nothing moved: " + "; ".join(f"tag {k}: {v}" for k, v in why.items()))
margin, segs, sign, dx, dy, t, s1, k = best
print(f"gripper opens {args.open_mm:.0f} mm")
print(f"grasp: middle of the tag's edge facing the robot ({t['edge'][0] * 100:.1f}, {t['edge'][1] * 100:+.1f}) cm; that edge is turned {t['turn']:.0f} deg; the hand comes in {math.degrees(YAW):+.0f} deg from straight ahead")
print(f"tag {k} (counted from the left): free end ({t['free'][0] * 100:.1f}, {t['free'][1] * 100:+.1f}) cm, {100 * (t['free'][2] - tz):.1f} cm above the table, tilted {t['tilt']:.0f} deg; fingertips go in 1.8 cm")
print(f"box: centre ({bx * 100:.1f}, {by * 100:+.1f}) cm; the tag is laid on its top and pressed on, {abs(dx) * 100:.0f} cm nearer and {abs(dy) * 100:.0f} cm to the right of the middle; closest to a joint limit {margin:.1f} deg")
plan(waypoints(t, s1, dx, dy), True)
Gs, Rs, pres = grasp(t, s1); json.dump(dict(pre=pres.tolist(), G=Gs.tolist(), R=Rs.tolist(), free=t['free'], dz=args.dz), open(os.path.join(OUT, 'pinch_target.json'), 'w'))
for s in segs: print(f"   {s.name:9s} {s.seconds / args.speed:5.1f} s  gripper {s.open_mm:.0f} mm")
if not args.run: print("plan only: nothing moved"); raise SystemExit
print("Check: nobody within 60 cm of the robot's sides, e-stop in hand, nothing moved on the table since the picture.")
if input(f"move at {args.speed:.2f} x speed? [y/N] ").strip().lower() != "y": raise SystemExit
a = types.SimpleNamespace(iface=args.iface, mode="motion"); robot = at.make_robot(a, kin); r = at.Runner(robot, kin, args.speed, True)
q_rest = None; robot.start()
try:
    r.q = robot.shaper.q_cmd.copy()
    q_rest = r.q.copy() if at.hands_low(kin, r.q, tz) else None
    if q_rest is not None:
        print("  raising the hands at the sides first", flush=True); r.home(at.side_pose(qr), 4.0)
    r.home(qr, 4.0)
    for s in segs: r.segment(s)
    r.home(qr, 4.0)
except KeyboardInterrupt:
    print("interrupted: opening nothing, hands up, back to the ready pose", flush=True); r.raise_and_home(qr)
finally:
    try:
        if q_rest is not None:
            print("  back to the hanging pose by the sides", flush=True); r.home(at.side_pose(qr), 3.0); r.home(q_rest, 4.0)
    finally:
        robot.stop()
