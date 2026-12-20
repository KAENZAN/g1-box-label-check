"""Which tags on the table can the sticky stick take, and with which ready-made plan? Camera only: nothing here moves the robot.

The plans are made beforehand for a 2 cm grid of stamp points (scripts/stick_tag/lib: one checked plan per point, index.json), because
planning one takes minutes. This reads the tags found by YOLO + depth (scripts/yolo_tag/tag_measure.py -> tags.json: centre and long
axis of every tag in the pelvis frame), and for every tag chooses the grid point on it from which the tag lands best on the box.

    python scripts/yolo_tag/tag_measure.py && python scripts/stick_tag/stick_pick.py          # on the Jetson, robot's camera
    python scripts/stick_tag/stick_pick.py --tags tags.json --photo frame.png [--crop]        # from files
    python scripts/stick_tag/stick_pick.py --map --photo frame.png [--crop] --save reach.jpg  # only draw the range

Picture: green = stamp points with a checked plan, red = points the hand can hold the stick on but the whole sequence fails,
nothing = out of reach. Per tag: its outline, the chosen stamp point, and how it will lie on the box.
The tag lands turned: the hand can turn the upright stick only within a window that depends on the place, so the turn is given, not chosen.
"""
import argparse, json, math, os, sys
import numpy as np
import cv2
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--lib", default=os.path.join(HERE, "lib")); ap.add_argument("--tags", default=os.path.join(REPO, "outputs", "yolo_tag", "tags.json"))
ap.add_argument("--photo", default=None); ap.add_argument("--crop", action="store_true"); ap.add_argument("--map", action="store_true"); ap.add_argument("--save", default=None)
ap.add_argument("--tag_size", type=float, nargs=2, default=(0.09, 0.06), help="long, short side")
ap.add_argument("--no_camera", action="store_true", help="no picture, the table only")
args = ap.parse_args()
CALIB = os.environ.get("G1_CALIB", os.path.join(REPO, "calib.json")); CAMERA = os.environ.get("G1_CAMERA", "remote:192.168.123.164:5601")
IDX = json.load(open(os.path.join(args.lib, "index.json"))); LAY = IDX["layout"]; E = IDX["plans"]; GRID = IDX["grid"]
bx, by = LAY["box"]; TZ = LAY["table_z"]; DY = LAY["touch_dy"]; LAY_AZ = LAY.get("lay_az", 0); RAD = LAY.get("contact_r", LAY.get("stick", [0, 0.024])[1] / 2); FINGER = 0.025   # left fingertips: this far left of the box centre
def rz(deg): a = math.radians(deg); return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
def wrap90(a): return (a + 90) % 180 - 90

def choose(c, psi):
    """Tag centre c (x, y), its long axis psi deg from the y axis (0 = lying square to the robot). -> the best plan for it, or (None, why)"""
    Lh, Sh = args.tag_size[0] / 2, args.tag_size[1] / 2; ax = rz(psi) @ np.array([0, 1.0]); sh = rz(psi) @ np.array([1.0, 0]); best = None; near = False
    for e in E:
        d = np.array([e["x"], e["y"]]) - c; u, v = float(d @ ax), float(d @ sh)
        if abs(u) > Lh + 0.01 or abs(v) > Sh + 0.01: continue
        near = True
        if not e["ok"] or abs(u) > Lh - RAD + 0.002 or abs(v) > Sh - RAD + 0.002: continue      # the whole end face on the tag
        skew = e["turn"] if "turn" in e else LAY_AZ - e["az"]                                                                  # the tag turns by this between table and box
        f = d + rz(-skew) @ np.array([0, FINGER - DY])                                           # where on the tag (table frame) the left fingertips will press
        fm = min(Lh - abs(float(f @ ax)), Sh - abs(float(f @ sh)))                               # their distance inside the tag's edge
        land_c = np.array([bx, by + DY]) - rz(skew) @ d; land_yaw = wrap90(psi + skew)
        Cn = [land_c + rz(psi + skew) @ np.array([sx * Sh, sy * Lh]) for sx in (-1, 1) for sy in (-1, 1)]
        over = max(0.0, max(max(abs(p[0] - bx), abs(p[1] - by)) for p in Cn) - 0.0625)           # how far a corner hangs over the box top
        score = (fm < 0.005, round(max(over - 0.01, 0), 3), -min(fm, 0.015), abs(land_yaw))
        if best is None or score < best[0]: best = (score, dict(file=e["file"], stamp=[e["x"], e["y"]], az=e["az"], turn=skew, land_yaw=land_yaw, land_centre=land_c.tolist(), finger_in=fm, overhang=over))
    if best is None: return None, ("no stamp point with a plan lies far enough inside it (only its edge is in reach, or a support of the stick is there)" if near else "out of the arm's reach with the upright stick")
    return best[1], None

def draw(bgr, K, T, picks):
    h, w = bgr.shape[:2]; s = w / 1280.0; out = bgr.copy(); Rt, t = T[:3, :3].T, T[:3, 3]
    def px(p):
        q = Rt @ (np.asarray(p, float) - t); u = K @ q; return (int(round(u[0] / u[2])), int(round(u[1] / u[2])))
    def quad(c, half, yaw, col, fill=None, th=2):
        P = np.array([px(np.r_[np.asarray(c[:2]) + rz(yaw) @ np.array([sx * half[0], sy * half[1]]), c[2]]) for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1))], np.int32)
        if fill is not None:
            ov = out.copy(); cv2.fillPoly(ov, [P], fill); cv2.addWeighted(ov, 0.45, out, 0.55, 0, out)
        if th: cv2.polylines(out, [P], True, col, max(1, int(th * s)), cv2.LINE_AA)
    def text(u, tx, col, sc=0.6):
        cv2.putText(out, tx, u, cv2.FONT_HERSHEY_SIMPLEX, sc * s, (0, 0, 0), max(2, int(4 * s)), cv2.LINE_AA); cv2.putText(out, tx, u, cv2.FONT_HERSHEY_SIMPLEX, sc * s, col, max(1, int(1.6 * s)), cv2.LINE_AA)
    for e in E: quad((e["x"], e["y"], TZ), (GRID / 2 - 0.001, GRID / 2 - 0.001), 0, None, fill=(0, 220, 0) if e["ok"] else (0, 220, 255) if e["why"] == "not planned yet" else (0, 0, 230), th=0)
    top = TZ + LAY.get("box_h", 0.125)
    for k, (tg, p, why) in enumerate(picks, 1):
        c = tg["c"]; col = (0, 255, 0) if p else (0, 0, 255); quad((c[0], c[1], TZ), (args.tag_size[1] / 2, args.tag_size[0] / 2), tg["psi"], col, th=3)
        text(px((c[0], c[1], TZ)), str(k), col, 0.9)
        if p:
            cv2.circle(out, px((p["stamp"][0], p["stamp"][1], TZ)), max(3, int(9 * s)), (0, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    for k, (tg, p, why) in enumerate(picks, 1):
        if p and k == 1: quad((p["land_centre"][0], p["land_centre"][1], top), (args.tag_size[1] / 2, args.tag_size[0] / 2), p["land_yaw"], (0, 255, 255), th=2)
    text((int(12 * s), int(28 * s)), "green: the stick can stamp here   red: hand reaches, sequence fails   elsewhere: out of reach", (255, 255, 255))
    return out

def frame():
    """(picture, K) from --photo, else from the robot's camera, else (None, None)."""
    calib = json.load(open(CALIB)); T = np.array(calib["T_base_cam"], float)
    if args.photo:
        img = cv2.imread(args.photo); h, w = img.shape[:2]; K = np.array(calib["K"], float)
        if args.crop: K[0] *= w / 640.0; K[1] *= h / 480.0
        else: K[:2] *= 2.25; K[0, 2] += 240; K[:2] *= w / 1920.0
        return img, K, T
    if args.no_camera: return None, None, T
    sys.path.insert(0, os.path.join(REPO, "src"))
    from g1_box_flip.robot.camera import make_camera
    m, colour, _ = make_camera(CAMERA)._fetch(); return np.ascontiguousarray(colour[..., ::-1]), np.array([[m["fx"], 0, m["cx"]], [0, m["fy"], m["cy"]], [0, 0, 1.0]]), T

picks = []
if not args.map:
    J = json.load(open(args.tags)); px_, py_ = LAY.get("plate", (-9.0, -9.0))      # no stick: no supports
    support = lambda t: t["centre"][0] < px_ + 0.05 and min(abs(t["centre"][1] - py_ - 0.095), abs(t["centre"][1] - py_ + 0.095)) < 0.05   # YOLO takes the stick's two white supports for cards
    seen = len(J["tags"]); J["tags"] = [t for t in J["tags"] if t["centre"][1] < 0.0 and not support(t)]                                   # only right of the robot's middle: the cards lying elsewhere are not ours
    print(f"{seen} white things seen, {len(J['tags'])} of them cards right of the box (the stick's supports and everything left of the middle are left out)")
    found = sorted(J["tags"], key=lambda t: -t["centre"][1])     # numbered from left to right as the robot sees them
    if J.get("box"): print(f"box seen at ({J['box'][0] * 100:.1f}, {J['box'][1] * 100:+.1f}) cm; the plans are for ({bx * 100:.1f}, {by * 100:+.1f}) cm" + ("   <-- MOVE THE BOX (or the robot): more than 1.5 cm off" if math.hypot(J["box"][0] - bx, J["box"][1] - by) > 0.015 else ""))
    PL = LAY.get("plane", [TZ, 0, 0]); hs = [t["centre"][2] - (PL[0] + PL[1] * t["centre"][0] + PL[2] * t["centre"][1]) for t in found if E and min(math.hypot(t["centre"][0] - e["x"], t["centre"][1] - e["y"]) for e in E) < 0.05]
    if hs:
        off = float(np.median(hs)); print(f"tags in the range lie {off * 100:+.1f} cm from the table top the plans were made for" + ("   <-- MORE THAN 6 mm: the robot stands at another height than the plans were made for. DO NOT RUN, make the plans again" if abs(off) > 0.006 else ""))
    for k, t in enumerate(found, 1):
        c = np.array(t["centre"][:2]); a = t["a_in"]; psi = wrap90(math.degrees(math.atan2(a[1], a[0])) - 90); tg = dict(c=c.tolist(), psi=psi)
        if abs(t["centre"][2] - (PL[0] + PL[1] * t["centre"][0] + PL[2] * t["centre"][1])) > 0.012 or t.get("tilt", 0) > 20: picks.append((tg, None, "not lying flat on the table")); print(f"tag {k} at ({c[0] * 100:.1f}, {c[1] * 100:+.1f}) cm: NO, not lying flat on the table"); continue
        p, why = choose(c, psi); picks.append((tg, p, why))
        if p is None: print(f"tag {k} at ({c[0] * 100:.1f}, {c[1] * 100:+.1f}) cm, turned {psi:+.0f} deg: NO, {why}"); continue
        warn = ("; the left fingers press only " + f"{p['finger_in'] * 1000:.0f} mm inside its edge" if p["finger_in"] < 0.005 else "") + (f"; hangs {p['overhang'] * 100:.1f} cm over the box top" if p["overhang"] > 0.01 else "")
        print(f"tag {k} at ({c[0] * 100:.1f}, {c[1] * 100:+.1f}) cm, turned {psi:+.0f} deg: stamp at ({p['stamp'][0] * 100:.0f}, {p['stamp'][1] * 100:+.0f}) cm, lands turned {p['land_yaw']:+.0f} deg, its centre {math.hypot(p['land_centre'][0] - bx, p['land_centre'][1] - by) * 100:.1f} cm from the box centre{warn}")
        print(f"      python scripts/stick_tag/stick_run.py --iface end0 --step --plan {os.path.join(args.lib, p['file'])}")
    out_dir = os.path.dirname(os.path.abspath(args.tags)); json.dump([dict(tag=tg, plan=p, why=why) for tg, p, why in picks], open(os.path.join(out_dir, "picks.json"), "w"), indent=1)
try:
    img, K, T = frame()
except Exception as ex:
    print("no picture:", ex); img = None
if img is not None:
    dst = args.save or os.path.join(os.path.dirname(os.path.abspath(args.tags)) if not args.map else ".", "stick_reach.jpg")
    o = draw(img, K, T, picks); cv2.imwrite(dst, o if o.shape[1] <= 1600 else cv2.resize(o, (1280, int(o.shape[0] * 1280 / o.shape[1])))); print("picture:", dst)
