"""Where are the tags in space? YOLOE TensorRT engine for the tags, full-frame depth for their 3-D shape. Camera only.
Writes tags.json (folder $YOLO_TAG_OUT, default outputs/yolo_tag): for every tag its near end (toward the robot), centre, far end, in the pelvis frame."""
import sys, json, numpy as np, cv2
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.environ.get("YOLO_TAG_OUT", os.path.join(REPO, "outputs", "yolo_tag")); os.makedirs(OUT, exist_ok=True)  # tags.json, pictures
CAMERA = os.environ.get("G1_CAMERA", "remote:192.168.123.164:5601")  # scripts/head_camera_server.py on the robot's PC2
CALIB = os.environ.get("G1_CALIB", os.path.join(REPO, "calib.json"))  # scripts/robot_run.py calib
ENGINE = os.environ.get("YOLO_ENGINE", "yoloe-11s-seg.engine")  # scripts/yolo_tag/yolo_export.py
sys.path.insert(0, os.path.join(REPO, "src"))
from g1_box_flip.robot.camera import make_camera
from g1_box_flip.perception.box_pose import estimate_box
from ultralytics import YOLO
tz = float(os.environ.get("G1_TABLE_Z", "-0.0727"))  # table top vs pelvis [m], as in the calibration (venue 12/19)
calib = json.load(open(CALIB)); T = np.array(calib["T_base_cam"])
cam = make_camera(CAMERA)
m, colour, depth = cam._fetch(); H, W = colour.shape[:2]
K = np.array([[m["fx"], 0, m["cx"]], [0, m["fy"], m["cy"]], [0, 0, 1.0]])
bgr = np.ascontiguousarray(colour[..., ::-1]); Z = depth.astype(np.float32) * m["depth_scale"]
def cloud(mask):
    v, u = np.nonzero(mask & (Z > 0.15) & (Z < 1.5)); z = Z[v, u]
    P = np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, np.ones(len(z))]
    return (T @ P.T).T[:, :3], u, v
det = YOLO(ENGINE, task="segment")
r = det.predict(bgr, imgsz=(736, 1280), conf=0.25, iou=0.5, verbose=False)[0]
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); white = (hsv[..., 1] < 60) & (hsv[..., 2] > 150)
out, tags = bgr.copy(), []
ALL, _, _ = cloud(~white)  # everything that is not a tag
for i, b in enumerate(r.boxes):
    if r.names[int(b.cls)] != "white paper card": continue
    x0, y0, x1, y1 = map(int, b.xyxy[0]); box = np.zeros((H, W), bool); box[y0:y1, x0:x1] = True
    if r.masks is not None:  # the tag's own outline: tags may overlap in the picture
        box &= cv2.resize(r.masks.data[i].cpu().numpy(), (W, H)) > 0.5
    P, u, v = cloud(box & white)
    if len(P) < 300: print(f"tag conf {float(b.conf):.2f}: too little depth on it ({len(P)} points)"); continue
    P = P[np.linalg.norm(P - np.median(P, 0), axis=1) < 0.08]
    c = P.mean(0); _, sv, Vt = np.linalg.svd(P - c, full_matrices=False); ax, wd, n = Vt[0], Vt[1], Vt[2]
    if n[2] < 0: n = -n
    P = P[np.abs((P - c) @ n) < 0.006]; c = P.mean(0)  # points of this flat piece only
    lo, hi = np.percentile((P - c) @ ax, [2, 98]); wlo, whi = np.percentile((P - c) @ wd, [2, 98])
    ends = []
    for e, d in ((c + ax * lo, -ax), (c + ax * hi, ax)):  # each end and the direction out of the tag there
        q = e + d * 0.025  # what is 2.5 cm beyond this end, and under the last 2 cm of the tag
        near = ALL[np.linalg.norm(ALL - q, axis=1) < 0.02]; beyond = int((np.abs((near - c) @ n) > 0.008).sum())  # things there, off the tag's own plane
        under = ALL[(np.linalg.norm((ALL - (e - d * 0.01))[:, :2], axis=1) < 0.012)]
        under = under[under[:, 2] < e[2] - 0.015]  # not the mixed pixels along the tag's own edge
        gap = float(e[2] - (under[:, 2].max() if len(under) else tz))  # nothing seen under it: the table
        for inside in (0.02,):  # the lower finger goes in 1.8 cm: there must be air that far in as well
            u2 = ALL[(np.linalg.norm((ALL - (e - d * inside))[:, :2], axis=1) < 0.012)]; u2 = u2[u2[:, 2] < e[2] - 0.015]
            gap = min(gap, float(e[2] - (u2[:, 2].max() if len(u2) else tz)))
        ends.append(dict(p=e.tolist(), out=d.tolist(), beyond=beyond, gap=gap))
    free = min(ends, key=lambda k: k["p"][0])  # the end toward the robot: the only one the right hand can come at
    t = dict(conf=float(b.conf), cut=bool(x1 >= W - 2 or y1 >= H - 2 or x0 <= 1), centre=c.tolist(), n=n.tolist(), length=float(hi - lo), width=float(whi - wlo),
             free=free["p"], a_in=(-np.array(free["out"])).tolist(), gap=free["gap"], beyond=free["beyond"], tilt=float(np.degrees(np.arccos(abs(n[2])))))
    tags.append(t)
    print(f"tag conf {t['conf']:.2f}{' (cut by the picture edge)' if t['cut'] else ''}: {t['length'] * 100:.1f} x {t['width'] * 100:.1f} cm seen, tilted {t['tilt']:.0f} deg; centre ({c[0] * 100:.1f}, {c[1] * 100:+.1f}) cm, {100 * (c[2] - tz):.1f} cm above the table")
    print(f"      free end at ({free['p'][0] * 100:.1f}, {free['p'][1] * 100:+.1f}) cm, {100 * (free['p'][2] - tz):.1f} cm above the table; {free['gap'] * 100:.1f} cm of air under it; the tag runs from there toward ({t['a_in'][0]:+.2f}, {t['a_in'][1]:+.2f}, {t['a_in'][2]:+.2f})")
    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 0, 255), 3)
    fu = (np.linalg.inv(T) @ np.r_[free["p"], 1.0])[:3]; fu = (K @ fu)[:2] / fu[2]; cv2.circle(out, (int(fu[0]), int(fu[1])), 14, (0, 255, 255), 4)
# everything that stands on the table, as a height map (for the carton under the tags)
P, u, v = cloud(np.ones((H, W), bool)); up = P[(P[:, 2] > tz + 0.03) & (P[:, 0] > 0.15) & (P[:, 0] < 0.9) & (np.abs(P[:, 1]) < 0.7)]
for ya, yb in [(-0.60, -0.45), (-0.45, -0.35), (-0.35, -0.25), (-0.25, -0.15), (-0.12, 0.12)]:
    s = up[(up[:, 1] > ya) & (up[:, 1] < yb)]
    if len(s) > 500:
        top = np.percentile(s[:, 2], 90); front = np.percentile(s[np.abs(s[:, 2] - top) < 0.03][:, 0], 2)
        print(f"things standing at y {ya * 100:+.0f}..{yb * 100:+.0f} cm: top {100 * (top - tz):.1f} cm above the table, its near edge at x {front * 100:.1f} cm, far {np.percentile(s[:, 0], 98) * 100:.1f} cm")
rgb, d640 = cam.read_rgbd(); e = estimate_box(d640, np.asarray(cam.K), T, known_footprint=(0.125, 0.125))
print("box:", f"centre ({e.center[0] * 100:.1f}, {e.center[1] * 100:+.1f}) cm, yaw {np.degrees(e.yaw):.0f} deg, table {e.table_z * 100:+.1f} cm" if e.ok else e.reason)
json.dump(dict(tags=tags, box=[float(e.center[0]), float(e.center[1]), float(e.yaw)] if e.ok else None, table_z=tz), open(os.path.join(OUT, "tags.json"), "w"))
cv2.imwrite(os.path.join(OUT, "tags.jpg"), cv2.resize(out, (1280, 720)))
