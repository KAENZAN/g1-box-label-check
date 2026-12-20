"""Where to put the stick, its two supports, the box and the tags: their outlines drawn on the head camera's picture.

The plans of stick_plan.py are for fixed places in the robot's pelvis frame (layout.json). This draws those places on
the live picture, using the robot's own camera calibration, so the things can be moved until they lie in their outlines.

  live, on the Jetson (camera server running on the robot's PC2), then open http://<jetson address>:8090 in a browser:
      python scripts/stick_tag/stick_guide.py
  one picture from a file (a full 16:9 frame, or with --crop the 4:3 centre crop):
      python scripts/stick_tag/stick_guide.py --photo frame.png --save guide.jpg

Camera only: nothing here moves the robot.
Orange: the stick (its centre line 3.4 cm above the table), black/white: the band the gripper takes, yellow: the sticky
end, cyan: the two supports (2.2 cm high), green: the box, white: the tags (numbered as in the plans), magenta: the
table's near edge as the plans assume it.
"""
import argparse, json, math, os, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--layout", default=os.path.join(HERE, "layout_default.json"), help="layout.json written by stick_plan.py")
ap.add_argument("--photo", default=None); ap.add_argument("--crop", action="store_true"); ap.add_argument("--save", default=None)
ap.add_argument("--port", type=int, default=8090); ap.add_argument("--fps", type=float, default=3.0)
ap.add_argument("--support", type=float, default=0.095, help="each support's distance from the band along the stick")
args = ap.parse_args()
CAMERA = os.environ.get("G1_CAMERA", "remote:192.168.123.164:5601")
CALIB = os.environ.get("G1_CALIB", os.path.join(REPO, "calib.json"))
LAY = json.load(open(args.layout)); calib = json.load(open(CALIB)); T = np.array(calib["T_base_cam"], float); TZ = LAY["table_z"]


def draw(bgr, K):
    """Draw the layout on a BGR picture taken with intrinsics K (3x3). Returns the picture."""
    h, w = bgr.shape[:2]; s = w / 1280.0; out = bgr.copy(); Rt, t = T[:3, :3].T, T[:3, 3]
    def px(p):
        q = Rt @ (np.asarray(p, float) - t)
        if q[2] < 0.05: return None
        u = K @ q; return (int(round(u[0] / u[2])), int(round(u[1] / u[2])))
    def poly(pts, col, th=2, closed=True, fill=None):
        P = [px(p) for p in pts]
        if any(p is None for p in P): return
        P = np.array(P, np.int32)
        if fill is not None:
            ov = out.copy(); cv2.fillPoly(ov, [P], fill); cv2.addWeighted(ov, 0.35, out, 0.65, 0, out)
        cv2.polylines(out, [P], closed, col, max(1, int(th * s)), cv2.LINE_AA)
    def text(p, tx, col, dy=0):
        u = px(p)
        if u is None: return
        u = (min(max(u[0], 5), w - int(160 * s)), min(max(u[1] + int(dy * s), int(20 * s)), h - 5))
        cv2.putText(out, tx, u, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (0, 0, 0), max(2, int(4 * s)), cv2.LINE_AA)
        cv2.putText(out, tx, u, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, col, max(1, int(1.6 * s)), cv2.LINE_AA)
    def boxy(c, a, b, hx, hy, z0, z1, col, fill=None):
        """A block: centre c (x, y), half sizes hx along a, hy along b, from height z0 to z1."""
        cs = [(c[0] + sa * hx * a[0] + sb * hy * b[0], c[1] + sa * hx * a[1] + sb * hy * b[1]) for sa, sb in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
        poly([(x, y, z0) for x, y in cs], col, 1); poly([(x, y, z1) for x, y in cs], col, 2, fill=fill)
        for x, y in cs: poly([(x, y, z0), (x, y, z1)], col, 1, closed=False)
    fx = LAY["front_x"]; poly([(fx, 0.35, TZ), (fx, -0.60, TZ)], (255, 0, 255), 2, closed=False); text((fx, 0.10, TZ), "table edge", (255, 0, 255), 22)
    bx, by = LAY["box"]; boxy((bx, by), (1, 0), (0, 1), 0.0625, 0.0625, TZ, TZ + 0.125, (0, 220, 0)); text((bx, by, TZ + 0.125), "box", (0, 255, 0))
    for tg in LAY["tags"]:
        a = math.radians(tg["yaw"]); ca, sa = math.cos(a), math.sin(a); c = tg["centre"]; hd, hw = tg["d"] / 2, tg["w"] / 2
        poly([(c[0] + ca * dx - sa * dy, c[1] + sa * dx + ca * dy, TZ) for dx, dy in ((-hd, hw), (-hd, -hw), (hd, -hw), (hd, hw))], (255, 255, 255), 2)
        text((c[0], c[1] + 0.012, TZ), str(tg["k"]), (255, 255, 255))
    az = math.radians(LAY["rest_az"]); a = np.array([math.cos(az), math.sin(az)]); b = np.array([-a[1], a[0]]); g = np.array(LAY["plate"]); rh = LAY["rest_h"]
    L, rad = LAY["stick"][0], LAY["stick"][1] / 2; front = LAY["front"]; rear = L - front
    for u in (-args.support, args.support):
        boxy(g + a * u, a, b, 0.015, 0.02, TZ, TZ + rh - rad, (255, 255, 0), fill=(255, 255, 0))
    e0, e1 = g - a * rear, g + a * front
    side = lambda p, sgn: (p[0] + sgn * rad * b[0], p[1] + sgn * rad * b[1], TZ + rh)
    poly([side(e0, 1), side(e1, 1), side(e1, -1), side(e0, -1)], (0, 150, 255), 2, fill=(0, 150, 255))
    poly([side(g - a * 0.01, 1), side(g + a * 0.01, 1), side(g + a * 0.01, -1), side(g - a * 0.01, -1)], (255, 255, 255), 2, fill=(0, 0, 0))
    st = e1 - a * LAY["sticky"]; poly([side(st, 1), side(e1, 1), side(e1, -1), side(st, -1)], (0, 255, 255), 2, fill=(0, 255, 255))
    text((g[0], g[1], TZ + rh), "BAND", (255, 255, 255), -14); text((e0[0], e0[1], TZ + rh), "stick", (0, 170, 255), -14)
    text(tuple(g - a * args.support) + (TZ,), "support 2.2cm", (255, 255, 0), 34); text(tuple(g + a * args.support) + (TZ,), "support", (255, 255, 0), 34)
    e = px((e1[0], e1[1], TZ + rh))
    if e is None or not (0 <= e[0] < w):
        cv2.putText(out, "sticky end -> outside the picture", (w - int(430 * s), h - int(14 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (0, 255, 255), max(1, int(1.6 * s)), cv2.LINE_AA)
    return out


def photo_K(w, h):
    K = np.array(calib["K"], float).copy()       # for the 640x480 crop
    if args.crop:
        K[0] *= w / 640.0; K[1] *= h / 480.0
    else:
        K[:2] *= 2.25; K[0, 2] += 240; K[:2] *= w / 1920.0
    return K


if args.photo:
    img = cv2.imread(args.photo); out = draw(img, photo_K(img.shape[1], img.shape[0]))
    dst = args.save or os.path.splitext(args.photo)[0] + "_guide.jpg"; cv2.imwrite(dst, out); print("wrote", dst); sys.exit(0)

sys.path.insert(0, os.path.join(REPO, "src"))
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
import threading  # noqa: E402
from g1_box_flip.robot.camera import make_camera  # noqa: E402

cam = None; latest = {"jpg": None, "n": 0}


def grab():
    global cam
    while True:
        try:
            cam = cam or make_camera(CAMERA)     # waits here until the camera server on the robot answers
            m, colour, _ = cam._fetch(); K = np.array([[m["fx"], 0, m["cx"]], [0, m["fy"], m["cy"]], [0, 0, 1.0]])
            out = draw(np.ascontiguousarray(colour[..., ::-1]), K); out = cv2.resize(out, (1280, 720))
            latest["jpg"] = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(); latest["n"] += 1
            if args.save: cv2.imwrite(args.save, out)
        except Exception as e:  # the camera server may be restarted while this runs
            print("camera:", e, flush=True); time.sleep(1.0)
        time.sleep(1.0 / args.fps)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path.startswith("/frame"):
            j = latest["jpg"]
            if j is None: self.send_error(503); return
            self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Content-Length", str(len(j))); self.end_headers(); self.wfile.write(j); return
        self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers(); n = -1
        try:
            while True:
                if latest["n"] != n and latest["jpg"] is not None:
                    n, j = latest["n"], latest["jpg"]
                    self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError):
            pass


threading.Thread(target=grab, daemon=True).start()
print(f"camera {CAMERA}; open http://<this machine's address>:{args.port} in a browser (Ctrl-C to stop)", flush=True)
ThreadingHTTPServer(("0.0.0.0", args.port), H).serve_forever()
