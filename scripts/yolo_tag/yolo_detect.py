"""Cups, tags (cards) and the box in the head-camera picture with the YOLOE-11s TensorRT engine. Camera only.
Prints each detection with its place on the table (pelvis frame, from the aligned depth) and writes a picture."""
import sys, json, time, numpy as np, cv2
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.environ.get("YOLO_TAG_OUT", os.path.join(REPO, "outputs", "yolo_tag")); os.makedirs(OUT, exist_ok=True)  # tags.json, pictures
CAMERA = os.environ.get("G1_CAMERA", "remote:192.168.123.164:5601")  # scripts/head_camera_server.py on the robot's PC2
CALIB = os.environ.get("G1_CALIB", os.path.join(REPO, "calib.json"))  # scripts/robot_run.py calib
ENGINE = os.environ.get("YOLO_ENGINE", "yoloe-11s-seg.engine")  # scripts/yolo_tag/yolo_export.py
sys.path.insert(0, os.path.join(REPO, "src"))
from g1_box_flip.robot.camera import make_camera
from ultralytics import YOLO
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "yolo_latest.jpg")
calib = json.load(open(CALIB))
T = np.array(calib["T_base_cam"])
cam = make_camera(CAMERA); cam.read()
rgb = np.asarray(cam.last_full); bgr = np.ascontiguousarray(rgb[..., ::-1]); H, W = bgr.shape[:2]
m = YOLO(ENGINE, task="segment")
m.predict(bgr, imgsz=(736, 1280), conf=0.1, verbose=False)  # warm-up
ts = []
for _ in range(10):
    t = time.perf_counter(); r = m.predict(bgr, imgsz=(736, 1280), conf=0.10, iou=0.5, verbose=False)[0]; ts.append(time.perf_counter() - t)
print(f"frame {W}x{H}; TensorRT FP16: {np.median(ts) * 1000:.0f} ms per frame whole call (model alone {r.speed['inference']:.0f} ms)")
_, depth = cam.read_rgbd()  # 640x480 crop, metres
K = np.asarray(cam.K); s = 1080 / 480; x_off = (1920 - 640 * s) / 2  # the crop inside the full frame
def table_xy(u, v):
    """Pelvis-frame point of full-frame pixel (u, v) from the depth of the 640x480 crop; None outside it."""
    uc, vc = (u - x_off) / s, v / s
    if not (2 <= uc < 638 and 2 <= vc < 478): return None
    d = depth[int(vc) - 2:int(vc) + 3, int(uc) - 2:int(uc) + 3]; d = d[d > 0.1]
    if not len(d): return None
    z = float(np.median(d)); p = T @ np.array([(uc - K[0, 2]) * z / K[0, 0], (vc - K[1, 2]) * z / K[1, 1], z, 1.0])
    return p[:3]
col = {"paper cup": (0, 200, 0), "white paper card": (0, 0, 255), "cardboard box": (255, 128, 0)}
out = bgr.copy()
for i, b in enumerate(r.boxes):
    n, c = r.names[int(b.cls)], float(b.conf); x0, y0, x1, y1 = map(float, b.xyxy[0])
    if n == "white paper card" and (x1 - x0) * (y1 - y0) > 0.03 * W * H: continue  # the carton top, not a tag
    u, v = (x0 + x1) / 2, (y0 + y1) / 2
    if r.masks is not None:
        ys, xs = np.nonzero(cv2.resize(r.masks.data[i].cpu().numpy(), (W, H)) > 0.5)
        if len(xs): u, v = float(xs.mean()), float(ys.mean())
    p = table_xy(u, v)
    where = "outside the depth picture" if p is None else f"x {p[0] * 100:+.0f} cm ahead, y {p[1] * 100:+.0f} cm (left +), {p[2] * 100:+.0f} cm vs pelvis"
    print(f"   {n:17s} conf {c:.2f}  box {x0:.0f},{y0:.0f}-{x1:.0f},{y1:.0f}  {where}")
    cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), col.get(n, (255, 255, 255)), 3)
    cv2.putText(out, f"{n.split()[-1]} {c:.2f}", (int(x0), int(y0) - 8), 0, 0.9, col.get(n, (255, 255, 255)), 2)
cv2.imwrite(OUT, cv2.resize(out, (1280, 720)))
