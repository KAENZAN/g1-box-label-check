"""Read one stationary box face at a time. See docs/g1_label_stream.md."""
import argparse
import json
from pathlib import Path
import re
import unicodedata
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from g1_box_flip.perception import label_check as lc  # noqa: E402

FIELDS = ("part_no", "name", "quantity")
FACES = ("front", "right", "back", "left")


def engine(model):
    if model == "repo":
        return lc.make_ocr()
    from rapidocr import ModelType, OCRVersion, RapidOCR

    params = {"Global.use_cls": False}
    for stage in ("Det", "Rec"):
        params[stage + ".ocr_version"] = OCRVersion.PPOCRV6
        params[stage + ".model_type"] = ModelType.SMALL
    return RapidOCR(params=params)


def table_color(value=None, config=ROOT / "configs/sim.yaml"):
    """Table top as a BGR triple from '#RRGGBB'. Defaults to visual.table_color of the simulator."""
    if value is None:
        import yaml

        cfg = yaml.safe_load(Path(config).read_text(encoding="utf8")) or {}
        visual = cfg.get("visual") or (cfg.get("randomization") or {}).get("visual") or {}
        value = visual.get("table_color")
    if not value or str(value).lower() == "none":
        return None
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(value).strip())
    if not m:
        raise ValueError(f"table colour must be #RRGGBB or none, got {value!r}")
    return tuple(int(m[1][i:i + 2], 16) for i in (4, 2, 0))


def table_mask(hsv, table):
    """Pixels of the table's colour that reach the ROI border.

    The venue table (#A0A4A4) is as unsaturated as label paper and only darker,
    so brightness alone would also remove a shaded label. A label is enclosed by
    its box face while the table runs out of the ROI: keep only regions on the border.
    """
    th, ts, tv = (int(x) for x in cv2.cvtColor(np.uint8([[table]]), cv2.COLOR_BGR2HSV)[0, 0])
    lo, hi = (0, max(0, ts - 45), int(.75 * tv)), (179, min(255, ts + 45), min(255, int(1.25 * tv)))
    band = cv2.inRange(hsv, lo, hi)
    if ts > 45:  # a coloured table also has a meaningful hue
        dh = np.abs(hsv[:, :, 0].astype(int) - th)
        band[np.minimum(dh, 180 - dh) > 12] = 0
    band = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(band)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    table = np.isin(labels, edge[edge > 0]).astype(np.uint8) * 255
    return cv2.dilate(table, np.ones((3, 3), np.uint8))


def on_table(quad, desk):
    """True for paper lying on the table (a shipping card): the table surrounds most of it.

    A label on a box face meets the table along one side at most.
    """
    inner = np.zeros(desk.shape, np.uint8)
    cv2.fillConvexPoly(inner, quad.astype(np.int32), 255)
    ring = cv2.dilate(inner, np.ones((13, 13), np.uint8)) - cv2.dilate(inner, np.ones((5, 5), np.uint8))
    return (desk[ring > 0] > 0).mean() > .5


def patches(bgr, table=None):
    """Find white paper against cardboard inside the selected face ROI.

    table is the BGR colour of the table top (see table_color), or None to ignore it.
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 125), (179, 60, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    desk = table_mask(hsv, table) if table is not None else None
    if desk is not None:
        mask[desk > 0] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(c)
        if area < max(900, .012 * w * h):
            break
        q = cv2.approxPolyDP(c, .035 * cv2.arcLength(c, True), True)
        if len(q) != 4 or not cv2.isContourConvex(q):
            continue
        q = q.reshape(4, 2).astype(np.float32)
        if (q <= 1).any() or (q >= [w-2, h-2]).any():
            continue
        if cv2.contourArea(q, oriented=True) < 0:
            q = q[::-1]
        q = np.roll(q, -int(q.sum(axis=1).argmin()), axis=0)
        sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
        a, b = np.maximum(sides[:2], sides[2:]).astype(int)
        if min(a, b) < 24 or max(a, b) > 7 * min(a, b):
            continue
        if desk is not None and on_table(q, desk):
            continue
        dst = np.float32([[0, 0], [a-1, 0], [a-1, b-1], [0, b-1]])
        patch = cv2.warpPerspective(bgr, cv2.getPerspectiveTransform(q, dst), (int(a), int(b)))
        yield patch, q.astype(int).tolist()


FACE_NAMES = {"正面": "front", "背面": "back", "左側面": "left", "右側面": "right"}


def valid_part(value):
    return bool(re.fullmatch(r"P-[0-9]{3}", value or ""))


def parse_product(lines, threshold):
    """Keep printed face hints separate from the shared field parser."""
    body, headers = [], []
    for row in lines:
        text, score = row[:2]
        text = "".join(unicodedata.normalize("NFKC", text).split()).replace("侧", "側")
        if text.startswith("箱"):
            m = re.fullmatch(r"箱([0-9]+)[・·.:－-]?(正面|背面|左側面|右側面)", text)
            if m and score >= threshold:
                headers.append((m[1], FACE_NAMES[m[2]]))
            continue
        body.append(row)
    fields = lc.parse_fields(body)
    fields["box_id"], fields["face"] = headers[0] if len(headers) == 1 else (None, None)
    return fields


def inspect(frame, ocr, catalog, threshold=.8, min_sharpness=0., table=None):
    candidates = list(patches(frame, table))
    if len(candidates) > 1:
        # Two adjacent side faces can be visible. Never combine their text lines.
        quads = [q for _, q in candidates]
        labels = [_read(im, q, ocr, catalog, threshold, min_sharpness)
                  for im, q in candidates] if len(candidates) == 2 else []
        return {"status": "multiple", "quads": quads, "labels": labels}
    patch, quad = candidates[0] if candidates else (frame, None)
    return _read(patch, quad, ocr, catalog, threshold, min_sharpness)


def _read(patch, quad, ocr, catalog, threshold, min_sharpness):
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    sharpness = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3)
    if sharpness <= min_sharpness:
        return {"status": "retry", "reason": "blur", "sharpness": sharpness, "quad": quad}
    best = None
    scale = min(4., 960 / max(patch.shape[:2]), max(1., 320 / min(patch.shape[:2])))
    patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    tall_strip = patch.shape[0] > 2.8 * patch.shape[1]
    for deg in ((90, 270, 0, 180) if tall_strip else (0, 180, 90, 270)):
        image = np.ascontiguousarray(np.rot90(patch, -deg // 90))
        # The competition label is 9 x 6 cm. Leave long strips and full frames alone.
        if quad is not None and max(image.shape[:2]) <= 2.8 * min(image.shape[:2]):
            image = cv2.resize(image, (600, 400), interpolation=cv2.INTER_LINEAR)
        lines = lc.ocr_lines(ocr, image)
        fields = parse_product(lines, threshold)
        confidence = min(fields["conf"].values(), default=0.)
        complete = all(fields[k] is not None for k in FIELDS)
        eligible = (complete and valid_part(fields["part_no"]) and confidence >= threshold
                    and not fields["destination"])
        if eligible and catalog["products"]:
            eligible = lc.match_name(fields["name"], catalog) is not None
        if eligible and quad is not None and not fields["face"]:
            # Aspect correction can erase the faint header. Cross-check the
            # product before borrowing metadata from the original crop.
            original = np.ascontiguousarray(np.rot90(patch, -deg // 90))
            if original.shape[:2] != image.shape[:2]:
                alt = parse_product(lc.ocr_lines(ocr, original), threshold)
                if alt["part_no"] == fields["part_no"] and alt["quantity"] == fields["quantity"]:
                    fields.update(box_id=alt["box_id"], face=alt["face"])
        rank = (eligible, complete, len(fields["conf"]), confidence)
        if best is None or rank > best[0]:
            best = rank, dict(fields, has_label=bool(lines), lines=[x[0] for x in lines],
                              sharpness=sharpness, rotation_cw=deg, quad=quad, status="candidate" if eligible else "retry")
        if eligible:
            break
    result = best[1]
    if (result.get("name") and len(result["lines"]) == 1 and not result["part_no"]
            and result["conf"].get("name", 0) >= threshold):
        result["status"] = "name_only"
    return result


class Votes:
    """Require consecutive matching observations from the same stationary view."""
    def __init__(self, required=3):
        if required < 2:
            raise ValueError("need at least two frames")
        self.required = required
        self.children = {}
        self.prev = None
        self.count = 0

    def push(self, r):
        key = None
        labels = r.get("labels", [])
        if labels:
            ids = {item.get("box_id") for item in labels}
            sides = {item.get("face") for item in labels}
            if (len(ids) == 1 and None not in ids and len(sides) == 2
                    and sides not in ({"left", "right"}, {"front", "back"})
                    and None not in sides):
                self.children = {(item["box_id"], item["face"]):
                                 self.children.get((item["box_id"], item["face"])) or Votes(self.required)
                                 for item in labels}
                r = dict(r, labels=[self.children[x["box_id"], x["face"]].push(x) for x in labels])
            else:
                self.children.clear()
                r = dict(r, labels=[dict(x, confirmed=False, votes=0) for x in labels])
        else:
            self.children.clear()
        if r["status"] == "candidate":
            key = (r.get("box_id"), r.get("face"), lc.part_key(r["part_no"]), lc.normalize_name(r["name"]), r["quantity"])
        self.count = (self.count + 1 if key == self.prev else 1) if key else 0
        self.prev = key
        return dict(r, votes=self.count, confirmed=self.count >= self.required)


def check_box(records, catalog):
    """Records keyed by physical face. Blank requires separate visibility evidence."""
    ids = {records[f].get("box_id") for f in FACES if records.get(f, {}).get("box_id")}
    if len(ids) > 1:
        return {"decision": "unsure", "why": "mixed boxes", "part_no": None, "tag": None}
    reads = {}
    for face in FACES:
        r = records.get(face, {})
        if r.get("status") == "verified_blank":
            reads[face] = {"has_label": False}
        elif (r.get("confirmed") is True and r.get("status") == "candidate"
              and r.get("face") in (None, face) and valid_part(r.get("part_no"))
              and r.get("has_label") and all(r.get(k) is not None for k in FIELDS)):
            reads[face] = r
        else:
            return {"decision": "unsure", "why": "reacquire " + face, "part_no": None, "tag": None}
    return lc.decide(reads, catalog=catalog)


def verified_tags(tags, catalog, threshold):
    destinations = {p["part_no"]: p["tag"]["destination"] for p in catalog["products"]}
    return [t for t in tags if not t.get("at_edge", True) and t["conf"] >= threshold
            and t.get("destination") and t["destination"] == destinations.get(t["part_no"])]


def emit(data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", nargs="+")
    src.add_argument("--camera", type=int)
    src.add_argument("--video")
    src.add_argument("--ros", help="sensor_msgs/Image topic")
    src.add_argument("--box", type=Path, help="JSON mapping of physical faces to records")
    p.add_argument("--model", choices=["repo", "v6"], default="v6")
    p.add_argument("--catalog", default=str(ROOT / "configs/catalog.yaml"))
    p.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    p.add_argument("--threshold", type=float, default=.8)
    p.add_argument("--votes", type=int, default=3)
    p.add_argument("--min-sharpness", type=float, default=0.)
    p.add_argument("--tags", action="store_true", help="scan shipping cards instead of box faces")
    p.add_argument("--table-color", help="table top as #RRGGBB, or none to ignore it "
                   "(default: visual.table_color in configs/sim.yaml)")
    p.add_argument("--topic", default="/g1/label_ocr")
    args = p.parse_args()
    if not 0 <= args.threshold <= 1 or args.votes < 2:
        p.error("threshold must be in [0,1], votes >= 2")
    if args.min_sharpness < 0 or (args.tags and args.box):
        p.error("nonnegative sharpness required; --tags cannot be used with --box")
    try:
        table = table_color(args.table_color)
    except ValueError as e:
        p.error(str(e))
    catalog = lc.load_catalog(args.catalog)
    if not catalog["products"]:
        p.error("catalog has no products")
    if args.box:
        emit(check_box(json.loads(args.box.read_text(encoding="utf8")), catalog))
        return
    ocr = engine(args.model)
    votes = Votes(args.votes)

    def process(frame, stamp, source):
        if frame is None:
            raise ValueError(f"cannot read {source}")
        start = time.perf_counter()
        if args.roi:
            x, y, w, h = args.roi
            if min(x, y) < 0 or min(w, h) < 1 or x+w > frame.shape[1] or y+h > frame.shape[0]:
                raise ValueError("ROI outside frame")
            frame = frame[y:y+h, x:x+w]
        if args.tags:
            tags = lc.scan_tags(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), ocr)
            r = {"status": "tags", "tags": verified_tags(tags, catalog, args.threshold),
                 "raw_tags": tags}
        else:
            r = inspect(frame, ocr, catalog, args.threshold, args.min_sharpness, table)
            if not args.images:
                r = votes.push(r)
        return dict(r, source=source, stamp_ns=stamp, roi=args.roi,
                    processing_ms=round(1000 * (time.perf_counter()-start), 1))

    if args.images:
        for path in args.images:
            emit(process(cv2.imread(path), time.time_ns(), path))
    elif args.ros:
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from cv_bridge import CvBridge
        from sensor_msgs.msg import Image
        from std_msgs.msg import String

        rclpy.init(args=[])
        node = rclpy.create_node("g1_label_stream")
        bridge = CvBridge()
        pub = node.create_publisher(String, args.topic, 1)
        last = -1

        def callback(msg):
            nonlocal last
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            if stamp <= last:
                return
            last = stamp
            result = process(bridge.imgmsg_to_cv2(msg, "bgr8"), stamp, args.ros)
            pub.publish(String(data=json.dumps(result, ensure_ascii=False)))

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(Image, args.ros, callback, qos)
        try:
            rclpy.spin(node)
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
    else:
        source = args.video or args.camera
        cap = cv2.VideoCapture(source)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"cannot open {source}")
            while True:
                ok, frame = cap.read()
                if not ok:
                    if args.video:
                        break
                    raise RuntimeError("camera disconnected")
                emit(process(frame, time.time_ns(), source))
        finally:
            cap.release()


if __name__ == "__main__":
    main()
