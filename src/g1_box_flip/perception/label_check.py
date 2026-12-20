"""The check of challenge 3: read each product label and decide what to do with the box.

Official spec (12/18): a label (6 x 9 cm, label paper) prints 品名 (name), 品番 (part number) and 数量
(quantity). A box carries 1-4 labels on its four side faces only. Boxes whose labels disagree are
rejected; otherwise the shipping tag (3 kinds, each printing a destination and a 品番) with the box's
品番 is attached to the top face.

read_label(rgb) -> {"has_label", "part_no", "name", "quantity", "conf", "lines"}
    OCR with RapidOCR (PP-OCRv5 mobile: Japanese incl. katakana; ONNX, CPU); runs in its own venv
    (scripts/read_label.py) because of onnxruntime.
decide(reads, catalog) -> {"decision", "part_no", "tag", "why"}
    accept   all four side faces were looked at and every label found agrees: attach `tag`
    reject   two labels differ in 品番, 品名 or 数量, or a label's 品名 belongs to another 品番
    no_tag   the labels agree, but no tag carries their 品番
    unsure   a side face was not seen, no label was found, or a label could not be read: look again
             (push farther, re-capture) or hand over to a person

scan_tags(rgb) -> [{"id", "slot", "part_no", "destination", "uv", ...}]
    the shipping tags laid out on the table, read once before the first box: one tag per 品番 found in
    the image, numbered T1.. along the row. tags_to_catalog() turns them into the catalog decide() uses,
    so the three tags need not be typed into configs/catalog.yaml on site.

品番 are compared exactly after normalization (near-miss numbers such as EF-3378 / EF-3878 are what a
disagreeing label would carry, so no fuzzy matching there). Names are matched to the catalog's names as a
closed set, because OCR garbles a kana now and then.
"""
from __future__ import annotations

import re

OCR_MIN_SIDE = 520  # crops are upscaled to at least this many pixels on the short side for OCR (720 -> 520: 25% faster on the Jetson, same reads, 12/20)
OCR_DET_SIDE = 544  # the detector's minimum input side (RapidOCR default 736)
PX_PER_M = 4000  # rectified face crops: 4 px per mm
NAME_SIM = 0.75  # two names (or a name and a catalog entry) are the same at this similarity
NAME_MIN, NAME_MARGIN = 0.45, 0.2  # ... or a catalog entry this similar and this far ahead of the next
NAME_DIFF = 0.5  # without a catalog, two names this dissimilar are different
NAME_PREFIXES = ("商品名", "品名", "品目", "商品", "item", "product", "name")
_PUNCT = re.compile(r"[\s\-_/|:;：・,，、。.\[\]()（）【】「」『』\"'`*#＃]+")
FIELD_KEYS = {  # field -> the words a label may print before it (NFKC, lower case)
    "name": ("商品名", "品名", "品目"),
    "part_no": ("品番", "型番", "商品コード", "コード", "partno", "p/n"),
    "quantity": ("数量", "入数", "個数", "qty"),
    "destination": ("行き先", "行先", "届け先", "届先", "送り先", "宛先", "配送先", "仕向地", "仕向先", "destination"),  # tags only
}
PART_RE = re.compile(r"[A-Z0-9]{1,6}(?:-[A-Z0-9]{1,8}){0,3}")


def normalize_name(s: str | None) -> str:
    """NFKC (full-width letters and digits to ASCII, half-width katakana to full-width), lower case, label
    prefixes and punctuation removed: '品名：特選 緑茶５００ｍｌ' -> '特選緑茶500ml'."""
    import unicodedata

    if not s:
        return ""
    s = unicodedata.normalize("NFKC", str(s)).strip().lower()
    s = _PUNCT.sub("", s)
    for p in NAME_PREFIXES:
        if s.startswith(p):
            s = s[len(p):]
            break
    return s


def name_similarity(a: str | None, b: str | None) -> float:
    """1.0 when one normalized name contains the other (and is not much shorter), else difflib's ratio."""
    import difflib

    na, nb = normalize_name(a), normalize_name(b)
    if not na or not nb:
        return 0.0
    short, long_ = sorted((na, nb), key=len)
    if short in long_ and len(short) >= max(2, 0.7 * len(long_)):
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def normalize_part_no(s: str | None) -> str:
    """'ab－1024 ' -> 'AB-1024': NFKC, upper case, every dash to '-', spaces and other marks removed."""
    import unicodedata

    if not s:
        return ""
    s = unicodedata.normalize("NFKC", str(s)).upper()
    s = re.sub(r"[‐‑‒–—―ー－_]", "-", s)
    return re.sub(r"[^A-Z0-9\-]", "", s).strip("-")


def part_key(s: str | None) -> str:
    """What two 品番 are compared by: normalized, dashes dropped, the look-alikes O/0 and I/1 merged."""
    return normalize_part_no(s).replace("-", "").replace("O", "0").replace("I", "1")


def load_catalog(path: str | None) -> dict:
    """configs/catalog.yaml as {"products": [...], "decoys": [...]}; a missing file gives an empty one."""
    import os

    if not path or not os.path.exists(path):
        return {"products": [], "decoys": []}
    import yaml

    with open(path) as f:
        d = yaml.safe_load(f) or {}
    return {"products": list(d.get("products") or []), "decoys": list(d.get("decoys") or [])}


def match_name(name: str | None, catalog: dict | None) -> str | None:
    """The catalog name (names[0] of a product or decoy) this read shows, or None: a closed-set choice,
    so a clear winner counts even when OCR garbled it ('ミネラルウォーター' read as 'ラウオター')."""
    if not catalog or len(normalize_name(name)) < 2:
        return None
    per = {}
    for p in catalog["products"] + catalog["decoys"]:
        for n in p.get("names") or []:
            per[p["names"][0]] = max(per.get(p["names"][0], 0.0), name_similarity(name, n))
    if not per:
        return None
    ranked = sorted(per.items(), key=lambda kv: -kv[1])
    (best_name, best), second = ranked[0], (ranked[1][1] if len(ranked) > 1 else 0.0)
    return best_name if best >= NAME_SIM or (best >= NAME_MIN and best - second >= NAME_MARGIN) else None


def face_quads(est, table_z: float | None = None) -> dict:
    """3D corners (top-left, top-right, bottom-right, bottom-left as seen from outside) of the box faces
    the head camera can see: the face toward the robot ("near") and the top. From a BoxEstimate (pelvis
    frame; yaw = angle of the face nearest the robot, size along the box axes at yaw)."""
    import numpy as np

    c = np.asarray(est.center, float)
    lx, ly, h = map(float, est.size)
    xp = np.array([np.cos(est.yaw), np.sin(est.yaw), 0.0])
    yp = np.array([-np.sin(est.yaw), np.cos(est.yaw), 0.0])
    z = np.array([0.0, 0.0, 1.0])

    def quad(center, right, up, w, hh):
        return [center - right * w / 2 + up * hh / 2, center + right * w / 2 + up * hh / 2,
                center + right * w / 2 - up * hh / 2, center - right * w / 2 - up * hh / 2]

    n = -xp  # the face toward the robot; seen from outside, right = up x n
    near = quad(c + n * lx / 2, np.cross(z, n), z, ly, h)
    top = quad(c + z * h / 2, -yp, xp, ly, lx)  # up = away from the robot
    return {"near": (near, ly, h), "top": (top, ly, lx)}


def face_crops(rgb, K, T_base_cam, est, margin: float = 0.004) -> dict:
    """Rectified (frontal) images of the near and top faces, cut out of `rgb` with the box estimate:
    only the box is read (not the shipping tags on the table), each label is tied to its face, and the
    oblique near face is unwarped before OCR. K must match `rgb` (scale it for the hi-res stream)."""
    import cv2
    import numpy as np

    out = {}
    Tinv = np.linalg.inv(T_base_cam)
    H_img, W_img = rgb.shape[:2]
    for name, (corners, w, h) in face_quads(est).items():
        P = np.c_[np.asarray(corners), np.ones(4)] @ Tinv.T
        if np.any(P[:, 2] <= 0.05):
            continue
        uv = (P[:, :3] @ np.asarray(K).T)
        uv = uv[:, :2] / uv[:, 2:3]
        inside = (uv[:, 0] > -0.1 * W_img) & (uv[:, 0] < 1.1 * W_img) & (uv[:, 1] > -0.1 * H_img) & (uv[:, 1] < 1.1 * H_img)
        if inside.sum() < 3:
            continue
        Wd, Hd = int((w + 2 * margin) * PX_PER_M), int((h + 2 * margin) * PX_PER_M)
        m = margin * PX_PER_M
        dst = np.float32([[m, m], [Wd - m, m], [Wd - m, Hd - m], [m, Hd - m]])
        Hm = cv2.getPerspectiveTransform(uv.astype(np.float32), dst)
        out[name] = cv2.warpPerspective(rgb, Hm, (Wd, Hd), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0))
    return out


def quad_crop(rgb, K, T_base_cam, corners, w: float, h: float, margin: float = 0.004):
    """Rectified image of a planar quad given by its 3D corners (pelvis frame; top-left, top-right,
    bottom-right, bottom-left seen from outside), w x h metres. None if it is not in view. Used for a
    face held tilted toward the camera (robot/routine.py, show)."""
    import cv2
    import numpy as np

    P = np.c_[np.asarray(corners, float), np.ones(4)] @ np.linalg.inv(T_base_cam).T
    if np.any(P[:, 2] <= 0.05):
        return None
    uv = P[:, :3] @ np.asarray(K).T
    uv = uv[:, :2] / uv[:, 2:3]
    Wd, Hd = int((w + 2 * margin) * PX_PER_M), int((h + 2 * margin) * PX_PER_M)
    m = margin * PX_PER_M
    dst = np.float32([[m, m], [Wd - m, m], [Wd - m, Hd - m], [m, Hd - m]])
    Hm = cv2.getPerspectiveTransform(uv.astype(np.float32), dst)
    return cv2.warpPerspective(rgb, Hm, (Wd, Hd), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0))


def make_ocr():
    """RapidOCR >= 3 with PP-OCRv5 mobile recognition (reads Japanese incl. katakana: 30/32 rendered
    Japanese label names exact vs 28/32 for the v4 Japanese model and almost none for the v4 Chinese
    default, 12/17); falls back to rapidocr_onnxruntime (v4) when rapidocr 3 is not installed."""
    try:
        from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

        # use_cls off: the text-line direction classifier turns some upright kana lines upside down
        # ('品名：りんごジュース' read as 'と-Ek2YG:', every time, 12/18); the face crops are upright.
        return RapidOCR(params={"Global.use_cls": False, "Rec.engine_type": EngineType.ONNXRUNTIME, "Rec.lang_type": "ch",
                                "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.model_type": ModelType.MOBILE,
                                "Det.limit_side_len": OCR_DET_SIDE})
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR

        return RapidOCR()


def ocr_boxes(ocr, img) -> list[tuple[str, float, "np.ndarray"]]:
    """(text, confidence, box corners (4,2) in pixels) per detected line, for both the rapidocr 3 and the
    rapidocr_onnxruntime API."""
    import numpy as np

    out = ocr(img)
    if isinstance(out, tuple):
        return [(r[1], float(r[2]), np.asarray(r[0], float)) for r in (out[0] or [])]
    return list(zip(out.txts or (), map(float, out.scores or ()), [np.asarray(b, float) for b in (out.boxes if out.boxes is not None else [])]))


def ocr_lines(ocr, img) -> list[tuple[str, float, float, float]]:
    """(text, confidence, x, y) per detected line (x: left edge, y: centre, pixels)."""
    return [(t, c, float(b[:, 0].min()), float(b[:, 1].mean())) for t, c, b in ocr_boxes(ocr, img)]


def key_of(text: str) -> tuple[str | None, str]:
    """(field, text after the key) when the line starts with one of FIELD_KEYS, else (None, text)."""
    low = text.lower().replace(" ", "")
    for field, keys in FIELD_KEYS.items():
        for k in keys:
            if low.startswith(k):
                return field, text.replace(" ", "")[len(k):].lstrip(":：.-=　 ")
            # OCR dropped the first character of the key ('名：…', '番：…', '量：…')
            if len(k) == 2 and low.startswith(k[1]) and low[1:2] in ":：":
                return field, text.replace(" ", "")[2:]
    return None, text


def parse_fields(lines: list[tuple[str, float, float, float]]) -> dict:
    """{"name", "part_no", "quantity", "destination", "conf"} from one label's (or tag's) OCR lines. A field is the text after its
    key on the same line ('品番：AB-1024', 'key value') or, in a ruled table, the line to the right of
    the key at the same height. Without keys (OCR lost them): the line that looks like a part number,
    a bare number as the quantity, the longest worded line as the name."""
    import unicodedata

    L = [(unicodedata.normalize("NFKC", t).strip(), c, x, y) for t, c, x, y in lines if c >= 0.5 and t.strip()]
    out, conf, used = {"name": None, "part_no": None, "quantity": None, "destination": None}, {}, set()
    # The real labels start with a line naming the box and the face (箱6・左側面): not a field. Kept as
    # box_id / face when it reads cleanly (never used as the name).
    header = None
    for row in list(L):
        t = "".join(row[0].split()).replace("侧", "側")
        if t.startswith("箱") and not key_of(row[0])[0]:
            m = re.fullmatch(r"箱(\d+)[・·.:\-－]?(正面|背面|左側面|右側面)", t)
            if m and header is None:
                header = (m.group(1), m.group(2))
            L.remove(row)
    if header:
        out["box_id"], out["face"] = header

    heights = sorted(abs(a[3] - b[3]) for a in L for b in L if a is not b) or [20.0]
    row_tol = max(8.0, 0.5 * (heights[0] if heights[0] > 4 else 20.0))
    for i, (t, c, x, y) in enumerate(L):
        field, rest = key_of(t)
        if field is None or out[field] is not None:
            continue
        used.add(i)
        if not rest:  # table layout: the value is the nearest line to the right on the same row
            cand = [(abs(y2 - y), j) for j, (t2, c2, x2, y2) in enumerate(L) if j not in used and x2 > x and key_of(t2)[0] is None]
            cand = [cj for cj in cand if cj[0] <= max(row_tol, 14.0)]
            if not cand:
                continue
            j = min(cand)[1]
            used.add(j)
            rest, c = L[j][0], min(c, L[j][1])
        out[field], conf[field] = rest, c
    rest_lines = [(t, c) for i, (t, c, x, y) in enumerate(L) if i not in used]
    if out["part_no"] is None:
        for t, c in rest_lines:
            m = PART_RE.fullmatch(normalize_part_no(t))
            if m and any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t):
                out["part_no"], conf["part_no"] = t, c
                break
    if out["quantity"] is None:
        for t, c in rest_lines:
            if re.fullmatch(r"\d{1,4}\s*(袋|個|枚|本|箱|pcs|PCS|点)?", t):
                out["quantity"], conf["quantity"] = t, c
                break
    if out["quantity"] is None:
        # the 数量 key misread (政量20袋, 改报10本: small or oblique text): a number with a counter behind a
        # short garbled key is still the quantity
        for t, c in rest_lines:
            m = re.fullmatch(r"\D{0,3}?(\d{1,4})\s*(袋|個|枚|本|箱|点)", t.replace(" ", ""))
            if m and "-" not in t:
                out["quantity"], conf["quantity"] = m.group(1), c
                break
    if out["quantity"] is None:
        # the counter itself misread (12/20, robot: '20袋' -> '20楼', '20俊'): a number of up to 3 digits followed by one
        # or two non-digit, non-Latin characters, on a line with no dash and no other digits, is the quantity
        for t, c in rest_lines:
            m = re.fullmatch(r"(\d{1,3})([^\dA-Za-z\-\s]{1,2})", t.replace(" ", ""))
            if m and "-" not in t:
                out["quantity"], conf["quantity"] = m.group(1), c
                break
    if out["name"] is None:
        worded = [(t, c) for t, c in rest_lines if sum(ch.isalpha() for ch in t) >= 2 and t not in (out["part_no"], out["quantity"])
                  and not any(ch.isdigit() for ch in t)]
        if worded:
            out["name"], conf["name"] = max(worded, key=lambda tc: len(normalize_name(tc[0])))
    if out["part_no"] is not None:
        out["part_no"] = normalize_part_no(out["part_no"]) or None
    if out["quantity"] is not None:
        m = re.search(r"\d+", out["quantity"])
        out["quantity"] = int(m.group(0)) if m else None
    out["conf"] = {k: round(float(v), 3) for k, v in conf.items() if out.get(k) is not None}
    return out


def read_label(rgb, ocr=None, rotations: bool = False) -> dict:
    """OCR one image of a box face (or of a tag). has_label: text was found on it (a face may carry no
    label). The raw image is read first; a contrast-equalized copy (CLAHE) only when the part number
    was not found (CLAHE turns small kana into garbage, 12/17)."""
    import cv2
    import numpy as np

    if ocr is None:
        ocr = make_ocr()
    raw = np.ascontiguousarray(rgb)
    # Upscale small crops: PP-OCR's detector loses ~4 mm kana at 3-4 px/mm (12/17).
    up = min(2.5, max(1.0, OCR_MIN_SIDE / min(raw.shape[:2])))
    img = raw if up == 1.0 else cv2.resize(raw, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    images = (img, cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    rots = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE) if rotations else (None,)
    best = None
    for vi in range(len(images)):
        if vi > 0 and best is not None and best[1]["part_no"]:
            break
        for rot in rots:
            im = images[vi] if rot is None else cv2.rotate(images[vi], rot)
            lines = ocr_lines(ocr, im)
            f = parse_fields(lines)
            score = 10 * bool(f["part_no"]) + 5 * bool(f["name"]) + 3 * (f["quantity"] is not None) + sum(c for _, c, _, _ in lines)
            if best is None or score > best[0]:
                best = (score, f, lines)
    _, f, lines = best
    texts = [t for t, c, _, _ in lines if c >= 0.5 and len(t.strip()) >= 2]
    return {"has_label": bool(texts), **f, "lines": [t for t, _, _, _ in lines]}


_DEST_KEY_LIKE = re.compile(r"^(行..|..先|.き.)[!！:：.\s]*(.*)$")  # a garbled '行き先' and what follows it


def _tag_part_no(text: str) -> str | None:
    """The 品番 a line carries ('品番：AB-1024', or a bare 'AB-1024'), else None."""
    import unicodedata

    t = unicodedata.normalize("NFKC", text).strip()
    field, rest = key_of(t)
    if field == "part_no":
        n = normalize_part_no(rest)
        return n if any(ch.isdigit() for ch in n) else None
    if field is None:
        n = normalize_part_no(t)
        if PART_RE.fullmatch(n) and any(ch.isdigit() for ch in n) and any(ch.isalpha() for ch in n) and len(n) >= 4:
            return n
    return None


def tags_from_lines(lines: list[tuple[str, float, float, float]]) -> list[dict]:
    """Group the OCR lines of an image of the tags on the table into tags. Every tag prints exactly one
    品番, so each line carrying one is a tag and every other line goes to the nearest of them (a tag is
    9 x 6 cm: its own lines are closer than a neighbour's). Returns the tags in row order (left to right,
    or far to near when they lie in a column), numbered T1..: {"id", "slot", "part_no", "destination",
    "uv" (image position of the text block), "conf", "lines"}."""
    import unicodedata

    import numpy as np

    L = [(t, c, x, y) for t, c, x, y in lines if c >= 0.5 and t.strip()]
    anchors = [i for i, (t, _, _, _) in enumerate(L) if _tag_part_no(t)]
    if not anchors:
        return []
    groups = {a: [a] for a in anchors}
    for i, (_, _, x, y) in enumerate(L):
        if i not in groups:
            groups[min(anchors, key=lambda a: (L[a][2] - x) ** 2 + (L[a][3] - y) ** 2)].append(i)
    tags = []
    for a, idx in groups.items():
        g = [L[i] for i in sorted(idx)]
        if any(key_of(unicodedata.normalize("NFKC", t).strip())[0] in ("name", "quantity") for t, _, _, _ in g):
            continue  # 品名 / 数量 are printed on product labels only: a box label in the picture, not a tag
        f = parse_fields(g)
        dest = f["destination"]
        if not dest:  # the 行き先 key was misread ('行志先', '行き光:東京'): drop what looks like it, keep the other words
            words = []
            for t, _, _, _ in g:
                t = unicodedata.normalize("NFKC", t).strip()
                if key_of(t)[0] is not None or _tag_part_no(t):
                    continue
                m = _DEST_KEY_LIKE.match(t)
                t = m.group(2) if m else t
                if sum(ch.isalpha() for ch in t) >= 2:
                    words.append(t)
            dest = max(words, key=len) if words else None
        # keyed: the 品番 key itself was read on this tag, so the text was the right way up
        keyed = any(key_of(unicodedata.normalize("NFKC", t).strip())[0] == "part_no" for t, _, _, _ in g)
        tags.append({"part_no": f["part_no"] or _tag_part_no(L[a][0]), "destination": dest, "keyed": keyed,
                     "uv": [float(np.mean([x for _, _, x, _ in g])), float(np.mean([y for _, _, _, y in g]))],
                     "conf": round(float(L[a][1]), 3), "lines": [t for t, _, _, _ in g]})
    if not tags:
        return []
    uv = np.array([t["uv"] for t in tags])
    axis = 0 if np.ptp(uv[:, 0]) >= np.ptp(uv[:, 1]) else 1
    tags.sort(key=lambda t: t["uv"][axis])
    for k, t in enumerate(tags):
        t.update(id=f"T{k + 1}", slot=k, order="left_to_right" if axis == 0 else "far_to_near")
    return tags


def scan_tags(rgb, ocr=None, rotations: bool = True) -> list[dict]:
    """Read the shipping tags lying face up in `rgb` (tags_from_lines). rotations: also try the image
    turned by 90 / 180 / 270 deg and keep the turn that shows the most tags (they may lie sideways to
    the camera); "uv" is always in the pixels of `rgb`. A tag with a text line touching the picture's
    border gets "at_edge": its 品番 may have lost characters ('AB-1024' read as 'AB-102' on a tag cut by
    the border, 12/18), so it must be moved into view and scanned again, not trusted."""
    import cv2
    import numpy as np

    if ocr is None:
        ocr = make_ocr()
    raw = np.ascontiguousarray(rgb)
    up = min(2.5, max(1.0, 1080 / min(raw.shape[:2])))
    img = raw if up == 1.0 else cv2.resize(raw, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    H, W = img.shape[:2]
    back = {None: lambda x, y: (x, y), cv2.ROTATE_90_CLOCKWISE: lambda x, y: (y, H - 1 - x),
            cv2.ROTATE_180: lambda x, y: (W - 1 - x, H - 1 - y), cv2.ROTATE_90_COUNTERCLOCKWISE: lambda x, y: (W - 1 - y, x)}
    best = None
    for rot in (list(back) if rotations else [None]):
        im = img if rot is None else cv2.rotate(img, rot)
        boxes = ocr_boxes(ocr, im)
        m = 0.012 * min(im.shape[:2])
        cut = {t for t, _, b in boxes if b[:, 0].min() < m or b[:, 1].min() < m or b[:, 0].max() > im.shape[1] - m or b[:, 1].max() > im.shape[0] - m}
        lines = [(t, c, *back[rot](float(b[:, 0].min()), float(b[:, 1].mean()))) for t, c, b in boxes]
        tags = tags_from_lines(lines)
        for t in tags:
            t["at_edge"] = any(ln in cut for ln in t["lines"])
        # tags whose 品番 key was read count first: text read upside down still gives part-number-like
        # strings ('AB-1024' turned over read as '20T-8V', 12/18), but not the key
        score = (sum(t["keyed"] for t in tags), len(tags), sum(bool(t["destination"]) for t in tags), sum(c for _, c, _ in boxes))
        if best is None or score > best[0]:
            best = (score, tags)
        if rot is None and len(tags) >= 3 and all(t["destination"] and t["keyed"] for t in tags):
            break  # upright and complete: no need to try the turned images
    for t in best[1]:
        t["uv"] = [round(t["uv"][0] / up, 1), round(t["uv"][1] / up, 1)]
    return best[1]


def tags_to_catalog(tags: list[dict], base: dict | None = None) -> dict:
    """The catalog decide() needs, from scanned tags: one product per 品番, its tag = the first tag that
    prints it (further copies are listed under "copies": officially there are 6 cards of each of the 3
    kinds). `base` (a catalog file) adds the 品名 of the 品番 it knows, its decoys, and the destination
    of a tag whose 行き先 the scan did not read; without it the labels' names are only compared with
    each other."""
    base = base or {"products": [], "decoys": []}
    known = {part_key(p["part_no"]): p for p in base["products"]}
    products = {}
    for t in tags:
        k = part_key(t.get("part_no"))
        if not k:
            continue
        dest = t.get("destination") or (known[k].get("tag") or {}).get("destination") if k in known else t.get("destination")
        tag = {"id": t["id"], "destination": dest, "slot": t.get("slot"), "uv": t.get("uv")}
        if k in products:
            products[k]["copies"].append(tag)
            continue
        names = list(known[k].get("names") or []) if k in known else []
        products[k] = {"part_no": normalize_part_no(t["part_no"]), "names": names, "tag": tag, "copies": []}
    return {"products": list(products.values()), "decoys": list(base["decoys"]) if any(p["names"] for p in products.values()) else []}


def is_read(r: dict) -> bool:
    return bool(r.get("has_label") and r.get("part_no"))


def _without_garbled_part_no(read: dict) -> dict:
    """A 品番 too short to be one, or without both letters and digits ("6", "4"), is an OCR misread, not a
    different product: the face counts as not read (unsure) instead of disagreeing (reject)."""
    part = read.get("part_no")
    n = normalize_part_no(part).replace("-", "")
    if not part or (len(n) >= 4 and any(c.isdigit() for c in n) and any(c.isalpha() for c in n)):
        return read
    return {**read, "part_no": None}


QUANTITIES = (5, 10, 12, 20, 24, 30, 40, 50, 100)  # what labels print (configs/catalog.yaml, sim/text_labels.py): a read that is one of these stays


def _edits(a: str, b: str) -> int:
    """Levenshtein distance."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


PART_SNAP = 2  # a 品番 read this many characters off the nearest catalog product is that product


def product_key(part_no: str | None, catalog: dict | None) -> str:
    """part_key of a read 品番, snapped to the catalog's product it is closest to (P-181, P-1O1, P-190 -> P-101) when that
    product is within PART_SNAP characters and strictly closer than every other one. The labels carry only the catalog's
    products (the user's, 12/20), so a read that is not one is the reader's mistake; two different products read exactly
    stay different (P-101 / P-202)."""
    k = part_key(part_no)
    if not k or not catalog or not catalog["products"]:
        return k
    keys = [part_key(p["part_no"]) for p in catalog["products"]]
    if k in keys or k in {part_key(d["part_no"]) for d in catalog.get("decoys", [])}:
        return k  # a product, or a listed decoy read exactly (P-110): a different 品番, not a misread
    d = sorted((_edits(k, c), c) for c in keys)
    if d[0][0] <= PART_SNAP and (len(d) == 1 or d[1][0] > d[0][0]):
        return d[0][1]
    return k


def complete_read(r: dict, catalog: dict | None) -> dict:
    """A label read with what it lacks filled in from the catalog: with the 品番 missing or garbled, the product whose 品名
    or 数量 the read shows (when exactly one does); with the product known, a missing 品名 / 数量. Filled fields are listed
    in "completed". Values that were read are never replaced, so this cannot make labels agree that disagree."""
    if not catalog or not catalog["products"] or not r.get("has_label"):
        return r
    prods = catalog["products"]
    r = _without_garbled_part_no(r)  # "P-2": too short to be a 品番, as good as not read
    prod = next((p for p in prods if part_key(p["part_no"]) == product_key(r.get("part_no"), catalog)), None) if r.get("part_no") else None
    done = []
    if prod is None and not r.get("part_no"):  # a 品番 that was read (even one that is no product) is never replaced
        n = match_name(r.get("name"), catalog)
        cand = [p for p in prods if p.get("names") and p["names"][0] == n] if n else []
        if len(cand) != 1 and r.get("quantity") is not None:
            cand = [p for p in prods if p.get("quantity") is not None and int(p["quantity"]) == int(r["quantity"])]
            if len(cand) != 1:  # 20袋 read as 206: the catalog's quantity plus one digit
                cand = [p for p in prods if p.get("quantity") is not None and str(int(r["quantity"])).startswith(str(int(p["quantity"])))
                        and len(str(int(r["quantity"]))) == len(str(int(p["quantity"]))) + 1 and int(r["quantity"]) not in QUANTITIES]
        if len(cand) == 1:
            prod = cand[0]
            r = {**r, "part_no": prod["part_no"]}
            done.append("part_no")
    if prod is None:
        return r
    if not r.get("name") and prod.get("names"):
        r, done = {**r, "name": prod["names"][0]}, done + ["name"]
    if r.get("quantity") is None and prod.get("quantity") is not None:
        r, done = {**r, "quantity": int(prod["quantity"])}, done + ["quantity"]
    return {**r, "completed": done} if done else r


def printed_quantity(q) -> int | None:
    """A quantity read with the counter taken for digits (12/20, robot: '20袋' -> 208, 2047, 206) back to what labels print:
    a read that is a printed quantity stays; otherwise its first two digits, then its first digit, when those are one."""
    if q is None:
        return None
    q = int(q)
    if q in QUANTITIES:
        return q
    for n in (2, 1):
        if len(str(q)) > n and int(str(q)[:n]) in QUANTITIES:
            return int(str(q)[:n])
    return q


def catalog_quantity(r: dict, catalog: dict | None) -> int | None:
    """The 数量 of a read, with the unit glyph's misread undone: the label prints '20袋' and OCR gives '206' / '208' / '200'
    (12/20, robot: the counter read as a digit, the same on the frames of one face, so voting does not remove it). When the
    read is the catalog's quantity for this 品番 plus one more digit, and that number is not itself a quantity labels print
    (100 on a product of 10 is a real disagreement), it is the catalog's quantity. Anything else is returned as read."""
    q = r.get("quantity")
    if q is None or not catalog or not r.get("part_no"):
        return q
    p = next((p for p in catalog["products"] if part_key(p["part_no"]) == product_key(r["part_no"], catalog)), None)
    q0 = (p or {}).get("quantity")
    if q0 is None or int(q) == int(q0):
        return q
    if int(q) not in QUANTITIES and len(str(int(q))) == len(str(int(q0))) + 1 and str(int(q)).startswith(str(int(q0))):
        return int(q0)
    return q


def decide(reads: dict, n_faces: int = 4, catalog: dict | None = None,
           compare: tuple[str, ...] = ("part_no", "name", "quantity")) -> dict:
    """reads: side face name -> read_label() result, one entry per side face looked at (faces without
    a label included). See the module docstring for the four outcomes."""
    def out(decision, why, part_no=None, tag=None):
        return {"decision": decision, "part_no": part_no, "tag": tag, "why": why}

    labels = {f: complete_read(_without_garbled_part_no(r), catalog) for f, r in sorted(reads.items()) if r.get("has_label")}
    # a catalog built from scanned tags knows the 品番 but no 品名: names are then compared pairwise
    named = bool(catalog) and any(p.get("names") for p in catalog["products"] + catalog["decoys"])
    seen = {}
    for f, r in labels.items():  # every value of every field, and the faces it was read on
        if "part_no" in compare and r.get("part_no"):
            seen.setdefault("品番", {}).setdefault(product_key(r["part_no"], catalog), []).append(f)
        if "name" in compare and r.get("name"):
            n = match_name(r["name"], catalog) if named else None
            if n is not None:
                seen.setdefault("品名", {}).setdefault(n, []).append(f)
        if "quantity" in compare and r.get("quantity") is not None:
            seen.setdefault("数量", {}).setdefault(int(printed_quantity(catalog_quantity(r, catalog))), []).append(f)
    for field, vals in seen.items():
        if len(vals) > 1:
            return out("reject", f"labels differ in {field}: " + "; ".join(f"{k} on {v}" for k, v in vals.items()))
    if "name" in compare and not named:
        named = [(f, r["name"]) for f, r in labels.items() if len(normalize_name(r.get("name"))) >= 3]
        for i, (fa, na) in enumerate(named):
            for fb, nb in named[i + 1:]:
                if name_similarity(na, nb) < NAME_DIFF:
                    return out("reject", f"labels differ in 品名: '{na}' on {fa}, '{nb}' on {fb}")
    prods = {part_key(p["part_no"]): p for p in (catalog or {}).get("products", [])}
    key = next(iter(seen.get("品番", {})), None)
    name = next(iter(seen.get("品名", {})), None)
    if key in prods and prods[key].get("names") and name is not None and name != prods[key]["names"][0]:
        return out("reject", f"品番 {prods[key]['part_no']} is {prods[key]['names'][0]}, the label prints {name}")
    if len(reads) < n_faces:
        return out("unsure", f"{len(reads)} of {n_faces} side faces seen")
    if not labels:
        return out("unsure", "no label found on any side face")
    unread = [f for f, r in labels.items() if not r.get("part_no")]
    if unread:
        return out("unsure", f"label on {unread} not read")
    part_no = normalize_part_no(next(r["part_no"] for r in labels.values()))
    if catalog and catalog["products"]:
        if key not in prods:
            return out("no_tag", f"{len(labels)} label(s) agree on 品番 {part_no}, but no tag carries it", part_no)
        return out("accept", f"{len(labels)} label(s) agree", prods[key]["part_no"], prods[key]["tag"])
    return out("accept", f"{len(labels)} label(s) agree", part_no)
