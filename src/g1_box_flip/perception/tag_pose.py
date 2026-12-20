"""Where the loose shipping tags stand in a paper cup, from one head-camera colour picture.

find_cups() looks for the cups on the table; they may stand anywhere the camera sees. The tags lean in them as they
like, and find_tags() fits them, cup by cup. The depth camera is of no use on the edge
of a sheet of paper, so the pose comes from the picture: a tag of known size, standing in a cup of known shape, is
fitted to the white pixels above and inside the cup (both tags at once, since they hide each other). Geometry that
cannot be, such as a corner outside the cup, costs.

Frames as in attach_tag.py. Camera frame: ROS optical (x right, y down, z forward).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

SCALE = 0.5  # the fit works on the picture at this scale (1920 x 1080 gives ~1.2 px/mm at the cups)
COARSE = 0.25  # ... and the search for the cups at this one
SPAN = {"turn": 35.0, "lean": (3.0, 32.0)}  # [deg] searched around the cup's nominal heading; lean to either side


@dataclass
class TagFit:
    ok: bool
    tags: list = field(default_factory=list)  # (4,4) poses in the pelvis frame, best visible first
    cup_xy: np.ndarray | None = None  # cup centre as seen
    overlap: float = 0.0  # of the fitted tags with the white pixels, 0..1
    reason: str = ""


def full_frame_K(K_640: np.ndarray, width: int = 1920, height: int = 1080) -> np.ndarray:
    """Intrinsics of the whole 16:9 stream from those of the 640x480 centre crop (robot/camera.py, calib json)."""
    s = height / 480.0
    K = np.array(K_640, np.float64) * s
    K[0, 2] += (width - height * 4 / 3) / 2
    K[2] = (0, 0, 1)
    return K


def _project(P, K, Tinv):
    q = np.asarray(P) @ Tinv[:3, :3].T + Tinv[:3, 3]
    return (q[..., :2] / q[..., 2:]) * (K[0, 0], K[1, 1]) + (K[0, 2], K[1, 2])


def _poly(shape, pts):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    return m


def _circle(xy, r, z, n=40):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[xy[0] + r * np.cos(a), xy[1] + r * np.sin(a), np.full(n, z)]


def _hull(pts):
    return cv2.convexHull(pts.astype(np.float32))[:, 0].astype(np.float64)


def box_mask(shape, K, T_base_cam, xy, yaw: float, table_z: float, size=(0.125, 0.125, 0.125), margin: float = 0.003):
    """Pixels covered by the box [1 = covered]: it may hide the lower part of a cup, and it is as brown as the cups."""
    c, s = math.cos(yaw), math.sin(yaw)
    half = np.array(size[:2]) / 2 + margin
    P = np.array([[xy[0] + c * a * half[0] - s * b * half[1], xy[1] + s * a * half[0] + c * b * half[1], table_z + z]
                  for a in (-1, 1) for b in (-1, 1) for z in (0.0, size[2] + margin)])
    return _poly(shape[:2], _hull(_project(P, K, np.linalg.inv(T_base_cam))))


def _pose(x, xy, tz):
    """x = turn, lean (+: top to the tag's -y side), offset of the lower edge along the normal, its height, slide
    along the width, tip within the plane -> (R, centre)."""
    turn, lean, off, low, slide, tip = x
    c, s = math.cos(turn), math.sin(turn)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    c, s = math.cos(lean), math.sin(lean)
    Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    c, s = math.cos(tip), math.sin(tip)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    foot = np.array([xy[0], xy[1], tz + low]) + Rz @ np.array([slide, off, 0.0])
    return Rz @ Rx @ Ry, foot


class _Fit:
    def __init__(self, rgb, K, T_base_cam, cup, xy, table_z, size, hidden=None):
        """cup: {height, r_top, r_bottom, lip, heading [deg]}; size: (width, height) of a tag.
        hidden: box_mask(); those pixels say nothing about the cup."""
        self.r_in = cup["r_top"] - cup.get("lip", 0.0)  # the wall inside the rolled rim
        self.cup, self.tz, self.size, self.xy = cup, table_z, size, np.asarray(xy, float)
        Tinv = np.linalg.inv(T_base_cam)
        K = np.diag([SCALE, SCALE, 1.0]) @ K
        img = cv2.resize(rgb, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        rim = table_z + cup["height"]
        around = np.vstack([_circle(xy, cup["r_top"] + 0.012, z) for z in (table_z, rim + 0.035)])
        lo = np.floor(_project(around, K, Tinv).min(0)).astype(int)
        hi = np.ceil(_project(around, K, Tinv).max(0)).astype(int)
        must = np.vstack([_circle(xy, cup["r_top"] + 0.002, z) for z in (table_z, rim + 0.02)])  # the cup and its tags
        px = _project(must, K, Tinv)
        self.cut = (px < 0).any() or (px > (img.shape[1], img.shape[0])).any()
        lo, hi = np.maximum(lo, 0), np.minimum(hi, (img.shape[1], img.shape[0]))
        self.empty = (hi - lo < 20).any()
        if self.empty:
            return
        self.img = img[lo[1]:hi[1], lo[0]:hi[0]]
        self.K = K.copy()
        self.K[0, 2] -= lo[0]
        self.K[1, 2] -= lo[1]
        self.Tinv, self.shape = Tinv, self.img.shape[:2]
        self.seen = np.ones(self.shape, np.uint8)
        if hidden is not None:
            h = cv2.resize(hidden, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            self.seen = 1 - h[lo[1]:hi[1], lo[0]:hi[0]]
        hsv = cv2.cvtColor(self.img, cv2.COLOR_RGB2HSV)
        grey = hsv[..., 1] < 60
        v = hsv[..., 2].astype(float)
        hist = np.bincount(hsv[..., 2][grey], minlength=256).astype(float)
        hist = np.convolve(hist, np.ones(9) / 9, "same")
        bright = np.percentile(v[grey], 99.5) if grey.any() else 255.0
        table = float(np.argmax(hist))  # the table: the commonest grey
        if bright - table < 25:  # ... unless that is the paper, or there is no paper
            darker = hist[: max(1, int(bright - 25))]
            table = float(np.argmax(darker)) if darker.max() > 0.02 * hist.sum() / 9 else 2 * bright
        paper = (grey & (v > max(table + 0.5 * (bright - table), table + 12))).astype(np.uint8)
        self.paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # over the print
        self.brown = (((hsv[..., 1] > 70) & (hsv[..., 0] < 28)) | (v < 40)).astype(np.uint8)  # or the dark inside of the cup
        e = cv2.Canny(cv2.cvtColor(self.img, cv2.COLOR_RGB2GRAY), 40, 110)
        self.edge = np.minimum(cv2.distanceTransform(255 - e, cv2.DIST_L2, 3), 6.0) / 6.0

    def locate_cup(self, reach=0.012, step=0.003):
        """Shift of the cup from its mark: the outline that separates brown (and white) from the rest best."""
        obj = ((self.brown | self.paper) > 0).astype(np.float32)
        c, best = self.cup, (-9.0, self.xy)
        k = np.ones((7, 7), np.uint8)
        for s in (step, step / 3):
            x0 = best[1]
            r = reach if s == step else step
            for dx in np.arange(-r, r + 1e-6, s):
                for dy in np.arange(-r, r + 1e-6, s):
                    xy = x0 + (dx, dy)
                    m = _poly(self.shape, _hull(np.vstack([_project(_circle(xy, c["r_bottom"], self.tz), self.K, self.Tinv),
                                                           _project(_circle(xy, c["r_top"], self.tz + c["height"]), self.K, self.Tinv)])))
                    low = _poly(self.shape, _project(_circle(xy, c["r_top"] + 0.03, self.tz + c["height"]), self.K, self.Tinv))
                    ring = (cv2.dilate(m, k) - m) & (1 - low) & self.seen  # beside and below the cup only: tags stick out on top
                    score = float(cv2.mean(obj, m & self.seen)[0] - (cv2.mean(obj, ring)[0] if ring.any() else 0.0))
                    if score > best[0] + 1e-4:
                        best = (score, xy)
        return best

    def prepare(self, xy):
        self.xy = xy
        c, rim = self.cup, self.tz + self.cup["height"]
        self.opening = _poly(self.shape, _project(_circle(xy, self.r_in, rim), self.K, self.Tinv))
        above = _poly(self.shape, _hull(_project(np.vstack([_circle(xy, c["r_top"] + 0.012, z) for z in (rim, rim + 0.045)]), self.K, self.Tinv)))
        self.zone = self.opening | above
        # in the opening, whatever is not cup is tag: also its dot, its print and the shadows on it
        self.white = np.where(self.opening > 0, 1 - self.brown, self.paper & above).astype(np.uint8) & self.seen
        self.n_white = int(self.white.sum())

    def cost(self, X):
        """X: (n tags, 6)."""
        c, (w, h) = self.cup, self.size
        union, pen, edge = np.zeros(self.shape, np.uint8), 0.0, 0.0
        feet = []
        for x in X:
            R, foot = _pose(x, self.xy, self.tz)
            at = lambda u, v: foot + R @ np.array([u, 0.0, v])  # noqa: E731
            s = np.clip((c["height"] - x[3]) / max(R[2, 2], 0.5), 0.0, h)  # height along the tag where it crosses the rim
            quad = np.array([at(-w / 2, 0), at(w / 2, 0), at(w / 2, h), at(-w / 2, h)])
            top = np.array([at(-w / 2, s), at(w / 2, s), at(w / 2, h), at(-w / 2, h)])
            union |= (_poly(self.shape, _project(quad, self.K, self.Tinv)) & self.opening) | _poly(self.shape, _project(top, self.K, self.Tinv))
            u = np.linspace(-w / 2, w / 2, 15)
            v = np.linspace(s + 0.002, h, 6)
            line = np.vstack([[at(a, h) for a in u], [at(-w / 2, b) for b in v], [at(w / 2, b) for b in v]])
            px = np.round(_project(line, self.K, self.Tinv)).astype(int)
            px = np.clip(px, 0, (self.shape[1] - 1, self.shape[0] - 1))
            edge += float(self.edge[px[:, 1], px[:, 0]].mean()) / len(X)
            # lower corners and the corners at the rim must be inside the cup; the tag must lean on something
            for p in (quad[0], quad[1]):
                z = p[2] - self.tz
                r = c["r_bottom"] + (self.r_in - c["r_bottom"]) * np.clip(z / c["height"], 0, 1)
                pen += max(0.0, np.hypot(*(p[:2] - self.xy)) - r - 0.001) + max(0.0, -z)
            r = max(np.hypot(*(p[:2] - self.xy)) for p in (top[0], top[1]))
            pen += max(0.0, r - self.r_in - 0.001) + 0.3 * max(0.0, self.r_in - 0.006 - r)
            feet.append(foot)
        union &= self.seen
        both = int((union & self.white).sum())
        self.overlap = both / max(1, int(union.sum()) + self.n_white - both)
        return (1 - self.overlap) + 0.35 * edge + 25.0 * pen

    def solve(self, sides, rng, pop=240, rounds=26):
        """Cross-entropy search from tags leaning to `sides` (+1 / -1 each)."""
        c, n = self.cup, len(sides)
        low = max(0.0, (self.size[0] / 2 - c["r_bottom"]) / ((self.r_in - c["r_bottom"]) / c["height"]))
        mid = np.array([[math.radians(c["heading"]), s * math.radians(19), -s * 0.002, low, 0.0, 0.0] for s in sides])
        sd = np.tile([math.radians(16), math.radians(5), 0.004, 0.005, 0.002, math.radians(4)], (n, 1))
        lo, hi = math.radians(SPAN["lean"][0]), math.radians(SPAN["lean"][1])
        best = (np.inf, mid, 0.0)
        for i in range(rounds):
            X = mid + sd * rng.standard_normal((pop, n, 6))
            X[0] = best[1]
            for j, s in enumerate(sides):
                X[:, j, 1] = s * np.clip(s * X[:, j, 1], lo, hi)
                X[:, j, 0] = math.radians(c["heading"]) + np.clip(X[:, j, 0] - math.radians(c["heading"]), *np.radians([-SPAN["turn"], SPAN["turn"]]))
            X[:, :, 3] = np.maximum(X[:, :, 3], 0.0)
            f = []
            for x in X:
                f.append(self.cost(x))
                if f[-1] < best[0]:
                    best = (f[-1], x.copy(), self.overlap)
            top = X[np.argsort(f)[: pop // 8]]
            mid = 0.2 * mid + 0.8 * top.mean(0)
            sd = np.maximum(0.2 * sd + 0.8 * top.std(0), 1e-5)
        return best


def find_cups(rgb: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray, cup: dict, table_z: float, x=(0.30, 0.62),
              y=(-0.45, 0.10), min_score: float = 0.28, step: float = 0.006, hidden=None) -> list[np.ndarray]:
    """Centres (x, y) of the brown paper cups that stand completely inside the picture, from left to right.

    Every position in the x, y range is scored: brown on the outside wall, no brown beside it, and an outline where the
    rim should be. hidden: box_mask(), left out of the score; a third of the wall must be in view. The carton is brown as well but has no round rim (simulation: cups > 0.4, anything else < 0.15)."""
    K_full, Tinv, K = K, np.linalg.inv(T_base_cam), np.diag([COARSE, COARSE, 1.0]) @ K
    img = cv2.resize(rgb, None, fx=COARSE, fy=COARSE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    brown = ((hsv[..., 1] > 70) & (hsv[..., 0] < 28)).astype(np.float32)
    e = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 40, 110)
    edge = np.minimum(cv2.distanceTransform(255 - e, cv2.DIST_L2, 3), 4.0) / 4.0
    seen = np.ones(brown.shape, np.uint8)
    if hidden is not None:
        seen = 1 - cv2.resize(hidden, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    near, beside, found = np.ones((7, 7), np.uint8), np.ones((9, 9), np.uint8), []
    for cx in np.arange(x[0], x[1] + 1e-6, step):
        for cy in np.arange(y[0], y[1] + 1e-6, step):
            rim = _project(_circle((cx, cy), cup["r_top"], table_z + cup["height"]), K, Tinv)
            pts = np.vstack([rim, _project(_circle((cx, cy), cup["r_bottom"], table_z), K, Tinv)])
            lo, hi = np.floor(pts.min(0)).astype(int), np.ceil(pts.max(0)).astype(int) + 1
            if (lo < 0).any() or hi[0] > img.shape[1] or hi[1] > img.shape[0]:
                continue
            lo, hi = np.maximum(lo - 5, 0), np.minimum(hi + 5, (img.shape[1], img.shape[0]))
            b = brown[lo[1]:hi[1], lo[0]:hi[0]]
            outline, opening = _poly(b.shape, _hull(pts - lo)), _poly(b.shape, rim - lo)
            wall = outline & (1 - opening)  # the tags hide the inside, hardly ever this
            part = seen[lo[1]:hi[1], lo[0]:hi[0]]
            if (wall & part).sum() * 3 < wall.sum():
                continue
            wall &= part
            ring = (cv2.dilate(outline, near) - outline) & (1 - cv2.dilate(opening, beside)) & part
            px = np.clip(np.round(rim).astype(int), 0, (img.shape[1] - 1, img.shape[0] - 1))
            px = px[seen[px[:, 1], px[:, 0]] > 0]
            if len(px) < 20:  # half of the rim
                continue
            s = cv2.mean(b, wall)[0] - cv2.mean(b, ring)[0] - 0.5 * float(edge[px[:, 1], px[:, 0]].mean())
            if s > min_score:
                found.append((s, np.array([cx, cy])))
    cups = []
    for _, xy in sorted(found, key=lambda f: -f[0]):
        if all(np.linalg.norm(xy - c) > 1.6 * cup["r_top"] for c in cups):  # two cups cannot be closer than 2 radii
            cups.append(xy)
    fine = []
    for xy in cups:
        f = _Fit(rgb, K_full, T_base_cam, cup, xy, table_z, (0.06, 0.09), hidden)
        fine.append(xy if f.empty else f.locate_cup(reach=step)[1])  # not farther: in poor light the carton beside it pulls
    return sorted(fine, key=lambda c: -c[1])


def name_cups(found: list, order: list[str], min_gap: float = 0.04, by: str = "left") -> dict:
    """{name: (x, y)} for the cups found, counted from left to right (by="left") or from the robot outward
    (by="near": a column in front of the camera; by="auto": whichever way they spread more). Nothing on the tags is read, so the order is all there is to tell
    the cups apart: every cup must be seen, clearly apart from its neighbour in that direction. ValueError otherwise."""
    if len(found) != len(order):
        raise ValueError(f"{len(found)} cup(s) found, {len(order)} needed: "
                         "which is which is not certain")
    if by == "auto":  # a column when the cups spread more toward the far side than sideways
        by = "near" if np.ptp([c[0] for c in found]) > np.ptp([c[1] for c in found]) else "left"
    if by == "near":
        found = sorted(found, key=lambda c: c[0])
        gaps, how = [b[0] - a[0] for a, b in zip(found, found[1:])], "stand side by side"
    else:
        found = sorted(found, key=lambda c: -c[1])
        gaps, how = [a[1] - b[1] for a, b in zip(found, found[1:])], "stand one behind the other"
    for i, g in enumerate(gaps, 1):
        if g < min_gap:
            raise ValueError(f"cups {i} and {i + 1} {how}: which is which is not certain")
    return dict(zip(order, found))


def find_tags(rgb: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray, cup: dict, xy, table_z: float, size=(0.06, 0.09),
              max_tags: int = 2, min_overlap: float = 0.75, seed: int = 0, hidden=None) -> TagFit:
    """rgb: the WHOLE colour frame (uint8), K its intrinsics. cup: {height, r_top, r_bottom, lip, heading}; xy: its
    mark, or where find_cups() saw it; hidden: box_mask()."""
    f = _Fit(rgb, K, T_base_cam, cup, xy, table_z, size, hidden)
    if f.empty or f.cut:
        return TagFit(False, reason="the cup is not completely in the picture")
    score, seen = f.locate_cup()
    if score < 0.25:  # low when the box hides a part of the cup
        return TagFit(False, reason=f"no cup at its mark (contrast {score:.2f})")
    f.prepare(seen)
    if f.n_white < 150:
        return TagFit(False, cup_xy=seen, reason="no tag in the cup")
    rng = np.random.default_rng(seed)
    found = []
    for n, extra in ((1, 0.0), (2, 0.01)):  # a second tag must explain clearly more of the picture
        if n <= max_tags:
            for sides in ([(1,), (-1,)] if n == 1 else [(1, -1), (1, 1), (-1, -1)]):
                c, X, o = f.solve(sides, rng)
                found.append((c + extra, X, o, sides, extra))
    _, _, _, sides, extra = min(found, key=lambda t: t[0])
    for _ in range(3):  # the search sometimes stops in a side valley
        c, X, o = f.solve(sides, rng)
        found.append((c + extra, X, o, sides, extra))
    _, X, o = min(found, key=lambda t: t[0])[:3]
    tags = []
    for x in X:
        R, foot = _pose(x, f.xy, table_z)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, foot + R[:, 2] * size[1] / 2
        tags.append(T)
    tags.sort(key=lambda T: -(T[2, 3] + T[2, 2] * size[1] / 2))
    return TagFit(o >= min_overlap, tags, seen, o, "" if o >= min_overlap else f"poor fit (overlap {o:.2f})")


def draw_cups(rgb: np.ndarray, K, T_base_cam, cup: dict, cups: list, table_z: float, names=None) -> np.ndarray:
    """The picture with the rims of the found cups, and their names below them, for a person to check."""
    out, Tinv = rgb.copy(), np.linalg.inv(T_base_cam)
    for i, xy in enumerate(cups):
        rim = _project(_circle(xy, cup["r_top"], table_z + cup["height"]), K, Tinv)
        cv2.polylines(out, [np.round(rim).astype(np.int32)], True, (0, 200, 0), 2, cv2.LINE_AA)
        if names:
            x, y = _project(np.array([*xy, table_z]), K, Tinv)
            cv2.putText(out, names[i], (int(x) - 50, int(y) + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 130, 0), 3, cv2.LINE_AA)
    return out


def draw_tags(rgb: np.ndarray, K, T_base_cam, fit: TagFit, size=(0.06, 0.09)) -> np.ndarray:
    """The picture with the outlines of the fitted tags, for a person to check."""
    out, w, h = rgb.copy(), size[0] / 2, size[1] / 2
    for T, col in zip(fit.tags, ((255, 0, 0), (0, 90, 255))):
        P = np.array([[-w, 0, -h], [w, 0, -h], [w, 0, h], [-w, 0, h]]) @ T[:3, :3].T + T[:3, 3]
        cv2.polylines(out, [np.round(_project(P, K, np.linalg.inv(T_base_cam))).astype(np.int32)], True, col, 2, cv2.LINE_AA)
    return out
