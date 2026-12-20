"""Key frames kept while a policy show turns the box, and which faces each one shows.

The policy holds the box square for about a second, then turns it ~45 deg to bring the next face round (recording
12/20: palm-line yaw 0 +- 3 deg from step 40 to 120, then 5 -> 24 deg in the last 25 steps). One frame picked by "hands
level" gave one read; a bad frame, a hold that never got level, or a read dropped meant a lost face. Here every step
of the window is offered to a FrameBank; it keeps a few level frames (the face square to the robot) and, per 10 deg of
yaw, the stillest oblique frame (two side faces face the camera). For each kept frame visible_face_quads() gives the
3D corners of every side face the camera sees, so each can be cut out and read.

Pure numpy: no robot, no OCR.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

HAND_BIAS = 0.018  # left palm x - right palm x while a square box is held [m] (as routine.SHOW_VLA_HAND_BIAS)
LEVEL_MAX_DEG = 12.0  # |yaw| below this: the near face is square to the robot ("level")
OBLIQUE_MAX_DEG = 55.0
MIN_COS = 0.2  # a face is returned when its normal is within ~78 deg of the line to the camera. The head camera looks down
# ~60 deg (Jetson, 12/20): a square near face has cos 0.40; turned 20 / 30 / 45 deg its cos is 0.36 / 0.31 / 0.22; the face
# beside it comes into view from ~35 deg (0.21) and reaches 0.27 at 45 deg. Near faces within ~30 deg read as well as level ones;
# the second face is that oblique (text foreshortened 4x) and is only an attempt.
NEAR_USABLE_DEG = 30.0  # key frames up to this yaw are good candidates for the near face's read


def box_yaw_from_palms(p_left, p_right, bias: float = HAND_BIAS) -> float:
    """Yaw [rad] of the box held between the palms, wrapped to (-45, 45] deg: the angle of the face nearest the robot
    (same meaning as BoxEstimate.yaw). The palms sit on opposite side faces, so the line between them turns with the box."""
    d = np.asarray(p_left, float) - np.asarray(p_right, float)
    a = math.atan2(-(d[0] - bias), d[1])
    return a - (math.pi / 2) * round(a / (math.pi / 2))


def visible_face_quads(center, size, yaw: float, cam_pos, min_cos: float = MIN_COS) -> list[dict]:
    """The side faces of the box the camera sees. center (3,), size (lx, ly, h) along the box axes at `yaw`, cam_pos (3,),
    all in the pelvis frame. Each: {"slot", "corners" (4,3: top-left, top-right, bottom-right, bottom-left seen from outside),
    "w", "h", "cos"}; slot "near" is the face toward the robot, "adj_a"/"adj_b" the two beside it (a is the one
    90 deg counter-clockwise seen from above)."""
    c = np.asarray(center, float)
    lx, ly, h = map(float, size)
    z = np.array([0.0, 0.0, 1.0])
    cam = np.asarray(cam_pos, float)
    out = []
    for k, slot in ((0, "near"), (1, "adj_a"), (3, "adj_b")):
        ang = yaw + math.pi + k * math.pi / 2
        n = np.array([math.cos(ang), math.sin(ang), 0.0])
        depth, width = (lx, ly) if k % 2 == 0 else (ly, lx)
        fc = c + n * depth / 2
        v = cam - fc
        cosv = float(n @ v / np.linalg.norm(v))
        if cosv < min_cos:
            continue
        right = np.cross(z, n)
        corners = np.array([fc - right * width / 2 + z * h / 2, fc + right * width / 2 + z * h / 2,
                            fc + right * width / 2 - z * h / 2, fc - right * width / 2 - z * h / 2])
        out.append({"slot": slot, "corners": corners, "w": width, "h": h, "cos": cosv})
    return out


@dataclass
class KeptFrame:
    k: int
    alpha: float  # box yaw from the palms [rad]
    speed: float  # fastest joint [rad/s] at this step: motion blur
    off: float  # |hands level error| [m]
    mid: np.ndarray  # midpoint of the palms (x, y)
    rgb: np.ndarray
    hires: np.ndarray | None
    kind: str = field(default="level")


class FrameBank:
    """Keeps at most max_level level frames (smallest `off`, spaced min_gap steps apart) and, for each 10 deg bucket of
    oblique yaw (both signs), the frame with the lowest joint speed. Images are copied only when a frame is kept."""

    def __init__(self, max_level: int = 3, min_gap: int = 3):
        self.level: list[KeptFrame] = []
        self.oblique: dict[int, KeptFrame] = {}
        self.max_level, self.min_gap = max_level, min_gap
        self.mid_ref: np.ndarray | None = None  # palm midpoint at the first offer: the box's place at the grasp

    def offer(self, k: int, alpha: float, speed: float, off: float, mid, get_images) -> bool:
        """get_images() -> (rgb, hires or None), called only when the frame is kept. True if kept."""
        mid = np.asarray(mid, float)[:2]
        if self.mid_ref is None:
            self.mid_ref = mid.copy()
        deg = abs(math.degrees(alpha))
        if deg <= LEVEL_MAX_DEG:
            near = [f for f in self.level if abs(f.k - k) < self.min_gap]
            if near and near[0].off <= off:
                return False
            if not near and len(self.level) >= self.max_level and off >= max(f.off for f in self.level):
                return False
            rgb, hires = get_images()
            fr = KeptFrame(k, alpha, speed, off, mid, rgb, hires, "level")
            self.level = [f for f in self.level if f not in near] + [fr]
            if len(self.level) > self.max_level:
                self.level.remove(max(self.level, key=lambda f: f.off))
            return fr in self.level
        if deg > OBLIQUE_MAX_DEG:
            return False
        b = int(round(deg / 10.0)) * (1 if alpha > 0 else -1)
        cur = self.oblique.get(b)
        if cur is not None and cur.speed <= speed:
            return False
        rgb, hires = get_images()
        self.oblique[b] = KeptFrame(k, alpha, speed, off, mid, rgb, hires, "oblique")
        return True

    def frames(self) -> list[KeptFrame]:
        return sorted(self.level + list(self.oblique.values()), key=lambda f: f.k)

    def shift(self, fr: KeptFrame, limit: float = 0.08) -> np.ndarray:
        """How far the box moved since the grasp (palm midpoint change), clipped: where to put the box centre for this frame."""
        if self.mid_ref is None:
            return np.zeros(2)
        return np.clip(fr.mid - self.mid_ref, -limit, limit)


def read_score(r: dict | None) -> float:
    """How complete a read_label() result is (same weights as read_label's choice between its two passes)."""
    if not r or not r.get("has_label"):
        return 0.0
    return 10.0 * bool(r.get("part_no")) + 5.0 * bool(r.get("name")) + 3.0 * (r.get("quantity") is not None) + sum((r.get("conf") or {}).values())


def merge_reads(reads: list[dict]) -> dict | None:
    """One read from several of the same face: the part number most reads agree on (ties: the more complete one), and
    among the reads with it the most complete. None if the list is empty. Adds "votes" and "n_reads"."""
    from g1_box_flip.perception.label_check import _without_garbled_part_no, part_key

    # a 品番 too short to be one ("P-30": the last digit lost) does not vote (12/20 robot: 5 x "P-30" outvoted 3 x "P-303")
    reads = [_without_garbled_part_no(r) for r in reads if r]
    if not reads:
        return None
    votes: dict[str, int] = {}
    for r in reads:
        if r.get("part_no"):
            votes[part_key(r["part_no"])] = votes.get(part_key(r["part_no"]), 0) + 1
    top = max(votes, key=lambda p: (votes[p], max(read_score(r) for r in reads if r.get("part_no") and part_key(r["part_no"]) == p))) if votes else None
    pool = [r for r in reads if top is not None and r.get("part_no") and part_key(r["part_no"]) == top] or reads
    best = dict(max(pool, key=read_score))
    # fields the best read lacks: the value most of the other reads with the same 品番 agree on (12/20, robot: the 品名
    # on some frames, the 数量 on others; no single frame had all three)
    for f in ("name", "quantity", "box_id", "face"):
        if best.get(f) is None:
            vals = [r.get(f) for r in pool if r.get("has_label") and r.get(f) is not None]
            if vals:
                best[f] = max(vals, key=lambda v: (vals.count(v), -vals.index(v)))
                best.setdefault("filled", []).append(f)
    best["votes"], best["n_reads"] = (votes.get(top, 0) if top else 0), len(reads)
    return best
