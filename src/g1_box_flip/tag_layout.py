"""Take a tag that lies loose on an upturned paper cup and lay it on the box (docs/tag_layout.md).

The tag lies face up on the bottom of the cup, nothing on it, one short edge sticking out a little toward the robot; its
hook-and-loop dot is below. The gripper takes that edge, one finger above and one below. Placing, holding with the left
hand and pressing are those of attach_tag.py, with the same limits and collision checks; only the pick differs. Where the
tag is comes from the YOLO measurement (scripts/yolo_tag/tag_measure.py) through layout_from_measurement().
Nothing here moves the robot.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from g1_box_flip.attach_tag import (BOX_HEIGHT, UP, AttachError, Plan, Scene, _cannot_reach, _Planner, _seeds, default_table_z, place_and_press,
                                    pose, ready_q, rpy, turning_clearance)
from g1_box_flip.kinematics import G1ArmKinematics
from g1_box_flip.sim_config import CFG

CARD = 0.0015  # thickness of the card at its edge, away from the dot [m]
PAD = (0.001, 0.1473, 0.012)  # gripper in the palm frame: pad faces off the middle when closed, tip of the fingers (x), half width of the pads [m]
SIZE_TOL = 0.015  # a measured tag may be this much larger or smaller [m]
MAX_SLOPE = 12.0  # of the tag [deg]
TACK = (0.025, 0.032)  # where the left hand presses: this far beyond the middle of the tag, away from the gripper [m]
IN_PLANE = (0.0, -30.0, 30.0)  # the hand may come in this far off the tag's long axis, in its plane [deg]


@dataclass(frozen=True)
class Layout:
    """Pelvis frame [m, deg]. edge: middle of the tag's free short edge, z above the table. heading: the way the tag
    points out of its holder (0 = away from the robot, 180 = toward it, -90 = to its right). tilt: > 0 = free edge higher."""
    edge: tuple
    heading: float
    tilt: float = 0.0
    box_xy: tuple = (0.32, -0.02)
    box_yaw: float = 0.0
    overhang: float = CFG.attach.flat.overhang  # how far the free edge sticks out beyond the top of the cup

    @property
    def hand_yaw(self) -> float:
        """Direction of the gripper when it comes in straight."""
        return (self.heading + 360.0) % 360.0 - 180.0

    def tag(self, table_z: float) -> np.ndarray:
        """(4,4) tag frame: x width, y out of the back (down), z along the long side toward the free edge."""
        a, t = math.radians(self.heading), math.radians(self.tilt)
        z = np.array([math.cos(a) * math.cos(t), math.sin(a) * math.cos(t), math.sin(t)])
        y = z * z[2] - UP
        y /= np.linalg.norm(y)
        edge = np.array([self.edge[0], self.edge[1], self.edge[2] + table_z])
        return pose(np.stack([np.cross(y, z), y, z], 1), edge - z * CFG.attach.tag.height / 2)

    @property
    def stand(self) -> float:
        """Height of what the cup stands on [m]: the tag can be raised with a block below the cup."""
        return max(0.0, self.edge[2] - self.overhang * math.sin(math.radians(self.tilt)) - CARD - CFG.attach.cup.height)

    def cup_xy(self) -> np.ndarray:
        """Centre of the cup."""
        a, d = math.radians(self.heading), self.overhang * math.cos(math.radians(self.tilt)) + CFG.attach.cup.r_bottom
        return np.array(self.edge[:2]) - np.array([math.cos(a), math.sin(a)]) * d


# Found with scripts/layout_search.py, 12/19: the most room for placing errors with the holder out of the way of the hand
# that turns the box.
BEST = Layout((0.35, -0.29, 0.0925), -160.0)


def layout_from_measurement(m: dict, number: int | None = None, cam_dy: float = 0.0, dz: float = 0.0, min_gap: float = 0.012,
                            overhang: float | None = None) -> Layout:
    """The layout seen by scripts/yolo_tag/tag_measure.py (its tags.json), or AttachError that says what to change.

    number: which complete tag, 1 = the leftmost; default: the only one (or the one with the most air below its end).
    cam_dy, dz: corrections measured on the robot (docs/yolo_tag.md), added to every y, and to the height of the tag.
    The whole tag is visible, so its middle and long axis place it; its size and slope tell whether it is one tag, flat."""
    g, f = CFG.attach.tag, CFG.attach.flat
    if m.get("box") is None:
        raise AttachError("the box was not found")
    tags = sorted((t for t in m["tags"] if not t["cut"]), key=lambda t: -t["centre"][1])
    if not tags:
        raise AttachError("no complete tag in the picture")
    if number is not None and not 1 <= number <= len(tags):
        raise AttachError(f"there is no tag {number}: {len(tags)} in the picture")
    t = tags[number - 1] if number else max(tags, key=lambda t: t["gap"])
    c, out, n = (np.array(t[k], dtype=float) for k in ("centre", "a_in", "n"))
    values = np.concatenate([c, out, n, [t["length"], t["width"], t["gap"]], m["box"], [m["table_z"]]]).astype(float)
    if not np.isfinite(values).all() or min(np.linalg.norm(out), np.linalg.norm(n)) < 0.5:
        raise AttachError("the measurement is not usable")
    out, n = -out / np.linalg.norm(out), n / np.linalg.norm(n)
    if abs(t["length"] - g.height) > SIZE_TOL or abs(t["width"] - g.width) > SIZE_TOL:
        raise AttachError(f"the tag looks {t['length'] * 100:.1f} x {t['width'] * 100:.1f} cm, not {g.height * 100:.0f} x {g.width * 100:.0f}: "
                          "something covers it, or two tags lie on each other")
    slope = math.degrees(math.acos(min(1.0, abs(n[2]))))
    if slope > MAX_SLOPE:
        raise AttachError(f"the tag is {slope:.0f} deg off level: lay it flat on the cup")
    if t["gap"] < min_gap:
        raise AttachError(f"only {t['gap'] * 100:.1f} cm of air below the tag, 2 cm in from its end: let it stick out {f.overhang * 100:.0f} cm")
    tz, yaw = float(m["table_z"]), (math.degrees(m["box"][2]) + 45.0) % 90.0 - 45.0  # the four sides of the box are alike
    e = c + out * g.height / 2 + [0.0, cam_dy, dz]
    return Layout((float(e[0]), float(e[1]), float(e[2] - tz)), math.degrees(math.atan2(out[1], out[0])), math.degrees(math.asin(np.clip(out[2], -1, 1))),
                  (float(m["box"][0]), float(m["box"][1] + cam_dy)), yaw, f.overhang if overhang is None else overhang)


def placing_hint(lay: Layout) -> str:
    """What to move to get to the recommended layout, '' if it is close."""
    out = []
    for what, have, want in (("the box", lay.box_xy, BEST.box_xy), ("the tag with its cup", lay.edge, BEST.edge)):
        d = [f"{abs(v) * 100:.0f} cm {a if v > 0 else b}" for v, a, b in (
            (want[0] - have[0], "away from the robot", "toward the robot"), (want[1] - have[1], "to its left", "to its right")) if abs(v) >= 0.015]
        if d:
            out.append(f"move {what} " + " and ".join(d))
    turn = (BEST.heading - lay.heading + 180.0) % 360.0 - 180.0
    if abs(turn) > 10:
        out.append(f"turn the tag {abs(turn):.0f} deg {'counterclockwise' if turn > 0 else 'clockwise'}, seen from above")
    if abs(lay.edge[2] - BEST.edge[2]) > 0.015:
        out.append(f"bring the tag to {BEST.edge[2] * 100:.0f} cm above the table (now {lay.edge[2] * 100:.0f})")
    if abs(lay.box_yaw) > 5:
        out.append(f"turn the box {abs(lay.box_yaw):.0f} deg {'clockwise' if lay.box_yaw > 0 else 'counterclockwise'}, seen from above")
    return "; ".join(out)


def holder_mesh(stand: float = 0.0):
    """Vertices and triangles of the cup upside down, on a block `stand` high (closed)."""
    c = CFG.attach.cup
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    n, e = len(a), 0.0005 if stand else 0.0
    rings = ((c.r_top, 0.0), (c.r_top, stand + e), (c.r_bottom, stand + c.height))
    v = [[q * np.cos(x), q * np.sin(x), z] for q, z in rings for x in a]
    f = [t for k in range(0, 2 * n, n) for i in range(n) for j in ((i + 1) % n,) for t in ([k + i, k + j, k + n + j], [k + i, k + n + j, k + n + i])]
    f += [[b, b + i, b + i + 1] for b in (0, 2 * n) for i in range(1, n - 1)]
    return np.array(v), np.array(f)


def turning_room(lay: Layout, kin: G1ArmKinematics, table_z: float, box_xy=None) -> float:
    """turning_clearance() with this holder and its tag on the table [m]. box_xy: where the box is turned (default: lay.box_xy)."""
    v, f = holder_mesh(lay.stand)
    T = lay.tag(0.0)
    w, h = CFG.attach.tag.width / 2, CFG.attach.tag.height / 2
    tag = np.array([[a * w, b * 0.001, c * h] for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1)) for b in (-1, 1)]) @ T[:3, :3].T + T[:3, 3]
    n, xy = len(v), lay.cup_xy()
    quad = np.array([[0, 2, 4], [0, 4, 6], [1, 5, 3], [1, 7, 5], [0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4], [4, 5, 7], [4, 7, 6], [6, 7, 1], [6, 1, 0]])
    mesh = np.vstack([v, tag - [*xy, 0.0]]), np.vstack([f, quad + n])
    return turning_clearance(kin, table_z, {"tag": {"xy": xy}}, lay.box_xy if box_xy is None else box_xy, mesh)


def pad_room(kin: G1ArmKinematics, q14, open_mm: float, tag: np.ndarray, depth: float) -> float:
    """How far the free end of `tag` (its pose, lying still) is from the nearer pad of the open gripper [m], measured
    along the closing axis; < 0: a finger runs into it. Infinite while no part of it is between the fingers."""
    M = kin.palm_poses(q14)[1]
    h = CFG.attach.tag.height / 2
    P = np.array([[w, 0.0, h - d, 1.0] for w in (-PAD[2], 0.0, PAD[2]) for d in np.linspace(0.0, depth, 4)]) @ tag.T
    L = (P[:, :3] - M.translation) @ M.rotation
    L = L[L[:, 0] <= PAD[1]]
    return float(open_mm / 2000 + PAD[0] - CARD / 2 - np.abs(L[:, 1]).max()) if len(L) else np.inf


def plan_layout(lay: Layout, kin: G1ArmKinematics | None = None, table_z: float | None = None, tack: bool | None = None,
                in_plane=IN_PLANE, seeds: int = 6, first: bool = False, **grip) -> Plan:
    """The whole motion for a layout, checked like plan_attach(), or AttachError with the attempt that got farthest.
    Of the possible motions the one with the most room() is returned; first: the first one found.
    grip: open_mm, depth, leave ("up" or "along"), pads, left_press (None: the closed gripper presses) of attach.flat to use instead of the configuration."""
    cfg, f = CFG.attach, {**CFG.raw["attach"]["flat"], **grip}
    if CFG.robot.hand != "dex1" or CFG.robot.hand_side != "right":
        raise AttachError("the motion is made for a Dex1 gripper on the right arm (robot.hand, robot.hand_side)")
    if abs(lay.box_yaw) > 20:
        raise AttachError(f"the box is {lay.box_yaw:.0f} deg off square; straighten it first")
    kin = kin or G1ArmKinematics()
    tz = default_table_z() if table_z is None else float(table_z)
    tack = cfg.tack.enabled if tack is None else tack
    pick, depth, pad_x = f["open_mm"], f["depth"], cfg.grip.pad_x
    bx, by = lay.box_xy
    scene = Scene(kin, cfg, tz, pose(rpy(lay.box_yaw, 0, 0), (bx, by, tz + BOX_HEIGHT / 2)), {"tag": {"xy": lay.cup_xy()}}, holder=holder_mesh(lay.stand))
    top = np.array([bx + cfg.bias[0], by + cfg.bias[1], tz + BOX_HEIGHT])
    T, q0 = lay.tag(tz), ready_q(kin, tz)
    shut = 0.5 + 0.02 * pick  # time for the fingers to close before the hand moves [s]
    point = T[:3, 3] + T[:3, 2] * (cfg.tag.height / 2 - depth)
    best, found = (-1, None), []
    for off in in_plane:
        for seed in itertools.islice(_seeds(q0), seeds):
            pitch = 90.0 + off  # of the hand, from the tag's width axis
            Rk = T[:3, :3] @ rpy(0, pitch, 0)
            p_grip = point - Rk[:, 0] * pad_x
            p_pre = p_grip - Rk[:, 0] * 0.08
            p_out = p_grip + T[:3, 2] * 0.05 if f["leave"] == "along" else p_grip + UP * f["test_lift"]
            tag_T = np.linalg.inv(pose(Rk, p_grip)) @ T
            P = np.array([m.translation for m in kin.palm_poses(q0)])
            R = np.array([m.rotation for m in kin.palm_poses(q0)])
            P[1], R[1] = p_pre, Rk
            q_pre, _ = kin.solve(P, R, seed, iters=300)
            q_pre[:7] = q0[:7]
            if _cannot_reach(kin, P, Rk, q_pre, (p_pre, p_grip, p_out)):
                best = max(best, (0, AttachError("insert: out of reach")), key=lambda x: x[0])
                continue
            a = _Planner(kin, scene, cfg, q0, "tag")
            try:
                a.joint("approach", q_pre, 1.5, pick)
                a.line("insert", {1: (p_grip, Rk)}, 1.0, pick, every=1)
                gap = min(pad_room(kin, q, pick, T, depth) for q in a.segments[-1].q)
                a.segments[-1].clear["pads"] = gap
                if gap < f["pads"]:
                    raise AttachError(f"insert: the tag is too close to a finger ({gap * 1000:.1f} mm, needs {f['pads'] * 1000:.1f})")
                if f["leave"] == "along":
                    a.line("pull", {1: (p_out, Rk)}, 0.8, 0.0, tag_T, settle=0.5)
                    a.line("lift", {1: (p_out + UP * max(0.02, 0.10 - lay.edge[2]), Rk)}, 0.6, 0.0, tag_T)
                else:  # a little first: nothing goes on before the tag is seen to hang in the gripper
                    a.line("test_lift", {1: (p_out, Rk)}, 0.6, 0.0, tag_T, settle=shut, hold=0.4)
                    a.line("lift", {1: (p_grip + UP * 0.06, Rk)}, 0.6, 0.0, tag_T)
            except AttachError as e:
                best = max(best, (len(a.segments), e), key=lambda x: x[0])
                continue
            q, segs, n = a.q.copy(), list(a.segments), len(found)
            # the tag lies square on the box either way; the left hand presses a little farther out if the gripper is close
            # and it need not turn with a box that stands askew, which takes it out of reach
            for turn, press, yd in itertools.product((90.0, 0.0), TACK, (lay.box_yaw, 0.0)):
                far = math.radians(turn)
                a.q, a.segments = q.copy(), list(segs)
                try:
                    place_and_press(a, top, lay.box_yaw, turn - off + lay.box_yaw, tag_T, q0, tack,
                                    (press * math.cos(far), press * math.sin(far)), yd, turn + lay.box_yaw, f["tack"], f["left_press"])
                    found.append(Plan("tag", tz, q0, a.segments, tag_T, scene))
                    break
                except AttachError as e:
                    best = max(best, (len(a.segments), e), key=lambda x: x[0])
            if first and found:
                return found[0]
            if len(found) > n:
                break  # another start posture seldom gives more room than another direction
    if found:
        return max(found, key=room)
    raise best[1]


def room(plan: Plan) -> float:
    """Room left to the joint stops, the body and the table, in units of "plenty"; the smallest of the three."""
    kin = plan.scene.col.kin
    q = np.vstack([s.q for s in plan.segments])
    joint = float(np.minimum(q - kin.q_lo, kin.q_hi - q)[:, 7:].min() / 0.2)  # 0.2 rad to a stop counts as plenty
    body = min(s.clear.get("body", 1) for s in plan.segments) / CFG.attach.limits.body / 2
    table = min(s.clear.get("table", 1) for s in plan.segments) / 0.02
    return float(min(joint, body, table))


def margin(plan: Plan) -> float:
    """room(), from 0 (none) to 1 (plenty)."""
    return float(np.clip(room(plan), 0, 1))


def visible(lay: Layout, table_z: float, up: float = 0.03, pitch: float = 49.0, border: int = 40) -> bool:
    """Box top, holder and tag are inside the whole 16:9 head picture (camera `up` higher and steeper than the model, as in the
    venue photos), and the box does not hide the tag."""
    f, c = 615.0 * 2.25, CFG.attach.cup
    R = rpy(0, pitch, 0) @ np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
    C = np.array([0.0537, 0.0175, 0.4739 + up])

    def px(P):
        q = (np.asarray(P) - C) @ R
        return q[:, :2] / q[:, 2:] * f + (960, 540)

    T, cup = lay.tag(table_z), lay.cup_xy()
    tag = np.array([T[:3, 3] + T[:3, 0] * a * 0.03 + T[:3, 2] * b * 0.045 for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1))])
    x = np.linspace(0, 2 * np.pi, 12)
    ring = [[cup[0] + r * np.cos(k), cup[1] + r * np.sin(k), table_z + z] for r, z in ((c.r_top, 0), (c.r_bottom, lay.stand + c.height)) for k in x]
    cy, sy = math.cos(math.radians(lay.box_yaw)), math.sin(math.radians(lay.box_yaw))
    box = np.array([[lay.box_xy[0] + cy * a - sy * b, lay.box_xy[1] + sy * a + cy * b, table_z + z] for a in (-.0625, .0625) for b in (-.0625, .0625) for z in (0, .125)])
    p = np.vstack([px(tag), px(ring), px(box[1::2])])  # of the box only the top matters here
    if (p < border).any() or (p[:, 0] > 1920 - border).any() or (p[:, 1] > 1080 - border).any():
        return False
    import cv2

    hull = cv2.convexHull(px(box).astype(np.float32))
    return all(cv2.pointPolygonTest(hull, (float(u), float(v)), False) < 0 for u, v in px(tag))


def apart(lay: Layout) -> bool:
    """Holder and tag stand clear of the box and on the table."""
    t, c = CFG.table, CFG.attach.cup
    T, cup, d = lay.tag(0.0), lay.cup_xy(), math.radians(lay.box_yaw)
    M = np.array([[math.cos(d), math.sin(d)], [-math.sin(d), math.cos(d)]])
    gap = lambda p: np.linalg.norm(np.maximum(np.abs(M @ (np.asarray(p) - lay.box_xy)) - 0.0625, 0))  # noqa: E731
    corners = [T[:2, 3] + T[:2, 0] * a * 0.03 + T[:2, 2] * b * 0.045 for a in (-1, 0, 1) for b in (-1, 0, 1)]
    on = t.front_x + 0.05 < cup[0] < t.front_x + t.size[0] - 0.05 and abs(cup[1]) < t.size[1] / 2 - 0.05
    return on and gap(cup) > c.r_top + 0.01 and min(map(gap, corners)) > 0.01


__all__ = ["BEST", "CARD", "Layout", "apart", "holder_mesh", "layout_from_measurement", "margin", "pad_room", "placing_hint", "plan_layout", "room", "turning_room", "visible"]
