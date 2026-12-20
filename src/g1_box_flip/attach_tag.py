"""Plan the tag-attach motion (docs/attach_tag.md): take a shipping tag that leans in its paper cup with
the Dex1 gripper (right arm), lay it on the centre of the box top, hold it with the left rubber hand while the
gripper lets go, then press its hook-and-loop dot with the closed fingertips.

Numpy + pinocchio + coal only (no torch, no Isaac). Nothing here moves the robot: plan_attach() returns the
whole motion, checked for reach and collisions, or raises AttachError.

Frames: pelvis frame, x forward, y left, z up. Hand targets are palm frames (hands.py): x along the hand; the
gripper's fingers open along +-y. Tag frame: x along its 6 cm width, y out of its back, z up its 9 cm height. The
tags stand loose in the cup, so where one is comes from the head camera (perception/tag_pose.py): plan_attach takes
its pose, and the hand takes hold of the upper corner nearest the robot, in the plane of the tag. At roll -90 the
hand's +y, and so the tag's back, points down.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pinocchio as pin

from g1_box_flip.collision import BodyCollision, _mesh
from g1_box_flip.kinematics import NOMINAL_ARM_Q, G1ArmKinematics
from g1_box_flip.sim_config import CFG

FPS = 30
READY = (0.12, 0.24, 0.15)  # the routine's ready pose (robot/routine.py, which needs torch): x, +-y, above the table
CHECK_EVERY = 3  # collision check on every n-th step (0.1 s) and on the last of each segment
BOX_HEIGHT = 0.125
TAG_THICK = 0.004  # card + dot
PINCH_YAW, PINCH_PITCH, PINCH_TIP = 45.0, 20.0, (0.145, 0.036, 0.0)  # the fingertip pinch that turns the box
UP = np.array([0.0, 0.0, 1.0])


class AttachError(RuntimeError):
    """The motion is not possible as asked; nothing was moved."""


@dataclass
class Segment:
    name: str
    q: np.ndarray  # (N, 14) arm targets at FPS
    open_mm: float  # gripper opening during the segment
    settle: float = 0.0  # wait at the start, after the gripper command [s]
    hold: float = 0.0  # wait at the end [s]
    pos_err: float = 0.0  # worst tracking error [m]
    rot_err: float = 0.0  # [deg]
    clear: dict = field(default_factory=dict)  # smallest distance [m] by kind

    @property
    def seconds(self) -> float:
        return len(self.q) / FPS + self.settle + self.hold


@dataclass
class Plan:
    part_no: str
    table_z: float
    q_ready: np.ndarray
    segments: list[Segment]
    tag_in_hand: np.ndarray  # (4,4) tag frame (x width, y back, z up when upright) in the right palm frame
    scene: "Scene" = field(repr=False, default=None)

    def __getitem__(self, name: str) -> Segment:
        return next(s for s in self.segments if s.name == name)

    def goto(self, name: str, open_mm: float = 0.0) -> Segment:
        """Checked move from the ready pose to where segment `name` starts (to run a part of the motion)."""
        i = [s.name for s in self.segments].index(name)
        p = _Planner(self.scene.col.kin, self.scene, CFG.attach, self.q_ready, self.part_no)
        p.joint(f"to_{name}", self.segments[i - 1].q[-1], 2.0, open_mm)
        return p.segments[0]

    @property
    def seconds(self) -> float:
        return sum(s.seconds for s in self.segments)

    def report(self) -> str:
        rows = [f"tag {self.part_no}, table {self.table_z * 100:+.1f} cm vs pelvis, {self.seconds:.1f} s at full speed",
                "segment      time  grip  error          smallest distance [cm]"]
        for s in self.segments:
            c = " ".join(f"{k} {v * 100:.1f}" for k, v in s.clear.items())
            rows.append(f"{s.name:<11}{s.seconds:5.1f}s {s.open_mm:3.0f}mm {s.pos_err * 1000:4.1f}mm {s.rot_err:3.1f}deg  {c}")
        return "\n".join(rows)


def rpy(yaw: float, pitch: float, roll: float) -> np.ndarray:
    return pin.rpy.rpyToMatrix(*np.radians([roll, pitch, yaw]))


def pose(R=None, p=(0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = p
    return T


def default_table_z() -> float:
    return float(CFG.table.top_height - CFG.robot.pelvis_height)


def ready_q(kin: G1ArmKinematics, table_z: float) -> np.ndarray:
    P = np.array([[READY[0], READY[1], table_z + READY[2]], [READY[0], -READY[1], table_z + READY[2]]])
    return kin.solve(P, np.array([np.eye(3)] * 2), NOMINAL_ARM_Q, iters=300)[0]


def leaning_tag(cup: dict, side: int, table_z: float) -> np.ndarray:
    """(4,4) pose of a tag that stands loose in `cup` {xy, heading} and leans on its rim.
    side: -1 = the top leans to the right (away from the box at heading 0), +1 = to the left."""
    c, g = CFG.attach.cup, CFG.attach.tag
    half = g.width / 2
    r_in = c.r_top - c.lip  # the wall inside the rolled rim
    slope = (r_in - c.r_bottom) / c.height
    low = max(0.0, (half - c.r_bottom) / slope)  # the lower corners wedge where the cup is as wide as the tag
    tilt = math.atan2(math.sqrt(r_in ** 2 - half ** 2), c.height - low)
    R = rpy(cup["heading"], 0, 0) @ pin.rpy.rpyToMatrix(-side * tilt, 0, 0)
    return pose(R, np.array([*cup["xy"], table_z + low]) + R[:, 2] * g.height / 2)


def grip_pose(tag: np.ndarray, pitch: float, follow: float):
    """How the hand takes hold of the top edge of `tag`: (rotation, position, tag pose once the fingers have closed).

    The hand follows only a part of the tag's lean (follow, 0..1): the tag is loose, so the closing fingers turn it
    parallel to themselves, and the arm reaches much farther with less roll. The hand stands `inward` off the side
    the tag leans to, so that the outer finger stays clear of the rim."""
    g = CFG.attach.grip
    lean = math.asin(np.clip(tag[2, 1], -1, 1))  # about the width axis; > 0: the top is on the tag's -y side
    point = np.array([g.along, 0.0, CFG.attach.tag.height / 2 - g.depth])
    R = tag[:3, :3] @ pin.rpy.rpyToMatrix(-(1 - follow) * lean, 0, 0)
    held = tag[:3, 3] + tag[:3, :3] @ point + tag[:3, 1] * math.copysign(g.inward, lean)
    Rk = R @ rpy(0, pitch, 0)
    return Rk, held - Rk[:, 0] * g.pad_x, pose(R, held - R @ point)


def _hull(coal, v):
    from scipy.spatial import ConvexHull

    v = np.asarray(v, np.float64)
    return _mesh(coal, v, ConvexHull(v).simplices)


def _block(coal, half):
    return _hull(coal, [[a * half[0], b * half[1], c * half[2]] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])


class Scene:
    """Distances of both arms, and of the tag in the gripper, to the robot, the table, the box and the cups."""

    def __init__(self, kin: G1ArmKinematics, cfg, table_z: float, box_T: np.ndarray, cups: dict, stays=(), holder=None):
        """holder: (vertices, triangles) that stand at `cups` instead of the open paper cups (tag_layout.py)."""
        t = CFG.table
        self._spheres = {}
        self.col = BodyCollision(kin, "right", (table_z, t.front_x, t.size[0], t.size[1], t.size[2]))
        coal = self.col.coal
        c, g = cfg.cup, cfg.tag
        self.box, self.box_T = _block(coal, (0.0625, 0.0625, BOX_HEIGHT / 2)), box_T
        a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        # an open cup, not a solid: a finger may go in between a leaning tag and the round wall
        n = len(a)
        ring = [[r * np.cos(x), r * np.sin(x), z] for r, z in ((c.r_bottom, 0.0), (c.r_top - c.lip, c.height), (c.r_top, c.height))
                for x in a]
        wall = [[k + t for t in tri] for k in (0, n) for i in range(n) for j in ((i + 1) % n,) for tri in ([i, j, n + j], [i, n + j, n + i])]
        self.cup = _mesh(coal, np.array(ring), np.array(wall + [[0, i, i + 1] for i in range(1, n - 1)]))
        # the space above a neighbour's rim that its tags can reach, whichever way they lean
        r, z1 = c.r_top + 0.01, c.height + g.sticks_out
        self.above = _hull(coal, [[r * np.cos(x), r * np.sin(x), z] for z in (c.height, z1) for x in a])
        if holder is not None:
            self.cup = self.above = _mesh(coal, *holder)
        self.tag = _block(coal, (g.width / 2, TAG_THICK / 2, g.height / 2))
        self.cups = {k: (pose(None, (*c["xy"], table_z)),
                         ) for k, c in cups.items()}
        self.stays = list(stays)  # poses of the other tags in the cup being worked on

    def _sphere(self, shape):
        """(centre, radius) around a mesh: cheap lower bound that skips most exact distances."""
        if id(shape) not in self._spheres:
            shape.computeLocalAABB()
            self._spheres[id(shape)] = (np.array(shape.aabb_center), float(shape.aabb_radius))
        return self._spheres[id(shape)]

    def distances(self, q14, open_mm: float, target: str | None, tag_T=None, touch: tuple = (), best=None) -> dict:
        """Smallest distance [m] by kind. target: the cup being worked on (its own tag is not an obstacle).
        touch: name prefixes of the parts meant to touch the box (and each other, for the tag) now.
        best: minima so far; only smaller values are computed exactly."""
        col, d = self.col, dict(best or {})

        def put(kind, sa, Ta, sb, Tb):
            (ca, ra), (cb, rb) = self._sphere(sa), self._sphere(sb)
            gap = np.linalg.norm(Ta[:3, :3] @ ca + Ta[:3, 3] - Tb[:3, :3] @ cb - Tb[:3, 3]) - ra - rb
            if gap < d.get(kind, np.inf):
                d[kind] = min(d.get(kind, np.inf), col._dist(sa, Ta, sb, Tb))

        P = col.poses(q14)
        shift = np.array([0.0, open_mm / 2000.0, 0.0])  # each finger moves half the opening; link 1 toward -y
        wrist = P["right_wrist_yaw_link"][:3, :3]
        items = []
        for b, T in P.items():
            if b.startswith("right_hand_Link"):
                T = T.copy()
                T[:3, 3] += wrist @ (shift if "Link2" in b else -shift)
            items.append((b, col.shapes[b], T))
        if tag_T is not None:
            palm = pose(wrist, col.kin.palm_poses(q14)[1].translation)
            items.append(("tag", self.tag, palm @ tag_T))
        left = [i for i in items if i[0].startswith("left")]
        for b, s, T in items:
            for o, To in col.static.items():
                put("body", s, T, col.shapes[o], To)
            put("table", s, T, col.table, col.T_table)
            if not b.startswith(touch):
                put("box", s, T, self.box, self.box_T)
            for k, (Tc,) in self.cups.items():
                if b == "tag" and k == target:
                    continue  # it slides out of its own cup
                put("rim" if k == target and b.startswith("right_hand_Link") else "cup", s, T, self.cup, Tc)
                if k != target:
                    put("cup", s, T, self.above, Tc)
            if b.startswith("right_hand"):
                for To in self.stays:
                    put("other_tag", s, T, self.tag, To)
            if not b.startswith("left"):
                for n, sl, Tl in left:
                    if not (b == "tag" and n.startswith(touch)):
                        put("arms", s, T, sl, Tl)
        return d


class _Planner:
    def __init__(self, kin, scene, cfg, q0, target):
        self.kin, self.scene, self.lim, self.target = kin, scene, cfg.limits, target
        self.q = np.asarray(q0, np.float64).copy()
        self.segments: list[Segment] = []
        self.max_dq = float(CFG.robot.max_joint_speed) / FPS

    def _finish(self, seg: Segment, tag_T, touch, every: int = CHECK_EVERY):
        for j in range(len(seg.q)):
            if j % every and j != len(seg.q) - 1:
                continue
            seg.clear = self.scene.distances(seg.q[j], seg.open_mm, self.target, tag_T, touch, seg.clear)
        if seg.pos_err > self.lim.pos or seg.rot_err > self.lim.rot:
            raise AttachError(f"{seg.name}: out of reach (off by {seg.pos_err * 1000:.0f} mm, {seg.rot_err:.0f} deg)")
        for k, v in seg.clear.items():
            need = getattr(self.lim, k, self.lim.obstacle)
            if v < need:
                raise AttachError(f"{seg.name}: too close to the {k} ({v * 100:.1f} cm, needs {need * 100:.1f})")
        self.q = seg.q[-1].copy()
        self.segments.append(seg)

    def joint(self, name, q1, seconds, open_mm, tag_T=None, touch=(), **kw):
        q0 = self.q
        peak = np.abs(q1 - q0).max() * np.pi / 2  # of the cosine profile
        n = max(2, int(math.ceil(max(seconds * FPS, peak / (0.8 * self.max_dq)))))
        s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)
        self._finish(Segment(name, q0 + s[:, None] * (q1 - q0), open_mm, **kw), tag_T, touch)

    def back(self, name, path, open_mm):
        """The left arm goes back along a path it came on; the right arm stays."""
        q = np.repeat(self.q[None], len(path), 0)
        fade = 0.5 + 0.5 * np.cos(np.pi * np.arange(1, len(path) + 1) / len(path))  # the arm may stand a little off the path
        q[:, :7] = path[::-1, :7] + fade[:, None] * (self.q[:7] - path[-1, :7])
        self._finish(Segment(name, q, open_mm), None, ())

    def line(self, name, goal: dict, seconds, open_mm, tag_T=None, touch=(), every: int = CHECK_EVERY, **kw):
        """goal: {arm (0 left, 1 right): (position, rotation)}; the other arm keeps its joints."""
        M = self.kin.palm_poses(self.q)
        n = max(2, int(round(seconds * FPS)))
        q, out, ep, er = self.q.copy(), [], 0.0, 0.0
        for j in range(1, n + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * j / n)
            P, R = np.array([m.translation for m in M]), np.array([m.rotation for m in M])
            for a, (p1, R1) in goal.items():
                P[a] = M[a].translation + s * (p1 - M[a].translation)
                R[a] = M[a].rotation @ pin.exp3(s * pin.log3(M[a].rotation.T @ R1))
            new, _ = self.kin.solve(P, R, q, iters=30, max_dq=self.max_dq)
            for a in (0, 1):
                if a not in goal:
                    new[7 * a:7 * a + 7] = self.q[7 * a:7 * a + 7]
            q = new
            N = self.kin.palm_poses(q)
            for a in goal:
                ep = max(ep, float(np.linalg.norm(N[a].translation - P[a])))
                er = max(er, float(np.degrees(np.linalg.norm(pin.log3(R[a] @ N[a].rotation.T)))))
            out.append(q.copy())
        self._finish(Segment(name, np.array(out), open_mm, pos_err=ep, rot_err=er, **kw), tag_T, touch, every)


def _cannot_reach(kin, P, R1, q, points) -> bool:
    R = np.array([m.rotation for m in kin.palm_poses(q)])
    R[1] = R1
    for p in points:
        P[1] = p
        q, _ = kin.solve(P, R, q, iters=200)
        M = kin.palm_poses(q)[1]
        if np.linalg.norm(M.translation - p) > 0.004 or np.linalg.norm(pin.log3(R1 @ M.rotation.T)) > math.radians(3):
            return True
    return False


def _seeds(q0):
    """Start postures for the first reach: the solver stays on the branch it starts from."""
    yield np.asarray(q0, np.float64).copy()
    for roll, yaw, wrist in ((-0.25, 0.0, 0.0), (-0.8, 0.4, 0.0), (-0.3, 0.0, 1.2), (-0.5, 0.6, 0.6), (-0.15, -0.4, 0.3)):
        q = NOMINAL_ARM_Q.copy()
        q[:7] = q0[:7]
        q[8], q[9], q[11] = roll, yaw, wrist
        yield q


def place_and_press(a: _Planner, top: np.ndarray, yd: float, yaw: float, tag_T: np.ndarray, q_ready: np.ndarray, tack: bool,
                    tack_offset=None, tack_yd: float | None = None, along: float | None = None,
                    tack_hand: dict | None = None, left_press: dict | None = None):
    """From the tag in the closed gripper to the ready pose: lay it on `top` with the hand at `yaw`, hold it with the
    left hand, let go, press. yd: yaw of the box [deg]; tag_T: the tag in the palm frame; tack_offset: where the left
    hand presses, from the box centre (default: attach.tack.offset); tack_yd: how far the left hand turns with the box
    (default: yd). along: direction of the tag's length on the box [deg]; the tag is then tipped forward about its own
    width, so that its whole far edge lands first and not a corner (default: about the hand).
    tack_hand: yaw, pitch, roll, tip, depth of the left hand to use instead of attach.tack.
    left_press: {depth, hold, hop}: the left hand, which is there already, also presses the middle: up by hop, over, down.
    The closed gripper is then not needed for it and both arms go home together. Only with tack."""
    cfg = CFG.attach
    pl, pr, tk, rel = cfg.place, cfg.press, SimpleNamespace(**{**vars(cfg.tack), **(tack_hand or {})}), cfg.open_mm.release
    if along is None:
        Rp = rpy(yaw, pl.pitch, pl.roll)
    else:
        Rp = rpy(along, pl.pitch, 0) @ rpy(yaw - along, 0, pl.roll)
    p_place = top + UP * pl.height - Rp @ tag_T[:3, 3]
    p_back = p_place - Rp[:, 0] * 0.07
    Rs = rpy(yaw, pr.pitch, pl.roll)
    p_press = top - UP * pr.depth - Rs[:, 0] * pr.tip_x
    RL = rpy(tk.yaw + (yd if tack_yd is None else tack_yd), tk.pitch, tk.roll)
    p_tack = top + rpy(yd, 0, 0) @ np.array([*(tack_offset or tk.offset), 0.0]) + UP * (TAG_THICK - tk.depth) - RL @ np.array(tk.tip)
    a.line("carry", {1: (p_place + UP * 0.07, Rp)}, 2.0, 0.0, tag_T)
    a.line("lower", {1: (p_place, Rp)}, 1.0, 0.0, tag_T, touch=("tag",))
    if tack:
        a.line("tack_over", {0: (p_tack + UP * 0.06, RL)}, 1.5, 0.0, tag_T, touch=("tag",))
        over = a.segments[-1].q
        a.line("tack", {0: (p_tack, RL)}, 0.7, 0.0, tag_T, touch=("tag", "left_rubber_hand"), hold=0.2)
    held = ("left_rubber_hand",) if tack else ()
    a.line("retreat", {1: (p_back, Rp)}, 0.8, rel, touch=held, settle=0.3)
    if tack and left_press:
        lp = SimpleNamespace(**left_press)
        p_mid = top + UP * (TAG_THICK - lp.depth) - RL @ np.array(tk.tip)
        # straight up first: moving over while it still presses would drag the tag along
        a.line("raise", {0: (p_tack + UP * lp.hop, RL), 1: (p_back + UP * 0.05, Rp)}, 0.5, rel, touch=held)
        a.line("press_over", {0: (p_mid + UP * lp.hop, RL)}, 0.4, 0.0, touch=held)
        a.line("press", {0: (p_mid, RL)}, 0.4, 0.0, touch=held, hold=lp.hold)
        a.line("up", {0: (p_mid + UP * 0.06, RL)}, 0.5, 0.0, touch=held)
        a.joint("home", q_ready, 1.5, 0.0)
        return
    a.line("raise", {1: (p_back + UP * 0.05, Rp)}, 0.5, rel, touch=held)
    if tack:
        a.line("tack_up", {0: (p_tack + UP * 0.06, RL)}, 0.5, 0.0, touch=held)
        a.back("left_home", over, 0.0)
    a.line("press_over", {1: (p_press + UP * 0.05, Rs)}, 1.2, 0.0)
    a.line("press", {1: (p_press, Rs)}, 0.8, 0.0, touch=("right_hand",), hold=pr.hold)
    a.line("up", {1: (p_press + UP * 0.06, Rs)}, 0.6, 0.0, touch=("right_hand",))
    a.joint("home", q_ready, 1.5, 0.0)


def plan_attach(part_no: str, kin: G1ArmKinematics | None = None, table_z: float | None = None, box_xy=None,
                box_yaw: float = 0.0, q_start=None, tack: bool | None = None, cups: dict | None = None,
                tag_pose: np.ndarray | None = None, others=()) -> Plan:
    """tag_pose: (4,4) pose of the tag to take, from the head camera (default: one leaning to the right in its cup).
    others: poses of the tags that stay in that cup. box_yaw [rad]: how far the box is off square.
    tack: use the left hand (default: the config)."""
    cfg = CFG.attach
    if CFG.robot.hand != "dex1" or CFG.robot.hand_side != "right":
        raise AttachError("the motion is made for a Dex1 gripper on the right arm (robot.hand, robot.hand_side)")
    cups = cups or CFG.raw["attach"]["cups"]
    if part_no not in cups:
        raise AttachError(f"no cup for tag {part_no!r}; known: {', '.join(cups)}")
    if abs(box_yaw) > math.radians(20):
        raise AttachError(f"the box is {math.degrees(box_yaw):.0f} deg off square; straighten it first")
    kin = kin or G1ArmKinematics()
    tz = default_table_z() if table_z is None else float(table_z)
    tack = cfg.tack.enabled if tack is None else tack
    bx, by = cfg.box_xy if box_xy is None else box_xy
    yd = math.degrees(box_yaw)
    box_T = pose(rpy(yd, 0, 0), (bx, by, tz + BOX_HEIGHT / 2))
    top = np.array([bx + cfg.bias[0], by + cfg.bias[1], tz + BOX_HEIGHT])
    scene = Scene(kin, cfg, tz, box_T, cups, others)
    q_ready = ready_q(kin, tz)
    q0 = q_ready if q_start is None else np.asarray(q_start, np.float64)

    cup, g = cups[part_no], cfg.grip
    Tt = leaning_tag(cup, -1, tz) if tag_pose is None else np.asarray(tag_pose, np.float64)
    pick = cfg.open_mm.pick

    best = (-1, None)  # the attempt that got farthest explains the refusal
    for (pitch, follow), seed in itertools.product(g.ways, list(_seeds(q0))):
        Rk, p_grip, T_closed = grip_pose(Tt, pitch, follow)
        p_pre = p_grip - Rk[:, 0] * 0.08
        p_out = p_grip + T_closed[:3, 2] * 0.09  # pulled out along the tag: less drag on the cup and the other tag
        tag_T = np.linalg.inv(pose(Rk, p_grip)) @ T_closed
        P = np.array([m.translation for m in kin.palm_poses(q0)])
        R = np.array([m.rotation for m in kin.palm_poses(q0)])
        P[1], R[1] = p_pre, Rk
        q_pre, _ = kin.solve(P, R, seed, iters=300)
        q_pre[:7] = q0[:7]
        if _cannot_reach(kin, P, Rk, q_pre, (p_pre, p_grip, p_out)):  # cheap test before the full plan
            best = max(best, (0, AttachError("insert: out of reach")), key=lambda x: x[0])
            continue
        a = _Planner(kin, scene, cfg, q0, part_no)
        try:
            a.joint("approach", q_pre, 1.5, pick)
            a.line("insert", {1: (p_grip, Rk)}, 1.0, pick)
            a.line("lift", {1: (p_out, Rk)}, 1.0, 0.0, tag_T, settle=0.5)
            place_and_press(a, top, yd, 90.0 - pitch + yd, tag_T, q_ready, tack)  # this yaw puts the tag square on the box
            return Plan(part_no, tz, q_ready, a.segments, tag_T, scene)
        except AttachError as e:
            if len(a.segments) > best[0]:
                best = (len(a.segments), e)
    raise best[1]


def turning_clearance(kin: G1ArmKinematics | None = None, table_z: float | None = None, cups: dict | None = None,
                      box_xy=None, holder=None) -> float:
    """Smallest distance [m] between the right arm and the cups (with their tags) while the fingertip pinch
    turns the box +-45 deg at box_xy (default: attach.box_xy). A negative value: the cups stand in the way of the label check."""
    cfg = CFG.attach
    kin = kin or G1ArmKinematics()
    tz = default_table_z() if table_z is None else float(table_z)
    c = np.array([*(cfg.box_xy if box_xy is None else box_xy), tz + BOX_HEIGHT / 2])
    scene = Scene(kin, cfg, tz, pose(None, c), cups or CFG.raw["attach"]["cups"], holder=holder)
    R, q, best = rpy(PINCH_YAW, PINCH_PITCH, 0), ready_q(kin, tz), np.inf
    for gap in (0.0, 0.03):
        for th in np.radians(np.arange(-45, 46, 9)):
            tip = c + np.array([math.sin(th), -math.cos(th), 0.0]) * (0.0625 + gap)
            P = np.array([[READY[0], READY[1], tz + READY[2]], tip - R @ np.array(PINCH_TIP)])
            q, _ = kin.solve(P, np.array([np.eye(3), R]), q, iters=200)
            best = min(best, scene.distances(q, 0.0, None)["cup"])
    return best


__all__ = ["AttachError", "Plan", "Segment", "default_table_z", "grip_pose", "leaning_tag", "plan_attach", "ready_q", "turning_clearance"]
