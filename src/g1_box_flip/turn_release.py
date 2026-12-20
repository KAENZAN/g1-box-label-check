"""Plan the hand-over of the box (docs/turn_release.md): both hands pinch it at the left and right face, lift it off
the table, the waist turns 90 deg to the left or right, and the hands let go above a larger box standing there.

Numpy + pinocchio + coal only. Nothing here moves the robot: plan_turn_release() returns the whole motion, checked for
reach and collisions, or raises AttachError.

Frames: pelvis frame, x forward, y left, z up. The waist yaw axis is the pelvis z axis, so arms, torso, head and the
held box turn together about it; hand targets and the arm IK are in the torso frame (= pelvis frame at waist 0).
A trajectory row is 14 arm joints + the waist yaw [rad]; left = positive.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pinocchio as pin

from g1_box_flip.attach_tag import BOX_HEIGHT, CHECK_EVERY, FPS, UP, AttachError, Scene, Segment, _block, default_table_z, pose, ready_q, rpy
from g1_box_flip.hands import hand_pair
from g1_box_flip.kinematics import G1ArmKinematics
from g1_box_flip.sim_config import CFG

HALF = 0.0625  # half the box's width
SIDES = {"left": 1.0, "right": -1.0}
TURNS_WITH_WAIST = ("torso_link", "head_link", "logo_link")


@dataclass
class Move(Segment):
    """q: (N, 15). holding: the box is (or may be) in the hands at some time in this segment."""
    holding: bool = False


@dataclass
class TurnPlan:
    side: str
    angle: float  # [rad], signed
    table_z: float
    q_ready: np.ndarray  # (15,)
    segments: list[Move]
    landing: np.ndarray  # box centre where it is let go, pelvis frame
    scene: "Surroundings" = field(repr=False, default=None)

    def __getitem__(self, name: str) -> Move:
        return next(s for s in self.segments if s.name == name)

    @property
    def seconds(self) -> float:
        return sum(s.seconds for s in self.segments)

    def report(self) -> str:
        x, y, z = self.landing
        rows = [f"{self.side}, waist {math.degrees(self.angle):+.0f} deg, table {self.table_z * 100:+.1f} cm vs pelvis, "
                f"{self.seconds:.1f} s at full speed; let go with the box centre at ({x:.2f}, {y:+.2f}), bottom "
                f"{(z - BOX_HEIGHT / 2 - self.table_z) * 100:.0f} cm above the table's height",
                "segment      time  waist  error          smallest distance [cm]"]
        for s in self.segments:
            c = " ".join(f"{k} {v * 100:.1f}" for k, v in s.clear.items())
            rows.append(f"{s.name:<11}{s.seconds:5.1f}s {math.degrees(s.q[-1, 14]):+4.0f}  {s.pos_err * 1000:4.1f}mm {s.rot_err:3.1f}deg  {c}")
        return "\n".join(rows)


class Surroundings(Scene):
    """Distances of the arms and the held box to the body, the legs, the table, the cups and the larger box."""

    def __init__(self, kin, cfg, table_z, box_T, cups, receiver_T):
        super().__init__(kin, CFG.attach, table_z, box_T, cups)
        self.receiver_T = receiver_T
        self.receiver = _block(self.col.coal, (*(v / 2 for v in cfg.receiver.size), cfg.receiver.height / 2))

    def distances(self, q15, load_T=None, box_T=None, best=None) -> dict:
        """load_T: the held box in the torso frame. box_T: the box standing free (pelvis frame), to be kept clear of."""
        col, d = self.col, dict(best or {})

        def put(kind, sa, Ta, sb, Tb):
            (ca, ra), (cb, rb) = self._sphere(sa), self._sphere(sb)
            gap = np.linalg.norm(Ta[:3, :3] @ ca + Ta[:3, 3] - Tb[:3, :3] @ cb - Tb[:3, 3]) - ra - rb
            if gap < d.get(kind, np.inf):
                d[kind] = min(d.get(kind, np.inf), col._dist(sa, Ta, sb, Tb))

        W = pose(rpy(math.degrees(q15[14]), 0, 0))
        items = [(b, col.shapes[b], W @ T) for b, T in col.poses(q15[:14]).items()]
        left = [i for i in items if i[0].startswith("left")]
        for b, s, T in items:
            if box_T is not None:
                put("box", s, T, self.box, box_T)
            if b.startswith("right"):
                for _, sl, Tl in left:
                    put("arms", s, T, sl, Tl)
        if load_T is not None:
            items.append(("load", self.box, W @ load_T))
        for b, s, T in items:
            for o, To in col.static.items():
                torso = o in TURNS_WITH_WAIST
                put("body" if torso else "legs", s, T, col.shapes[o], W @ To if torso else To)
            if b != "load" or abs(q15[14]) > 1e-6:  # at waist 0 the box comes off the table
                put("table", s, T, col.table, col.T_table)
            for (Tc,) in self.cups.values():
                put("cups", s, T, self.cup, Tc)
                put("cups", s, T, self.above, Tc)
            if self.receiver_T is not None:
                put("receiver", s, T, self.receiver, self.receiver_T)
        return d


FOLLOW = None  # deg: set by plan_turned() to try pinch lines other than the nearest to the box's faces


def pinch(c, yaw_deg: float, gap: float):
    """Palm targets ((2,3), (2,3,3)) with the fingertips `gap` off the left / right face (< 0: pressed in) at the
    point c between them, the box turned by yaw_deg. The hands point 45 deg inward so that the arms stay clear of the
    body, and do not turn with the box (as in the turn of the label check): following it, one arm could not reach a
    box that is 10 deg off square."""
    # The pinch line follows the box up to release.follow deg (farther, one arm does not reach); beyond that the
    # fingertips meet the faces askew by the rest, at most 20 deg for a box on its diagonal: friction holds that.
    follow = 0.0 if yaw_deg == 0 else float(np.clip(yaw_deg, -CFG.release.follow, CFG.release.follow)) if FOLLOW is None else FOLLOW
    half = HALF / math.cos(math.radians(yaw_deg - follow))
    P, R, B = [], [], rpy(follow, 0, 0)
    for g, s in zip(hand_pair(), (1.0, -1.0)):
        Rm = rpy(-s * math.degrees(g.pinch_toe), math.degrees(g.pinch_pitch), 0)
        P.append(c + B @ np.array([0.0, s * (half + gap), 0.0]) - Rm @ np.array([g.pinch_tip[0], -s * g.pinch_tip[1], 0.0]))
        R.append(Rm)
    return np.array(P), np.array(R)


class _Planner:
    def __init__(self, kin, scene, cfg, q0):
        self.kin, self.scene, self.lim, self.q = kin, scene, cfg.limits, np.asarray(q0, np.float64).copy()
        self.max_dq = float(CFG.robot.max_joint_speed) / FPS
        self.segments: list[Move] = []

    def _finish(self, seg: Move, loads, box_T):
        if seg.pos_err > self.lim.pos or seg.rot_err > self.lim.rot:
            raise AttachError(f"{seg.name}: out of reach (off by {seg.pos_err * 1000:.0f} mm, {seg.rot_err:.0f} deg)")
        for j in range(len(seg.q)):
            if j % CHECK_EVERY == 0 or j == len(seg.q) - 1:
                seg.clear = self.scene.distances(seg.q[j], None if loads is None else loads[j], box_T, seg.clear)
        for k, v in seg.clear.items():
            need = getattr(self.lim, k)
            if v < need:
                raise AttachError(f"{seg.name}: too close to the {k} ({v * 100:.1f} cm, needs {need * 100:.1f})")
        self.q = seg.q[-1].copy()
        self.segments.append(seg)

    def joint(self, name, q1, seconds, load_T=None, **kw):
        n = max(2, int(math.ceil(max(seconds * FPS, np.abs(q1 - self.q)[:14].max() * np.pi / 2 / (0.8 * self.max_dq)))))
        s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)
        self._finish(Move(name, self.q + s[:, None] * (q1 - self.q), 0.0, **kw), None if load_T is None else [load_T] * n, None)

    def turn(self, name, angle, seconds, load_T=None, **kw):
        self.joint(name, np.r_[self.q[:14], angle], seconds, load_T, **kw)

    def line(self, name, goal, seconds, load=None, box_T=None, **kw):
        """Both hands straight to goal = (P, R). load: (pose at the start, pose at the end) of the held box."""
        M = self.kin.palm_poses(self.q[:14])
        for slower in (1.0, 1.5, 2.25):  # an arm that runs into its speed limit gets more time
            n = max(2, int(round(seconds * slower * FPS)))
            q, out, loads, ep, er = self.q.copy(), [], [], 0.0, 0.0
            for j in range(1, n + 1):
                s = 0.5 - 0.5 * np.cos(np.pi * j / n)
                P = np.array([m.translation + s * (p - m.translation) for m, p in zip(M, goal[0])])
                R = np.array([m.rotation @ pin.exp3(s * pin.log3(m.rotation.T @ r)) for m, r in zip(M, goal[1])])
                q[:14], _ = self.kin.solve(P, R, q[:14], iters=30, max_dq=self.max_dq)
                N = self.kin.palm_poses(q[:14])
                ep = max(ep, max(float(np.linalg.norm(m.translation - p)) for m, p in zip(N, P)))
                er = max(er, max(float(np.degrees(np.linalg.norm(pin.log3(r @ m.rotation.T)))) for m, r in zip(N, R)))
                out.append(q.copy())
                if load is not None:
                    T = load[0].copy()
                    T[:3, 3] += s * (load[1][:3, 3] - load[0][:3, 3])
                    T[:3, :3] = load[0][:3, :3] @ pin.exp3(s * pin.log3(load[0][:3, :3].T @ load[1][:3, :3]))
                    loads.append(T)
            if ep <= self.lim.pos and er <= self.lim.rot:
                break
        self._finish(Move(name, np.array(out), 0.0, pos_err=ep, rot_err=er, **kw), loads or None, box_T)


def plan_turn_release(side: str, kin: G1ArmKinematics | None = None, table_z: float | None = None, box_xy=None,
                      box_yaw: float = 0.0, cups: dict | None = None, angle_deg: float | None = None) -> TurnPlan:
    """side: 'left' or 'right'. box_yaw [rad]: how far the box is off square. cups: the paper cups to keep clear of
    (default: on their marks; {} = none on the table). angle_deg: smaller turns, for trials without a box."""
    cfg = CFG.release
    if side not in SIDES:
        raise AttachError(f"side must be left or right, not {side!r}")
    if CFG.robot.hand != "dex1" or CFG.robot.hand_side != "right" or getattr(CFG.robot, "other_hand", "") != "rubber":
        raise AttachError("the motion is made for a Dex1 gripper on the right arm and the rubber hand on the left")
    xy = np.asarray(cfg.box_xy if box_xy is None else box_xy, np.float64)
    if not (np.isfinite(xy).all() and math.isfinite(box_yaw)):
        raise AttachError("the box pose is not a number")
    yd = math.degrees(box_yaw)
    if abs(yd) > cfg.max_off_square:
        raise AttachError(f"the box is {yd:.0f} deg off square; straighten it first")
    angle = cfg.angle if angle_deg is None else float(angle_deg)
    if not 0 < angle <= 90:
        raise AttachError("the turn must be between 0 and 90 deg")
    a = SIDES[side] * math.radians(angle)
    kin = kin or G1ArmKinematics()
    tz = default_table_z() if table_z is None else float(table_z)
    mid = tz + BOX_HEIGHT / 2
    grip = UP * cfg.grip_up
    start, carry = np.array([*xy, mid]), np.array([*cfg.carry_xy, mid])
    box_T = pose(rpy(yd, 0, 0), start)
    held = lambda z: pose(None, carry + UP * z)  # noqa: E731
    W = pose(rpy(math.degrees(a), 0, 0))
    landing = W @ held(cfg.drop)
    receiver_T = None
    if angle == 90:
        receiver_T = pose(None, (*landing[:2, 3], tz - cfg.receiver.height / 2))
    scene = Surroundings(kin, cfg, tz, box_T, CFG.raw["attach"]["cups"] if cups is None else cups, receiver_T)
    q_ready = np.r_[ready_q(kin, tz), 0.0]

    p = _Planner(kin, scene, cfg, q_ready)
    p.line("over", pinch(start + grip + UP * cfg.lift, yd, cfg.gap), 2.0, box_T=box_T)
    p.line("down", pinch(start + grip, yd, cfg.gap), 1.2, box_T=box_T)
    p.line("close", pinch(start + grip, yd, -cfg.squeeze), 0.8, hold=0.3, holding=True)
    p.line("lift", pinch(carry + grip + UP * cfg.lift, 0.0, -cfg.squeeze), 1.5, load=(box_T, held(cfg.lift)), holding=True)
    p.turn("turn", a, cfg.turn_seconds, held(cfg.lift), hold=0.3, holding=True)
    p.line("lower", pinch(carry + grip + UP * cfg.drop, 0.0, -cfg.squeeze), 1.0, load=(held(cfg.lift), held(cfg.drop)), holding=True)
    p.line("open", pinch(carry + grip + UP * cfg.drop, 0.0, cfg.gap), 0.6, hold=0.3, holding=True)
    p.line("up", pinch(carry + grip + UP * cfg.leave, 0.0, cfg.gap), 1.0, box_T=landing)
    p.turn("turn_back", 0.0, cfg.turn_seconds)
    p.joint("home", q_ready, 1.5)
    for s in p.segments:
        v = np.abs(np.diff(s.q[:, 14])).max() * FPS
        if v > cfg.max_waist_speed:
            raise AttachError(f"{s.name}: the waist would turn at {v:.2f} rad/s, limit {cfg.max_waist_speed}")
    return TurnPlan(side, a, tz, q_ready, p.segments, landing[:3, 3].copy(), scene)


def plan_tail(side: str, kin: G1ArmKinematics, table_z: float, cups: dict | None = None) -> TurnPlan:
    """The hand-over planned once ahead (a box square at the marked spot): its segments from "turn" on, and the pose at the
    end of "lift" (the box carried 10 cm above the table in front of the robot), are the same for every box. Used by
    plan_from_hold(), which only has to get the box from the hands of a policy show to that pose."""
    return plan_turn_release(side, kin, table_z, None, 0.0, {} if cups is None else cups)


def tips_of(kin, q14: np.ndarray) -> np.ndarray:
    """The two fingertip points (left, right) of pinch() for an arm pose, (2, 3) torso frame."""
    out = []
    for m, g, s in zip(kin.palm_poses(np.asarray(q14, np.float64)), hand_pair(), (1.0, -1.0)):
        out.append(m.translation + m.rotation @ np.array([g.pinch_tip[0], -s * g.pinch_tip[1], 0.0]))
    return np.array(out)


HOLD_MAX_GAP = 0.008  # fingertips this far outside the faces of a 12.5 cm box at most: they still hold it [m]


def _smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 0.5 - 0.5 * math.cos(math.pi * x)


def plan_from_hold(tail: TurnPlan, kin: G1ArmKinematics, q_hold: np.ndarray, seconds: float = 1.6) -> list[Move]:
    """From a pose in which both fingertips hold the box (a policy show, box tilted toward the camera) straight into the
    start of tail's "turn", as one segment: the two fingertips move rigidly with the box (their distance, the grip, does
    not change). The box rises first (the height leads: half of it in the first 40% of the time, 12/20 robot: a straight
    line from a low hold came 2.0 cm from the table) and goes to release.carry_xy 10 cm above the table, turning square;
    the palms turn to the pinch of the planned hand-over about the fingertips; the last 25% blends into tail's pose, so
    the turn follows without a separate move. Checked like the plan. q_hold: (15,), waist 0. AttachError when the hands
    do not hold a box or it cannot be planned."""
    cfg = CFG.release
    q0 = np.asarray(q_hold, np.float64).copy()
    tips0 = tips_of(kin, q0[:14])
    gap = float(np.linalg.norm(tips0[0] - tips0[1])) / 2 - HALF
    if gap > HOLD_MAX_GAP or gap < -0.05:
        raise AttachError(f"the fingertips are {2 * (gap + HALF) * 100:.1f} cm apart: they do not hold the box")
    yaw0 = math.atan2(-(tips0[0] - tips0[1])[0], (tips0[0] - tips0[1])[1])
    c0 = tips0.mean(axis=0) - UP * cfg.grip_up
    c1 = np.array([*cfg.carry_xy, tail.table_z + BOX_HEIGHT / 2]) + UP * cfg.lift
    T0, T1 = pose(rpy(math.degrees(yaw0), 0, 0), c0), pose(None, c1)
    q_goal = tail["lift"].q[-1].copy()
    R1 = [m.rotation for m in kin.palm_poses(q_goal[:14])]
    M0 = kin.palm_poses(q0[:14])
    offs = [np.array([g.pinch_tip[0], -s * g.pinch_tip[1], 0.0]) for g, s in zip(hand_pair(), (1.0, -1.0))]
    p = _Planner(kin, tail.scene, cfg, q0)
    dR = pin.log3(T1[:3, :3] @ T0[:3, :3].T)
    last = None
    for slower in (1.0, 1.5, 2.25):
        n = max(8, int(round(seconds * slower * FPS)))
        q, out, loads, ep, er = q0.copy(), [], [], 0.0, 0.0
        nb = max(2, n // 4)
        for j in range(1, n + 1):
            u = j / n
            uz, uxy = _smooth(u / 0.7), _smooth((u - 0.15) / 0.85)
            T = T0.copy()
            T[:3, 3] = c0 + np.r_[uxy * (c1 - c0)[:2], uz * (c1 - c0)[2]]
            T[:3, :3] = pin.exp3(uxy * dR) @ T0[:3, :3]
            rel = T @ np.linalg.inv(T0)
            tips = [rel[:3, :3] @ t + rel[:3, 3] for t in tips0]
            R = np.array([m.rotation @ pin.exp3(uxy * pin.log3(m.rotation.T @ r)) for m, r in zip(M0, R1)])
            P = np.array([t - r @ o for t, r, o in zip(tips, R, offs)])
            q[:14], _ = kin.solve(P, R, q[:14], iters=30, max_dq=p.max_dq)
            qo = q.copy()
            if j > n - nb:  # blend into the planned hand-over's pose
                w = _smooth((j - (n - nb)) / nb)
                qo = (1 - w) * q + w * q_goal
            N = kin.palm_poses(qo[:14])
            if j <= n - nb:
                ep = max(ep, max(float(np.linalg.norm(m.translation - pp)) for m, pp in zip(N, P)))
                er = max(er, max(float(np.degrees(np.linalg.norm(pin.log3(r @ m.rotation.T)))) for m, r in zip(N, R)))
            out.append(qo)
            loads.append(T)
        if ep <= p.lim.pos and er <= p.lim.rot:
            break
    out = np.array(out)
    jump = np.abs(out[0, :14] - q0[:14]).max()
    if jump > 0.008:  # the first IK step may jump in the arm's redundancy: ease into it (as in plan_rise)
        m = int(math.ceil(jump / 0.008))
        out = np.vstack([q0 + (np.arange(1, m + 1) / (m + 1))[:, None] * (out[0] - q0), out])
        loads = [loads[0]] * m + loads
    if np.abs(np.diff(out[:, :14], axis=0)).max() > 1.5 * p.max_dq:
        raise AttachError("carry: the arms would move faster than the robot's limit")
    p._finish(Move("carry", out, 0.0, pos_err=ep, rot_err=er, holding=True), loads, None)
    return p.segments


RISE = 0.05  # [m] the box straight up first, before the carry is planned


def plan_rise(tail: TurnPlan, kin: G1ArmKinematics, q_hold: np.ndarray, rise: float = RISE, seconds: float = 0.8) -> Move:
    """The first move of the hand-over from the hold, quick to plan (about 25 IK steps): both fingertips straight up by
    `rise` with the box, the palms keep their orientation (the grip does not change). Checked like the plan. Moving up is
    moving away from the table; the carry is planned from its end while it runs."""
    cfg = CFG.release
    q0 = np.asarray(q_hold, np.float64).copy()
    tips0 = tips_of(kin, q0[:14])
    gap = float(np.linalg.norm(tips0[0] - tips0[1])) / 2 - HALF
    if gap > HOLD_MAX_GAP or gap < -0.05:
        raise AttachError(f"the fingertips are {2 * (gap + HALF) * 100:.1f} cm apart: they do not hold the box")
    yaw0 = math.atan2(-(tips0[0] - tips0[1])[0], (tips0[0] - tips0[1])[1])
    c0 = tips0.mean(axis=0) - UP * cfg.grip_up
    M0 = kin.palm_poses(q0[:14])
    p = _Planner(kin, tail.scene, cfg, q0)
    n = max(4, int(round(seconds * FPS)))
    q, out, loads, ep = q0.copy(), [], [], 0.0
    for j in range(1, n + 1):
        dz = rise * _smooth(j / n)
        P = np.array([m.translation + UP * dz for m in M0])
        R = np.array([m.rotation for m in M0])
        q[:14], _ = kin.solve(P, R, q[:14], iters=15, max_dq=p.max_dq)
        ep = max(ep, max(float(np.linalg.norm(m.translation - pp)) for m, pp in zip(kin.palm_poses(q[:14]), P)))
        out.append(q.copy())
        loads.append(pose(rpy(math.degrees(yaw0), 0, 0), c0 + UP * dz))
    out = np.array(out)
    jump = np.abs(out[0, :14] - q0[:14]).max()
    if jump > 0.008:  # the first IK step may jump in the arm's redundancy (12/20 replay: 50 mrad): ease into it
        m = int(math.ceil(jump / 0.008))
        lead = q0 + (np.arange(1, m + 1) / (m + 1))[:, None] * (out[0] - q0)
        out = np.vstack([lead, out])
        loads = [loads[0]] * m + loads
    p._finish(Move("rise", out, 0.0, pos_err=ep, holding=True), loads, None)
    return p.segments[0]


def planner_process(conn, side: str, table_z: float, cups):
    """A process of its own that plans the hand-over (multiprocessing, spawn): the control loop keeps its time. Plans the
    tail once and sends ("ready", landing, q_ready, [(name, q, hold, holding)]) or ("error", text); then for every
    ("plan", tag, q_hold) sends ("rise", tag, q_hold, q or None, text) at once and ("carry", tag, q_start, q or None, text)
    when it is planned (from the end of the rise)."""
    try:
        kin = G1ArmKinematics()
        tail = plan_tail(side, kin, table_z, cups)
        conn.send(("ready", tail.landing, tail.q_ready, [(s.name, s.q, s.hold, s.holding) for s in tail.segments
                                                          if s.name not in ("over", "down", "close", "lift")]))
    except Exception as e:  # noqa: BLE001
        conn.send(("error", repr(e)))
        return
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg[0] != "plan":
            return
        _, tag, q_hold = msg
        try:  # the rise first, sent at once: the robot moves it while the carry is planned from its end
            rise = plan_rise(tail, kin, q_hold)
            conn.send(("rise", tag, q_hold, rise.q, ""))
        except AttachError as e:
            conn.send(("rise", tag, q_hold, None, str(e)))
            continue
        try:
            seg = plan_from_hold(tail, kin, rise.q[-1])[0]
            conn.send(("carry", tag, rise.q[-1], seg.q, f"table {min(seg.clear.get('table', 1), rise.clear.get('table', 1)) * 100:.1f} cm"))
        except AttachError as e:
            conn.send(("carry", tag, rise.q[-1], None, str(e)))


__all__ = ["AttachError", "FPS", "Move", "TurnPlan", "default_table_z", "pinch", "plan_from_hold", "plan_rise", "plan_tail", "planner_process", "plan_turn_release", "tips_of"]


def plan_turned(side, kin, table_z, box_xy, box_yaw, cups, angle_deg, max_skew: float = 25.0):
    """plan_turn_release for a cube turned any way: tries the pinch lines within release.follow of square, the one
    nearest to the faces first (the cube looks the same every 90 deg), and takes the first that plans. The fingertips
    then meet the faces up to max_skew deg askew. Returns (plan, pinch line [deg], skew [deg])."""
    global FOLLOW
    yd = (math.degrees(box_yaw) + 45.0) % 90.0 - 45.0
    tries = sorted(((abs(y - f), f, y) for y in (yd, yd - 90.0, yd + 90.0) for f in np.arange(-CFG.release.follow, CFG.release.follow + 1e-6, 5.0)
                    if abs(y - f) <= max_skew), key=lambda t: (round(t[0]), abs(t[1])))
    if box_xy is None and abs(yd) < 1e-9:
        tries = [(0.0, 0.0, 0.0)]
    last = AttachError("no pinch line within the skew limit")
    try:
        for skew, f, y in tries:
            FOLLOW = float(f)
            try:
                return plan_turn_release(side, kin, table_z, box_xy, math.radians(y) if abs(y) > 1e-9 else 0.0, cups, angle_deg), float(f), float(y - f)
            except AttachError as e:
                last = e
    finally:
        FOLLOW = None
    raise last
