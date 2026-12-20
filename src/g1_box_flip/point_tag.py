"""Plan "point at the shipping tag": the finger of one hand aims at the tag (荷札) that belongs to the box, without
touching it (docs/point_tag.md). The checked box still stands between the robot and the tags, so the whole path is
checked against it, the table, the body and the other arm. Nothing here moves the robot: Pointer.plan() returns the
joint path or raises PointError.

Frames: pelvis frame, x forward, y left, z up. The tags lie flat on an arc around the pelvis axis: configs/sim.yaml
`point` (distance, angle for each 品番; left = positive).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pinocchio as pin

from g1_box_flip.attach_tag import BOX_HEIGHT, Scene, _hull, pose, rpy
from g1_box_flip.kinematics import G1ArmKinematics
from g1_box_flip.perception.label_check import part_key
from g1_box_flip.sim_config import CFG

FPS = 30
CHECK_EVERY = 2  # path steps per collision check
BOX_RADIUS = 0.0625 * math.sqrt(2)  # the box in any yaw stays inside this cylinder
ARMS = ("left", "right")
# tried in this order; the first pose whose whole path is clear is taken
GAPS = (0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.24)  # fingertip to tag, along the finger; long ones reach over the box [m]
PITCHES = (60.0, 45.0, 75.0, 30.0)  # finger below the horizontal [deg]
YAWS = (0.0, 20.0, -20.0, 40.0, -40.0)  # finger direction against the line shoulder -> tag, seen from above [deg]
ROLLS = (0.0, 45.0, -45.0, 90.0, -90.0)  # about the finger [deg]
LIFTS = (0.10, 0.16, 0.05)  # the hand goes up this much before it goes over the box [m]
FAR_OFF = 0.05  # a third of the solver's steps must bring the palm this near [m]
HAND_HALF = 0.02  # the hand is at least this thick around its axis: cheap test against the box [m]
MAX_POS_ERR, MAX_ROT_ERR = 0.004, math.radians(3.0)


class PointError(RuntimeError):
    pass


@dataclass(frozen=True)
class PointPlan:
    part_no: str
    arm: str
    target: np.ndarray  # the tag's middle on the table (3,)
    tip: np.ndarray  # fingertip while it points (3,)
    gap: float  # fingertip to tag [m]
    path: np.ndarray  # (N, 14) ready pose -> pointing pose; the way back is the same path reversed
    clear: dict  # smallest distance on the path by kind [m]

    @property
    def seconds(self) -> float:
        return len(self.path) / FPS

    def report(self) -> str:
        c = ", ".join(f"{k} {v * 100:.1f}" for k, v in sorted(self.clear.items()))
        return (f"point at {self.part_no}: {self.arm} hand, tag at ({self.target[0]:.2f}, {self.target[1]:+.2f}), fingertip "
                f"{self.gap * 100:.0f} cm from it, {self.seconds:.1f} s; smallest distances [cm]: {c}")


def tag_spot(part_no: str) -> np.ndarray:
    """(x, y) on the table of the tags with this 品番, from the config."""
    angles = {part_key(k): float(v) for k, v in CFG.raw["point"]["angles"].items()}
    if part_key(part_no) not in angles:
        raise PointError(f"no place for tag {part_no!r} in configs/sim.yaml point.angles ({', '.join(CFG.raw['point']['angles'])})")
    r, a = float(CFG.point.distance), math.radians(angles[part_key(part_no)])
    return np.array([r * math.cos(a), r * math.sin(a)])


def smooth_path(points: np.ndarray, joint_speed: float) -> np.ndarray:
    """(N, 14) one motion through the joint postures `points` without a stop in between: starts and ends at rest with no
    jump in speed or acceleration, no joint faster than joint_speed [rad/s]."""
    from scipy.interpolate import CubicSpline

    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    curve = CubicSpline(along / along[-1], points, axis=0)
    t = np.linspace(0.0, 1.0, 400)
    s = t ** 3 * (10 - 15 * t + 6 * t ** 2)  # minimum jerk
    peak = np.abs(np.diff(curve(s), axis=0)).max() * (len(t) - 1)  # for one second
    t = np.linspace(0.0, 1.0, max(int(math.ceil(peak / joint_speed * FPS)), FPS) + 1)
    return curve(t ** 3 * (10 - 15 * t + 6 * t ** 2))


class Pointer:
    """Plans for one table height, all from the ready pose, where every show ends. A plan made earlier (prepare(), before the
    robot moves) is used again as it is while the box stands near enough to where it was planned around: the hand then
    goes on from the last show without a pause."""

    def __init__(self, kin: G1ArmKinematics, table_z: float, q_ready: np.ndarray):
        if CFG.robot.hand != "dex1" or CFG.robot.hand_side != "right":
            raise PointError("made for a Dex1 gripper on the right arm (robot.hand, robot.hand_side)")
        self.kin, self.table_z, self.q_ready = kin, float(table_z), np.asarray(q_ready, np.float64).copy()
        self.lim = CFG.point.limits
        self.ready_plans: dict = {}  # 品番 -> (PointPlan, box_xy it was checked with)
        self.scene = Scene(kin, CFG.attach, self.table_z, np.eye(4), {})
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        r = BOX_RADIUS / math.cos(math.pi / 16)  # the polygon stands around the circle
        self.scene.box = _hull(self.scene.col.coal, [[r * np.cos(x), r * np.sin(x), z] for z in (0.0, BOX_HEIGHT) for x in a])
        self.tips = [self._fingertip(s) for s in ARMS]

    def _fingertip(self, side: str) -> np.ndarray:
        """Middle of the hand's front end in its palm frame, from the collision meshes."""
        from g1_box_flip.collision import _load

        bodies = _load(CFG.robot.hand_side)["bodies"]
        T = self.scene.col.poses(self.q_ready)
        M = self.kin.palm_poses(self.q_ready)[ARMS.index(side)]
        pts = np.concatenate([(bodies[b][0] @ T[b][:3, :3].T + T[b][:3, 3] - M.translation) @ M.rotation
                              for b in T if b.startswith((f"{side}_hand_", f"{side}_rubber_hand"))])
        return pts[pts[:, 0] > pts[:, 0].max() - 0.008].mean(0)

    def _solve(self, arm: int, p, R, q, iters=150):
        """Both arms' joints with only `arm` moved to the palm pose (p, R); None when it does not get there."""
        M = self.kin.palm_poses(self.q_ready)
        P, Rm = np.array([m.translation for m in M]), np.array([m.rotation for m in M])
        P[arm], Rm[arm] = p, R
        q1 = self.kin.solve(P, Rm, q, iters=iters // 3)[0]
        if np.linalg.norm(self.kin.palm_poses(q1)[arm].translation - p) > FAR_OFF:
            return None  # out of reach: not worth the other steps
        q1 = self.kin.solve(P, Rm, q1, iters=iters)[0]
        N = self.kin.palm_poses(q1)[arm]
        if np.linalg.norm(N.translation - p) > MAX_POS_ERR or np.linalg.norm(pin.log3(R @ N.rotation.T)) > MAX_ROT_ERR:
            return None
        out = self.q_ready.copy()
        out[7 * arm:7 * arm + 7] = q1[7 * arm:7 * arm + 7]
        return out

    def _hits_box(self, tip, axis) -> bool:
        """The middle line of the hand (fingertip back to the wrist) passes through the box: no need for the solver."""
        pts = tip - np.linspace(0.0, 0.15, 7)[:, None] * axis
        c = self.scene.box_T[:3, 3]
        near = np.hypot(*(pts[:, :2] - c[:2]).T) < BOX_RADIUS + HAND_HALF
        return bool((near & (pts[:, 2] < c[2] + BOX_HEIGHT + HAND_HALF)).any())

    def _poses(self, xy):
        """Pointing poses that reach: (arm, gap, fingertip, joints), best first."""
        goal = np.array([*xy, self.table_z])
        first = 0 if xy[1] > 0.02 else 1  # the hand on the tag's side; the gripper for the middle
        for gap in GAPS:
            for arm in (first, 1 - first):
                shoulder = np.array([0.0, 0.1 if arm == 0 else -0.1])
                along = math.atan2(*(goal[:2] - shoulder)[::-1])
                for pitch in PITCHES:
                    for yaw in YAWS:
                        for roll in ROLLS:
                            R = rpy(math.degrees(along) + yaw, pitch, 0) @ pin.rpy.rpyToMatrix(math.radians(roll), 0, 0)
                            tip = goal - R[:, 0] * gap
                            if self._hits_box(tip, R[:, 0]):
                                break  # the same for every roll
                            q = self._solve(arm, tip - R @ self.tips[arm], R, self.q_ready)
                            if q is not None:
                                yield arm, gap, tip, q

    def _path(self, arm: int, q_point, lift: float):
        M = self.kin.palm_poses(self.q_ready)[arm]
        up = self._solve(arm, M.translation + [0, 0, lift], M.rotation, self.q_ready)
        if up is None:
            return None
        return smooth_path(np.array([self.q_ready, up, q_point]), float(CFG.point.joint_speed))

    def _blocked(self, rows, room: float = 0.0) -> tuple[str | None, dict]:
        """(the first kind of obstacle that is too near or None, smallest distances)."""
        d: dict = {}
        for q in rows:
            d = self.scene.distances(q, 0.0, None, best=d)
            for k, v in d.items():
                if v < getattr(self.lim, k) + (room if k == "box" else 0.0):
                    return k, d
        return None, d

    def prepare(self, box_xy) -> list[str]:
        """Plan for every tag before the robot moves; returns a line per tag (a refusal is a line too). With more room
        to the box where that is possible, because the shows shift it a little."""
        lines = []
        for part_no in CFG.raw["point"]["angles"]:
            for room in (float(CFG.point.box_shift), 0.0):
                try:
                    p = self._search(part_no, box_xy, room)
                except PointError as e:
                    line = f"WARNING, cannot point: {e}"
                    continue
                self.ready_plans = {**self.ready_plans, part_key(part_no): (p, np.array(box_xy[:2], np.float64))}
                line = p.report()
                break
            lines.append(line)
        return lines

    def plan(self, part_no: str, box_xy) -> PointPlan:
        """box_xy: where the checked box stands now."""
        if part_key(part_no) in self.ready_plans:
            p, was = self.ready_plans[part_key(part_no)]
            # the box came nearer to the path by at most the way it moved
            left = p.clear["box"] - float(np.hypot(*(np.asarray(box_xy)[:2] - was)))
            if left >= self.lim.box:
                return replace(p, clear={**p.clear, "box": left})
        return self._search(part_no, box_xy, 0.0)

    def _search(self, part_no: str, box_xy, room: float) -> PointPlan:
        """room: distance to the box on top of limits.box [m]."""
        xy = tag_spot(part_no)
        if np.hypot(*(xy - np.asarray(box_xy)[:2])) < BOX_RADIUS:
            raise PointError(f"tag {part_no}: the box stands on the tag's place")
        self.scene.box_T = pose(None, (float(box_xy[0]), float(box_xy[1]), self.table_z))
        why: dict = {}
        for arm, gap, tip, q in self._poses(xy):
            k, _ = self._blocked([q], room)
            if k is None:
                for lift in LIFTS:
                    path = self._path(arm, q, lift)
                    if path is None:
                        continue
                    k, d = self._blocked([*path[::-CHECK_EVERY], path[0]], room)
                    if k is None:
                        return PointPlan(part_no, ARMS[arm], np.array([*xy, self.table_z]), tip, gap, path, d)
            why[k] = why.get(k, 0) + 1
        raise PointError(f"tag {part_no} at ({xy[0]:.2f}, {xy[1]:+.2f}): " + (
            "too near to " + ", ".join(f"{k} ({n} poses)" for k, n in why.items()) if why else "out of reach"))
