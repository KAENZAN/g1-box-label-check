"""Off-line collision check of arm motions against the robot's own body and the table (pure Python:
pinocchio + coal, no Isaac).

The sim USD's collision meshes (the real link shapes, triangle meshes) are exported by
scripts/export_collision_geom.py to assets/collision/g1_dex1_<side>.npz. The arm links follow the arm
joints (pinocchio FK of the URDF; the Dex1 links ride on the wrist, fingers closed); the legs, pelvis,
waist and torso are where the sim's default pose holds them (fixed base).

The sim has self-collision off (Unitree's articulation default), so an arm can pass through the body
there; the real robot cannot. Every planned or demonstrated motion should pass `check()`.
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "collision"
ARM_LINKS = ("elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link")
# body parts an arm must keep clear of (shoulder links touch the torso by design and are left out)
BODY_LINKS = ("pelvis_contour_link", "torso_link", "head_link", "logo_link", "left_hip_pitch_link", "right_hip_pitch_link",
              "left_hip_roll_link", "right_hip_roll_link", "left_hip_yaw_link", "right_hip_yaw_link",
              "left_knee_link", "right_knee_link")


@functools.lru_cache(maxsize=4)
def _load(side: str):
    from g1_box_flip.sim_config import CFG

    rub = getattr(CFG.robot, "other_hand", "bare") == "rubber"
    d = np.load(ASSETS / ("g1_rubber.npz" if CFG.robot.hand == "rubber" else f"g1_dex1_{side}{'_rubber' if rub else ''}.npz"))
    out = {"arm_q": d["arm_q"], "bodies": {}}
    for b in d["bodies"].tolist():
        out["bodies"][b] = (d[f"v/{b}"].astype(np.float64), d[f"f/{b}"].astype(np.int64), d[f"T/{b}"])
    return out


def _mesh(coal, v, f):
    m = coal.BVHModelOBBRSS()
    m.beginModel(len(f), len(v))
    m.addVertices(np.ascontiguousarray(v))
    m.addTriangles(np.ascontiguousarray(f))
    m.endModel()
    return m


class BodyCollision:
    """check(q14) -> dict of the closest pairs (signed distance [m], < 0 = penetrating)."""

    def __init__(self, kin, hand_side: str, table: tuple | None = None):
        """table: (top_z, front_x, depth, width, thickness) in the pelvis frame, or None."""
        import coal
        import pinocchio as pin

        self.coal, self.pin, self.kin = coal, pin, kin
        g = _load(hand_side)
        self.shapes, self.static, self.moving = {}, {}, {}
        for b, (v, f, T) in g["bodies"].items():
            self.shapes[b] = _mesh(coal, v, f)
        bodies = {b: (v, T) for b, (v, f, T) in g["bodies"].items()}
        for b in BODY_LINKS:
            if b in bodies:
                self.static[b] = bodies[b][1]
        for side in ("left", "right"):
            wy = bodies[f"{side}_wrist_yaw_link"][1]
            for b in bodies:
                if not b.startswith(side + "_"):
                    continue
                if b.endswith(ARM_LINKS):
                    self.moving[b] = (b, np.eye(4))  # a URDF frame of the same name
                elif b.startswith((f"{side}_hand_", f"{side}_rubber_hand")):
                    self.moving[b] = (f"{side}_wrist_yaw_link", np.linalg.inv(wy) @ bodies[b][1])  # on the wrist
        self.fid = {f: kin.model.getFrameId(f) for f, _ in self.moving.values()}
        self.table = None
        if table is not None:
            top, front, depth, width, thick = table
            hx, hy, hz = depth / 2, width / 2, thick / 2
            v = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            from scipy.spatial import ConvexHull

            self.table = _mesh(coal, v, ConvexHull(v).simplices)
            T = np.eye(4)
            T[:3, 3] = (front + depth / 2, 0.0, top - thick / 2)
            self.T_table = T
        self.req = coal.DistanceRequest()
        self.creq = coal.CollisionRequest()
        self.creq.enable_contact = True
        self.creq.num_max_contacts = 50
        # consistency of the FK with the sim at the exported arm pose [m]
        Tm = self.poses(g["arm_q"])
        self.fk_err = max(float(np.linalg.norm(Tm[b][:3, 3] - bodies[b][1][:3, 3])) for b in self.moving)

    def poses(self, q14) -> dict:
        pin = self.pin
        q = self.kin._q_model(np.asarray(q14, np.float64))
        pin.forwardKinematics(self.kin.model, self.kin.data, q)
        pin.updateFramePlacements(self.kin.model, self.kin.data)
        out = {}
        for b, (f, rel) in self.moving.items():
            M = self.kin.data.oMf[self.fid[f]]
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = M.rotation, M.translation
            out[b] = T @ rel
        return out

    def _dist(self, sa, Ta, sb, Tb) -> float:
        """Distance [m] between two meshes; when they intersect, minus the deepest triangle overlap."""
        coal = self.coal
        ta, tb = coal.Transform3s(Ta[:3, :3], Ta[:3, 3]), coal.Transform3s(Tb[:3, :3], Tb[:3, 3])
        cres = coal.CollisionResult()
        if coal.collide(sa, ta, sb, tb, self.creq, cres):
            depth = max((abs(c.penetration_depth) for c in cres.getContacts()), default=0.0)
            return -max(depth, 1e-4)
        res = coal.DistanceResult()
        return float(coal.distance(sa, ta, sb, tb, self.req, res))

    def check(self, q14, table: bool = True) -> dict:
        """{(arm body, other): signed distance} for every arm link vs the body, the other arm, the table."""
        P = self.poses(q14)
        out = {}
        for b, Tb in P.items():
            side = b.split("_")[0]
            for s, Ts in self.static.items():
                out[(b, s)] = self._dist(self.shapes[b], Tb, self.shapes[s], Ts)
            for o, To in P.items():
                if not o.startswith(side) and side == "left":  # each pair of arms once
                    out[(b, o)] = self._dist(self.shapes[b], Tb, self.shapes[o], To)
            if table and self.table is not None:
                out[(b, "table")] = self._dist(self.shapes[b], Tb, self.table, self.T_table)
        return out

    def min_clearance(self, q14, table: bool = True) -> tuple[float, tuple]:
        d = self.check(q14, table)
        k = min(d, key=d.get)
        return d[k], k

    def body_table(self) -> dict:
        """The static body vs the table (the robot's legs/pelvis must not be inside the desk)."""
        if self.table is None:
            return {}
        return {s: self._dist(self.shapes[s], Ts, self.table, self.T_table) for s, Ts in self.static.items()}
