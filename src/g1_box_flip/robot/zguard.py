"""Vertical speed limit for the hands (safety on the robot).

Every point of both hands (the collision meshes of the wrist and hand links, assets/collision) is moved by the
arm joints; `HandHeights.z(q14)` gives their heights in the pelvis frame. `ArmCommandShaper` scales a command step
down when it would move any of these points up or down faster than `robot.max_hand_vz` [m/s]. Sideways motion is not
limited here (the joint speed limit still is). A policy that sends a wrist far down at full joint speed therefore
comes down slowly instead of hitting the table.
"""
from __future__ import annotations

import numpy as np

WRIST = "wrist_yaw_link"


class HandHeights:
    def __init__(self, kin, n_per_body: int = 60, seed: int = 0):
        import pinocchio as pin

        from g1_box_flip.collision import _load
        from g1_box_flip.sim_config import CFG

        self.pin, self.kin = pin, kin
        g = _load(CFG.robot.hand_side)
        rng = np.random.default_rng(seed)
        self.frames, self.pts = [], []  # per moving body: URDF frame id, points in that frame (N, 3)
        for side in ("left", "right"):
            wy = g["bodies"][f"{side}_{WRIST}"][2]
            for b, (v, f, T) in g["bodies"].items():
                if not b.startswith(side + "_"):
                    continue
                if b.endswith(WRIST):
                    rel = np.eye(4)
                elif b.startswith((f"{side}_hand_", f"{side}_rubber_hand")):
                    rel = np.linalg.inv(wy) @ T
                else:
                    continue
                sel = v if len(v) <= n_per_body else v[rng.choice(len(v), n_per_body, replace=False)]
                p = (rel[:3, :3] @ sel.T).T + rel[:3, 3]
                self.frames.append(kin.model.getFrameId(f"{side}_{WRIST}"))
                self.pts.append(p)
        if not self.pts:
            raise RuntimeError("no hand collision meshes found")

    def xyz(self, q14) -> np.ndarray:
        """(N, 3) hand points in the pelvis frame."""
        pin, kin = self.pin, self.kin
        q = kin._q_model(np.asarray(q14, np.float64))
        pin.forwardKinematics(kin.model, kin.data, q)
        pin.updateFramePlacements(kin.model, kin.data)
        out = []
        for fid, p in zip(self.frames, self.pts):
            M = kin.data.oMf[fid]
            out.append(p @ M.rotation.T + M.translation)
        return np.concatenate(out)

    def z(self, q14) -> np.ndarray:
        return self.xyz(q14)[:, 2]


class VerticalGuard:
    """Scale factor in [0, 1] for one command step q_old -> q_new so that no hand point over the table
    (x > front_x) moves down faster than the allowed speed at its height, or up faster than v_up, or down below
    table_z - floor. Points beside the table (x <= front_x) are not limited (hands hanging past the edge).

    Allowed downward speed: v_far at h >= h_far above the table, v_near at h <= h_near, linear between.
    Defaults from the training demos (pinch_v3, 200 demos): downward speed over the table p99 0.8-1.1 m/s and
    max 1.4-2.4 m/s; within 2 cm of the table median 0.29, p99 0.96 m/s; lowest hand point median 1.8 cm above the
    table, 5 % of the demos below -0.3 cm.
    """

    def __init__(self, points_fn, table_z: float, front_x: float = 0.19, v_far: float = 1.5, v_near: float = 0.3,
                 h_far: float = 0.06, h_near: float = 0.02, v_up: float = 1.5, floor: float = 0.01):
        self.points_fn, self.table_z, self.front_x = points_fn, table_z, front_x
        self.v_far, self.v_near, self.h_far, self.h_near, self.v_up, self.floor = v_far, v_near, h_far, h_near, v_up, floor
        self.clipped = 0  # steps slowed so far

    def v_down(self, h: np.ndarray) -> np.ndarray:
        t = np.clip((h - self.h_near) / (self.h_far - self.h_near), 0.0, 1.0)
        return self.v_near + t * (self.v_far - self.v_near)

    def scale(self, P_old: np.ndarray, P_new: np.ndarray, dt: float) -> float:
        # over the table: ahead of the edge line, and not already below the floor (a point there cannot be inside the
        # table, so it is beside or under the edge: hands hanging past it are free)
        over = ((P_new[:, 0] > self.front_x) | (P_old[:, 0] > self.front_x)) & (P_old[:, 2] >= self.table_z - self.floor - 1e-6)
        if not over.any():
            return 1.0
        z0, z1 = P_old[over, 2], P_new[over, 2]
        dz = z1 - z0
        s = 1.0
        down = dz < -1e-9
        if down.any():
            h = np.minimum(z0[down], z1[down]) - self.table_z
            s = min(s, float(np.min(self.v_down(h) * dt / -dz[down])))
            room = np.maximum(z0[down] - (self.table_z - self.floor), 0.0)  # the floor: never pushed further below it
            s = min(s, float(np.min(room / -dz[down])))
        up = dz > 1e-9
        if up.any():
            s = min(s, float(np.min(self.v_up * dt / dz[up])))
        s = max(0.0, min(1.0, s))
        if s < 1.0:
            self.clipped += 1
        return s
