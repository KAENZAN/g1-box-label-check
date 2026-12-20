"""G1 arm kinematics with pinocchio: palm forward kinematics, dual-arm IK, gravity torques.

Independent of Isaac Sim, so the same code drives the sim expert, open-loop replay on the real
robot and the rule-based fallback. The model is the 29-DoF + Dex3 URDF with everything except
the 14 arm joints locked; its root frame is the pelvis (= the sim articulation root).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pinocchio as pin

DEFAULT_URDF = Path(__file__).resolve().parents[2] / "assets" / "urdf" / "g1_body29_hand14.urdf"

ARM_JOINTS = [
    f"{side}_{name}_joint"
    for side in ("left", "right")
    for name in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
]
PALM_FRAMES = ("left_hand_palm_link", "right_hand_palm_link")

# Dex3 hand pose used for pushing: index/middle straight, thumb folded along the fingers so the
# thumb's outer surface (~5 cm inside the palm-link origin) is the contact surface.
DEX3_PUSH_POSE = {
    "left_hand_thumb_1_joint": 1.0,
    "left_hand_thumb_2_joint": 1.0,
    "right_hand_thumb_1_joint": -1.0,
    "right_hand_thumb_2_joint": -1.0,
}

# Elbows bent, forearms forward: the posture the null-space term pulls towards.
NOMINAL_ARM_Q = np.array([-0.3, 0.25, 0.0, 1.0, 0.0, 0.0, 0.0, -0.3, -0.25, 0.0, 1.0, 0.0, 0.0, 0.0])


def quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    """(..., 4) xyzw -> (..., 3, 3)."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


# Mass of what hangs on each wrist_yaw_link (for the gravity feed-forward only; IK is unaffected).
# The URDF has Dex3 (0.70 kg with the wrist link: 0.457 palm+wrist, 0.324 fingers). Dex1-1 from
# Unitree's USD: 0.19 kg, centre ~8.5 cm ahead of the wrist; wrist_yaw_link alone: 0.085 kg at 2.2 cm.
_WRIST_ONLY = (0.0846, (0.022, 0.0, 0.0))
_DEX1_GRIPPER = (0.193, (0.085, 0.0, 0.005))


def _wrist_body_inertia(hand: str) -> pin.Inertia:
    m_w, c_w = _WRIST_ONLY
    parts = [(m_w, np.array(c_w))]
    if hand == "dex1":
        parts.append((_DEX1_GRIPPER[0], np.array(_DEX1_GRIPPER[1])))
    if hand == "rubber":  # g1_29dof_rev_1_0.urdf: 0.17 kg, 5.4 cm ahead of the hand joint (4.15 cm ahead of the wrist)
        parts.append((0.170, np.array((0.095, 0.0, 0.002))))
    m = sum(p[0] for p in parts)
    com = sum(p[0] * p[1] for p in parts) / m
    return pin.Inertia(m, com, np.eye(3) * 1e-4)


def face_slide_weights(target_rot: np.ndarray, w_along: float, w_up: float) -> np.ndarray:
    """(2,3,3) position-error weights: w_along along the hand's horizontal heading (the box face the hand
    squeezes), w_up vertical, 1 across (the squeeze direction)."""
    out = np.empty((2, 3, 3))
    for s in range(2):
        f = np.array([target_rot[s][0, 0], target_rot[s][1, 0], 0.0])
        f /= np.linalg.norm(f) + 1e-9
        n = np.array([-f[1], f[0], 0.0])
        out[s] = w_along * np.outer(f, f) + np.outer(n, n) + w_up * np.diag([0.0, 0.0, 1.0])
    return out


class G1ArmKinematics:
    def __init__(self, urdf: str | Path = DEFAULT_URDF, limit_margin: float = 0.05,
                 hands: tuple[str, str] | None = None):
        """hands: (left, right) among 'dex3', 'dex1', 'bare' for the gravity model (default: the robot
        in configs/sim.yaml)."""
        full = pin.buildModelFromUrdf(str(urdf))
        lock = [full.getJointId(n) for n in full.names[1:] if n not in ARM_JOINTS]
        self.model = pin.buildReducedModel(full, lock, pin.neutral(full))
        if hands is None:
            from g1_box_flip.hands import hand_pair

            hands = tuple(g.name for g in hand_pair())
        for side, hand in zip(("left", "right"), hands):
            if hand != "dex3":  # the locked Dex3 links were merged into the wrist_yaw body: replace it
                self.model.inertias[self.model.getJointId(f"{side}_wrist_yaw_joint")] = _wrist_body_inertia(hand)
        self.hands = hands
        self.data = self.model.createData()
        names = list(self.model.names[1:])
        # permutation between our ARM_JOINTS order and the reduced model's q order
        self.to_model = np.array([names.index(j) for j in ARM_JOINTS])
        self.frame_ids = [self.model.getFrameId(f) for f in PALM_FRAMES]
        self.clear_frames = [[self.model.getFrameId(f"{side}_{l}") for l in ("elbow_link", "wrist_roll_link")] for side in ("left", "right")]
        lo = self.model.lowerPositionLimit[self.to_model]
        hi = self.model.upperPositionLimit[self.to_model]
        span = hi - lo
        self.q_lo, self.q_hi = lo + limit_margin * span, hi - limit_margin * span
        self.side_cols = [np.arange(0, 7), np.arange(7, 14)]

    def _q_model(self, q14: np.ndarray) -> np.ndarray:
        q = np.zeros(self.model.nq)
        q[self.to_model] = q14
        return q

    def palm_poses(self, q14: np.ndarray) -> list[pin.SE3]:
        q = self._q_model(q14)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return [self.data.oMf[f].copy() for f in self.frame_ids]

    def solve(
        self,
        target_pos: np.ndarray,  # (2,3) left, right palm-link positions in the pelvis frame
        target_rot: np.ndarray,  # (2,3,3)
        q_init: np.ndarray,  # (14,)
        iters: int = 40,
        damping: float = 1e-2,
        rot_weight: float = 0.6,
        posture_gain: float = 0.05,
        max_step: float = 0.2,
        tol: float = 1e-4,
        max_dq: float | None = None,
        clear_gain: float = 0.0,
        pos_weight: np.ndarray | None = None,
        face_slide: tuple | None = None,
        posture_roll: float = 0.0,
        roll_min: float | None = None,
        tip_offset: np.ndarray | None = None,
        yaw_weight: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Damped least-squares IK for both arms. Returns (q14, residual (2,) [pos m + rot rad*w]).
        max_dq: no joint moves more than this from q_init (per call). Tracking a moving target with
        max_dq = speed limit / rate keeps the solution on its branch: unlimited, a target the branch cannot
        reach (a wrist at its limit) makes the solver jump to another branch (up to 1.8 rad in one 33 ms
        step on the reach and retreat of the scripted experts, 12/18), which rate-limited arms then sweep
        through slowly, knocking the box."""
        if face_slide is not None and pos_weight is None:
            pos_weight = face_slide_weights(target_rot, *face_slide)
        q14 = np.clip(q_init.astype(float).copy(), self.q_lo, self.q_hi)
        lo, hi = self.q_lo, self.q_hi
        if roll_min is not None:
            # The URDF lets the shoulder roll 1.4 rad inward, through the torso (the plain IK used up to 0.5 rad
            # of it: elbow 5-17 cm inside the body, collision.py). Keep each upper arm at least roll_min outward.
            lo, hi = lo.copy(), hi.copy()
            lo[1], hi[8] = max(lo[1], roll_min), min(hi[8], -roll_min)
            q14 = np.clip(q14, lo, hi)
        if max_dq is not None:
            lo, hi = np.maximum(lo, q14 - max_dq), np.minimum(hi, q14 + max_dq)
        # tip_offset (2,3): the position target is for this point of each palm frame (e.g. a fingertip), not its
        # origin; yaw_weight: weight of the orientation error about the vertical (low: the hand may turn about z
        # as the arm likes, e.g. with the elbow out, while its tilt stays controlled).
        w = np.diag([1, 1, 1, rot_weight, rot_weight, rot_weight if yaw_weight is None else yaw_weight])
        res = np.zeros(2)
        # the posture the spare freedom is drawn to: the nominal one, with the upper arms lifted sideways by
        # posture_roll [rad] (elbows out, away from the torso). A spring to a posture settles; clear_gain is a
        # constant push that keeps the elbow moving while tracking (boxes fell in physics with it).
        q_post = NOMINAL_ARM_Q.copy()
        q_post[1] += posture_roll
        q_post[8] -= posture_roll
        for _ in range(iters):
            q = self._q_model(q14)
            pin.computeJointJacobians(self.model, self.data, q)
            pin.updateFramePlacements(self.model, self.data)
            done = True
            for s in range(2):
                fid = self.frame_ids[s]
                cur = self.data.oMf[fid]
                r_tip = cur.rotation @ tip_offset[s] if tip_offset is not None else None
                e_pos = target_pos[s] - cur.translation - (r_tip if r_tip is not None else 0.0)
                e_rot = pin.log3(target_rot[s] @ cur.rotation.T)
                ws = w
                if pos_weight is not None:
                    ws = w.copy()
                    ws[:3, :3] = pos_weight[s]
                err = ws @ np.concatenate([e_pos, e_rot])
                res[s] = np.linalg.norm(err)
                if res[s] < tol:
                    continue
                done = False
                J_full = pin.getFrameJacobian(self.model, self.data, fid, pin.LOCAL_WORLD_ALIGNED)
                if r_tip is not None:  # velocity of the offset point: v + w x r
                    J_full = J_full.copy()
                    J_full[:3] -= pin.skew(r_tip) @ J_full[3:]
                cols = self.to_model[self.side_cols[s]]
                J = ws @ J_full[:, cols]
                JJt = J @ J.T + damping**2 * np.eye(6)
                J_pinv = J.T @ np.linalg.solve(JJt, np.eye(6))
                dq = J_pinv @ err
                null = np.eye(7) - J_pinv @ J
                if clear_gain > 0.0:
                    out = np.array([0.3, 1.0 if s == 0 else -1.0, 0.0])  # outward (and a little forward)
                    g = np.zeros(7)
                    for fe in self.clear_frames[s]:
                        Je = pin.getFrameJacobian(self.model, self.data, fe, pin.LOCAL_WORLD_ALIGNED)[:3, cols]
                        g += Je.T @ out
                    dq += null @ (clear_gain * g)
                else:
                    dq += null @ (posture_gain * (q_post[self.side_cols[s]] - q14[self.side_cols[s]]))
                n = np.abs(dq).max()
                if n > max_step:
                    dq *= max_step / n
                c = self.side_cols[s]
                q14[c] = np.clip(q14[c] + dq, lo[c], hi[c])
            if done:
                break
        return q14, res

    def solve_batch(self, target_pos, target_rot, q_init, **kw):
        """Loop over envs: target_pos (N,2,3), target_rot (N,2,3,3), q_init (N,14)."""
        out = np.empty_like(q_init, dtype=float)
        res = np.empty((q_init.shape[0], 2))
        for i in range(q_init.shape[0]):
            out[i], res[i] = self.solve(target_pos[i], target_rot[i], q_init[i], **kw)
        return out, res

    def gravity_torque(self, q14: np.ndarray) -> np.ndarray:
        """Arm joint torques that hold the arms against gravity (feed-forward for the real robot)."""
        q = self._q_model(q14)
        tau = pin.computeGeneralizedGravity(self.model, self.data, q)
        return tau[self.to_model]
