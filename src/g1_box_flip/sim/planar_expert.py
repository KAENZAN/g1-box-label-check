"""Scripted experts for the planar push-away and pull-back primitives (torch only).

Why: the head camera looks down ~48 deg. A box within arm reach (centre ~0.25 m ahead of the
pelvis) shows only its top face; at ~0.45 m the face toward the robot becomes visible. Rotation
needs the box near (two-hand squeeze), viewing needs it far, so the robot pushes the box out to
the viewing zone and pulls it back. The box never leaves the table.

push: both fingertips on the near face, slide the box straight away from the robot.
pull: both hands squeeze the lateral faces as far out as they reach and slide the box back.
All quantities are in the robot root (pelvis) frame, batched over envs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from g1_box_flip.hands import hand_pair, squeeze_pitch

from .yaw_expert import (
    CLEAR,
    FINGER_PITCH,
    FINGERTIP_REACH,
    HAND_BELOW,
    PALM_REACH,
    PALM_THICKNESS,
    SQUEEZE,
    _smooth,
    quat_from_euler_xyz,
    slerp,
    wrap90,
)

FINGERTIP_FRONT = 0.16  # palm-link origin to the front of the index/middle fingertips along the fingers [m]
FINGER_LOW = 0.04  # lowest finger surface below the palm-link origin (middle finger) [m]
PUSH_LATERAL = 0.05  # hand contacts at +-this from the box centre line (clamped to the face) [m]
APPROACH_GAP = 0.04  # fingertip gap to the face before contact [m]
PRESS = 0.02  # commanded penetration into the top face when dragging [m]
LIFT_CLEAR = 0.05  # palm clearance above the top face before/after dragging [m]

PHASES = ("pre", "approach", "move", "release", "retreat")


def _timing_scale() -> float:
    from g1_box_flip.sim_config import CFG

    return float(getattr(CFG.primitives, "timing_scale", 1.0) or 1.0)


def _free_timing_scale() -> float:
    """Reach and retreat (free space, joint-space moves): primitives.timing_scale_free, default timing_scale."""
    from g1_box_flip.sim_config import CFG

    v = getattr(CFG.primitives, "timing_scale_free", None)
    return float(v) if v else _timing_scale()


@dataclass
class PlanarTimeline:
    pre: float = 1.2
    approach: float = 0.6
    move: float = 2.0
    release: float = 0.5
    retreat: float = 1.0

    def __post_init__(self):
        # contact phases slower for a gentle touch (primitives.timing_scale); reach and retreat at
        # primitives.timing_scale_free (joint-space moves, well under robot.max_joint_speed at 1.0)
        k, kf = _timing_scale(), _free_timing_scale()
        for f in ('approach', 'release'):
            setattr(self, f, getattr(self, f) * k)
        for f in ('pre', 'retreat'):
            setattr(self, f, getattr(self, f) * kf)

    def bounds(self) -> list[float]:
        t, out = 0.0, [0.0]
        for name in PHASES:
            t += getattr(self, name)
            out.append(t)
        return out

    @property
    def total(self) -> float:
        return self.bounds()[-1]


class _PlanarBase:
    def __init__(self, center, box_yaw, size, target_x, table_z, ready_pos, ready_quat, timeline):
        self.c = center
        self.phi0 = wrap90(box_yaw)
        k = torch.round((box_yaw - self.phi0) / (torch.pi / 2)).long()
        lateral_is_y = torch.remainder(k, 2) == 0
        self.hw = torch.where(lateral_is_y, size[:, 1], size[:, 0]) / 2
        self.hd = torch.where(lateral_is_y, size[:, 0], size[:, 1]) / 2
        self.h = size[:, 2]
        self.table_z = table_z
        self.target_x = target_x  # desired box-centre x at the end
        self.dx = target_x - center[:, 0]
        self.s = torch.minimum(torch.full_like(self.hw, PUSH_LATERAL), self.hw - 0.02)
        self.ready_pos, self.ready_quat = ready_pos, ready_quat
        self.tl = timeline
        self.b = timeline.bounds()
        n, dev = center.shape[0], center.device
        self.ex = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3)
        self.ey = torch.tensor([0.0, 1.0, 0.0], device=dev).expand(n, 3)
        self.ez = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)

    def _phase(self, t):
        b = self.b
        n, dev = self.c.shape[0], self.c.device
        phase = next((i for i in range(len(PHASES)) if t < b[i + 1]), len(PHASES))
        ph = min(phase, len(PHASES) - 1)
        s = _smooth(torch.full((n,), (t - b[ph]) / max(b[ph + 1] - b[ph], 1e-6), device=dev))
        if phase == len(PHASES):
            s = torch.ones_like(s)
        return phase, ph, s

    def targets(self, t: float):
        phase, ph, s = self._phase(t)
        lerp = torch.lerp
        start_p, start_q = self.hands(0.0, contact=False)
        if ph == 0:
            return lerp(self.ready_pos, start_p, s[:, None, None]), slerp(self.ready_quat, start_q, s[:, None].expand(-1, 2)), phase
        if ph == 1:
            p1, q1 = self.hands(0.0, contact=True)
            return lerp(start_p, p1, s[:, None, None]), q1, phase
        if ph == 2:
            return (*self.hands(s, contact=True), phase)
        end_c, q_end = self.hands(torch.ones_like(s), contact=True)
        end_free, _ = self.hands(torch.ones_like(s), contact=False)
        if ph == 3:
            return lerp(end_c, end_free, s[:, None, None]), q_end, phase
        return lerp(end_free, self.ready_pos, s[:, None, None]), slerp(q_end, self.ready_quat, s[:, None].expand(-1, 2)), phase


def _mat_to_quat_xyzw(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (...,3,3) -> xyzw quaternions (for well-conditioned constant matrices)."""
    w = torch.sqrt(torch.clamp(1 + R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2], min=1e-9)) / 2
    x = (R[..., 2, 1] - R[..., 1, 2]) / (4 * w)
    y = (R[..., 0, 2] - R[..., 2, 0]) / (4 * w)
    z = (R[..., 1, 0] - R[..., 0, 1]) / (4 * w)
    return torch.stack([x, y, z, w], -1)


PUSH_PITCH = math.radians(30.0)  # fingers forward-down (screened for reach from beside the waist)
PUSH_YAW_IN = math.radians(20.0)  # fingers turned inward toward the near corners
TIPS_LOCAL = torch.tensor([[0.16, 0.0, 0.029], [0.16, 0.0, -0.029]])  # index / middle fingertip in the palm frame
TIP_R = 0.008  # fingertip radius [m]
CORNER_IN = 0.015  # fingertip contact this far inside the near-face corners [m]
# push yaw feedback: each hand moves +-gain x lateral arm x sin(box turn) along the push. gain 1 puts the
# hands' line at the mirror angle of the turned face (the lagging corner gets pushed 2 x arm x sin ahead)
PUSH_FB_GAIN = 1.0
PUSH_FB_MAX = 0.025  # [m]


def _rotm(roll, pitch, yaw):
    q = quat_from_euler_xyz(torch.tensor([roll]), torch.tensor([pitch]), torch.tensor([yaw]))[0]
    x, y, z, w = q.tolist()
    return torch.tensor([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class PushExpert(_PlanarBase):
    """Hands start beside the waist; fingertips (30 deg down, turned inward) push the near-face
    corners and slide the box straight away (+x). A box rotated a little is squared up by the push.

    Pushing from in front of the box would need the palms inside the torso when the box sits in the
    rotation zone (checked with IK)."""

    def observe(self, box_pose: torch.Tensor):
        """Closed-loop correction (sim data generation; the box pose is privileged there): the gripper
        and the bare wrist push unevenly and a box that starts to turn keeps turning (expert failures
        all turn the same way, ~15 deg). Each step the hand on the lagging side is advanced in
        proportion to the box's turn, so the data shows the correction and a policy can learn it from
        the image. Without calls to observe() the push is open-loop (the real-robot rule-based path)."""
        from g1_box_flip.sim.yaw_expert import wrap90, yaw_of

        self.yaw_err = wrap90(yaw_of(box_pose[:, 3:]))

    def hands(self, progress, contact: bool):
        dev = self.c.device
        progress = torch.as_tensor(progress, device=dev).expand(self.c.shape[0])
        face_x = self.c[:, 0] - self.hd * torch.cos(self.phi0)
        gap = torch.full_like(face_x, -0.005 if contact else APPROACH_GAP)
        tip_x = face_x - gap + self.dx * progress
        cy = self.c[:, 1]
        e = getattr(self, "yaw_err", None)
        fb = torch.zeros_like(face_x) if (e is None or not contact) else \
            torch.clamp(PUSH_FB_GAIN * (self.hw - CORNER_IN) * torch.sin(e), -PUSH_FB_MAX, PUSH_FB_MAX)
        poses, quats = [], []
        for g, (side, sgn) in zip(hand_pair(), (("left", 1.0), ("right", -1.0))):
            R = _rotm(0.0, g.push_pitch, -sgn * PUSH_YAW_IN).to(dev)
            tips = torch.tensor(g.push_tips, device=dev) @ R.T  # tip offsets in the root frame
            front = tips[:, 0].max() + g.tip_r
            low = tips[:, 2].min() - g.tip_r
            tip_y = tips[:, 1].mean()
            palm_x = tip_x - front + sgn * fb  # box turned ccw (e > 0): its left corner lags, advance the left hand
            palm_y = cy + sgn * (self.hw - CORNER_IN) - tip_y
            palm_z = torch.zeros_like(face_x) + (self.table_z + 0.012) - low
            poses.append(torch.stack([palm_x, palm_y, palm_z], -1))
            q = quat_from_euler_xyz(torch.zeros(1, device=dev), torch.full((1,), g.push_pitch, device=dev),
                                    torch.full((1,), -sgn * PUSH_YAW_IN, device=dev))
            quats.append(q.expand(face_x.shape[0], 4))
        return torch.stack(poses, 1), torch.stack(quats, 1)


PULL_CONTACT_MAX_X = 0.37  # farthest squeeze contact (checked with IK) [m]
PULL_CONTACT_Z = 0.055  # squeeze contact height above the table: low, so table friction cannot pitch the box [m]
PULL_EDGE_IN = 0.015  # squeeze contact at least this far behind the near face [m]
# The pull also slides the box back toward the robot's centre line (y = 0), by up to this much: with
# one gripper and one bare wrist every squeeze drifts the box ~0.4 cm toward the bare side, which
# otherwise adds up to 10 cm over the four faces and puts the box out of reach (routine_sim, 12/17).
PULL_RECENTER_MAX = 0.06  # [m]


def pull_recenter(cy: torch.Tensor) -> torch.Tensor:
    """Lateral shift [m] the pull applies to a box centred at y = cy."""
    return torch.clamp(-cy, -PULL_RECENTER_MAX, PULL_RECENTER_MAX)


class PullExpert(_PlanarBase):
    """Squeeze the lateral faces (like the rotation primitive) as far out as the arms reach, and slide
    the box back toward the robot. Pressing on the top face and dragging was tried first: with the
    pull force at the top, the box tips toward the robot or the hands slip (5/32 in sim)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        top = self.table_z + self.h
        self.z = torch.minimum(torch.zeros_like(top) + (self.table_z + PULL_CONTACT_Z), top - 0.015)
        self.geoms = hand_pair()
        clearance = self.z - self.table_z - 0.015
        self.pitch = torch.stack([squeeze_pitch(clearance, g) for g in self.geoms], 1)  # (N, 2)
        near_x = self.c[:, 0] - self.hd * torch.cos(self.phi0)
        max_x = min(g.pull_max_x for g in self.geoms)  # both contacts at the same x: a collinear squeeze
        self.xc = torch.maximum(torch.minimum(self.c[:, 0] - 0.01, torch.full_like(top, max_x)), near_x + PULL_EDGE_IN)
        self.dy = pull_recenter(self.c[:, 1])

    def hands(self, progress, contact: bool, offset=None):
        dev = self.c.device
        n = self.c.shape[0]
        progress = torch.as_tensor(progress, device=dev).expand(n)
        if offset is None:
            offset = torch.full((n,), -SQUEEZE if contact else CLEAR, device=dev)
        center = torch.stack([self.xc + self.dx * progress, self.c[:, 1] + self.dy * progress, self.z], -1)
        zero = torch.zeros(n, device=dev)
        pos, quat = [], []
        for s, (g, sgn) in enumerate(zip(self.geoms, (1.0, -1.0))):
            p = self.pitch[:, s]
            fingers = torch.stack([torch.cos(p), zero, -torch.sin(p)], -1)
            out = (self.hw + offset + g.side_thick)[:, None]
            pos.append(center + sgn * self.ey * out - fingers * g.side_reach)
            quat.append(quat_from_euler_xyz(zero, p, zero))
        return torch.stack(pos, 1), torch.stack(quat, 1)

    def targets(self, t: float):
        # approach = close in to the faces, then squeeze; release = open back to the clearance
        phase, ph, s = self._phase(t)
        if ph == 1:
            n, dev = self.c.shape[0], self.c.device
            off = torch.lerp(torch.full((n,), CLEAR, device=dev), torch.full((n,), -SQUEEZE, device=dev), s)
            return (*self.hands(0.0, True, off), phase)
        return super().targets(t)
