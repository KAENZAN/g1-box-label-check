"""Batched scripted expert for the yaw primitive (torch only; no Isaac dependency, so it also runs
on the real-robot side with a detected box pose): squeeze the box between both palms, rotate
it about the vertical axis, release, return to the ready pose.

All quantities are in the robot root (pelvis) frame, batched over envs with torch.
The palm targets are for the *palm link* origin; PALM_* constants map the box face to it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from g1_box_flip.hands import hand_pair, squeeze_pitch

# Dex3 values, kept for the retired tilt expert; the experts below take each arm's geometry from hands.py.
PALM_THICKNESS = 0.05  # palm-link origin to the folded thumb's outer surface along the palm normal [m]
PALM_REACH = 0.07  # palm-link origin to the thumb contact along the fingers [m]
FINGER_PITCH = math.radians(30.0)  # max finger tilt down; frees reach, keeps squeeze direction
FINGERTIP_REACH = 0.14  # palm-link origin to fingertips [m]
HAND_BELOW = 0.04  # lowest finger surface below the palm centre at zero tilt (middle finger) [m]
CLEAR = 0.06  # palm surface clearance before contact / after release [m]
SQUEEZE = 0.015  # commanded penetration into the face [m] (position error -> squeeze force)


def _timing_scale() -> float:
    from g1_box_flip.sim_config import CFG

    return float(getattr(CFG.primitives, "timing_scale", 1.0) or 1.0)


def _free_timing_scale() -> float:
    """Reach and retreat (free space, joint-space moves): primitives.timing_scale_free, default timing_scale."""
    from g1_box_flip.sim_config import CFG

    v = getattr(CFG.primitives, "timing_scale_free", None)
    return float(v) if v else _timing_scale()


@dataclass
class Timeline:
    pre: float = 1.2
    contact: float = 0.6
    squeeze: float = 0.4
    rotate: float = 1.8
    release: float = 0.5
    retreat: float = 1.0

    def __post_init__(self):
        # contact phases slower for a gentle touch (primitives.timing_scale); reach and retreat at
        # primitives.timing_scale_free (joint-space moves, well under robot.max_joint_speed at 1.0)
        k, kf = _timing_scale(), _free_timing_scale()
        for f in ('contact', 'squeeze', 'release'):
            setattr(self, f, getattr(self, f) * k)
        for f in ('pre', 'retreat'):
            setattr(self, f, getattr(self, f) * kf)

    def bounds(self) -> list[float]:
        t, out = 0.0, [0.0]
        for d in (self.pre, self.contact, self.squeeze, self.rotate, self.release, self.retreat):
            t += d
            out.append(t)
        return out

    @property
    def total(self) -> float:
        return self.bounds()[-1]


def quat_from_euler_xyz(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """xyzw quaternion of R = Rz(yaw) Ry(pitch) Rx(roll) (same convention as Isaac Lab)."""
    cr, sr = torch.cos(roll / 2), torch.sin(roll / 2)
    cp, sp = torch.cos(pitch / 2), torch.sin(pitch / 2)
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    w = cy * cr * cp + sy * sr * sp
    x = cy * sr * cp - sy * cr * sp
    y = cy * cr * sp + sy * sr * cp
    z = sy * cr * cp - cy * sr * sp
    return torch.stack([x, y, z, w], -1)


def wrap90(a: torch.Tensor) -> torch.Tensor:
    """Wrap an angle (rad) into [-pi/4, pi/4): faces repeat every 90 deg."""
    return torch.remainder(a + math.pi / 4, math.pi / 2) - math.pi / 4


def yaw_of(quat_xyzw: torch.Tensor) -> torch.Tensor:
    x, y, z, w = quat_xyzw.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def tilt_of(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Angle between the box z axis and world z (rad)."""
    x, y, z, w = quat_xyzw.unbind(-1)
    zz = 1 - 2 * (x * x + y * y)
    return torch.acos(torch.clamp(zz, -1.0, 1.0))


def slerp(q0: torch.Tensor, q1: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Batched slerp for (..., 4) quaternions with interpolation factor s of shape (...)."""
    d = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(d < 0, -q1, q1)
    d = d.abs().clamp(max=1.0)
    theta = torch.acos(d)
    sin_t = torch.sin(theta)
    s = s[..., None]
    small = sin_t < 1e-4
    w0 = torch.where(small, 1 - s, torch.sin((1 - s) * theta) / sin_t.clamp(min=1e-8))
    w1 = torch.where(small, s, torch.sin(s * theta) / sin_t.clamp(min=1e-8))
    out = w0 * q0 + w1 * q1
    return out / out.norm(dim=-1, keepdim=True)


def _smooth(s: torch.Tensor) -> torch.Tensor:
    s = torch.clamp(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


def pinch_palm(g, sgn: float, point: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Palm-frame target that puts the hand's inner fingertip on `point` (N,3), the hand at its fixed pinch
    yaw (turned inward, whatever the box's yaw) and pitch. sgn: +1 left hand, -1 right hand. The arms then
    stay in front of the body with the elbows out over the whole +-45 deg of a turn (collision.py scan)."""
    n = point.shape[0]
    yaw = torch.full((n,), -sgn * g.pinch_toe, device=point.device)
    p = torch.full((n,), g.pinch_pitch, device=point.device)
    tx, ty = g.pinch_tip[0], -sgn * g.pinch_tip[1]
    cy, sy, cp, sp = torch.cos(yaw), torch.sin(yaw), torch.cos(p), torch.sin(p)
    tip = torch.stack([cy * tx * cp - sy * ty, sy * tx * cp + cy * ty, -tx * sp], -1)  # Rz(yaw) Ry(p) (tx, ty, 0)
    return point - tip, quat_from_euler_xyz(torch.zeros_like(yaw), p, yaw)


class YawExpert:
    """One yaw stroke per episode, synchronised timeline across envs, per-env geometry."""

    def __init__(
        self,
        center: torch.Tensor,  # (N,3) box centre at episode start
        box_yaw: torch.Tensor,  # (N,)
        size: torch.Tensor,  # (N,3) lx, ly, lz
        delta: torch.Tensor,  # (N,) signed stroke angle, + = counter-clockwise seen from above
        table_z,  # float or (N,) tensor, table top in the pelvis frame
        ready_pos: torch.Tensor,  # (N,2,3) palm-link ready positions
        ready_quat: torch.Tensor,  # (N,2,4)
        timeline: Timeline,
    ):
        self.c = center
        # Grip the pair of faces that keeps the stroke centred on the robot axis: the face angle at
        # mid-stroke is in [-45, 45) deg. A second 40 deg stroke then starts at about -50 deg on the
        # next pair of faces instead of +40 deg on the same pair (which would end out of reach).
        self.phi0 = wrap90(box_yaw + delta / 2) - delta / 2
        k = torch.round((box_yaw - self.phi0) / (math.pi / 2)).long()
        lateral_is_y = torch.remainder(k, 2) == 0
        self.hw = torch.where(lateral_is_y, size[:, 1], size[:, 0]) / 2
        top = center[:, 2] + size[:, 2] / 2
        # Contact a little below the top edge, kept >= 6.5 cm above the table and >= 1.5 cm below the top.
        self.z = torch.minimum(torch.maximum(top - 0.035, torch.zeros_like(top) + (table_z + 0.065)), top - 0.015)
        # Tilt each hand down for reach, keeping its lowest point >= 1.5 cm above the table.
        self.hands = hand_pair()
        clearance = self.z - table_z - 0.015
        self.pitch = torch.stack([squeeze_pitch(clearance, g) for g in self.hands], 1)  # (N, 2) left, right
        self.delta = delta
        self.ready_pos, self.ready_quat = ready_pos, ready_quat
        self.tl = timeline
        self.b = timeline.bounds()

    def palm_targets(self, phi: torch.Tensor, offset: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Palm-frame targets for hand yaw `phi` and contact-surface offset `offset` from the faces."""
        cphi, sphi = torch.cos(phi), torch.sin(phi)
        side = torch.stack([-sphi, cphi, torch.zeros_like(phi)], -1)  # outward normal of the left face
        contact_c = torch.stack([self.c[:, 0], self.c[:, 1], self.z], -1)
        pos, quat = [], []
        for s, (g, sgn) in enumerate(zip(self.hands, (1.0, -1.0))):
            p = self.pitch[:, s]
            cp, sp = torch.cos(p), torch.sin(p)
            fingers = torch.stack([cphi * cp, sphi * cp, -sp], -1)
            if g.pinch_toe > 0:
                pp, qq = pinch_palm(g, sgn, contact_c + sgn * side * (self.hw + offset)[:, None])
                pos.append(pp); quat.append(qq)
                continue
            out = (self.hw + offset + g.side_thick)[:, None]
            pos.append(contact_c + sgn * side * out - fingers * g.side_reach)
            quat.append(quat_from_euler_xyz(torch.zeros_like(phi), p, phi + sgn * g.toe))
        return torch.stack(pos, 1), torch.stack(quat, 1)

    def targets(self, t: float) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Palm-link targets at time t; also returns the phase index (0..5, 6 = done)."""
        b = self.b
        n = self.c.shape[0]
        dev = self.c.device
        phase = next((i for i in range(6) if t < b[i + 1]), 6)
        s = _smooth(torch.full((n,), (t - b[min(phase, 5)]) / max(b[min(phase, 5) + 1] - b[min(phase, 5)], 1e-6), device=dev))
        phi_end = self.phi0 + self.delta
        lerp = torch.lerp
        if phase == 0:
            p1, q1 = self.palm_targets(self.phi0, torch.full((n,), CLEAR, device=dev))
            pos = lerp(self.ready_pos, p1, s[:, None, None])
            quat = slerp(self.ready_quat, q1, s[:, None].expand(-1, 2))
            return pos, quat, phase
        if phase == 1:
            off = lerp(torch.full((n,), CLEAR, device=dev), torch.full((n,), 0.005, device=dev), s)
            return (*self.palm_targets(self.phi0, off), phase)
        if phase == 2:
            off = lerp(torch.full((n,), 0.005, device=dev), torch.full((n,), -SQUEEZE, device=dev), s)
            return (*self.palm_targets(self.phi0, off), phase)
        if phase == 3:
            phi = lerp(self.phi0, phi_end, s)
            return (*self.palm_targets(phi, torch.full((n,), -SQUEEZE, device=dev)), phase)
        if phase == 4:
            off = lerp(torch.full((n,), -SQUEEZE, device=dev), torch.full((n,), CLEAR, device=dev), s)
            return (*self.palm_targets(phi_end, off), phase)
        p0, q0 = self.palm_targets(phi_end, torch.full((n,), CLEAR, device=dev))
        s = s if phase == 5 else torch.ones_like(s)
        pos = lerp(p0, self.ready_pos, s[:, None, None])
        quat = slerp(q0, self.ready_quat, s[:, None].expand(-1, 2))
        return pos, quat, phase
