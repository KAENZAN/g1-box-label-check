"""Scripted expert for the "show the front face" primitive (torch only, no Isaac dependency).

The head camera looks down ~48 deg and only sees the top face of a box lying on the table within
arm reach. To read a side face, the robot squeezes the lateral faces on the near half of the box and
pivots the box about its far bottom edge (which stays on the table), lifting the near face up toward
the camera; it holds the pose for reading and puts the box back down.

All quantities are in the robot root (pelvis) frame, batched over envs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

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

PHASES = ("pre", "contact", "squeeze", "tilt_up", "hold", "tilt_down", "release", "retreat")


def _timing_scale() -> float:
    from g1_box_flip.sim_config import CFG

    return float(getattr(CFG.primitives, "timing_scale", 1.0) or 1.0)


@dataclass
class TiltTimeline:
    pre: float = 1.2
    contact: float = 0.6
    squeeze: float = 0.4
    tilt_up: float = 1.6
    hold: float = 1.2
    tilt_down: float = 1.4
    release: float = 0.5
    retreat: float = 1.0

    def __post_init__(self):
        # slower reach / contact / release for the rate-limited arms (robot.max_joint_speed), all experts alike
        k = _timing_scale()
        for f in ('pre', 'contact', 'squeeze'):
            setattr(self, f, getattr(self, f) * k)

    def bounds(self) -> list[float]:
        t, out = 0.0, [0.0]
        for name in PHASES:
            t += getattr(self, name)
            out.append(t)
        return out

    @property
    def total(self) -> float:
        return self.bounds()[-1]


def _rot_about_axis(v: torch.Tensor, axis: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation of vectors v (N,K,3) about unit axes (N,3) by angles (N,)."""
    k = axis[:, None, :]
    c, s = torch.cos(ang)[:, None, None], torch.sin(ang)[:, None, None]
    return v * c + torch.cross(k.expand_as(v), v, dim=-1) * s + k * (k * v).sum(-1, keepdim=True) * (1 - c)


class TiltExpert:
    """One tilt-and-show per episode; synchronised timeline across envs, per-env geometry."""

    def __init__(
        self,
        center: torch.Tensor,  # (N,3) box centre at episode start
        box_yaw: torch.Tensor,  # (N,)
        size: torch.Tensor,  # (N,3)
        tilt: torch.Tensor,  # (N,) tilt angle [rad], near face goes up
        table_z: float,
        ready_pos: torch.Tensor,  # (N,2,3)
        ready_quat: torch.Tensor,  # (N,2,4)
        timeline: TiltTimeline,
        contact_frac: float = 0.5,  # contact this fraction of the half-depth toward the robot from the centre
        hand_follow: float = 0.5,  # fraction of the box tilt the hands pitch along
    ):
        self.hand_follow = hand_follow
        self.c = center
        self.phi0 = wrap90(box_yaw)
        k = torch.round((box_yaw - self.phi0) / (math.pi / 2)).long()
        lateral_is_y = torch.remainder(k, 2) == 0
        self.hw = torch.where(lateral_is_y, size[:, 1], size[:, 0]) / 2  # half-size along the squeeze axis
        self.hd = torch.where(lateral_is_y, size[:, 0], size[:, 1]) / 2  # half-depth (toward/away from robot)
        top = center[:, 2] + size[:, 2] / 2
        self.z = torch.minimum(torch.maximum(top - 0.035, torch.zeros_like(top) + (table_z + 0.065)), top - 0.015)
        clearance = self.z - table_z - 0.015
        r = math.hypot(HAND_BELOW, FINGERTIP_REACH)
        beta = math.atan2(HAND_BELOW, FINGERTIP_REACH)
        self.pitch = torch.clamp(torch.asin(torch.clamp(clearance / r, -1.0, 1.0)) - beta, 0.0, FINGER_PITCH)
        self.tilt = tilt
        self.fwd = torch.stack([torch.cos(self.phi0), torch.sin(self.phi0), torch.zeros_like(self.phi0)], -1)
        self.lat = torch.stack([-torch.sin(self.phi0), torch.cos(self.phi0), torch.zeros_like(self.phi0)], -1)
        # pivot: far bottom edge (a line along `lat`); we rotate about it
        self.pivot = torch.stack([center[:, 0], center[:, 1], torch.zeros_like(top) + table_z], -1) + self.fwd * self.hd[:, None]
        self.a = -contact_frac * self.hd  # contact offset along fwd from the centre
        self.ready_pos, self.ready_quat = ready_pos, ready_quat
        self.tl = timeline
        self.b = timeline.bounds()

    def palm_targets(self, offset: torch.Tensor, tilt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Palm-link targets for palm-surface offset from the lateral faces and current box tilt.

        The contact points ride on the box (rigid rotation about the pivot line); the hands pitch
        only by `hand_follow` x tilt, which keeps the wrists inside their limits. Thumb contacts are
        nearly point contacts, so the box can turn relative to the hands."""
        phi = self.phi0
        down = torch.tensor([0.0, 0.0, -1.0], device=phi.device)
        contact = torch.stack([self.c[:, 0], self.c[:, 1], self.z], -1) + self.fwd * self.a[:, None]
        # +tilt about +lat lifts the near side
        contact = self.pivot + _rot_about_axis((contact - self.pivot)[:, None], self.lat, tilt)[:, 0]
        hp = self.pitch + self.hand_follow * tilt
        fingers = self.fwd * torch.cos(hp)[:, None] + down * torch.sin(hp)[:, None]
        out = (self.hw + offset + PALM_THICKNESS)[:, None]
        left = contact + self.lat * out - fingers * PALM_REACH
        right = contact - self.lat * out - fingers * PALM_REACH
        q = quat_from_euler_xyz(torch.zeros_like(phi), hp, phi)
        return torch.stack([left, right], 1), torch.stack([q, q], 1)

    def box_pose(self, tilt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Nominal box centre and the near-face outward normal when tilted (for view checks)."""
        c = self.pivot[:, None] + _rot_about_axis((self.c - self.pivot)[:, None], self.lat, tilt)
        n = _rot_about_axis(-self.fwd[:, None], self.lat, tilt)
        return c[:, 0], n[:, 0]

    def targets(self, t: float) -> tuple[torch.Tensor, torch.Tensor, int]:
        b = self.b
        n, dev = self.c.shape[0], self.c.device
        last = len(PHASES) - 1
        phase = next((i for i in range(len(PHASES)) if t < b[i + 1]), len(PHASES))
        ph = min(phase, last)
        s = _smooth(torch.full((n,), (t - b[ph]) / max(b[ph + 1] - b[ph], 1e-6), device=dev))
        if phase == len(PHASES):
            s = torch.ones_like(s)
        full = lambda v: torch.full((n,), v, device=dev)  # noqa: E731
        zero = full(0.0)
        lerp = torch.lerp
        if ph == 0:
            p1, q1 = self.palm_targets(full(CLEAR), zero)
            return lerp(self.ready_pos, p1, s[:, None, None]), slerp(self.ready_quat, q1, s[:, None].expand(-1, 2)), phase
        if ph == 1:
            return (*self.palm_targets(lerp(full(CLEAR), full(0.005), s), zero), phase)
        if ph == 2:
            return (*self.palm_targets(lerp(full(0.005), full(-SQUEEZE), s), zero), phase)
        if ph == 3:
            return (*self.palm_targets(full(-SQUEEZE), self.tilt * s), phase)
        if ph == 4:
            return (*self.palm_targets(full(-SQUEEZE), self.tilt), phase)
        if ph == 5:
            return (*self.palm_targets(full(-SQUEEZE), self.tilt * (1 - s)), phase)
        if ph == 6:
            return (*self.palm_targets(lerp(full(-SQUEEZE), full(CLEAR), s), zero), phase)
        p0, q0 = self.palm_targets(full(CLEAR), zero)
        return lerp(p0, self.ready_pos, s[:, None, None]), slerp(q0, self.ready_quat, s[:, None].expand(-1, 2)), phase
