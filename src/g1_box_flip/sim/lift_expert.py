"""Scripted expert for the "lift and show" primitive (torch only, no Isaac dependency).

Reading a side face by pushing the box away needs the arms to reach far forward at table height, which
they cannot at the venue's 70 cm desk (docs/task_spec.md). The box is 300 g at most and may be lifted,
so the face is brought to the camera instead: the two hands squeeze the left / right faces as for a
rotation, lift the box, turn it square to the robot, tilt its near face up toward the head camera, hold
for the read, and put it back down square. One primitive reads one face; the hands stay within the
reach of the rotation.

All quantities are in the robot root (pelvis) frame, batched over envs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .yaw_expert import CLEAR, SQUEEZE, YawExpert, _free_timing_scale, _smooth, _timing_scale, quat_from_euler_xyz, slerp, tilt_of


@dataclass
class LiftTimeline:
    pre: float = 1.2
    contact: float = 0.6
    squeeze: float = 0.4
    lift: float = 1.2
    hold: float = 0.6
    lower: float = 1.2
    release: float = 0.5
    retreat: float = 1.0

    def __post_init__(self):
        k, kf = _timing_scale(), _free_timing_scale()
        for f in ("contact", "squeeze", "release"):
            setattr(self, f, getattr(self, f) * k)
        for f in ("pre", "retreat"):
            setattr(self, f, getattr(self, f) * kf)

    def bounds(self) -> list[float]:
        t, out = 0.0, [0.0]
        for d in (self.pre, self.contact, self.squeeze, self.lift, self.hold, self.lower, self.release, self.retreat):
            t += d
            out.append(t)
        return out

    @property
    def total(self) -> float:
        return self.bounds()[-1]


class LiftReadExpert(YawExpert):
    """delta: the turn that squares the box up (as the straighten stroke). read_x / read_h: where the box
    centre is held for the read (x ahead of the pelvis, height above the table); tilt: how far the near
    face is turned up toward the camera [rad]."""

    def __init__(self, center, box_yaw, size, delta, table_z, ready_pos, ready_quat, timeline: LiftTimeline,
                 read_x: float = 0.30, read_h: float = 0.20, tilt: float = math.radians(35.0), squeeze: float = SQUEEZE,
                 mode: str = "lift", grip_back: float = 0.0, edge_x: float | None = None, tilt_gain: float = 0.0):
        """mode 'lift': the box leaves the table and is carried to (read_x, read_h). mode 'edge': the box
        stays where it is and is tilted about its far bottom edge, which never leaves the table (a slip
        then drops the near side a few centimetres instead of the whole box); edge_x: while tilting, the box is
        also slid forward on that edge until its centre is at this x, where the head camera sees the
        whole label (closer, the face is under the image's lower border), and slid back while lowering. grip_back: the hands hold
        the box this far toward the robot from the middle of the side faces [m]."""
        super().__init__(center, box_yaw, size, delta, table_z, ready_pos, ready_quat, timeline)
        self.mode, self.grip_back, self.edge_x = mode, grip_back, edge_x
        # closed loop on the box's tilt (observe()): the box turns a little in the squeeze, so the tilt the
        # hands command and the tilt the box reaches differ by up to +-15 deg, and a cube past 45 deg on
        # its edge falls over. The correction is added to the commanded tilt.
        self.corr, self.tilt_gain = torch.zeros_like(center[:, 0]), tilt_gain
        self._want = None
        k = torch.round((box_yaw - self.phi0) / (math.pi / 2)).long()
        self.hd = torch.where(torch.remainder(k, 2) == 0, size[:, 0], size[:, 1]) / 2
        tz = table_z if torch.is_tensor(table_z) else torch.full_like(center[:, 2], float(table_z))
        self.c_read = torch.stack([torch.full_like(tz, read_x), torch.zeros_like(tz), tz + read_h], -1)
        self.tilt, self.sq, self.table_z_t = tilt, squeeze, tz

    def held(self, c: torch.Tensor, phi: torch.Tensor, tilt: torch.Tensor, offset: torch.Tensor):
        """Palm targets with the box centre at c, the hands' yaw phi, the box tilted by `tilt` about the
        hand-to-hand axis (near face up)."""
        cphi, sphi = torch.cos(phi), torch.sin(phi)
        side = torch.stack([-sphi, cphi, torch.zeros_like(phi)], -1)
        fwd = torch.stack([cphi, sphi, torch.zeros_like(phi)], -1)
        up = torch.tensor([0.0, 0.0, 1.0], device=c.device).expand_as(side)
        ct, st = torch.cos(tilt)[:, None], torch.sin(tilt)[:, None]
        fwd_t, up_t = fwd * ct - up * st, fwd * st + up * ct  # the box's forward / up axes after the tilt
        dz = (self.z - self.c[:, 2])[:, None]  # contact height above the box centre
        pos, quat = [], []
        for s, (g, sgn) in enumerate(zip(self.hands, (1.0, -1.0))):
            p = self.pitch[:, s]
            cp, sp = torch.cos(p)[:, None], torch.sin(p)[:, None]
            out = (self.hw + offset + g.side_thick)[:, None]
            fingers = fwd_t * cp - up_t * sp
            pos.append(c + up_t * dz - fwd_t * self.grip_back + sgn * side * out - fingers * g.side_reach)
            quat.append(quat_from_euler_xyz(torch.zeros_like(phi), p + tilt, phi))
        return torch.stack(pos, 1), torch.stack(quat, 1)

    def targets(self, t: float):
        b, n, dev = self.b, self.c.shape[0], self.c.device
        phase = next((i for i in range(8) if t < b[i + 1]), 8)
        i = min(phase, 7)
        s = _smooth(torch.full((n,), (t - b[i]) / max(b[i + 1] - b[i], 1e-6), device=dev))
        full = lambda v: torch.full((n,), float(v), device=dev)  # noqa: E731
        zero = full(0.0)
        phi_end = self.phi0 + self.delta
        lerp = torch.lerp
        if phase == 0:
            p1, q1 = self.held(self.c, self.phi0, zero, full(CLEAR))
            return lerp(self.ready_pos, p1, s[:, None, None]), slerp(self.ready_quat, q1, s[:, None].expand(-1, 2)), phase
        if phase == 1:
            return (*self.held(self.c, self.phi0, zero, lerp(full(CLEAR), full(0.005), s)), phase)
        if phase == 2:
            return (*self.held(self.c, self.phi0, zero, lerp(full(0.005), full(-self.sq), s)), phase)
        if phase in (3, 4, 5):
            # up first, then forward / turn / tilt; on the way down the tilt and the turn are undone first
            a = s if phase == 3 else (torch.ones_like(s) if phase == 4 else 1 - s)
            if self.mode == "edge":  # square the box up flat on the table, then tilt it about its far bottom edge
                turn = _smooth(torch.clamp(a / 0.35, 0, 1))
                up = _smooth(torch.clamp((a - 0.35) / 0.65, 0, 1))
                self._want = full(self.tilt) * up if phase in (3, 4) else None
                tilt = (full(self.tilt) + self.corr) * up
                phi = lerp(self.phi0, phi_end, turn)
                fwd = torch.stack([torch.cos(phi), torch.sin(phi), torch.zeros_like(phi)], -1)
                hz = (self.c[:, 2] - self.table_z_t)[:, None]
                ct, st = torch.cos(tilt)[:, None], torch.sin(tilt)[:, None]
                upv = torch.tensor([0.0, 0.0, 1.0], device=dev).expand_as(fwd)
                c0 = self.c.clone()
                if self.edge_x is not None:
                    c0[:, 0] = lerp(self.c[:, 0], torch.maximum(self.c[:, 0], full(self.edge_x)), up)
                    c0[:, 1] = lerp(self.c[:, 1], self.c[:, 1] * 0.0, up)
                pivot = c0 + fwd * self.hd[:, None] - upv * hz
                # centre = pivot + R(tilt) (-hd, +hz): forward and up axes tilted as in held()
                c = pivot - (fwd * ct - upv * st) * self.hd[:, None] + (fwd * st + upv * ct) * hz
                return (*self.held(c, phi, tilt, full(-self.sq)), phase)
            up = _smooth(torch.clamp(a / 0.6, 0, 1))
            rest = _smooth(torch.clamp((a - 0.25) / 0.75, 0, 1))
            c = self.c.clone()
            c[:, 2] = lerp(self.c[:, 2], self.c_read[:, 2], up)
            c[:, :2] = lerp(self.c[:, :2], self.c_read[:, :2], rest[:, None])
            return (*self.held(c, lerp(self.phi0, phi_end, rest), full(self.tilt) * rest, full(-self.sq)), phase)
        if phase == 6:
            return (*self.held(self.c_down(), phi_end, zero, lerp(full(-self.sq), full(CLEAR), s)), phase)
        p0, q0 = self.held(self.c_down(), phi_end, zero, full(CLEAR))
        s = s if phase == 7 else torch.ones_like(s)
        return lerp(p0, self.ready_pos, s[:, None, None]), slerp(q0, self.ready_quat, s[:, None].expand(-1, 2)), phase

    def c_down(self) -> torch.Tensor:
        return self.c

    def observe(self, box_pose: torch.Tensor, limit: float = math.radians(20.0)) -> None:
        """box_pose (N,7) pos + quat xyzw, once per control step: steer the commanded tilt so the box
        itself reaches the wanted tilt (privileged in the sim demos; the policy sees it in the image)."""
        if self._want is None or self.tilt_gain <= 0:
            return
        err = self._want - tilt_of(box_pose[:, 3:])
        self.corr = torch.clamp(self.corr + self.tilt_gain * err * (self._want > math.radians(8.0)), -limit, limit)
