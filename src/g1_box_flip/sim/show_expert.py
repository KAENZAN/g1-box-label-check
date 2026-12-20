"""Scripted expert for the "show the next face" primitive (torch only, no Isaac dependency).

One grasp per side face: the two hands squeeze the box's left / right faces, turn it until a face is
square to the robot, tilt it about its far bottom edge so that face looks at the head camera (the edge
never leaves the table: a slip drops the near side a few centimetres, not the box), hold for the read,
lower it, turn it on toward the next face and let go. Four of these read the four side faces.

Why not push the box out and pull it back: at the venue's 70 cm desk the arms do not reach the reading
distance at table height (docs/task_spec.md). Tilted, the hands are higher and closer.

Geometry of the tilt: the far bottom edge on the table is a hinge and the two squeeze contacts are a
pin through the box, so where the pin is fixes the tilt; no torque has to pass through the contacts.
The hands' own pitch follows the box only partly (pitch_follow), which keeps the wrists in range.

All quantities are in the robot root (pelvis) frame, batched over envs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .yaw_expert import CLEAR, YawExpert, _smooth, quat_from_euler_xyz, slerp, pinch_palm

from g1_box_flip.sim_config import CFG

_SHOW = CFG.raw["primitives"].get("show", {})
SHOW_HOME = (float(_SHOW.get("home_x", 0.195)),  # (x, y): y toward the gripper arm
             (-1.0 if CFG.robot.hand_side == "right" else 1.0) * float(_SHOW.get("home_y", 0.0)))
SHOW_READ_X = SHOW_HOME[0]  # the box is read where it is turned
SHOW_GRIP_BACK = float(_SHOW.get("grip_back", 0.055))
SHOW_TILT = math.radians(float(_SHOW.get("tilt_deg", 34.0)))
SHOW_SQUEEZE = float(_SHOW.get("squeeze", 0.025))
SHOW_GRIP_UP = _SHOW.get("grip_up", None)
# the box centre must be inside this zone for a grasp (pelvis frame): outside it the arms reach badly and can
# enter the body (12/19: both body-clearance failures were hands following a box pushed to x 0.38-0.47 m)
SHOW_ZONE_X = tuple(float(v) for v in _SHOW.get("zone_x", [SHOW_HOME[0] - 0.06, SHOW_HOME[0] + 0.045]))
SHOW_ZONE_Y = float(_SHOW.get("zone_y", 0.08))


def in_zone(x, y):
    """Works on floats and tensors."""
    return (x >= SHOW_ZONE_X[0]) & (x <= SHOW_ZONE_X[1]) & (abs(y) <= SHOW_ZONE_Y)

TILTED = (4, 5, 6)  # tilt, hold, lower: the hands must hold the pin exactly
PHASES = ("pre", "contact", "squeeze", "turn_in", "tilt", "hold", "lower", "turn_out", "release", "retreat")
HOLD = PHASES.index("hold")


@dataclass
class ShowTimeline:
    """Phase times [s]: the fastest the arms track within 3 rad/s (off-line IK, docs/show_face.md).
    Not scaled by primitives.timing_scale."""

    pre: float = 0.8
    contact: float = 0.6
    squeeze: float = 0.4
    turn_in: float = 1.0
    tilt: float = 0.9
    hold: float = 0.4
    lower: float = 0.9
    turn_out: float = 1.0
    release: float = 0.4
    retreat: float = 0.7

    def bounds(self) -> list[float]:
        t, out = 0.0, [0.0]
        for name in PHASES:
            t += getattr(self, name)
            out.append(t)
        return out

    @property
    def total(self) -> float:
        return self.bounds()[-1]


class ShowFaceExpert(YawExpert):
    """turn_in: signed turn that brings a face square to the robot; turn_out: further turn after the
    read (same sign convention, + = counter-clockwise from above). tilt: how far the near face is
    turned up [rad]; read_x: box-centre x the box is slid to on its far edge while tilted (None: stay);
    grip_back / grip_up: where the hands hold the side faces, toward the robot / above the middle [m]."""

    def __init__(self, center, box_yaw, size, turn_in, turn_out, table_z, ready_pos, ready_quat, timeline: ShowTimeline,
                 tilt: float = SHOW_TILT, read_x: float | None = SHOW_READ_X, grip_back: float = SHOW_GRIP_BACK,
                 grip_up: float | None = SHOW_GRIP_UP, pitch_follow: float = 0.5, squeeze: float = SHOW_SQUEEZE,
                 home_x: float | None = SHOW_HOME[0], read_y: float | None = None, home_y: float = SHOW_HOME[1], exact: bool = False,
                 pre_phi: torch.Tensor | None = None, keep: bool = False, recenter: bool = False,
                 rest_back: float = float(_SHOW.get("rest_back", 0.0))):
        super().__init__(center, box_yaw, size, turn_in + turn_out, table_z, ready_pos, ready_quat, timeline)
        k = torch.round((box_yaw - self.phi0) / (math.pi / 2)).long()
        self.hd = torch.where(torch.remainder(k, 2) == 0, size[:, 0], size[:, 1]) / 2
        self.tz = table_z if torch.is_tensor(table_z) else torch.full_like(center[:, 2], float(table_z))
        self.turn_in, self.turn_out = turn_in, turn_out
        self.turn_out_abs = (turn_out if torch.is_tensor(turn_out) else torch.full_like(center[:, 0], float(turn_out))).abs()
        self.tilt, self.read_x, self.grip_back, self.pitch_follow, self.sq = tilt, read_x, grip_back, pitch_follow, squeeze
        # pre_phi: the hands are already beside the box (CLEAR off the faces) at this orbit angle, left there by the
        # grasp before: they go round the box to the new start instead of in from the ready pose (that
        # straight move can clip a corner of the box and knock it away). keep: stay beside the box at the
        # end instead of returning to the ready pose.
        self.pre_phi, self.keep = pre_phi, keep
        if recenter and tilt != 0:
            raise ValueError("recenter requires a flat box")
        self.recenter = recenter
        # rest_back: during the turn out the box is slid this far toward the robot [m] (not on the last face, which
        # has no turn out). The next grasp starts 45 deg around the box with one hand between box and body; that
        # hand reaches its place only when the box is not beyond the reading spot, and the turn out lets the box
        # drift 1-3 cm forward.
        self.rest_back = rest_back
        self.pre_lift = float(_SHOW.get("pre_lift", 0.10))  # fingertips this far above the pinch height on the way round [m]
        # read_y: the lateral position at the read; exact: go to read_x even when that is closer than the
        # box is (the slide to the side that sets a rejected box apart uses both, with tilt 0)
        self.read_y, self.exact = (home_y if read_y is None else read_y), exact
        if grip_up is not None:
            self.z = center[:, 2] + grip_up
        self.b = timeline.bounds()
        # where the box is put down after the read: on the centre line, at home_x (None: where it was)
        self.c_end = center.clone()
        if home_x is not None:
            self.c_end[:, 0], self.c_end[:, 1] = home_x, home_y

    def held(self, phi: torch.Tensor, up: torch.Tensor, offset: torch.Tensor, after: bool = False, lift: torch.Tensor | None = None,
             progress: torch.Tensor | None = None, rest: torch.Tensor | None = None):
        """Palm targets with the hands' yaw phi and the tilt at fraction `up` (0 flat .. 1 full); after:
        on the way down / after the read (the box goes to c_end instead of back to where it was)."""
        n, dev = phi.shape[0], phi.device
        tilt = self.tilt * up
        cphi, sphi = torch.cos(phi), torch.sin(phi)
        side = torch.stack([-sphi, cphi, torch.zeros_like(phi)], -1)
        fwd = torch.stack([cphi, sphi, torch.zeros_like(phi)], -1)
        upv = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)
        ct, st = torch.cos(tilt)[:, None], torch.sin(tilt)[:, None]
        fwd_t, up_t = fwd * ct - upv * st, fwd * st + upv * ct  # the box's forward / up axes, tilted
        base = self.c_end if after else self.c
        c0 = base.clone()
        if rest is not None and self.rest_back:
            c0[:, 0] = c0[:, 0] - self.rest_back * rest * (self.turn_out_abs > 1e-3)
        if self.recenter:
            # Start at the measured box centre. Slide during turn_in instead of
            # jumping to home in the two short tilt/lower phases of a flat turn.
            if progress is not None:
                c0 = torch.lerp(self.c, self.c_end, progress[:, None])
        elif self.read_x is not None:  # slide on the far edge toward the reading distance and the centre line
            rx = torch.full_like(up, self.read_x)
            c0[:, 0] = torch.lerp(base[:, 0], rx if self.exact else torch.maximum(self.c[:, 0], rx), up)
            c0[:, 1] = torch.lerp(base[:, 1], torch.full_like(up, self.read_y), up)
        hz = (self.c[:, 2] - self.tz)[:, None]
        pivot = c0 + fwd * self.hd[:, None] - upv * hz
        c = pivot - fwd_t * self.hd[:, None] + up_t * hz
        dz = (self.z - self.c[:, 2])[:, None]
        pin = c + up_t * dz - fwd_t * self.grip_back  # the point of the box the two hands hold
        if lift is not None:  # hands raised by this much (going round the box above its top)
            pin = pin + upv * lift[:, None]
        pos, quat = [], []
        for s, (g, sgn) in enumerate(zip(self.hands, (1.0, -1.0))):
            p = self.pitch[:, s] + self.pitch_follow * tilt
            cp, sp = torch.cos(p)[:, None], torch.sin(p)[:, None]
            fingers = fwd * cp - upv * sp
            if g.pinch_toe > 0:
                pp, qq = pinch_palm(g, sgn, pin + sgn * side * (self.hw + offset)[:, None])
                pos.append(pp); quat.append(qq)
                continue
            out = (self.hw + offset + g.side_thick)[:, None]
            pos.append(pin + sgn * side * out - fingers * g.side_reach)
            quat.append(quat_from_euler_xyz(torch.zeros_like(phi), p, phi + sgn * g.toe))
        return torch.stack(pos, 1), torch.stack(quat, 1)

    def targets(self, t: float):
        b, n, dev = self.b, self.c.shape[0], self.c.device
        phase = next((i for i in range(10) if t < b[i + 1]), 10)
        self.last_phase = phase  # the IK lets the hands slide on the faces except while tilted (robot.ik.face_slide)
        i = min(phase, 9)
        s = _smooth(torch.full((n,), (t - b[i]) / max(b[i + 1] - b[i], 1e-6), device=dev))
        full = lambda v: torch.full((n,), float(v), device=dev)  # noqa: E731
        zero, one, lerp = full(0.0), full(1.0), torch.lerp
        phi_sq, phi_end = self.phi0 + self.turn_in, self.phi0 + self.turn_in + self.turn_out
        if phase == 0 and self.pre_phi is not None:
            # up, round the box above its top, down: the hands cannot clip the box whatever its yaw
            r = float(min(max((t - b[0]) / max(b[1] - b[0], 1e-6), 0.0), 1.0))
            lift = full(self.pre_lift * min(1.0, r / 0.25, (1.0 - r) / 0.25))
            return (*self.held(lerp(self.pre_phi, self.phi0, _smooth(full((r - 0.2) / 0.6))), zero, full(CLEAR), lift=lift), phase)
        if phase == 0:
            p1, q1 = self.held(self.phi0, zero, full(CLEAR))
            return lerp(self.ready_pos, p1, s[:, None, None]), slerp(self.ready_quat, q1, s[:, None].expand(-1, 2)), phase
        if phase == 1:
            return (*self.held(self.phi0, zero, lerp(full(CLEAR), full(0.005), s)), phase)
        if phase == 2:
            return (*self.held(self.phi0, zero, lerp(full(0.005), full(-self.sq), s)), phase)
        if phase == 3:
            return (*self.held(lerp(self.phi0, phi_sq, s), zero, full(-self.sq), progress=s), phase)
        if phase == 4:
            return (*self.held(phi_sq, s, full(-self.sq), progress=one), phase)
        if phase == 5:
            return (*self.held(phi_sq, one, full(-self.sq), progress=one), phase)
        if phase == 6:
            return (*self.held(phi_sq, 1 - s, full(-self.sq), after=True), phase)
        if phase == 7:
            return (*self.held(lerp(phi_sq, phi_end, s), zero, full(-self.sq), after=True, rest=s), phase)
        if phase == 8:
            return (*self.held(phi_end, zero, lerp(full(-self.sq), full(CLEAR), s), after=True, rest=one), phase)
        p0, q0 = self.held(phi_end, zero, full(CLEAR), after=True, rest=one)
        if self.keep:
            return p0, q0, phase
        s = s if phase == 9 else torch.ones_like(s)
        return lerp(p0, self.ready_pos, s[:, None, None]), slerp(q0, self.ready_quat, s[:, None].expand(-1, 2)), phase
