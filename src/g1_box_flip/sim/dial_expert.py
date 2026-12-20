"""Scripted expert for the "dial turn" (torch only, no Isaac dependency).

The box stays at the reading distance (box centre ~0.33 m ahead of the pelvis): there the head camera
reads the near side face directly, so nothing has to be lifted, pushed or pulled. To bring the next
face to the front, the gripper arm's closed fingertips press on the box top, off its centre, and sweep
an arc about the centre; friction carries the box round like a dial. The other arm stays at the ready
pose.

Why not two hands on the side faces (sim/show_expert.py): squeezing the box needs it close to the body,
and turning it 90 deg there folds an arm into the torso (collision.py: every such demo, 6-18 cm). Here
the working arm is stretched forward the whole time (>= 7 cm off the body in the off-line scan, both
gripper sides, table 3-9 cm below the pelvis) and only one arm moves.

All quantities are in the robot root (pelvis) frame, batched over envs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from g1_box_flip.hands import hand_pair
from g1_box_flip.sim_config import CFG

from .yaw_expert import _smooth, quat_from_euler_xyz, slerp

PHASES = ("pre", "down", "sweep", "up", "retreat")
SWEEP = PHASES.index("sweep")


@dataclass
class DialTimeline:
    pre: float = 1.0
    down: float = 0.4
    sweep: float = 1.6
    up: float = 0.3
    retreat: float = 0.9

    def bounds(self) -> list[float]:
        t, out = 0.0, [0.0]
        for name in PHASES:
            t += getattr(self, name)
            out.append(t)
        return out

    @property
    def total(self) -> float:
        return self.bounds()[-1]


class DialExpert:
    """turn: signed turn of the box [rad] (+ = counter-clockwise from above). The fingertips touch the
    top at `radius` from the box centre, starting at angle a0 (pelvis frame, from +x) and sweeping by
    `turn` (+ overshoot, the box lags a little); press: how far below the top surface the fingertips are
    commanded (the arm's stiffness turns that into the normal force)."""

    def __init__(self, center, size, turn, table_z, ready_pos, ready_quat, timeline: DialTimeline,
                 radius: float = 0.05, a0: float | None = None, press: float = 0.012, hover: float = 0.04,
                 pitch: float = math.radians(75.0), hand_yaw: float | None = None, overshoot: float = 0.0):
        n, dev = center.shape[0], center.device
        self.c, self.size, self.turn = center, size, turn
        self.tz = table_z if torch.is_tensor(table_z) else torch.full((n,), float(table_z), device=dev)
        self.top = self.tz + size[:, 2]
        self.ready_pos, self.ready_quat, self.b = ready_pos, ready_quat, timeline.bounds()
        self.side = CFG.robot.hand_side
        self.arm = 0 if self.side == "left" else 1
        sg = 1.0 if self.side == "left" else -1.0
        self.g = hand_pair()[self.arm]
        self.r, self.press, self.hover, self.pitch, self.over = radius, press, hover, pitch, overshoot
        # the arc stays on the gripper arm's half of the top: it starts at the near corner on that side for a
        # turn that carries the contact outward-forward, at the far corner for the other direction
        d = torch.sign(turn)
        if a0 is None:
            mid = sg * math.pi / 2  # the middle of the arc: the gripper's side of the box
            self.a0 = mid - d * turn.abs() / 2
        else:
            self.a0 = torch.full((n,), float(a0), device=dev)
        self.hand_yaw = (-sg * math.radians(45.0)) if hand_yaw is None else hand_yaw
        self.q_hand = quat_from_euler_xyz(torch.zeros(n, device=dev), torch.full((n,), pitch, device=dev),
                                          torch.full((n,), self.hand_yaw, device=dev))
        cp, sp, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(self.hand_yaw), math.sin(self.hand_yaw)
        self.fingers = torch.tensor([cp * cy, cp * sy, -sp], device=dev)  # the hand's x axis
        self.last_phase = 0

    def _palm(self, ang: torch.Tensor, dz: torch.Tensor):
        """Palm target with the fingertips at angle `ang` on the arc, dz above the top surface."""
        tip = torch.stack([self.c[:, 0] + self.r * torch.cos(ang), self.c[:, 1] + self.r * torch.sin(ang), self.top + dz], -1)
        return tip - self.fingers * self.g.tip_reach

    def targets(self, t: float):
        b, n, dev = self.b, self.c.shape[0], self.c.device
        phase = next((i for i in range(5) if t < b[i + 1]), 5)
        self.last_phase = phase
        i = min(phase, 4)
        s = _smooth(torch.full((n,), (t - b[i]) / max(b[i + 1] - b[i], 1e-6), device=dev))
        full = lambda v: torch.full((n,), float(v), device=dev)  # noqa: E731
        a1 = self.a0 + self.turn * (1.0 + self.over)
        pos, quat = self.ready_pos.clone(), self.ready_quat.clone()
        if phase == 0:
            p1 = self._palm(self.a0, full(self.hover))
            pos[:, self.arm] = torch.lerp(self.ready_pos[:, self.arm], p1, s[:, None])
            quat[:, self.arm] = slerp(self.ready_quat[:, self.arm:self.arm + 1], self.q_hand[:, None], s[:, None])[:, 0]
            return pos, quat, phase
        quat[:, self.arm] = self.q_hand
        if phase == 1:
            pos[:, self.arm] = self._palm(self.a0, torch.lerp(full(self.hover), full(-self.press), s))
        elif phase == 2:
            pos[:, self.arm] = self._palm(torch.lerp(self.a0, a1, s), full(-self.press))
        elif phase == 3:
            pos[:, self.arm] = self._palm(a1, torch.lerp(full(-self.press), full(self.hover), s))
        else:
            s = s if phase == 4 else torch.ones_like(s)
            p0 = self._palm(a1, full(self.hover))
            pos[:, self.arm] = torch.lerp(p0, self.ready_pos[:, self.arm], s[:, None])
            quat[:, self.arm] = slerp(self.q_hand[:, None], self.ready_quat[:, self.arm:self.arm + 1], s[:, None])[:, 0]
        return pos, quat, phase
