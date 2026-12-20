"""Scripted expert for the "poke turn" (torch only, no Isaac dependency).

The gripper arm's closed fingertips push the box's near side straight ahead, off-centre on the gripper's
own side; the box turns on the table (away from the gripper: counter-clockwise for a right gripper) and
slides a little forward. The other arm stays at the ready pose. A point push off-centre turns a box by an
amount set by geometry, not by its weight.

It supplies the part of a quarter turn the two-hand grasp cannot: holding the box flat between the hands,
the arms stay clear of the body only for about +-25 deg of hand yaw (collision.py), so one grasp carries
the box 50 deg and this push adds the remaining ~40 deg before the next grasp (which squares up whatever
error is left).

All quantities are in the robot root (pelvis) frame, batched over envs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from g1_box_flip.hands import hand_pair
from g1_box_flip.sim_config import CFG

from .yaw_expert import _smooth, quat_from_euler_xyz, slerp

PHASES = ("pre", "push", "back", "retreat")


@dataclass
class PokeTimeline:
    pre: float = 0.9
    push: float = 0.9
    back: float = 0.3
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


def near_x(yaw: torch.Tensor, half: float, v: float) -> torch.Tensor:
    """x (box-centred) of the square's near boundary on the line y = v."""
    xs = torch.linspace(-1.5 * half, 0.0, 96, device=yaw.device)[None, :]
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    u, w = c * xs + s * v, -s * xs + c * v  # the points in the box frame
    inside = (u.abs() <= half) & (w.abs() <= half)
    first = torch.where(inside, xs.expand_as(inside), torch.full_like(u, 9.0)).min(-1).values
    return torch.where(first > 8.0, torch.zeros_like(first), first)


class PokeExpert:
    """length: how far the fingertips travel after touching [m]; lateral: the push line's offset from the
    box centre toward the gripper's side [m]."""

    def __init__(self, center, yaw, size, table_z, ready_pos, ready_quat, timeline: PokeTimeline,
                 length: float = 0.07, lateral: float = 0.04, standoff: float = 0.025, height: float = 0.05,
                 pitch: float = math.radians(30.0)):
        n, dev = center.shape[0], center.device
        self.n, self.b = n, timeline.bounds()
        self.ready_pos, self.ready_quat = ready_pos, ready_quat
        side = CFG.robot.hand_side
        self.arm = 0 if side == "left" else 1
        sg = 1.0 if side == "left" else -1.0
        g = hand_pair()[self.arm]
        tz = table_z if torch.is_tensor(table_z) else torch.full((n,), float(table_z), device=dev)
        half = float(size[0, 0]) / 2
        x0 = center[:, 0] + near_x(yaw, half, sg * lateral)
        y = center[:, 1] + sg * lateral
        tip_x = g.push_tips[0][0]
        off = torch.tensor([tip_x * math.cos(pitch), 0.0, -tip_x * math.sin(pitch)], device=dev)
        self.p_start = torch.stack([x0 - standoff, y, tz + height], -1) - off
        self.p_end = torch.stack([x0 + length, y, tz + height], -1) - off
        self.q_hand = quat_from_euler_xyz(torch.zeros(n, device=dev), torch.full((n,), pitch, device=dev), torch.zeros(n, device=dev))
        self.last_phase = 0

    def targets(self, t: float):
        b, n, dev = self.b, self.n, self.ready_pos.device
        phase = next((i for i in range(4) if t < b[i + 1]), 4)
        self.last_phase = phase
        i = min(phase, 3)
        s = _smooth(torch.full((n,), (t - b[i]) / max(b[i + 1] - b[i], 1e-6), device=dev))
        if phase >= 3 and phase == 4:
            s = torch.ones_like(s)
        pos, quat, a = self.ready_pos.clone(), self.ready_quat.clone(), self.arm
        if phase == 0:
            pos[:, a] = torch.lerp(self.ready_pos[:, a], self.p_start, s[:, None])
            quat[:, a] = slerp(self.ready_quat[:, a], self.q_hand, s)
        elif phase == 1:
            pos[:, a], quat[:, a] = torch.lerp(self.p_start, self.p_end, s[:, None]), self.q_hand
        elif phase == 2:
            pos[:, a], quat[:, a] = torch.lerp(self.p_end, self.p_start, s[:, None]), self.q_hand
        else:
            pos[:, a] = torch.lerp(self.p_start, self.ready_pos[:, a], s[:, None])
            quat[:, a] = slerp(self.q_hand, self.ready_quat[:, a], s)
        return pos, quat, phase


class SweepExpert:
    """Side sweep: the bare wrist (the arm without the gripper) points straight ahead beside the box's near
    end and moves sideways into it; the box turns away (counter-clockwise when the bare wrist is the left
    arm, i.e. a right gripper) and slides a little sideways. The arm stays in the posture of the two-hand
    grasp at zero yaw, which is clear of the body. lever: contact this far before the box centre [m];
    travel: sideways travel after touching [m]."""

    def __init__(self, center, yaw, size, table_z, ready_pos, ready_quat, timeline: PokeTimeline,
                 lever: float = 0.05, travel: float = 0.05, standoff: float = 0.03, height: float = 0.07):
        from .couple_expert import _side_y

        n, dev = center.shape[0], center.device
        self.n, self.b = n, timeline.bounds()
        self.ready_pos, self.ready_quat = ready_pos, ready_quat
        self.arm = 1 if CFG.robot.hand_side == "left" else 0  # the bare arm
        sg = 1.0 if self.arm == 0 else -1.0
        g = hand_pair()[self.arm]
        tz = table_z if torch.is_tensor(table_z) else torch.full((n,), float(table_z), device=dev)
        half = float(size[0, 0]) / 2
        x = torch.full((n,), -lever, device=dev)
        yb = _side_y(yaw, half, x, self.arm == 0)  # the box boundary on the bare arm's side at the contact x
        travel = travel if torch.is_tensor(travel) else torch.full((n,), float(travel), device=dev)
        px = center[:, 0] + x
        z = tz + height
        self.p_start = torch.stack([px, center[:, 1] + yb + sg * (g.side_thick + standoff), z], -1)
        self.p_end = torch.stack([px, center[:, 1] + yb + sg * (g.side_thick - travel), z], -1)
        self.q_hand = quat_from_euler_xyz(torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.zeros(n, device=dev))
        self.last_phase = 0

    targets = PokeExpert.targets
