"""Scripted expert for the "couple turn" (torch only, no Isaac dependency).

Both hands keep pointing forward (their heading never follows the box) and touch the box with a point
each: one on the box's left side near its near end, one on its right side near its far end (or the
mirror image). Moving the two points round the box centre is a pure couple: the box turns in place on
the table. Because the contacts are points, a stroke can start at any box yaw, so a quarter turn is
two or three short strokes and no arm ever has to fold back toward the body (sim/show_expert.py needs
a 90 deg window per grasp, and that puts an elbow 6-18 cm inside the torso; collision.py).

The turning force is the hands' normal force on the box, not a friction ratio: a heavier box or a
grippier cloth only needs more push. The box stays flat on the table at the reading distance.

All quantities are in the robot root (pelvis) frame, batched over envs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from g1_box_flip.sim_config import CFG

from .yaw_expert import _smooth, quat_from_euler_xyz, slerp

PHASES = ("pre", "close", "turn", "open", "retreat")
# each hand is a straight edge along its x axis: (start, end) of the edge in the palm frame T [m]; the
# edge is side_thick (hands.py) from the T origin. Dex1: the gripper housing and finger roots; bare: the wrist link.
EDGE = {"dex1": (0.0, 0.10), "bare": (-0.06, 0.0)}


@dataclass
class CoupleTimeline:
    pre: float = 0.9
    close: float = 0.35
    turn: float = 0.9
    open: float = 0.25
    retreat: float = 0.8

    def bounds(self) -> list[float]:
        t, out = 0.0, [0.0]
        for name in PHASES:
            t += getattr(self, name)
            out.append(t)
        return out

    @property
    def total(self) -> float:
        return self.bounds()[-1]


def _side_y(yaw: torch.Tensor, half: float, u: torch.Tensor, left: bool) -> torch.Tensor:
    """y (box-centred) of the square's boundary at x = u, on the left (+y) or right (-y) side."""
    best = torch.full_like(u, -1e9)
    for k in range(4):  # the four faces: |n.p| = half; on the face, p = n*half + t*s, |s| <= half
        a = yaw + k * math.pi / 2
        nx, ny = torch.cos(a), torch.sin(a)
        tx, ty = -ny, nx
        s = (u - nx * half) / torch.where(tx.abs() < 1e-6, torch.full_like(tx, 1e-6), tx)
        y = ny * half + ty * s
        ok = s.abs() <= half + 1e-6
        y = y if left else -y
        best = torch.where(ok & (y > best), y, best)
    return best if left else -best


class CoupleExpert:
    """turn: signed turn of this stroke [rad] (+ = counter-clockwise from above), |turn| <= ~45 deg.
    The near hand's edge ends `gap_x` before the box centre line, the far hand's edge starts `gap_x` past it
    (so the two pushes are offset along x: a couple). During the stroke each edge's inner end follows the
    box point it started at; sideways, each hand is placed where its whole edge just touches the box at
    the current yaw, minus `squeeze`. The bare wrist is the near hand, the gripper the far one (reach)."""

    def __init__(self, center, yaw, size, turn, table_z, ready_pos, ready_quat, timeline: CoupleTimeline,
                 gap_x: float = 0.005, squeeze: float = 0.012, open_gap: float = 0.035, height: float = 0.10):
        from g1_box_flip.hands import hand_pair

        n, dev = center.shape[0], center.device
        self.c, self.yaw, self.turn, self.n = center, yaw, turn, n
        self.tz = table_z if torch.is_tensor(table_z) else torch.full((n,), float(table_z), device=dev)
        self.ready_pos, self.ready_quat, self.b = ready_pos, ready_quat, timeline.bounds()
        self.g = hand_pair()
        self.kind = [g.name for g in self.g]
        self.half = float(size[0, 0]) / 2
        d = torch.sign(turn)  # ccw: left hand near, right hand far; cw: mirrored
        self.near = [d > 0, d < 0]  # per arm (left, right): is it the near hand
        self.squeeze, self.gap, self.h, self.gap_x = squeeze, open_gap, height, gap_x
        self.q_hand = quat_from_euler_xyz(torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.zeros(n, device=dev))[:, None].expand(n, 2, 4).contiguous()
        # the box point each edge's inner end starts at (box-centred): x = -+gap_x, y on the boundary
        self.ref = []
        for i in range(2):
            x = torch.where(self.near[i], torch.full((n,), -gap_x, device=dev), torch.full((n,), gap_x, device=dev))
            self.ref.append(torch.stack([x, _side_y(yaw, self.half, x, i == 0)], -1))
        self.last_phase = 0

    def _palms(self, ang: torch.Tensor, out: torch.Tensor):
        """Palm targets with the box turned by ang; `out`: + away from the box, - into it."""
        ca, sa = torch.cos(ang), torch.sin(ang)
        pos = torch.zeros(self.n, 2, 3, device=ang.device)
        ext = self.half * (torch.cos(self.yaw + ang).abs() + torch.sin(self.yaw + ang).abs())  # the box's half extent along x
        for i, k in enumerate(self.kind):
            e0, e1 = EDGE[k]
            x_ref = self.ref[i][:, 0] * ca - self.ref[i][:, 1] * sa  # where the edge's inner end is now
            tx = torch.where(self.near[i], x_ref - e1, x_ref - e0)  # T origin x, box-centred
            best = torch.full((self.n,), -1e9, device=ang.device)
            for f in torch.linspace(0, 1, 9):
                xs = tx + e0 + (e1 - e0) * float(f)
                y = _side_y(self.yaw + ang, self.half, xs.clamp(-ext + 1e-4, ext - 1e-4), i == 0)
                y = y if i == 0 else -y
                best = torch.where((xs.abs() <= ext) & (y > best), y, best)
            best = torch.where(best < -1e8, torch.zeros_like(best), best)
            sgn = 1.0 if i == 0 else -1.0
            pos[:, i, 0] = self.c[:, 0] + tx
            pos[:, i, 1] = self.c[:, 1] + sgn * (best + self.g[i].side_thick + out)
            pos[:, i, 2] = self.tz + self.h
        return pos

    def targets(self, t: float):
        b, n, dev = self.b, self.n, self.c.device
        phase = next((i for i in range(5) if t < b[i + 1]), 5)
        self.last_phase = phase
        i = min(phase, 4)
        s = _smooth(torch.full((n,), (t - b[i]) / max(b[i + 1] - b[i], 1e-6), device=dev))
        full = lambda v: torch.full((n,), float(v), device=dev)  # noqa: E731
        zero = torch.zeros(n, device=dev)
        if phase == 0:
            p1 = self._palms(zero, full(self.gap))
            return torch.lerp(self.ready_pos, p1, s[:, None, None]), slerp(self.ready_quat, self.q_hand, s[:, None].expand(n, 2)), phase
        if phase == 1:
            return self._palms(zero, torch.lerp(full(self.gap), full(-self.squeeze), s)), self.q_hand, phase
        if phase == 2:
            return self._palms(self.turn * s, full(-self.squeeze)), self.q_hand, phase
        if phase == 3:
            return self._palms(self.turn, torch.lerp(full(-self.squeeze), full(self.gap), s)), self.q_hand, phase
        s = s if phase == 4 else torch.ones_like(s)
        p0 = self._palms(self.turn, full(self.gap))
        return torch.lerp(p0, self.ready_pos, s[:, None, None]), slerp(self.q_hand, self.ready_quat, s[:, None].expand(n, 2)), phase
