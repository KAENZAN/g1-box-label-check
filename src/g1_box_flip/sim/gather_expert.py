"""Scripted expert for "gather" (torch only, no Isaac dependency): one hand slides a box that was put down
away from the reading spot back to it, so the two-hand pinch (sim/show_expert.py) can take over.

The hand touches the box with its fingertip on the side away from the reading spot: it comes down behind the box (from above, so it cannot knock it), pushes it along the
straight line to the spot, lifts off and returns. The arm on the side of the contact point does it; the
other arm stays at the ready pose. The box may turn while it slides: the pinch squares it afterwards.

Measured 12/19 (scripts/gather_sim.py, 32 boxes put down anywhere in x 0.27-0.39 m, y +-0.24 m): 21 moved,
17 of them end within 4 cm of the reading spot, none fell, arms at least 6.7 cm from the body. Not reachable:
a box 4-9 cm on the robot's side of the spot (the hand would have to go between box and body) and a box
beyond about 0.37 m (the fingertip cannot get behind it). 4 boxes pushed from more than 0.17 m to the side
slipped forward off the fingertip to x 0.41-0.43 m, out of reach for a second try.

Two hands pulling together were ruled out off-line: with both fingertips on the far corners or behind the far
face the hands are 1-5 cm short already for a box at 0.36-0.39 m (scratch scans, 12/19).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from g1_box_flip.hands import hand_pair

from .show_expert import SHOW_HOME
from .yaw_expert import _smooth, quat_from_euler_xyz, slerp

PHASES = ("pre", "down", "push", "up", "retreat")


@dataclass
class GatherTimeline:
    pre: float = 1.2      # ready pose -> above the point behind the box (joint-space move, sim/free_motion.py)
    down: float = 0.5
    push: float = 2.0
    up: float = 0.6
    retreat: float = 1.0  # back to the ready pose (joint-space move)

    def bounds(self) -> list[float]:
        t, out = 0.0, [0.0]
        for name in PHASES:
            t += getattr(self, name)
            out.append(t)
        return out

    @property
    def total(self) -> float:
        return self.bounds()[-1]


class GatherExpert:
    def __init__(self, center, size, table_z, ready_pos, ready_quat, timeline: GatherTimeline,
                 home=SHOW_HOME, pitch: float = math.radians(40.0), end_pitch: float = math.radians(25.0), end_toe: float = 1.0,
                 height: float = 0.05, lift: float = 0.14,
                 standoff: float = 0.035, overshoot: float = 0.0, lead: float = 0.0):
        """center (N,3) box centre, pelvis frame. standoff: the fingertip comes down this far outside the box's
        circumscribed circle [m]; overshoot: push this much past the point where the centre reaches home."""
        n, dev = center.shape[0], center.device
        self.n, self.b = n, timeline.bounds()
        self.ready_pos, self.ready_quat = ready_pos, ready_quat
        tz = table_z if torch.is_tensor(table_z) else torch.full((n,), float(table_z), device=dev)
        hm = torch.tensor([home[0], home[1]], device=dev, dtype=center.dtype)
        d = hm[None, :] - center[:, :2]
        self.dist = d.norm(dim=-1)
        u = d / self.dist.clamp(min=1e-6)[:, None]
        half = size[:, 0] / 2
        r_out = half * math.sqrt(2.0) + standoff  # outside every corner, whatever the box's yaw
        start = center[:, :2] - u * r_out[:, None]
        # the fingertip touches a face (half away from the centre) or a corner: stop when a face contact has
        # brought the centre to home
        end = hm[None, :] - u * (half - overshoot)[:, None]
        # lead > 0 touches with the finger's side behind its tip on sideways pushes. Tried 0.04 against the box
        # slipping forward off the tip (4 of 21 boxes): no better (15/19 moved boxes arrive, 17/21 without).
        ahead = torch.stack([lead * u[:, 1].abs(), torch.zeros_like(u[:, 1])], -1)
        start, end = start + ahead, end + ahead
        self.arm = (start[:, 1] < 0).long()  # 0 left, 1 right: the arm on the contact point's side
        # The hand starts pointing straight ahead (that reaches far and sideways) and turns to the pinch yaw
        # (inward, elbow out) while it pushes: straight all the way the elbow ends 0-3 cm from the torso,
        # pinch yaw all the way the hand cannot get outside a box more than 0.12 m off the centre line.
        G = hand_pair()
        left = self.arm == 0
        f = lambda a, b: torch.where(left, torch.full((n,), float(a), device=dev), torch.full((n,), float(b), device=dev))  # noqa: E731
        self.tx, self.ty = f(G[0].pinch_tip[0], G[1].pinch_tip[0]), f(-G[0].pinch_tip[1], G[1].pinch_tip[1])
        self.yaw0, self.yaw1 = torch.zeros(n, device=dev), end_toe * f(-G[0].pinch_toe, G[1].pinch_toe)
        self.pit0, self.pit1 = torch.full((n,), pitch, device=dev), torch.full((n,), end_pitch, device=dev)
        z_lo, z_hi = tz + height, tz + height + lift
        self.t_above, self.t_start = torch.cat([start, z_hi[:, None]], -1), torch.cat([start, z_lo[:, None]], -1)
        self.t_end, self.t_end_up = torch.cat([end, z_lo[:, None]], -1), torch.cat([end, z_hi[:, None]], -1)
        self.p_above, self.q_hand = self._palm(self.t_above, torch.zeros(n, device=dev))
        self.last_phase = 0

    def _palm(self, tip, s):
        """Palm target that puts the fingertip on `tip` (N,3) with the hand orientation at push fraction s (N,)."""
        yaw, p = torch.lerp(self.yaw0, self.yaw1, s), torch.lerp(self.pit0, self.pit1, s)
        cy, sy, cp, sp = torch.cos(yaw), torch.sin(yaw), torch.cos(p), torch.sin(p)
        off = torch.stack([cy * self.tx * cp - sy * self.ty, sy * self.tx * cp + cy * self.ty, -self.tx * sp], -1)
        return tip - off, quat_from_euler_xyz(torch.zeros_like(yaw), p, yaw)

    def targets(self, t: float):
        b, n, dev = self.b, self.n, self.ready_pos.device
        phase = next((i for i in range(len(PHASES)) if t < b[i + 1]), len(PHASES) - 1)
        self.last_phase = phase
        s = _smooth(torch.full((n,), min(max((t - b[phase]) / max(b[phase + 1] - b[phase], 1e-6), 0.0), 1.0), device=dev))
        pos, quat = self.ready_pos.clone(), self.ready_quat.clone()
        idx = torch.arange(n, device=dev)
        rp, rq = self.ready_pos[idx, self.arm], self.ready_quat[idx, self.arm]
        zero, one = torch.zeros_like(s), torch.ones_like(s)
        if phase == 0:
            p, q = torch.lerp(rp, self.p_above, s[:, None]), slerp(rq, self.q_hand, s)
        elif phase == 1:
            p, q = self._palm(torch.lerp(self.t_above, self.t_start, s[:, None]), zero)
        elif phase == 2:
            p, q = self._palm(torch.lerp(self.t_start, self.t_end, s[:, None]), s)
        elif phase == 3:
            p, q = self._palm(torch.lerp(self.t_end, self.t_end_up, s[:, None]), one)
        else:
            pe, qe = self._palm(self.t_end_up, one)
            p, q = torch.lerp(pe, rp, s[:, None]), slerp(qe, rq, s)
        pos[idx, self.arm], quat[idx, self.arm] = p, q
        return pos, quat, phase
