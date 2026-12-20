"""Arm joint commands for a scripted expert, shared by the sim demos and the real robot.

The experts give Cartesian palm targets. Tracking them with IK every control step is right while the
hands touch the box, but in the free-space reach (ready pose -> beside the box, the first phase) and
retreat (back to the ready pose, the last phase) a straight Cartesian line makes the joints race (elbow
up to 10 rad/s) and lets the IK jump to another branch (up to 1.8 rad in one 33 ms step, 12/18). The
real arms are rate-limited (robot.max_joint_speed), so they would sweep slowly through such a jump and
knock the box. Here the reach and the retreat are smoothstep moves in joint space instead: to the IK
solution at the end of the reach (found by tracking the reach once, off-line), and back to the joint
configuration the primitive started from.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def smoothstep(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


class ExpertJointPlan:
    """solve(pos, quat, q_prev) -> q: batched tracking IK (arrays (N,14)). q_ready: the arms' joint
    configuration at the start (the retreat goes back there)."""

    def __init__(self, expert, timeline, solve: Callable, q_ready: np.ndarray, fps: float,
                 solve_reach: Callable | None = None):
        """solve_reach: the IK used to find the end of the reach (default solve), e.g. without a
        per-step joint limit; solve tracks the targets while touching the box."""
        self.solve, self.fps = solve, fps
        self.solve_reach = solve_reach or solve
        self.b = timeline.bounds()
        self.ret_ph = len(self.b) - 2
        self.q_ready = np.array(q_ready, dtype=np.float64, copy=True)
        self.q_ret0 = None
        self.replan(expert, self.q_ready, 0.0)

    def replan(self, expert, q_now: np.ndarray, t_now: float):
        """(Re)plan the rest of the reach from q_now at t_now, e.g. after the box moved."""
        self.expert = expert
        q = np.array(q_now, dtype=np.float64, copy=True)
        t_end = self.b[1]
        for k in range(int(round(t_now * self.fps)), int(np.ceil(t_end * self.fps)) + 1):
            p, qu, _ = expert.targets(min(k / self.fps, t_end - 1e-4))
            q = self.solve_reach(p, qu, q)
        self.q_reach0, self.q_reach1, self.t_reach0 = np.array(q_now, dtype=np.float64, copy=True), q, t_now

    def command(self, t: float, q_prev: np.ndarray):
        """(q (N,14), target pos, target quat, phase) at time t; q_prev: the last command."""
        p, qu, ph = self.expert.targets(t)
        if ph == 0 and getattr(self.expert, "pre_phi", None) is not None:  # round the box, tracked
            return self.solve(p, qu, q_prev), p, qu, ph
        if ph >= self.ret_ph and getattr(self.expert, "keep", False):  # stay beside the box
            return self.solve(p, qu, q_prev), p, qu, ph
        if ph == 0:
            s = smoothstep((t - self.t_reach0) / max(self.b[1] - self.t_reach0, 1e-6))
            return self.q_reach0 + s * (self.q_reach1 - self.q_reach0), p, qu, ph
        if ph >= self.ret_ph:
            if self.q_ret0 is None:
                self.q_ret0 = np.array(q_prev, dtype=np.float64, copy=True)
            s = smoothstep((t - self.b[self.ret_ph]) / max(self.b[self.ret_ph + 1] - self.b[self.ret_ph], 1e-6))
            return self.q_ret0 + s * (self.q_ready - self.q_ret0), p, qu, ph
        return self.solve(p, qu, q_prev), p, qu, ph
