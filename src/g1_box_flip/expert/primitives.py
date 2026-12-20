"""Palm-only box manipulation primitives (no fingers needed).

Pure geometry: given the box pose and size, emit a sequence of palm-centre
waypoints for both hands. A simulator- or robot-specific layer turns these into
arm joint targets with IK. The same waypoints drive (a) the scripted expert that
generates training demos in sim and (b) the rule-based fallback on the real
robot, where the box pose comes from a detector instead of privileged state.

Frames: world/robot frame is x forward, y left, z up. The box frame sits at the
box centre; `yaw` is the box rotation about world z. Box size is (lx, ly, lz)
along the box's own axes.

NOT YET VALIDATED: arm reachability and contact behaviour of these waypoints
have not been checked in simulation. Stroke angles and offsets are first guesses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Box:
    center: np.ndarray  # (3,) world position of the box centre
    size: np.ndarray  # (3,) lx, ly, lz
    yaw: float = 0.0  # rad, about world z


@dataclass(frozen=True)
class Waypoint:
    name: str
    left_pos: np.ndarray  # (3,) left palm centre, world
    left_normal: np.ndarray  # (3,) unit vector the left palm faces along
    right_pos: np.ndarray
    right_normal: np.ndarray
    duration: float  # seconds to reach this waypoint from the previous one


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def yaw_stroke(
    box: Box,
    angle: float = np.deg2rad(45.0),
    clearance: float = 0.06,
    squeeze: float = 0.008,
    steps: int = 6,
    speed: float = np.deg2rad(30.0),
) -> list[Waypoint]:
    """Squeeze the box between two palms and rotate it about the vertical axis.

    Positive `angle` is counter-clockwise seen from above. One stroke is kept
    small (default 45 deg) because the arms run out of reach; chain strokes with
    a release in between for 90 deg.
    """
    half = box.size[1] / 2.0

    def at(theta: float, offset: float, name: str, duration: float) -> Waypoint:
        r = _rz(box.yaw + theta)
        side = r @ np.array([0.0, 1.0, 0.0])
        return Waypoint(
            name,
            box.center + side * (half + offset),
            -side,
            box.center - side * (half + offset),
            side,
            duration,
        )

    wps = [at(0.0, clearance, "approach", 1.5), at(0.0, -squeeze, "squeeze", 0.8)]
    for i in range(1, steps + 1):
        wps.append(at(angle * i / steps, -squeeze, f"rotate_{i}", abs(angle) / steps / speed))
    wps.append(at(angle, clearance, "release", 0.8))
    return wps


def tip_forward(
    box: Box,
    angle: float = np.deg2rad(95.0),
    clearance: float = 0.06,
    push_height: float = 0.8,
    steps: int = 8,
    speed: float = np.deg2rad(25.0),
) -> list[Waypoint]:
    """Tip the box 90 deg away from the robot about its far bottom edge.

    The left palm acts as a stopper at the far bottom edge so the box pivots
    instead of sliding; the right palm pushes the near face high up and follows
    the arc. `angle` slightly over 90 deg lets gravity finish the tip. A fixed
    stopper jig on the table can replace the left palm.
    """
    lx, _, lz = box.size
    r = _rz(box.yaw)
    fwd = r @ np.array([1.0, 0.0, 0.0])
    pivot = box.center + r @ np.array([lx / 2.0, 0.0, -lz / 2.0])
    stop_pos = pivot + fwd * 0.01 + np.array([0.0, 0.0, 0.03])
    # Push point on the near face, expressed relative to the pivot edge.
    push_rel = np.array([-lx, 0.0, lz * push_height])

    def at(phi: float, back_off: float, name: str, duration: float) -> Waypoint:
        rot = r @ _ry(phi)  # positive pitch tips the top away from the robot
        normal = rot @ np.array([1.0, 0.0, 0.0])
        pos = pivot + rot @ push_rel - normal * back_off
        return Waypoint(name, stop_pos, -fwd, pos, normal, duration)

    wps = [at(0.0, clearance, "approach", 1.5), at(0.0, 0.0, "contact", 0.8)]
    for i in range(1, steps + 1):
        wps.append(at(angle * i / steps, 0.0, f"tip_{i}", angle / steps / speed))
    wps.append(at(angle, clearance, "release", 0.8))
    return wps


def box_after(box: Box, primitive: str, angle: float = 0.0) -> Box:
    """Nominal box state after a primitive succeeds (used for success checks)."""
    if primitive == "yaw":
        return Box(box.center, box.size, box.yaw + angle)
    if primitive == "tip_forward":
        lx, ly, lz = box.size
        r = _rz(box.yaw)
        shift = r @ np.array([lx / 2.0 + lz / 2.0, 0.0, 0.0]) + np.array([0.0, 0.0, (lx - lz) / 2.0])
        return Box(box.center + shift, np.array([lz, ly, lx]), box.yaw)
    raise ValueError(primitive)
