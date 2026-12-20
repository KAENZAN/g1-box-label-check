"""From hanging arms to the ready pose and back without touching the table edge.

With the table edge 22 cm ahead of the hip axis and 7 cm below the pelvis, a straight joint-space move from hanging
arms to the ready pose takes the fingertips through the table edge (5.5 cm below the top at the edge, computed
12/20). So the arms go by way of a pose in between.

That pose was the one of scripts/attach_tag.py (shoulder pitch 40 deg back: the hands 8 cm behind the pelvis). Swinging
the arms back like that moved the arms' centre of mass 9.7 cm back and the robot leaned backward on the venue robot
(12/20). The pose now is searched (12/20): arms out at the sides and a little forward, elbows bent. Over the whole raise
and lowering the arms' centre of mass never goes behind where it is with hanging arms, the hands pass at least 4 cm
above the table top at the edge (22 cm ahead, table 5.6-7.3 cm below the pelvis) and keep 4 cm from the body
(collision meshes).

Speed: each move takes the shortest time with a cosine profile under RISE_MAX_VEL and RISE_MAX_ACC (both well under
the 3 rad/s of the training data, to keep the reaction on the standing robot small): about 1.5-2 s per move instead
of 3-4 s. slow=True keeps the old durations.
"""
from __future__ import annotations

import numpy as np

SIDE_DEG = (10.0, 40.0, 40.0, 50.0)  # shoulder pitch, roll, yaw and elbow of the left arm (mirrored on the right)
RISE_MAX_VEL = 2.0   # [rad/s], largest joint
RISE_MAX_ACC = 5.0   # [rad/s^2], largest joint


def move_time(q_from, q_to, v: float = RISE_MAX_VEL, a: float = RISE_MAX_ACC, min_s: float = 0.4) -> float:
    """Shortest duration of robot.move_to (cosine profile) from q_from to q_to under joint speed v and acceleration a."""
    dq = float(np.abs(np.asarray(q_to, dtype=np.float64) - np.asarray(q_from, dtype=np.float64)).max())
    return max(min_s, np.pi * dq / (2 * v), np.pi * np.sqrt(dq / (2 * a)))


def _move(robot, q, slow_s: float, slow: bool):
    robot.move_to(q, slow_s if slow else move_time(robot.shaper.q_cmd, q))


def side_pose(q_ready: np.ndarray) -> np.ndarray:
    q, (p, r, y, e) = np.asarray(q_ready, dtype=np.float64).copy(), np.radians(SIDE_DEG)
    q[0:4], q[7:11] = (p, r, y, e), (p, -r, -y, e)
    return q


def hands_low(kin, q: np.ndarray, table_z: float) -> bool:
    """True when a palm or a fingertip is lower than 4 cm above the table top."""
    return any(min(m.translation[2], (m.translation + m.rotation[:, 0] * 0.16)[2]) < table_z + 0.04
               for m in kin.palm_poses(np.asarray(q, dtype=np.float64)))


def raise_to_ready(robot, kin, q_ready: np.ndarray, table_z: float, seconds: float = 3.0, slow: bool = False):
    """Move to the ready pose; from hands below the table top, by way of the side pose. Returns the pose the arms
    started in when they were low (to go back to at the end), else None."""
    q0 = np.asarray(robot.shaper.q_cmd, dtype=np.float64).copy()
    low = hands_low(kin, q0, table_z)
    if low:
        print("the hands are below the table top: raising them at the sides first (keep 60 cm clear on both sides)", flush=True)
        _move(robot, side_pose(q_ready), 4.0, slow)
    _move(robot, q_ready, seconds, slow)
    return q0 if low else None


def lower_from_ready(robot, q_ready: np.ndarray, q_rest, seconds: float = 2.0, slow: bool = False):
    """To the ready pose and, when the arms started low, back down to where they started (by way of the side pose)."""
    _move(robot, q_ready, seconds, slow)
    if q_rest is not None:
        _move(robot, side_pose(q_ready), 3.0, slow)
        _move(robot, np.asarray(q_rest, dtype=np.float64), 4.0, slow)
