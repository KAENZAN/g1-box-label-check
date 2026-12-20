"""Hanging arms to the ready pose and back: the hands never pass below the table top over the table."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("pinocchio")

from g1_box_flip.kinematics import NOMINAL_ARM_Q, G1ArmKinematics  # noqa: E402
from g1_box_flip.robot import rise  # noqa: E402
from g1_box_flip.robot.routine import ik, ready_pose  # noqa: E402

TZ, EDGE = -0.073, 0.22
HANG = np.array([0.3, 0.25, 0, 1.0, 0, 0, 0, 0.3, -0.25, 0, 1.0, 0, 0, 0.0])


class Robot:
    def __init__(self, q):
        self.shaper = type("S", (), {"q_cmd": np.array(q, dtype=np.float64)})()
        self.path = []

    def move_to(self, q, seconds):
        q0 = self.shaper.q_cmd.copy()
        for s in np.linspace(0, 1, 41)[1:]:
            self.path.append(q0 + (0.5 - 0.5 * np.cos(np.pi * s)) * (np.asarray(q) - q0))
        self.shaper.q_cmd = np.asarray(q, dtype=np.float64).copy()


def lowest_over_table(kin, path):
    low = 9.0
    for q in path:
        for m in kin.palm_poses(q):
            for p in (m.translation, m.translation + m.rotation[:, 0] * 0.16):
                if p[0] > EDGE - 0.01:
                    low = min(low, p[2] - TZ)
    return low


def test_up_and_down_clear_the_table_edge():
    kin = G1ArmKinematics()
    q_ready = np.asarray(ik(kin, *ready_pose(TZ), NOMINAL_ARM_Q, iters=300, body=False)[0], dtype=np.float64).reshape(-1)
    straight = Robot(HANG)
    straight.move_to(q_ready, 3.0)
    assert lowest_over_table(kin, straight.path) < 0.0  # the reason for the side pose
    r = Robot(HANG)
    q_rest = rise.raise_to_ready(r, kin, q_ready, TZ)
    assert q_rest is not None and np.allclose(r.shaper.q_cmd, q_ready)
    rise.lower_from_ready(r, q_ready, q_rest)
    assert np.allclose(r.shaper.q_cmd, HANG)
    assert lowest_over_table(kin, r.path) > 0.05


def test_arms_already_up_go_straight_and_stay_at_ready():
    kin = G1ArmKinematics()
    q_ready = np.asarray(ik(kin, *ready_pose(TZ), NOMINAL_ARM_Q, iters=300, body=False)[0], dtype=np.float64).reshape(-1)
    r = Robot(q_ready + 0.05)
    assert rise.raise_to_ready(r, kin, q_ready, TZ) is None and len(r.path) == 40
    rise.lower_from_ready(r, q_ready, None)
    assert np.allclose(r.shaper.q_cmd, q_ready)


def test_arms_never_swing_back_and_moves_are_quick():
    """The venue robot leaned backward when the arms swung back (old side pose: arms' COM 9.7 cm back)."""
    import pinocchio as pin

    kin = G1ArmKinematics()
    m, d = kin.model, kin.data

    def com_x(q):
        pin.centerOfMass(m, d, kin._q_model(np.asarray(q, float)))
        return float(d.com[0][0])

    for tz in (-0.073, -0.056):
        q_ready = np.asarray(ik(kin, *ready_pose(tz), NOMINAL_ARM_Q, iters=300, body=False)[0], dtype=np.float64).reshape(-1)
        r = Robot(HANG)
        q_rest = rise.raise_to_ready(r, kin, q_ready, tz)
        rise.lower_from_ready(r, q_ready, q_rest)
        c0 = com_x(HANG)
        assert min(com_x(q) for q in r.path) > c0 - 0.01
        assert rise.move_time(HANG, rise.side_pose(q_ready)) < 2.0
        assert rise.move_time(rise.side_pose(q_ready), q_ready) < 2.0
