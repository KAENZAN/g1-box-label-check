import numpy as np

from g1_box_flip.robot.g1 import ArmCommandShaper, dex3_mode_byte, step_toward


def test_step_toward_limits_largest_joint():
    q = step_toward(np.zeros(3), np.array([1.0, 0.5, -0.2]), 0.1)
    assert np.isclose(np.max(np.abs(q)), 0.1)
    assert np.allclose(q / q[0], np.array([1.0, 0.5, -0.2]))  # direction kept


def test_shaper_interpolates_and_reaches_target():
    lo, hi = -np.ones(14) * 3, np.ones(14) * 3
    sh = ArmCommandShaper(np.zeros(14), lo, hi, max_vel=10.0, rate_hz=250, target_period=1 / 30)
    goal = np.full(14, 0.05)
    sh.set_target(goal)
    first = sh.tick()
    assert 0 < first[0] < 0.05  # interpolated, not a jump
    for _ in range(20):
        q = sh.tick()
    assert np.allclose(q, goal)


def test_shaper_velocity_and_limit_clamp():
    lo, hi = -np.ones(14), np.ones(14)
    sh = ArmCommandShaper(np.zeros(14), lo, hi, max_vel=1.0, rate_hz=250, target_period=1 / 30)
    sh.set_target(np.full(14, 5.0))  # beyond the joint limit
    for _ in range(25):
        q = sh.tick()
    assert np.all(q <= 1.0 / 250 * 25 + 1e-9)  # never faster than max_vel
    for _ in range(1000):
        q = sh.tick()
    assert np.allclose(q, 1.0)  # clipped to the limit


def test_dex3_mode_byte():
    assert dex3_mode_byte(0) == 0x10
    assert dex3_mode_byte(6) == 0x16
