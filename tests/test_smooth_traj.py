import numpy as np

from g1_box_flip.robot.routine import smooth_traj


def test_off_returns_an_equal_copy():
    traj = np.arange(12.0).reshape(6, 2)

    out = smooth_traj(traj, 0.0)

    assert np.array_equal(out, traj) and out is not traj


def test_a_jump_is_spread_out_and_the_ends_stay():
    traj = np.r_[np.zeros((15, 1)), np.ones((15, 1))]

    out = smooth_traj(traj, 3.0)

    assert np.abs(np.diff(out, axis=0)).max() < 0.2
    assert np.isclose(out[0, 0], 0.0) and np.isclose(out[-1, 0], 1.0)
