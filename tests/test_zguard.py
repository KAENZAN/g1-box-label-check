"""Vertical guard of the hands (robot/zguard.py) and its use in the command shaper (robot/g1.py)."""
import numpy as np

from g1_box_flip.robot.g1 import ArmCommandShaper
from g1_box_flip.robot.zguard import VerticalGuard

TZ = -0.07


def pts_fn(q):
    """One hand point over the table whose height is q[0] (and x = 0.3); one beside the table at q[1]."""
    return np.array([[0.30, 0.0, q[0]], [0.05, 0.2, q[1]]])


def test_fast_drop_far_above_the_table_is_slowed_to_v_far():
    g = VerticalGuard(pts_fn, TZ)
    s = g.scale(pts_fn([0.10, 0]), pts_fn([0.10 - 0.02, 0]), dt=0.004)  # 5 m/s down, 17 cm above the table
    assert abs(s * 0.02 / 0.004 - g.v_far) < 1e-6


def test_near_the_table_the_drop_is_slower():
    g = VerticalGuard(pts_fn, TZ)
    z0 = TZ + 0.015
    s = g.scale(pts_fn([z0, 0]), pts_fn([z0 - 0.004, 0]), dt=0.004)  # 1 m/s down, 1.5 cm above the table
    assert abs(s * 0.004 / 0.004 - g.v_near) < 1e-6 or s * 0.004 / 0.004 <= g.v_near + 1e-6


def test_never_pushed_below_the_floor():
    g = VerticalGuard(pts_fn, TZ)
    z0 = TZ - 0.0095
    s = g.scale(pts_fn([z0, 0]), pts_fn([z0 - 0.001, 0]), dt=0.004)
    assert z0 - s * 0.001 >= TZ - g.floor - 1e-9
    assert g.scale(pts_fn([TZ - 0.0099, 0]), pts_fn([TZ - 0.011, 0]), dt=0.004) < 0.1  # at the floor: no further down
    assert g.scale(pts_fn([TZ - 0.02, 0]), pts_fn([TZ - 0.021, 0]), dt=0.004) == 1.0  # already below: beside the edge
    assert g.scale(pts_fn([TZ - 0.02, 0]), pts_fn([TZ - 0.0195, 0]), dt=0.004) == 1.0  # going up is fine


def test_points_beside_the_table_and_slow_moves_are_free():
    g = VerticalGuard(pts_fn, TZ)
    assert g.scale(pts_fn([0.1, 0.0]), pts_fn([0.1, -0.05]), dt=0.004) == 1.0      # beside the table, fast down
    assert g.scale(pts_fn([0.1, 0.0]), pts_fn([0.1 - 0.001, 0.0]), dt=0.004) == 1.0  # 0.25 m/s down, high up


def test_shaper_with_guard_comes_down_slowly_and_still_arrives():
    q0 = np.array([0.10, 0.0]); lo, hi = np.full(2, -5.0), np.full(2, 5.0)
    sh = ArmCommandShaper(q0, lo, hi, max_vel=3.0, rate_hz=250, target_period=1 / 30)
    sh.set_vertical_guard(VerticalGuard(pts_fn, TZ))
    sh.set_target(np.array([TZ + 0.01, 0.0]))          # 16 cm down, asked within one 33 ms step
    zs = [sh.tick()[0] for _ in range(250)]            # 1 s
    v = -np.diff(np.r_[0.10, zs]) * 250
    assert v.max() <= 1.5 + 1e-6
    assert abs(zs[-1] - (TZ + 0.01)) < 1e-6           # it gets there
    near = np.array(zs[:-1]) - TZ < 0.02
    assert (v[1:][near] <= 0.3 + 1e-6).all()


def test_shaper_without_guard_is_unchanged():
    q0 = np.zeros(2); sh = ArmCommandShaper(q0, np.full(2, -5.0), np.full(2, 5.0), 3.0, 250, 1 / 30)
    sh.set_target(np.array([1.0, 0.0]))
    assert abs(sh.tick()[0] - 3.0 / 250) < 1e-9
