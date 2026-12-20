"""Pointing at the matching shipping tag (point_tag.py) and its place in the label-check routine."""
import math

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("pinocchio")
pytest.importorskip("coal")

from g1_box_flip.attach_tag import ready_q  # noqa: E402
from g1_box_flip.kinematics import G1ArmKinematics  # noqa: E402
from g1_box_flip.perception.box_pose import BoxEstimate  # noqa: E402
from g1_box_flip.point_tag import ARMS, Pointer, PointError, tag_spot  # noqa: E402
from g1_box_flip.robot import routine as RT  # noqa: E402

TABLE = -0.073
BOX = (0.33, 0.0)


@pytest.fixture(scope="module")
def pointer():
    kin = G1ArmKinematics()
    return Pointer(kin, TABLE, ready_q(kin, TABLE))


def test_tags_lie_left_to_right_303_202_101_at_half_a_metre():
    left, middle, right = (tag_spot(t) for t in ("P-303", "P-202", "P-101"))

    assert left[1] > 0.15 and abs(middle[1]) < 1e-9 and right[1] < -0.15
    assert all(math.isclose(np.hypot(*p), 0.5) for p in (left, middle, right))


def test_unknown_tag_is_refused():
    with pytest.raises(PointError):
        tag_spot("P-999")


@pytest.mark.parametrize("tag", ["P-303", "P-202", "P-101"])
def test_the_finger_aims_at_its_own_tag_and_keeps_clear(pointer, tag):
    plan = pointer.plan(tag, BOX)

    arm = ARMS.index(plan.arm)
    M = pointer.kin.palm_poses(plan.path[-1])[arm]
    tip, ray = M.translation + M.rotation @ pointer.tips[arm], M.rotation[:, 0]
    hit = tip + ray * (TABLE - tip[2]) / ray[2]  # where the finger's line meets the table
    assert np.linalg.norm(hit[:2] - tag_spot(tag)) < 0.02
    assert all(plan.clear[k] >= getattr(pointer.lim, k) for k in plan.clear)
    assert np.allclose(plan.path[0], pointer.q_ready)
    other = slice(7, 14) if arm == 0 else slice(0, 7)
    assert np.allclose(plan.path[:, other], pointer.q_ready[other])


@pytest.mark.parametrize("tag", ["P-303", "P-202", "P-101"])
def test_the_hand_moves_on_from_the_ready_pose_without_a_stop_or_a_jerk(pointer, tag):
    speed = np.abs(np.diff(pointer.plan(tag, BOX).path, axis=0)).max(1) * 30

    assert speed[0] < 0.02 and speed[-1] < 0.02  # starts and ends at rest
    assert speed[len(speed) // 8: -len(speed) // 8].min() > 0.1  # no stop on the way
    assert speed.max() < 1.55
    assert np.abs(np.diff(speed)).max() < 0.2


def test_a_prepared_plan_is_used_at_once_and_made_again_when_the_box_moved_far(pointer):
    pointer.prepare(BOX)
    ready = pointer.ready_plans["P303"][0]

    assert pointer.plan("P-303", (0.335, 0.005)).path is ready.path
    assert pointer.plan("P-303", (0.33, 0.06)).path is not ready.path


def test_a_box_on_the_tags_place_is_refused(pointer):
    with pytest.raises(PointError):
        pointer.plan("P-202", (0.48, 0.0))


class Robot:
    def __init__(self, stop_at=None):
        self.sent, self.stop_at = [], stop_at

    def set_arm_target(self, q):
        if self.stop_at is not None and len(self.sent) == self.stop_at:
            self.stop_at = None
            raise KeyboardInterrupt
        self.sent.append(np.array(q))

    def move_to(self, q, seconds):
        pass


def stream(rec, fn, n):
    for k in range(n):
        fn(k)


class Plan:
    path = np.arange(10.0)[:, None] * np.ones((1, 14))


def test_the_hand_goes_back_on_the_path_it_came():
    robot = Robot()

    RT.follow_point(robot, Plan, stream)

    assert np.allclose(robot.sent[:10], Plan.path) and np.allclose(robot.sent[-10:], Plan.path[::-1])


def test_ctrl_c_goes_back_from_where_the_hand_is():
    robot = Robot(stop_at=5)

    with pytest.raises(KeyboardInterrupt):
        RT.follow_point(robot, Plan, stream)

    assert [q[0] for q in robot.sent] == [0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0]


def routine(estimates):
    r = RT.LabelCheckRoutine.__new__(RT.LabelCheckRoutine)
    r._pointer, r.log, r.kin, r.table_z, r.q_ready = None, [], None, TABLE, None
    r.estimate = lambda tag: (estimates.pop(0), None)
    return r


def test_no_pointing_while_the_box_is_not_seen():
    lost = BoxEstimate(False, np.zeros(3), 0.0, np.zeros(3), TABLE, 0, "lost")

    assert routine([lost, lost]).point_at_tag("P-101", None) is False
