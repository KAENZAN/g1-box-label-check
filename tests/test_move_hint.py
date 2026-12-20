import numpy as np

from g1_box_flip.perception.box_pose import BoxEstimate
from g1_box_flip.robot.routine import move_hint


def box(x: float, y: float) -> BoxEstimate:
    return BoxEstimate(True, np.array([x, y, 0.0]), 0.0, np.array([0.125] * 3), -0.073, 0, "test")


def test_far_box_on_the_left_is_moved_toward_the_robot_and_right():
    text = move_hint(box(0.41, 0.10))

    assert "toward the robot" in text and "right" in text


def test_near_box_on_the_right_is_moved_away_and_left():
    text = move_hint(box(0.25, -0.05))

    assert "away from the robot" in text and "left" in text
