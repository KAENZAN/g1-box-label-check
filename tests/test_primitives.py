import numpy as np

from g1_box_flip.expert.primitives import Box, box_after, tip_forward, yaw_stroke

BOX = Box(np.array([0.35, 0.0, 0.85]), np.array([0.20, 0.25, 0.15]))


def test_yaw_palms_stay_opposed_and_on_the_box_sides():
    wps = yaw_stroke(BOX, squeeze=0.0)
    for w in wps[1:-1]:
        assert np.allclose((w.left_pos + w.right_pos) / 2, BOX.center)
        assert np.isclose(np.linalg.norm(w.left_pos - w.right_pos), BOX.size[1])
        assert np.allclose(w.left_normal, -w.right_normal)
    # Final contact pose is rotated by the stroke angle.
    d = wps[-2].left_pos - BOX.center
    assert np.isclose(np.arctan2(-d[0], d[1]), np.deg2rad(45.0))


def test_tip_push_point_keeps_distance_to_pivot_and_ends_low_and_forward():
    wps = tip_forward(BOX, angle=np.deg2rad(90.0))
    pivot = BOX.center + np.array([BOX.size[0] / 2, 0.0, -BOX.size[2] / 2])
    radii = [np.linalg.norm(w.right_pos - pivot) for w in wps[1:-1]]
    assert np.allclose(radii, radii[0])
    start, end = wps[1].right_pos, wps[-2].right_pos
    assert end[0] > start[0] and end[2] > pivot[2]
    # After 90 deg the pushed face points up, so the palm faces down.
    assert np.allclose(wps[-2].right_normal, [0.0, 0.0, -1.0], atol=1e-9)


def test_box_after_tip_rests_on_table():
    after = box_after(BOX, "tip_forward")
    table = BOX.center[2] - BOX.size[2] / 2
    assert np.isclose(after.center[2] - after.size[2] / 2, table)
    assert np.allclose(after.size, [0.15, 0.25, 0.20])
