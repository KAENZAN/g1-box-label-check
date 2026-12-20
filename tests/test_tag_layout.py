import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pinocchio")
pytest.importorskip("coal")
pytest.importorskip("scipy")
pytest.importorskip("cv2")

from g1_box_flip import attach_tag as at  # noqa: E402
from g1_box_flip import tag_layout as tl  # noqa: E402
from g1_box_flip.kinematics import G1ArmKinematics  # noqa: E402
from g1_box_flip.sim_config import CFG  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import layout_search as search  # noqa: E402

KIN, TZ, BEST = G1ArmKinematics(), at.default_table_z(), tl.BEST


@pytest.fixture(scope="module")
def plan():
    return tl.plan_layout(BEST, KIN, TZ)


def held(plan, q):
    M = KIN.palm_poses(q)[1]
    return at.pose(M.rotation, M.translation) @ plan.tag_in_hand


def test_tag_lies_face_up_with_its_free_edge_where_asked():
    for tilt in (0.0, 12.0):
        lay = replace(BEST, tilt=tilt)
        T = lay.tag(TZ)
        assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3)) and np.isclose(np.linalg.det(T[:3, :3]), 1)
        assert np.allclose((T @ [0, 0, 0.045, 1])[:3], [*lay.edge[:2], lay.edge[2] + TZ])
        assert T[2, 1] < -math.cos(math.radians(tilt + 1)) and np.isclose(T[2, 0], 0)  # the back is down


def test_gripper_takes_the_free_edge_and_lays_the_tag_square_on_the_box(plan):
    assert np.allclose(held(plan, plan["insert"].q[-1]), BEST.tag(TZ), atol=0.004)
    T = held(plan, plan["lower"].q[-1])
    assert np.allclose(T[:2, 3], BEST.box_xy, atol=1e-3) and T[2, 1] < -0.95
    assert (np.abs(T[:2, 2]) / np.linalg.norm(T[:2, 2])).max() > math.cos(math.radians(3))
    assert np.abs(np.diff(np.vstack([plan.q_ready] + [s.q for s in plan.segments]), axis=0)).max() * at.FPS <= CFG.robot.max_joint_speed + 1e-6


def test_best_layout_is_seen_and_out_of_the_way():
    assert tl.visible(BEST, TZ) and tl.apart(BEST)
    assert tl.turning_room(BEST, KIN, TZ, tuple(CFG.attach.box_xy)) > 0.025  # where the box is turned (primitives.show.home)
    assert tl.turning_room(BEST, KIN, TZ) > 0.01  # ... and if it is turned where it is best for the tag


@pytest.mark.parametrize("change", [
    dict(edge=(0.40, -0.31, 0.035), heading=-145.0),  # the desk of 12/19, read from its photo
    dict(edge=(0.37, -0.30, 0.05)),  # too low: the hand meets the table
    dict(box_xy=(0.41, 0.0)),  # the box as it stood on 12/19: the left hand does not reach its top
])
def test_the_desk_of_the_photo_is_refused(change):
    with pytest.raises(at.AttachError):
        tl.plan_layout(replace(BEST, **change), KIN, TZ)


def seen(lay, **tag):
    """tags.json of scripts/yolo_tag/tag_measure.py for this layout."""
    T = lay.tag(TZ)
    t = dict(conf=0.6, cut=False, centre=T[:3, 3].tolist(), n=(-T[:3, 1]).tolist(), a_in=(-T[:3, 2]).tolist(), length=0.088, width=0.058, gap=0.02)
    return {"table_z": TZ, "box": [*lay.box_xy, math.radians(lay.box_yaw)], "tags": [{**t, **tag}]}


def test_layout_is_read_from_the_yolo_measurement():
    lay = replace(BEST, edge=(0.38, -0.28, 0.095), heading=-150.0, tilt=3.0, box_yaw=-4.0)
    got = tl.layout_from_measurement(seen(lay))
    assert np.allclose([*got.edge, got.heading, got.tilt, *got.box_xy, got.box_yaw], [*lay.edge, lay.heading, 3.0, *lay.box_xy, -4.0])
    m = seen(lay)
    m["box"][2] += math.pi / 2  # another side of the same cube
    assert np.isclose(tl.layout_from_measurement(m).box_yaw, -4.0)
    got = tl.layout_from_measurement(seen(lay), cam_dy=0.035, dz=0.005)
    assert np.allclose(got.edge, np.add(lay.edge, [0, 0.035, 0.005])) and np.allclose(got.box_xy, np.add(lay.box_xy, [0, 0.035]))


@pytest.mark.parametrize("tag, why", [
    (dict(cut=True), "no complete tag"), (dict(length=0.06), "not 9 x 6"), (dict(width=0.09), "not 9 x 6"), (dict(gap=0.008), "stick out"),
    (dict(n=[0.0, math.sin(0.35), math.cos(0.35)]), "off level"), (dict(centre=[float("nan")] * 3), "not usable"),
])
def test_a_doubtful_measurement_is_refused(tag, why):
    with pytest.raises(at.AttachError, match=why):
        tl.layout_from_measurement(seen(BEST, **tag))


def test_no_box_no_plan_and_the_hint_says_what_to_move():
    with pytest.raises(at.AttachError, match="box"):
        tl.layout_from_measurement({**seen(BEST), "box": None})
    assert tl.placing_hint(BEST) == ""
    h = tl.placing_hint(replace(BEST, box_xy=(BEST.box_xy[0] + 0.09, BEST.box_xy[1]), heading=BEST.heading + 30, edge=(*BEST.edge[:2], 0.04)))
    assert "the box 9 cm toward the robot" in h and "30 deg clockwise" in h and "above the table (now 4)" in h


def test_cup_stands_where_the_tag_sticks_out_by_the_overhang():
    for o in (0.02, 0.035):
        lay = replace(BEST, overhang=o)
        assert np.isclose(np.linalg.norm(lay.cup_xy() - lay.edge[:2]), o + CFG.attach.cup.r_bottom)
        assert lay.stand == pytest.approx(0.0, abs=1e-3)


def test_the_tag_passes_between_the_open_fingers(plan):
    f, T, q = CFG.attach.flat, BEST.tag(TZ), plan["insert"].q[-1]
    room = tl.pad_room(KIN, q, f.open_mm, T, f.depth)
    assert f.pads <= room <= f.open_mm / 2000 + 0.001 and np.isclose(room, plan["insert"].clear["pads"], atol=2e-3)
    off = T.copy()
    off[2, 3] += 0.006  # 6 mm along the closing axis is 6 mm less room, up or down
    assert tl.pad_room(KIN, q, f.open_mm, off, f.depth) == pytest.approx(room - 0.006, abs=1e-3)
    with pytest.raises(at.AttachError, match="too close to a finger"):
        tl.plan_layout(BEST, KIN, TZ, open_mm=6)


def test_the_left_fingertip_presses_the_tag_and_not_the_hand_the_box(plan):
    """With the angles of attach.tack the roots of the fingers are 28 mm lower than the fingertip."""
    v = np.load(Path(at.__file__).resolve().parents[2] / "assets/rubber_hand/rubber_hands.npz")["left_vis_v"]
    M, top = KIN.palm_poses(plan["tack"].q[-1])[0], TZ + at.BOX_HEIGHT
    w = v @ M.rotation.T + M.translation
    low = w[w[:, 2].argmin()]
    assert abs(low[2] - (top + at.TAG_THICK - CFG.attach.flat.tack.depth)) < 0.003
    T = held(plan, plan["lower"].q[-1])
    x, y = (low[:2] - T[:2, 3]) @ T[:2, 0], (low[:2] - T[:2, 3]) @ T[:2, 2]  # across and along the tag, from its middle
    assert abs(x) < 0.02 and -0.045 < y < -0.015  # on the half away from the gripper



def test_the_left_fingertip_also_presses_the_middle(plan):
    """The hook-and-loop dots are under the middle of the tag, 10 mm in radius; the left hand holds it beside them."""
    f, top = CFG.attach.flat, np.array([*BEST.box_xy, TZ + at.BOX_HEIGHT])
    tip = lambda q: (lambda M: M.translation + M.rotation @ np.array(f.tack.tip))(KIN.palm_poses(q)[0])  # noqa: E731
    names = [s.name for s in plan.segments]
    assert names[names.index("retreat"):] == ["retreat", "raise", "press_over", "press", "up", "home"]
    p = tip(plan["press"].q[-1])
    assert np.linalg.norm(p[:2] - top[:2]) < 0.003 and p[2] == pytest.approx(top[2] + at.TAG_THICK - f.left_press.depth, abs=1e-3)
    rise = np.array([tip(q) for q in plan["raise"].q]) - tip(plan["retreat"].q[-1])
    assert np.abs(rise[:, :2]).max() < 0.002 and rise[-1, 2] == pytest.approx(f.left_press.hop, abs=1e-3)  # off the tag before it moves over
    assert np.allclose(plan["press"].q[:, 7:], plan["raise"].q[-1, 7:])  # the gripper stays away


def test_without_the_left_hand_the_gripper_presses(plan):
    for kw in ({"left_press": None}, {"tack": False}):
        p = tl.plan_layout(BEST, KIN, TZ, **kw)
        assert np.ptp(p["press"].q[:, 7:], axis=0).max() > 0.01 and p.seconds > plan.seconds - (2.5 if "tack" in kw else 0)

class FakeRobot:
    def __init__(self, state=(0.05, 0.3)):
        self.q, self.mm, self.state = [], [], state

    def set_arm_target(self, q):
        self.q.append(q)

    def set_gripper_mm(self, mm, _):
        self.mm.append(mm)

    def gripper_state(self):
        return self.state


@pytest.mark.parametrize("state, answer, goes_on", [((0.05, 0.3), "y", True), ((0.05, 0.3), "", False), (None, "y", False)])
def test_nothing_is_carried_before_the_tag_is_confirmed(plan, monkeypatch, state, answer, goes_on):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "yolo_tag"))
    import attach
    monkeypatch.setattr(attach.at.time, "sleep", lambda _: None)
    r = attach.at.Runner(FakeRobot(state), KIN, 1.0, False)
    r.q = plan.q_ready.copy()
    done = []
    segment = r.segment
    r.segment = lambda s: (done.append(s.name), segment(s))
    assert attach.execute(r, plan, ask=lambda _: answer) is goes_on
    assert ("carry" in done) is goes_on and np.allclose(r.q, plan.q_ready)
    if not goes_on:
        assert done[-1] == "test_lift" and r.open_mm == CFG.attach.flat.open_mm  # opened where the tag lay


def test_room_is_the_distance_to_the_nearest_refused_layout():
    rows = [{"edge": [0.02 * i, 0.02 * j, 0.09], "heading": 15 * k, "result": "ok", "margin": 1.0} for i in range(5) for j in range(5) for k in range(5)]
    best = search.rooms(rows)[0]
    assert best["edge"][:2] == [0.04, 0.04] and best["heading"] == 30 and best["room"] == 3
