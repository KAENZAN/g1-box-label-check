import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pinocchio")
pytest.importorskip("coal")
pytest.importorskip("scipy")
pytest.importorskip("cv2")

from g1_box_flip import attach_tag as at  # noqa: E402
from g1_box_flip.perception import tag_pose as tp  # noqa: E402
from g1_box_flip.kinematics import NOMINAL_ARM_Q, G1ArmKinematics  # noqa: E402
from g1_box_flip.robot.g1 import gripper_rad  # noqa: E402
from g1_box_flip.sim_config import CFG  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import attach_tag as script  # noqa: E402

KIN = G1ArmKinematics()
A = CFG.attach
CUPS = CFG.raw["attach"]["cups"]
CASES = [(p, tz) for p in CUPS for tz in (-0.06, -0.04)]  # table vs pelvis: pelvis at 0.78 m and 0.76 m


@pytest.fixture(scope="module")
def plans():
    return {c: at.plan_attach(c[0], KIN, c[1]) for c in CASES}


def tag_pose(plan, q):
    M = KIN.palm_poses(q)[1]
    return at.pose(M.rotation, M.translation) @ plan.tag_in_hand


def test_every_cup_is_planned_within_the_limits(plans):
    for plan in plans.values():
        for s in plan.segments:
            assert s.pos_err <= A.limits.pos and s.rot_err <= A.limits.rot, s.name
            assert s.clear["body"] >= A.limits.body and s.clear["arms"] >= A.limits.arms, s.name


def test_motion_is_continuous_and_within_the_speed_limit(plans):
    for plan in plans.values():
        q = np.vstack([plan.q_ready] + [s.q for s in plan.segments])
        assert np.abs(np.diff(q, axis=0)).max() * at.FPS <= CFG.robot.max_joint_speed + 1e-6
        assert np.allclose(q[-1], plan.q_ready)


def test_fingers_take_the_top_edge_and_turn_the_tag_to_themselves(plans):
    for (part, tz), plan in plans.items():
        nominal, T = at.leaning_tag(CUPS[part], -1, tz), tag_pose(plan, plan["insert"].q[-1])
        grip = [A.grip.along, 0, A.tag.height / 2 - A.grip.depth, 1]
        assert np.linalg.norm((T @ grip - nominal @ grip)[:3]) <= A.grip.inward + 1e-3
        assert T[2, 2] >= nominal[2, 2] - 1e-3  # not leaning more than before
        assert A.tag.height / 2 - A.grip.depth > 0.010 + 0.015  # the fingertips stay above the dot
        assert plan["insert"].clear["rim"] >= A.limits.rim


def test_leaning_tag_stands_inside_its_cup():
    for side in (-1, 1):
        T = at.leaning_tag({"xy": [0.4, -0.2], "heading": 0}, side, -0.06)
        foot = T @ [0.03, 0, -0.045, 1]
        assert foot[2] > -0.06 and np.hypot(foot[0] - 0.4, foot[1] + 0.2) < A.cup.r_top - A.cup.lip
        assert np.sign((T @ [0, 0, 0.045, 1])[1] + 0.2) == side
        assert (T @ [0, 0, 0.045, 1])[2] > -0.06 + A.cup.height + 0.01  # enough above the rim to take hold of


@pytest.mark.parametrize("part", list(CUPS))
def test_takes_either_of_the_two_tags(part):
    two = [at.leaning_tag(CUPS[part], s, -0.06) for s in (-1, 1)]
    for i in (0, 1):
        plan = at.plan_attach(part, KIN, -0.06, tag_pose=two[i], others=[two[1 - i]])
        assert plan["insert"].clear["other_tag"] > 0.01


def test_all_cups_are_in_the_head_camera_picture():
    K, T = camera()
    for c in CUPS.values():
        for z, r in ((0.0, A.cup.r_bottom), (A.cup.height, A.cup.r_top), (A.cup.height + A.tag.sticks_out, A.cup.r_top)):
            px = tp._project(tp._circle(c["xy"], r, -0.06 + z), K, np.linalg.inv(T))
            assert px.min() > 10 and px[:, 0].max() < 1910 and px[:, 1].max() < 1070


def camera():
    R = at.rpy(0, 47.6, 0) @ np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])  # d435_link at zero waist angles
    return tp.full_frame_K(np.array([[615.0, 0, 320], [0, 615, 240], [0, 0, 1]])), at.pose(R, (0.0537, 0.0175, 0.4739))


def picture(tags, xy, tz=-0.06):
    """Flat-shaded head-camera picture of a cup at `xy` with `tags`, the one nearer the camera last."""
    K, T = camera()
    Ti, c = np.linalg.inv(T), CFG.raw["attach"]["cup"]
    im = np.full((1080, 1920, 3), 120, np.uint8)
    ring = lambda r, z: tp._project(tp._circle(xy, r, tz + z), K, Ti)  # noqa: E731
    opening = tp._poly(im.shape[:2], ring(c["r_top"] - c["lip"], c["height"]))
    im[tp._poly(im.shape[:2], tp._hull(np.vstack([ring(c["r_bottom"], 0), ring(c["r_top"], c["height"])]))) > 0] = (150, 100, 50)
    im[opening > 0] = (90, 55, 20)
    for i, t in enumerate(tags):
        s = (c["height"] - (t[2, 3] - tz)) / t[2, 2]  # where the tag crosses the rim
        quad = lambda lo: tp._project(np.array([[-.03, 0, lo], [.03, 0, lo], [.03, 0, .045], [-.03, 0, .045]]) @ t[:3, :3].T + t[:3, 3], K, Ti)  # noqa: E731,B023
        m = (tp._poly(im.shape[:2], quad(-.045)) & opening) | tp._poly(im.shape[:2], quad(s))
        im[m > 0] = 235 - 15 * i
    return im


@pytest.mark.parametrize("sides", [(-1, 1), (-1,), (1,), ()])
def test_head_camera_finds_the_loose_tags(sides):
    K, T = camera()
    mark = CUPS["P-202"]
    real = {"xy": [mark["xy"][0] + 0.005, mark["xy"][1] - 0.004], "heading": mark["heading"] + 8}  # placed by hand
    truth = [at.leaning_tag(real, s, -0.06) for s in sides]
    f = tp.find_tags(picture(truth, real["xy"]), K, T, {**CFG.raw["attach"]["cup"], "heading": mark["heading"]}, mark["xy"], -0.06)
    assert np.linalg.norm(f.cup_xy - real["xy"]) < 0.003
    assert f.ok == bool(sides) and len(f.tags) == len(sides)
    top = np.array([0, 0, 0.045, 1])
    for t in truth:
        e = min(f.tags, key=lambda g: np.linalg.norm((g - t) @ top))
        assert np.linalg.norm((e - t) @ top) < 0.006
        assert e[:3, 1] @ t[:3, 1] > np.cos(np.radians(6))


def table_picture(places, box=True):
    """Head-camera picture of several cups {品番: {xy, heading}} with two tags each, and the brown carton."""
    K, T = camera()
    im = np.full((1080, 1920, 3), 120, np.uint8)
    for p in sorted(places, key=lambda p: -p["xy"][0]):  # the far ones first
        one = picture([at.leaning_tag(p, s, -0.06) for s in (-1, 1)], p["xy"])
        m = (one != 120).any(-1)
        im[m] = one[m]
    if box:
        x, y = A.box_xy
        P = lambda z: np.array([[x + a * .0625, y + b * .0625, -0.06 + z] for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1))])  # noqa: E731
        for pts, col in ((np.vstack([P(0), P(at.BOX_HEIGHT)]), (130, 95, 50)), (P(at.BOX_HEIGHT), (200, 170, 115))):
            im[tp._poly(im.shape[:2], tp._hull(tp._project(pts, K, np.linalg.inv(T)))) > 0] = col
    return im


ORDER = CFG.raw["attach"]["find"]["order"]
SHIFTS = [((0, 0),) * 3, ((0.03, 0.02), (0.04, 0.0), (0.04, -0.01)), ((0.02, -0.02), (-0.04, -0.01), (0.0, 0.01))]


@pytest.mark.parametrize("shifts", SHIFTS)
def test_cups_are_found_wherever_they_stand(shifts):
    K, T = camera()
    places = [{"xy": [CUPS[k]["xy"][0] + d[0], CUPS[k]["xy"][1] + d[1]], "heading": CUPS[k]["heading"]} for k, d in zip(ORDER, shifts)]
    cups = tp.name_cups(tp.find_cups(table_picture(places), K, T, CFG.raw["attach"]["cup"], -0.06), ORDER)
    for k, p in zip(ORDER, places):
        assert np.linalg.norm(cups[k] - p["xy"]) < 0.004, k


@pytest.mark.parametrize("xy", [(0.46, -0.095), (0.495, -0.08), (0.48, -0.08)])  # within 2 cm of the mark
def test_a_cup_partly_behind_the_box_is_found(xy):
    """The box hides the lower part of the cup beside it, and is as brown as the cup."""
    K, T = camera()
    places = [{"xy": list(xy), "heading": 8}, CUPS[ORDER[1]], CUPS[ORDER[2]]]
    im, cup = table_picture(places), CFG.raw["attach"]["cup"]
    hidden = tp.box_mask(im.shape, K, T, A.box_xy, 0.0, -0.06)
    cups = tp.name_cups(tp.find_cups(im, K, T, cup, -0.06, hidden=hidden), ORDER)
    assert np.linalg.norm(cups[ORDER[0]] - xy) < 0.005
    f = tp.find_tags(im, K, T, {**cup, "heading": 8}, cups[ORDER[0]], -0.06, hidden=hidden)
    top = np.array([0, 0, 0.045, 1])
    assert f.ok and len(f.tags) == 2
    for s in (-1, 1):
        assert min(np.linalg.norm((g - at.leaning_tag(places[0], s, -0.06)) @ top) for g in f.tags) < 0.006


def test_a_cup_almost_hidden_by_the_box_is_not_guessed():
    K, T = camera()
    im = table_picture([{"xy": [0.45, -0.065], "heading": 8}, CUPS[ORDER[1]], CUPS[ORDER[2]]])
    found = tp.find_cups(im, K, T, CFG.raw["attach"]["cup"], -0.06, hidden=tp.box_mask(im.shape, K, T, A.box_xy, 0.0, -0.06))
    with pytest.raises(ValueError):
        tp.name_cups(found, ORDER)


def test_cups_are_not_named_when_the_order_is_not_certain():
    K, T = camera()
    two = tp.find_cups(table_picture([CUPS["P-101"], CUPS["P-303"]]), K, T, CFG.raw["attach"]["cup"], -0.06)
    assert len(two) == 2  # and not the carton
    with pytest.raises(ValueError, match="2 cup"):
        tp.name_cups(two, ORDER)
    with pytest.raises(ValueError, match="behind"):
        tp.name_cups([np.array([0.4, -0.1]), np.array([0.5, -0.12]), np.array([0.4, -0.3])], ORDER)
    assert tp.find_cups(table_picture([]), K, T, CFG.raw["attach"]["cup"], -0.06) == []


def test_the_seen_cups_are_the_ones_planned_with(monkeypatch, tmp_path):
    """The collision check and the warning about turning must use the cups as seen, not their marks."""
    K, T = camera()
    places = {k: {"xy": [CUPS[k]["xy"][0] + d[0], CUPS[k]["xy"][1] + d[1]], "heading": CUPS[k]["heading"]} for k, d in zip(ORDER, SHIFTS[1])}
    K640 = np.array([[615.0, 0, 320], [0, 615, 240], [0, 0, 1]])
    monkeypatch.setattr(script, "head_picture", lambda _: (None, table_picture(list(places.values())), {"K": K640, "T_base_cam": T}))
    used, parts, plan = [], [], at.plan_attach
    monkeypatch.setattr(script, "plan_attach", lambda *a, **k: used.append(k["cups"]) or parts.append(a[0]) or plan(*a, **k))
    monkeypatch.setattr(script, "turning_clearance", lambda kin, tz, cups: used.append(cups) or 0.05)
    args = SimpleNamespace(cmd="plan", tag=2, box=None, estimate=False, no_left_tack=False, dry_run=True, marks=False,
                           speed=0.5, step=False, only=None, calib="calib.json", picture=str(tmp_path / "x.png"))
    script.run(args, KIN, -0.06)
    assert len(used) >= 2 and set(parts) == {ORDER[1]}  # --tag 2: the second cup from the left
    for cups in used:
        for k in ORDER:
            assert np.linalg.norm(np.subtract(cups[k]["xy"], places[k]["xy"])) < 0.004


@pytest.mark.parametrize("tag", ["0", "4", "P-101"])
def test_a_tag_is_asked_for_by_its_number(monkeypatch, tag):
    monkeypatch.setattr(sys, "argv", ["attach_tag.py", "plan", "--tag", tag])
    with pytest.raises(SystemExit) as e:
        script.main()
    assert e.value.code == 2


def test_head_camera_refuses_without_a_cup_or_outside_the_picture():
    K, T = camera()
    cup = {**CFG.raw["attach"]["cup"], "heading": 0}
    im = np.full((1080, 1920, 3), 120, np.uint8)
    assert not tp.find_tags(im, K, T, cup, (0.47, -0.20), -0.06).ok
    f = tp.find_tags(im, K, T, cup, (0.34, -0.40), -0.06)
    assert not f.ok and "picture" in f.reason


def test_dot_lands_on_the_box_centre_with_the_back_down(plans):
    for (_, tz), plan in plans.items():
        T = tag_pose(plan, plan["lower"].q[-1])
        assert np.allclose(T[:2, 3], A.box_xy, atol=1e-3)
        assert np.isclose(T[2, 3], tz + at.BOX_HEIGHT + A.place.height, atol=1e-3)
        assert T[2, 1] < -np.cos(np.radians(A.place.pitch + 1))  # tag +y = its back, pointing down
        # square to the box: the tag's long edge lies along an axis of the box
        edge = np.abs(T[:2, 2]) / np.linalg.norm(T[:2, 2])
        assert edge.max() > np.cos(np.radians(3))


def test_tag_follows_a_box_that_is_moved_and_turned():
    yaw = np.radians(10)
    plan = at.plan_attach("P-202", KIN, -0.06, (0.34, 0.015), yaw)
    T = tag_pose(plan, plan["lower"].q[-1])
    assert np.allclose(T[:2, 3], (0.34, 0.015), atol=1e-3)
    c, s = np.cos(yaw), np.sin(yaw)
    edge = np.abs(np.array([[c, s], [-s, c]]) @ T[:2, 2])
    assert edge.max() / np.linalg.norm(edge) > np.cos(np.radians(3))


def test_press_touches_the_centre(plans):
    for (_, tz), plan in plans.items():
        M = KIN.palm_poses(plan["press"].q[-1])[1]
        tip = M.translation + M.rotation[:, 0] * A.press.tip_x
        assert np.allclose(tip, [*A.box_xy, tz + at.BOX_HEIGHT - A.press.depth], atol=1e-3)


def test_gripper_closes_on_the_tag_and_opens_only_once_the_left_hand_holds_it(plans):
    for plan in plans.values():
        n = [s.name for s in plan.segments]
        assert plan["insert"].open_mm == A.open_mm.pick
        for name in n[n.index("lift"):n.index("tack") + 1]:
            assert plan[name].open_mm == 0
        assert n.index("tack") + 1 == n.index("retreat") and plan["retreat"].open_mm == A.open_mm.release
        assert plan["press"].open_mm == 0
        left = plan["retreat"].q[:, :7]
        assert np.allclose(left, plan["tack"].q[-1, :7])  # the left hand does not move while the gripper leaves


def test_without_the_left_hand():
    plan = at.plan_attach("P-101", KIN, -0.06, tack=False)
    assert "tack" not in [s.name for s in plan.segments]
    q = np.vstack([s.q for s in plan.segments])
    assert np.allclose(q[:, :7], plan.q_ready[:7])


@pytest.mark.parametrize("kw", [
    dict(part_no="P-999"),
    dict(part_no="P-101", box_xy=(0.195, 0.0)),  # the old box position: the forearm meets the torso
    dict(part_no="P-101", box_yaw=np.radians(30)),
    dict(part_no="P-303", cups={**CUPS, "P-303": {"xy": [0.50, -0.40], "heading": 0}}),  # out of reach
    dict(part_no="P-101", cups={**CUPS, "P-202": {"xy": [0.40, -0.13], "heading": 0}}),  # a cup in the way
])
def test_refuses(kw):
    with pytest.raises(at.AttachError):
        at.plan_attach(kin=KIN, table_z=-0.06, **kw)


def test_cups_stay_clear_of_the_hand_that_turns_the_box():
    for tz in (-0.06, -0.04):
        assert at.turning_clearance(KIN, tz) > 0.01
    old = {"P-101": {"xy": [0.30, -0.24], "heading": 15}}
    assert at.turning_clearance(KIN, -0.06, old) < 0


def test_moves_to_the_start_of_a_part(plans):
    plan = plans[("P-101", -0.06)]
    for name in ("lower", "press_over"):
        seg = plan.goto(name)
        i = [s.name for s in plan.segments].index(name)
        assert np.allclose(seg.q[-1], plan.segments[i - 1].q[-1])


def test_gripper_command_is_bounded():
    assert gripper_rad(0, 0.06) == 0 and np.isclose(gripper_rad(20, 0.06), 1.2)
    assert gripper_rad(-5, 0.06) == 0 and gripper_rad(1000, 0.06) == 5.4


def test_retime_keeps_the_path_and_slows_it():
    q0, q = np.zeros(14), np.linspace(0.1, 1.0, 10)[:, None] * np.ones(14)
    for speed in (1.0, 0.33):
        out = script.retime(q0, q, speed)
        assert len(out) == int(np.ceil(10 / speed)) and np.allclose(out[-1], q[-1])
        assert np.diff(np.vstack([q0, out]), axis=0).max() <= 0.1 * speed * 1.05


class FakeRobot:
    def __init__(self, interrupt_at=None):
        self.q, self.mm, self.stopped, self.interrupt_at = [], [], False, interrupt_at
        self.shaper = SimpleNamespace(q_cmd=NOMINAL_ARM_Q.copy())

    def start(self):
        pass

    def stop(self):
        self.stopped = True

    def set_arm_target(self, q):
        self.q.append(q)
        if len(self.q) == self.interrupt_at:
            raise KeyboardInterrupt

    def set_gripper_mm(self, mm, _):
        self.mm.append(mm)

    def gripper_state(self):
        return None


def test_runner_closes_before_lifting_and_recovers_upward(plans, monkeypatch):
    monkeypatch.setattr(script.time, "sleep", lambda _: None)
    plan, robot = plans[("P-101", -0.06)], FakeRobot()
    r = script.Runner(robot, KIN, 0.5, False)
    r.q = plan.q_ready.copy()
    for s in plan.segments[:2]:
        r.segment(s)
    grips, moves = len(robot.mm), len(robot.q)
    r.segment(plan["lift"])
    assert set(robot.mm[grips:]) == {0.0}
    waits = (len(robot.mm) - grips) - (len(robot.q) - moves)  # gripper commands sent while the arms stand still
    assert waits >= plan["lift"].settle * at.FPS
    z0, k = KIN.palm_poses(r.q)[1].translation[2], len(robot.q)
    r.raise_and_home(plan.q_ready)
    z = [KIN.palm_poses(q)[1].translation[2] for q in robot.q[k:k + 20]]
    assert min(z) >= z0 - 1e-3
    assert np.allclose(robot.q[-1], plan.q_ready)


@pytest.mark.parametrize("only, interrupt_at", [(None, None), ("pick", None), ("place", None), ("press", None), (None, 500)])
def test_run_ends_at_the_ready_pose(plans, monkeypatch, only, interrupt_at):
    robot, plan = FakeRobot(interrupt_at), plans[("P-101", -0.06)]
    monkeypatch.setattr(script.time, "sleep", lambda _: None)
    monkeypatch.setattr("builtins.input", lambda _="": "y")
    monkeypatch.setattr(script, "make_robot", lambda *_: robot)
    monkeypatch.setattr(script, "plan_attach", lambda *_, **__: plan)
    args = SimpleNamespace(cmd="run", tag=1, box=None, estimate=False, no_left_tack=False, dry_run=False,
                           speed=0.5, step=False, only=only, calib="calib.json", picture="x.png")
    monkeypatch.setattr(script, "head_picture", lambda _: (None, None, {}))
    monkeypatch.setattr(script, "look_at_cups", lambda *_: ({"P-101": SimpleNamespace(ok=True, tags=[np.eye(4)], reason="")}, CUPS))
    script.run(args, KIN, -0.06)
    # it starts with the arms hanging, so after the ready pose it goes back there, by the sides (PR 50)
    assert robot.stopped and np.allclose(robot.q[-1], NOMINAL_ARM_Q)
    assert min(np.abs(q - plan.q_ready).max() for q in robot.q[len(robot.q) // 2:]) < 1e-6
    assert np.abs(np.diff(np.array(robot.q), axis=0)).max() * at.FPS <= CFG.robot.max_joint_speed + 1e-6
