import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pinocchio")
pytest.importorskip("coal")
pytest.importorskip("scipy")

from g1_box_flip import turn_release as tr  # noqa: E402
from g1_box_flip.kinematics import NOMINAL_ARM_Q, G1ArmKinematics  # noqa: E402
from g1_box_flip.robot import g1  # noqa: E402
from g1_box_flip.sim_config import CFG  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import turn_release as script  # noqa: E402

KIN = G1ArmKinematics()
C = CFG.release
# side, table vs pelvis, box centre, box yaw [deg]
CASES = [("left", -0.048, (0.33, 0.0), 0), ("right", -0.048, (0.33, 0.0), 0), ("left", -0.03, (0.30, 0.03), 10),
         ("right", -0.03, (0.36, -0.03), -10), ("left", -0.07, (0.33, -0.03), 10), ("right", -0.07, (0.30, -0.03), 10)]


@pytest.fixture(scope="module")
def plans():
    return {c: tr.plan_turn_release(c[0], KIN, c[1], c[2], np.radians(c[3])) for c in CASES}


def tips(q15):
    """Fingertips (left, right) in the pelvis frame."""
    W = tr.rpy(np.degrees(q15[14]), 0, 0)
    return [W @ (m.translation + m.rotation @ np.array([g.pinch_tip[0], -s * g.pinch_tip[1], 0]))
            for m, g, s in zip(KIN.palm_poses(q15[:14]), tr.hand_pair(), (1, -1))]


def test_the_box_is_let_go_beside_the_robot_on_the_asked_side(plans):
    for (side, tz, _, _), plan in plans.items():
        y = 0.33 if side == "left" else -0.33
        assert np.allclose(plan.landing, (0, y, tz + C.drop + 0.0625), atol=1e-6)
        mid = np.mean(tips(plan["lower"].q[-1]), 0)
        assert np.allclose(mid, plan.landing + [0, 0, C.grip_up], atol=0.005)


def test_the_hands_take_hold_of_the_box_where_it_stands(plans):
    for (_, tz, xy, yd), plan in plans.items():
        t = tips(plan["close"].q[-1])
        assert np.allclose(np.mean(t, 0), [*xy, tz + 0.0625 + C.grip_up], atol=0.003)
        side = tr.rpy(yd, 0, 0)[:, 1]
        assert np.isclose((t[0] - t[1]) @ side, 0.125 - 2 * C.squeeze, atol=0.004)


def test_speed_and_order(plans):
    for plan in plans.values():
        q = np.vstack([plan.q_ready, *(s.q for s in plan.segments)])
        v = np.abs(np.diff(q, axis=0)).max(0) * tr.FPS
        assert v[:14].max() <= CFG.robot.max_joint_speed + 1e-6 and v[14] <= C.max_waist_speed
        for s in plan.segments:
            if s.name in ("turn", "turn_back"):
                assert np.ptp(s.q[:, :14], axis=0).max() < 1e-12  # the arms hold still
            else:
                assert np.ptp(s.q[:, 14]) == 0  # and the waist while the arms move
        assert [s.name for s in plan.segments if s.holding] == ["close", "lift", "turn", "lower", "open"]
        assert np.allclose(plan.segments[-1].q[-1], plan.q_ready)
        assert min(t[2] for t in tips(plan["turn_back"].q[0])) > plan.table_z + 0.0625 + C.leave


def test_distances_turn_with_the_waist(plans):
    """The arms keep their distance to the torso while turning, not to the legs; turned the same way as the arms, the
    surroundings would never be met."""
    plan = plans[CASES[0]]
    q = plan["turn"].q[0].copy()
    a = plan.scene.distances(np.r_[q[:14], 0.0])
    b = plan.scene.distances(np.r_[q[:14], np.pi / 2])
    assert np.isclose(a["body"], b["body"], atol=1e-6) and abs(a["table"] - b["table"]) > 0.01
    far = tr.plan_turn_release("left", KIN, -0.048)["turn"]
    assert far.clear["table"] > C.limits.table


@pytest.mark.parametrize("kw", [
    dict(side="front"),
    dict(side="left", box_yaw=np.radians(20)),
    dict(side="left", box_yaw=float("nan")),
    dict(side="left", box_xy=(0.55, 0.0)),  # out of reach
    dict(side="left", box_xy=(0.36, 0.03), box_yaw=np.radians(-10)),  # 23 mm out of reach
    dict(side="left", angle_deg=120),
    dict(side="right", cups={"x": {"xy": [0.28, -0.30], "heading": 0}}),  # a cup in the way of the turn
    dict(side="left", cups={"x": {"xy": [0.33, 0.12], "heading": 0}}),  # a cup where the left hand comes down
])
def test_refuses(kw):
    with pytest.raises(tr.AttachError):
        tr.plan_turn_release(kin=KIN, table_z=-0.048, **kw)


def test_the_waist_command_is_limited():
    sh = g1.waist_shaper(0.0, 0.8, 250.0, 30.0)
    sh.set_target(np.array([3.0]))
    last = 0.0
    for _ in range(2000):
        q = float(sh.tick()[0])
        assert q - last <= 0.8 / 250 + 1e-12
        last = q
    assert np.isclose(last, g1.WAIST_LIMIT)
    with pytest.raises(ValueError, match="motion"):
        g1.G1Arms("none", mode="debug", waist=True)


class FakeRobot:
    def __init__(self, start=0.0, interrupt_at=None):
        self.q, self.w, self.n, self.interrupt_at = [], [start], 0, interrupt_at
        self.shaper, self.waist_shaper, self.stopped = SimpleNamespace(q_cmd=NOMINAL_ARM_Q.copy()), SimpleNamespace(q_cmd=np.array([start])), False

    def wait_state(self): pass
    def start(self): pass
    def set_gripper(self, _): pass
    def motor_q(self): return np.r_[np.zeros(12), self.w[-1], np.zeros(16)]
    def set_waist_target(self, w): self.w.append(float(w))
    def stop(self): self.stopped = True

    def set_arm_target(self, q):
        self.q.append(np.asarray(q).copy())
        self.n += 1
        if self.n == self.interrupt_at:
            raise KeyboardInterrupt


def play(plans, monkeypatch, interrupt_in=None, **kw):
    """Run the script on a fake robot; Ctrl-C in the middle of segment `interrupt_in`. Returns (robot, plan, prompts)."""
    plan = plans[CASES[0]]
    at = None
    if interrupt_in:
        i = [s.name for s in plan.segments].index(interrupt_in)
        at = 4 * tr.FPS + sum(len(s.q) for s in plan.segments[:i]) + len(plan.segments[i].q) // 2
    robot, asked = FakeRobot(kw.pop("start", 0.0), at), []
    monkeypatch.setattr(script.time, "sleep", lambda _: None)
    monkeypatch.setattr("builtins.input", lambda p="": asked.append((p, robot.n)) or "y")
    monkeypatch.setattr(script, "make_robot", lambda _: robot)
    monkeypatch.setattr(script, "plan_turn_release", lambda *_: plan)
    args = dict(cmd="run", side="left", box=None, estimate=False, no_cups=False, angle=90.0, empty=False, speed=1.0, step=False)
    script.run(SimpleNamespace(**{**args, **kw}), KIN, -0.048)
    return robot, plan, asked


@pytest.mark.parametrize("where", [None, "down", "lift", "turn", "lower", "up", "turn_back"])
def test_every_run_ends_at_the_ready_pose_with_the_waist_in_front(plans, monkeypatch, where):
    robot, plan, asked = play(plans, monkeypatch, where)
    assert robot.stopped and np.allclose(robot.q[-1], plan.q_ready[:14]) and robot.w[-1] == 0
    held = [a for a in asked if "holding the box" in a[0]]
    assert len(held) == (where in ("lift", "turn", "lower"))
    if held:  # nothing moved between the stop and Enter, and the hands only open after it
        assert held[0][1] == robot.interrupt_at
        width = lambda q: np.linalg.norm(np.subtract(*tips(np.r_[q, 0.0])))  # noqa: E731
        assert width(robot.q[robot.n - 1]) > width(robot.q[robot.interrupt_at - 1]) + 0.05


def test_a_run_does_not_start_with_a_turned_waist_or_a_wrong_angle(plans, monkeypatch):
    with pytest.raises(SystemExit, match="waist"):
        play(plans, monkeypatch, start=0.1)
    with pytest.raises(SystemExit, match="--empty"):
        play(plans, monkeypatch, angle=45.0)


def test_only_enter_lets_go(monkeypatch):
    answers = iter([KeyboardInterrupt, EOFError, ""])

    def ask(_):
        a = next(answers)
        if a != "":
            raise a
        return a

    monkeypatch.setattr("builtins.input", ask)
    monkeypatch.setattr(script.time, "sleep", lambda _: None)
    script.wait_enter("?")
    assert next(answers, None) is None


@pytest.mark.parametrize("size, ok", [((0.126, 0.121, 0.127), True), ((0.17, 0.128, 0.125), False), ((0.125, 0.125, 0.09), False)])
def test_something_that_does_not_measure_like_the_box_is_refused(monkeypatch, tmp_path, size, ok):
    pytest.importorskip("cv2")
    from g1_box_flip.perception import box_pose
    from g1_box_flip.robot import camera

    est = box_pose.BoxEstimate(True, np.array([0.33, 0.0, 0.01]), 0.05, np.array(size), -0.048, 1000)
    monkeypatch.setattr(camera, "make_camera", lambda _: SimpleNamespace(read_rgbd=lambda: (None, None), close=lambda: None))
    monkeypatch.setattr(box_pose, "estimate_box", lambda *_, **__: est)
    (tmp_path / "c.json").write_text(script.json.dumps({"K": np.eye(3).tolist(), "T_base_cam": np.eye(4).tolist()}))
    args = SimpleNamespace(calib=str(tmp_path / "c.json"), camera="x")
    if ok:
        xy, yaw = script.box_from_camera(args, -0.048)
        assert np.allclose(xy, (0.33, 0.0)) and yaw == 0.05
    else:
        with pytest.raises(SystemExit, match="measures"):
            script.box_from_camera(args, -0.048)


def test_hand_over_from_a_hold():
    """plan_from_hold: from the hold (fingertips on the box, here the plan's own carry pose moved 3 cm down and 2 cm right)
    to the start of the turn; refused when the hands are open."""
    import numpy as np

    from g1_box_flip.kinematics import G1ArmKinematics
    from g1_box_flip.turn_release import AttachError, plan_from_hold, plan_tail, tips_of

    kin = G1ArmKinematics()
    tail = plan_tail("left", kin, -0.073)
    q_lift = tail["lift"].q[-1]
    segs = plan_from_hold(tail, kin, q_lift)
    assert [s.name for s in segs] == ["carry"] and np.abs(segs[-1].q[-1] - tail["lift"].q[-1]).max() < 1e-9
    t0, t1 = tips_of(kin, segs[0].q[0, :14]), tips_of(kin, segs[0].q[-1, :14])
    assert abs(np.linalg.norm(t0[0] - t0[1]) - np.linalg.norm(t1[0] - t1[1])) < 0.004  # the grip does not loosen
    q_open = tail["open"].q[-1].copy()
    q_open[14] = 0.0
    with pytest.raises(AttachError, match="do not hold"):
        plan_from_hold(tail, kin, q_open)
