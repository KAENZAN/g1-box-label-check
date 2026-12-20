"""The routine stops turning the box once two labels disagree (early_reject), and not otherwise."""
import json
import os

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("pinocchio")

from g1_box_flip.perception.box_pose import BoxEstimate  # noqa: E402
from g1_box_flip.perception.label_check import load_catalog  # noqa: E402
from g1_box_flip.robot import routine as RT  # noqa: E402

CAT = load_catalog(os.path.join(os.path.dirname(__file__), "..", "configs", "catalog.yaml"))
P = CAT["products"]


def run(tmp_path, labels, early):
    """labels: per side face, None (no label) or (product index, overrides)."""
    r = RT.LabelCheckRoutine.__new__(RT.LabelCheckRoutine)
    r.out_dir, r.log, r.catalog, r.tags, r.early_reject = str(tmp_path), [], CAT, None, early
    est = BoxEstimate(True, np.array([0.235, 0.0, 0.04]), 0.0, np.array([0.125] * 3), -0.02, 0)
    far = BoxEstimate(True, np.array([0.345, 0.0, 0.04]), 0.0, np.array([0.125] * 3), -0.02, 0)
    done = []
    r.estimate = lambda tag: (est, None)
    r.recentre = lambda e: e
    r.do = lambda prim, e, check: (done.append(prim), far if prim == "push" else est)[1]

    def capture(name, rgb, e=None, **kw):
        lab = labels[len([d for d in done if d == "push"]) - 1]
        read = {"has_label": False} if lab is None else {
            "has_label": True, "name": P[lab[0]]["names"][0], "part_no": P[lab[0]]["part_no"], "quantity": 12, **lab[1]}
        return {"face": name, "reads": {"near": read}}

    r.capture = capture
    faces = r.run("pushpull")
    return faces, done, r.decision, json.load(open(os.path.join(str(tmp_path), "routine.json")))


def test_stops_after_the_face_that_disagrees(tmp_path):
    faces, done, dec, saved = run(tmp_path, [(0, {}), (0, {"part_no": "AB-1042"}), (0, {}), None], early=True)
    assert len(faces) == 2 and dec["decision"] == "reject" and saved["decision"]["decision"] == "reject"
    assert done[-1] == "pull"  # the box is pulled back before the routine ends, and not turned again
    assert done.count("push") == 2 and sum(p.startswith("rotate") for p in done) >= 2


def test_all_four_faces_when_labels_agree_or_early_reject_is_off(tmp_path):
    faces, done, dec, _ = run(tmp_path, [(1, {}), None, (1, {}), None], early=True)
    assert len(faces) == 4 and dec["decision"] == "accept" and dec["tag"]["id"] == "T2"
    faces, done, dec, _ = run(tmp_path, [(0, {}), (0, {"quantity": 6}), (0, {}), None], early=False)
    assert len(faces) == 4 and dec["decision"] == "reject"


def test_a_disagreement_on_the_last_face_is_still_found(tmp_path):
    faces, _, dec, _ = run(tmp_path, [(2, {}), None, None, (2, {"quantity": 30})], early=True)
    assert len(faces) == 4 and dec["decision"] == "reject"


def test_show_turn_out_scales_the_extra_with_the_table_height(monkeypatch):
    """turn_out_extra_deg is added in full with the table 4 cm below the pelvis or higher, 60% of it at 7 cm,
    and never less than half (the same rule as the pinch_v3 demonstrations)."""
    import math

    monkeypatch.setattr(RT, "SHOW_TURN_OUT", math.radians(45.0))
    monkeypatch.setattr(RT, "SHOW_TURN_OUT_EXTRA", math.radians(10.0))
    deg = lambda tz: math.degrees(RT.show_turn_out(tz))  # noqa: E731
    assert deg(-0.02) == pytest.approx(55.0)
    assert deg(-0.04) == pytest.approx(55.0)
    assert deg(-0.07) == pytest.approx(51.0)
    assert deg(-0.10) == pytest.approx(50.0)
    monkeypatch.setattr(RT, "SHOW_TURN_OUT_EXTRA", 0.0)
    assert deg(-0.07) == pytest.approx(45.0)


def test_pinch_height_follows_the_table_height(monkeypatch):
    """Table 7.3 cm below the pelvis, box on the diagonal 35 cm ahead: the left hand's first contact pose is out of
    reach at the usual pinch height and the plan is refused; with grip_table_ref the hands keep the height they have
    at the reference table and the plan is accepted."""
    import math

    from g1_box_flip.kinematics import NOMINAL_ARM_Q, G1ArmKinematics

    kin, tz = G1ArmKinematics(), -0.073
    rpos, rquat = RT.ready_pose(tz)
    q_ready, _ = RT.ik(kin, rpos, rquat, NOMINAL_ARM_Q, iters=300, body=False)
    est = BoxEstimate(True, np.array([0.35, 0.0, tz + 0.0625]), math.radians(44.0), np.array([0.125, 0.125, 0.125]), tz, 0, "test")
    monkeypatch.setattr(RT, "SHOW_GRIP_TABLE_REF", None)
    with pytest.raises(RuntimeError, match="out of reach"):
        RT.plan_show(est, tz, kin, q_ready, math.radians(46.0), math.radians(45.0), read=True)
    monkeypatch.setattr(RT, "SHOW_GRIP_TABLE_REF", -0.048)
    traj, k_hold, quad, rx = RT.plan_show(est, tz, kin, q_ready, math.radians(46.0), math.radians(45.0), read=True)
    assert len(traj) > 100


def test_a_missing_box_estimate_does_not_stop_the_routine_with_the_policy(tmp_path):
    """Depth estimate fails before every show: with the policy doing the shows each show still runs (three "next",
    one "last"), without scripted corrections; the scripted routine stops, as before."""
    r = RT.LabelCheckRoutine.__new__(RT.LabelCheckRoutine)
    r.out_dir, r.log, r.catalog, r.tags, r.early_reject = str(tmp_path), [], CAT, None, False
    r.executor, r.vla_prims, r.client, r.table_z, r.decision, r.act_on_decision = "vla", ("show",), object(), -0.073, None, False
    bad = BoxEstimate(False, np.zeros(3), 0.0, np.zeros(3), -0.073, 0, "no points")
    shows = []
    r.estimate = lambda tag: (bad, None)
    r.run_show_vla = lambda est, last: (shows.append((est.reason, bool(last))), ("rgb", None, None, None))[1]
    r.run_show = lambda *a, **k: pytest.fail("no scripted step without an estimate")
    r.capture = lambda name, rgb, quad=None, hires=None, frames=None: {"face": name}
    r._finish = lambda faces: faces
    assert len(r.run_show_routine()) == 4
    assert shows == [("nominal", False)] * 3 + [("nominal", True)]
    r.executor = "expert"
    with pytest.raises(RuntimeError, match="box not found"):
        r.run_show_routine()


@pytest.mark.parametrize("aside, expected", [(True, ["set_aside"]), (False, [])])
def test_a_rejected_box_is_set_aside_only_when_robot_run_does_not_hand_it_over(tmp_path, aside, expected):
    """robot_run --on_reject hand_over: the routine leaves the rejected box where it is (set_aside_on_reject False);
    scripts/turn_release.py takes it after the routine. Default: set aside as before."""
    r = RT.LabelCheckRoutine.__new__(RT.LabelCheckRoutine)
    r.out_dir, r.log, r.catalog, r.tags, r.early_reject = str(tmp_path), [], CAT, None, False
    r.executor, r.vla_prims, r.client, r.table_z, r.decision, r.act_on_decision = "vla", ("show",), object(), -0.073, None, True
    r.set_aside_on_reject, r.acted = aside, None
    bad = BoxEstimate(False, np.zeros(3), 0.0, np.zeros(3), -0.073, 0, "no points")
    calls = []
    r.estimate = lambda tag: (bad, None)
    r.run_show_vla = lambda est, last: ("rgb", None, None, None)
    r.capture = lambda name, rgb, quad=None, hires=None, frames=None: {"face": name}
    r.set_aside = lambda est: calls.append("set_aside") or True
    r._finish = lambda faces: (setattr(r, "decision", {"decision": "reject", "why": "labels differ"}), faces)[1]
    r.run_show_routine()
    assert calls == expected
    assert r.acted == ("set_aside" if aside else None)


def test_an_estimate_that_does_not_measure_like_a_box_is_not_the_box():
    """12/20 robot: 3 x 5 x 2 cm at x 0.67 was taken for the box and its footprint remembered."""
    ok = lambda size, reason="": RT._sane_box(BoxEstimate(True, np.array([0.33, 0.0, 0.0]), 0.0, np.array(size), -0.073, 100, reason)).ok  # noqa: E731
    assert ok([0.125, 0.131, 0.132])
    assert not ok([0.03, 0.048, 0.02])
    assert not ok([0.03, 0.048, 0.047], "truncated")
    assert ok([0.08, 0.13, 0.13], "truncated")
    assert not ok([0.544, 0.158, 0.149])  # the box together with a hand (12/20)


def test_point_when_every_read_part_number_has_the_same_digits():
    """12/20 robot, a P-303 box: side 2 read as garbage ('10', 'P-JO'), side 4 as P-30J. Every face whose 品番 was read
    says 303: point at P-303's tag. Different digits or no 品番 at all: no."""
    from g1_box_flip.perception.label_check import decide

    lab = lambda pn, name="ボールベン", q=None: {"has_label": True, "part_no": pn, "name": name, "quantity": q}  # noqa: E731
    reads = {"side1": lab("P-303", q=10), "side2": lab("10", "P-JO"), "side3": lab("P-303"), "side4": lab("P-30J")}
    d = decide(reads, n_faces=4, catalog=CAT)
    assert d["decision"] == "unsure"
    a = RT._accept_on_part_digits(reads, CAT)
    assert a["decision"] == "accept" and a["part_no"] == "P-303" and a["tag"]["id"] == "T3"
    assert RT._accept_on_part_digits({"side1": lab("P-303"), "side2": lab("P-101")}, CAT) is None
    assert RT._accept_on_part_digits({"side1": lab(None), "side2": {"has_label": False}}, CAT) is None
