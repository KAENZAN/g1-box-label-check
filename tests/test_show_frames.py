"""Key frames of a policy show: yaw from the palms, which faces the camera sees, the frame bank, merging reads."""
import math
import os

import numpy as np
import pytest

from g1_box_flip.perception.show_frames import FrameBank, box_yaw_from_palms, merge_reads, visible_face_quads

CAM = np.array([0.054, 0.0175, 0.47])
SIZE = (0.125, 0.125, 0.12)
CENTER = np.array([0.33, 0.0, -0.013])


def palms(yaw, width=0.34, bias=0.018):
    yp = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    c = np.array([0.33, 0.0, 0.0])
    return c + yp * width / 2 + np.array([bias, 0, 0]) / 2, c - yp * width / 2 - np.array([bias, 0, 0]) / 2


@pytest.mark.parametrize("deg", [-40, -20, -5, 0, 5, 20, 40])
def test_yaw_from_palms_round_trip(deg):
    pl, pr = palms(math.radians(deg))
    assert math.degrees(box_yaw_from_palms(pl, pr)) == pytest.approx(deg, abs=0.5)


def test_yaw_wraps_to_45():
    pl, pr = palms(math.radians(60))  # a box turned 60 deg looks like -30 deg: the other face is nearest
    assert math.degrees(box_yaw_from_palms(pl, pr)) == pytest.approx(-30, abs=0.5)


def test_square_box_shows_only_the_near_face():
    q = visible_face_quads(CENTER, SIZE, 0.0, CAM)
    assert [f["slot"] for f in q] == ["near"]
    assert q[0]["w"] == pytest.approx(0.125) and q[0]["h"] == pytest.approx(0.12)


@pytest.mark.parametrize("deg", [-45, 40, 45])
def test_turned_box_shows_two_faces(deg):
    q = visible_face_quads(CENTER, SIZE, math.radians(deg), CAM)
    slots = [f["slot"] for f in q]
    assert "near" in slots and len(slots) == 2
    assert all(f["cos"] >= 0.2 for f in q)


def test_quad_corner_order_is_top_left_first_seen_from_outside():
    q = visible_face_quads(CENTER, SIZE, 0.0, CAM)[0]["corners"]
    assert q[0][2] > q[3][2]  # top above bottom
    assert q[0][1] > q[1][1]  # near face seen from the robot: the left corner has the larger y
    assert np.allclose(q[:, 0], CENTER[0] - SIZE[0] / 2)


def test_bank_keeps_the_best_level_frames_and_copies_only_those():
    bank, copies = FrameBank(max_level=2, min_gap=3), [0]

    def img():
        copies[0] += 1
        return np.zeros((2, 2, 3), np.uint8), None

    for k, off in [(40, 0.02), (50, 0.01), (60, 0.03), (70, 0.005), (71, 0.004)]:
        bank.offer(k, 0.0, 0.1, off, (0.3, 0.0), img)
    assert len(bank.level) == 2
    assert min(f.off for f in bank.level) == 0.004 and max(f.off for f in bank.level) <= 0.01
    assert copies[0] < 5  # frame 60 (worse than both kept) was never copied


def test_bank_keeps_the_stillest_oblique_frame_per_10_degrees():
    bank = FrameBank()
    mk = lambda: (np.zeros((2, 2, 3), np.uint8), None)
    bank.offer(130, math.radians(22), 1.0, 0.1, (0.3, 0.0), mk)
    bank.offer(134, math.radians(24), 0.2, 0.1, (0.3, 0.0), mk)  # same bucket, stiller
    bank.offer(146, math.radians(44), 0.5, 0.1, (0.3, 0.0), mk)
    bank.offer(147, math.radians(70), 0.1, 0.1, (0.3, 0.0), mk)  # beyond 55 deg: ignored
    assert sorted(f.k for f in bank.oblique.values()) == [134, 146]


def test_bank_box_shift_follows_the_palms_and_is_clipped():
    bank = FrameBank()
    mk = lambda: (np.zeros((2, 2, 3), np.uint8), None)
    bank.offer(40, 0.0, 0.0, 0.0, (0.25, 0.0), mk)
    bank.offer(100, math.radians(30), 0.0, 0.0, (0.28, -0.01), mk)
    fr = bank.frames()[-1]
    assert np.allclose(bank.shift(fr), [0.03, -0.01])
    bank.offer(101, math.radians(50), 0.0, 0.0, (0.5, 0.0), mk)
    assert bank.shift(bank.frames()[-1])[0] == pytest.approx(0.08)


def test_merge_reads_votes_on_the_part_number_then_completeness():
    a = {"has_label": True, "part_no": "AB-1024", "name": None, "quantity": None, "conf": {"part_no": 0.9}}
    b = {"has_label": True, "part_no": "AB-1024", "name": "りんご", "quantity": 20, "conf": {"part_no": 0.8, "name": 0.8}}
    c = {"has_label": True, "part_no": "AB-1824", "name": "みかん", "quantity": 5, "conf": {"part_no": 0.99, "name": 0.99}}
    m = merge_reads([a, c, b])
    assert m["part_no"] == "AB-1024" and m["name"] == "りんご" and m["votes"] == 2 and m["n_reads"] == 3
    assert merge_reads([]) is None
    assert merge_reads([None, {"has_label": False}])["has_label"] is False


def test_adjacent_reads_only_join_when_they_confirm_and_name_a_new_face():
    pytest.importorskip("pinocchio")
    from g1_box_flip.robot.routine import LabelCheckRoutine

    near = {"has_label": True, "part_no": "AB-1024", "face": "正面", "box_id": "6"}
    adj_ok = {"has_label": True, "part_no": "AB-1024", "face": "左側面", "box_id": "6"}
    adj_dup = {"has_label": True, "part_no": "AB-1024", "face": "正面", "box_id": "6"}
    adj_bad = {"has_label": True, "part_no": "CD-7777", "face": "背面", "box_id": "6"}
    faces = [{"face": "side1", "reads": {"near": near}, "reads_adj": {"adj_a": adj_ok, "adj_b": adj_bad}},
             {"face": "side2", "reads": {"near": {"has_label": False}}, "reads_adj": {"adj_a": adj_dup}}]
    reads = LabelCheckRoutine.label_reads(None, faces)
    assert set(reads) == {"side1", "side2", "adj:左側面"}


def test_adjacent_face_is_out_of_view_below_30_degrees():
    assert [f["slot"] for f in visible_face_quads(CENTER, SIZE, math.radians(20), CAM)] == ["near"]


def test_merge_fills_fields_from_the_other_reads_of_the_same_part():
    from g1_box_flip.perception.show_frames import merge_reads

    reads = [{"has_label": True, "part_no": "P-202", "name": "緑茶ティーバッグ", "quantity": None},
             {"has_label": True, "part_no": "P-202", "name": None, "quantity": 20},
             {"has_label": True, "part_no": "P-101", "name": None, "quantity": 50}]
    m = merge_reads(reads)
    assert (m["part_no"], m["name"], m["quantity"], m["votes"]) == ("P-202", "緑茶ティーバッグ", 20, 2)
    assert m["filled"] == ["quantity"] or m["filled"] == ["name"]


def test_live_judge_rejects_only_on_agreeing_reads(tmp_path):
    """Reads during the hold (fake OCR server): one read of a disagreeing label does not reject, two agreeing do;
    a label that agrees with the faces before never rejects."""
    import numpy as np
    import pytest

    pytest.importorskip("torch")
    pytest.importorskip("pinocchio")
    from g1_box_flip.perception.label_check import load_catalog
    from g1_box_flip.robot import routine as RT

    cat = load_catalog(os.path.join(os.path.dirname(__file__), "..", "configs", "catalog.yaml"))
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float).T  # camera axes as columns: looking along +x
    quad = ([[0.4, 0.05, 0.05], [0.4, -0.05, 0.05], [0.4, -0.05, -0.05], [0.4, 0.05, -0.05]], 0.1, 0.1)
    rgb = np.full((480, 640, 3), 128, np.uint8)
    prior = {"side1": {"has_label": True, "part_no": "P-101", "name": "緑茶ティーバッグ", "quantity": 20}}

    def judge(read):
        return RT.LiveJudge("tcp://x", "side2", prior, cat, str(tmp_path), K, T,
                            reader=lambda url, paths: {paths[0]: dict(read)})

    j = judge({"has_label": True, "part_no": "P-101", "name": "緑茶ティーバッグ", "quantity": 50})
    j.offer(0, rgb, None, quad, block=True)
    assert j.reject is None  # one read
    j.offer(10, rgb, None, quad, block=True)
    assert j.reject and "数量" in j.reject
    j = judge({"has_label": True, "part_no": "P-101", "name": "緑茶ティーバッグ", "quantity": 20})
    for k in range(0, 40, 10):
        j.offer(k, rgb, None, quad, block=True)
    j2 = RT.LiveJudge("tcp://a,tcp://b", "side2", prior, cat, str(tmp_path), K, T, reader=lambda url, paths: {})
    assert j2.urls == ["tcp://a", "tcp://b"]
    assert j.reject is None and len(j.reads) == 4


def test_a_cut_part_number_does_not_outvote_the_whole_one():
    from g1_box_flip.perception.show_frames import merge_reads

    whole = {"has_label": True, "part_no": "P-303", "name": "ボールペン", "quantity": 10}
    cut = {"has_label": True, "part_no": "P-30", "name": "ポール", "quantity": 10}
    m = merge_reads([whole] * 3 + [cut] * 5)
    assert m["part_no"] == "P-303" and m["votes"] == 3
