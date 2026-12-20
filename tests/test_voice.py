"""Announcements: which clip is said when, and that a missing player never stops the robot."""
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from g1_box_flip.robot import routine as RT
from g1_box_flip.robot import voice as V


@pytest.mark.parametrize("name", ["match", "mismatch", "tokyo", "osaka", "fukuoka"])
def test_clips_are_in_the_robots_format_and_short(name):
    assert 1 < len(V.load_clip(name)) / (2 * V.RATE) < 7


@pytest.mark.parametrize("part_no, clip", [("P-101", "tokyo"), ("P-202", "osaka"), ("P-303", "fukuoka"), ("P-999", None)])
def test_city_of_a_part(part_no, clip):
    assert RT.city_clip(part_no) == clip


@pytest.mark.parametrize("decision, handed_over, said", [
    ("accept", None, ["match"]), ("reject", None, ["mismatch"]), ("unsure", None, []), ("reject", {"why": "x"}, [])])
def test_the_decision_is_said_once(monkeypatch, tmp_path, decision, handed_over, said):
    import g1_box_flip.perception.label_check as LC
    monkeypatch.setattr(LC, "decide", lambda *a, **k: {"decision": decision, "why": ""})
    monkeypatch.setattr(RT, "_accept_on_part_digits", lambda *a: None)
    r, heard = RT.LabelCheckRoutine.__new__(RT.LabelCheckRoutine), []
    r.voice, r.handed_over, r.catalog, r.tags, r.log = SimpleNamespace(say=heard.append), handed_over, None, None, []
    r.out_dir, r.label_reads = str(tmp_path), lambda faces: {}

    r._finish([{"reads": {}}])

    assert heard == said


def test_the_city_is_said_when_the_finger_is_at_the_tag():
    sent, at = [], []
    robot = SimpleNamespace(set_arm_target=lambda q: sent.append(float(q[0])))
    plan = SimpleNamespace(path=np.arange(5.0)[:, None] * np.ones(14))

    RT.follow_point(robot, plan, lambda rec, step, n: [step(k) for k in range(n)], lambda: at.append(sent[-1]))

    assert at == [4.0]


def test_a_player_that_stops_does_not_stop_the_robot(capfd):
    v = V.Voice("none", command=[sys.executable, "-c", "pass"])
    v._proc.wait(10)
    t = time.time()

    for _ in range(3):
        v.say("match")
    v.close()

    assert time.time() - t < 1 and "player has stopped" in capfd.readouterr().out


def test_clips_play_in_order_after_close(tmp_path):
    out = tmp_path / "heard"
    v = V.Voice("none", command=[sys.executable, "-c", f"import sys; open({str(out)!r}, 'w').write(sys.stdin.read())"])
    p = v._proc
    v.say("match"); v.say("tokyo"); v.close()

    assert p.wait(10) == 0 and out.read_text() == "match\ntokyo\n"


@pytest.mark.parametrize("name", ["tokyo", "mismatch"])
def test_a_clip_is_sent_whole_in_messages_of_at_most_three_seconds(monkeypatch, name):
    sent = []
    monkeypatch.setattr(V.time, "sleep", lambda s: None)

    V.play(SimpleNamespace(PlayStream=lambda app, stream, pcm: sent.append(pcm) or (0, None)), name)

    assert b"".join(sent) == V.load_clip(name) and max(map(len, sent)) <= V.CHUNK
