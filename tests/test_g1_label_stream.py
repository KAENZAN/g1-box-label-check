"""No model downloads, ROS or camera needed."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import g1_label_stream as stream  # noqa: E402

CAT = stream.lc.load_catalog(str(ROOT / "configs/catalog.yaml"))
GOOD = dict(status="candidate", has_label=True, part_no="P-101",
            name="緑茶ティーバッグ", quantity=20, confirmed=True)
BLANK = {"status": "verified_blank"}


def box(**kw):
    return stream.check_box(dict(front=GOOD, right=BLANK, back=BLANK, left=kw or GOOD), CAT)


def test_accept():
    assert box()["tag"]["id"] == "T1"


@pytest.mark.parametrize("change", [dict(quantity=21), dict(part_no="P-110"), dict(name="紙コップ")])
def test_disagreement(change):
    assert box(**{**GOOD, **change})["decision"] == "reject"


@pytest.mark.parametrize("change", [dict(confirmed=False), dict(status="retry"), dict(quantity=None)])
def test_incomplete(change):
    assert box(**{**GOOD, **change})["decision"] == "unsure"


def test_missing_or_all_blank():
    assert stream.check_box({"front": GOOD}, CAT)["decision"] == "unsure"
    assert stream.check_box(dict.fromkeys(stream.FACES, BLANK), CAT)["decision"] == "unsure"


def test_votes_reset():
    votes = stream.Votes()
    for r in [GOOD, GOOD, {"status": "multiple"}, GOOD, dict(GOOD, quantity=21), GOOD, GOOD]:
        assert not votes.push(r)["confirmed"]
    assert votes.push(GOOD)["confirmed"]


def test_multiple(monkeypatch):
    frame = np.zeros((300, 600, 3), np.uint8)
    frame[30:180, 30:240] = frame[30:180, 320:530] = 255
    monkeypatch.setattr(stream.lc, "ocr_lines", lambda *args: [])
    result = stream.inspect(frame, None, CAT)
    assert result["status"] == "multiple" and len(result["labels"]) == 2


def test_low_confidence(monkeypatch):
    lines = [("品名緑茶ティーバッグ", .99, 0, 0), ("品番P-101", .7, 0, 40), ("数量20袋", .99, 0, 80)]
    monkeypatch.setattr(stream.lc, "ocr_lines", lambda *args: lines)
    r = stream.inspect(np.eye(320, dtype=np.uint8)[:, :, None].repeat(3, axis=2) * 255, None, CAT)
    assert r["status"] == "retry" and r["part_no"] == "P-101"


@pytest.mark.parametrize("header", ["箱6·左侧面", "箱６・左側面"])
def test_box_header_is_not_a_sku(header):
    lines = [(s, .95, 0, i*40) for i, s in enumerate([header, "ボールペン", "P-303", "10本"])]
    r = stream.parse_product(lines, .8)
    assert (r["box_id"], r["face"], r["part_no"], r["quantity"]) == ("6", "left", "P-303", 10)


def test_blank_is_not_evidence():
    r = stream.inspect(np.zeros((64, 64, 3), np.uint8), None, CAT)
    assert r["status"] == "retry" and r["reason"] == "blur"


def pair(a="left", b="front", second="6"):
    return dict(status="multiple", labels=[dict(GOOD, face=a, box_id="6"),
                                           dict(GOOD, face=b, box_id=second)])


def test_two_independent_faces_and_reset():
    v = stream.Votes(2)
    assert not any(x["confirmed"] for x in v.push(pair())["labels"])
    assert all(x["confirmed"] for x in v.push(pair("front", "left"))["labels"])
    v.push({"status": "retry"})
    assert not any(x["confirmed"] for x in v.push(pair())["labels"])


@pytest.mark.parametrize("r", [pair("front"), pair("back"), pair(second="7"), pair(None)])
def test_ambiguous_pair(r):
    votes = stream.Votes(2)
    for _ in range(3):
        assert not any(x["confirmed"] for x in votes.push(r)["labels"])


def test_invalid_part_and_conflicting_identity():
    assert box(**dict(GOOD, part_no="6"))["decision"] == "unsure"
    assert box(**dict(GOOD, face="front"))["decision"] == "unsure"
    records = dict(front=dict(GOOD, box_id="1"), left=dict(GOOD, box_id="2"), right=BLANK, back=BLANK)
    assert stream.check_box(records, CAT)["decision"] == "unsure"


def test_shipping_cards():
    good = dict(part_no="P-101", destination="東京センター行き", conf=.99, at_edge=False)
    cards = [good, dict(good, at_edge=True), dict(good, destination=None),
             dict(good, part_no="P-202"), dict(good, conf=.6)]
    assert stream.verified_tags(cards, CAT, .8) == [good]


def scene(table_bgr, label=255):
    """Cardboard face with a label that reaches the table at the bottom of the ROI."""
    frame = np.full((400, 600, 3), (60, 110, 160), np.uint8)
    frame[300:] = table_bgr
    frame[150:300, 200:425] = label
    return frame


def test_table_colour_defaults_to_the_simulator():
    assert stream.table_color() == stream.table_color("#A0A4A4") == (0xA4, 0xA4, 0xA0)
    assert stream.table_color("none") is None
    with pytest.raises(ValueError):
        stream.table_color("grey")


@pytest.mark.parametrize("gain", [.85, 1., 1.15])
def test_label_on_the_venue_table(gain):
    table = stream.table_color()
    frame = scene(tuple(min(255, round(gain * c)) for c in table))
    assert not list(stream.patches(frame))  # the grey table passes for paper and swallows the label
    (_, quad), = stream.patches(frame, table)
    assert np.abs(np.array(quad) - [[200, 150], [424, 150], [424, 299], [200, 299]]).max() <= 3


def test_shaded_label_is_not_mistaken_for_the_table():
    table = stream.table_color()
    frame = scene((30, 30, 30), label=table)  # a label as dark as the table, enclosed by the face
    frame[290:300] = (60, 110, 160)
    assert len(list(stream.patches(frame, table))) == 1


def test_table_without_a_label_gives_no_candidate():
    frame = scene(stream.table_color(), label=(60, 110, 160))
    assert not list(stream.patches(frame, stream.table_color()))


def test_box_surrounded_by_the_table_and_a_card_lying_on_it():
    table = stream.table_color()
    frame = np.full((720, 1280, 3), table, np.uint8)  # the table fills the view around the box
    frame[150:550, 400:900] = (70, 120, 165)
    frame[250:430, 520:790] = 255
    frame[600:690, 100:300] = 255  # shipping card on the table, not a box label
    assert not list(stream.patches(frame))  # nested inside the table contour
    (_, quad), = stream.patches(frame, table)
    assert np.abs(np.array(quad) - [[520, 250], [789, 250], [789, 429], [520, 429]]).max() <= 3
