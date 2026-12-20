"""Label check of challenge 3: field parsing, part-number / name matching, the box decision."""
import os

from g1_box_flip.perception.label_check import (decide, load_catalog, match_name, normalize_name, normalize_part_no,
                                                 parse_fields, part_key)

CAT = load_catalog(os.path.join(os.path.dirname(__file__), "..", "configs", "catalog.yaml"))
P = CAT["products"]


def lab(i=0, qty=12, **over):
    return {"has_label": True, "name": P[i]["names"][0], "part_no": P[i]["part_no"], "quantity": qty, **over}


BARE = {"has_label": False, "name": None, "part_no": None, "quantity": None}


def L(*texts, x=10.0):
    return [(t, 0.95, x, 40.0 * i) for i, t in enumerate(texts)]


def test_part_no_normalization():
    assert normalize_part_no(" ab－1024 ") == "AB-1024"
    assert part_key("AB-1O24") == part_key("ab 1024")
    assert part_key("EF-3378") != part_key("EF-3878")


def test_name_normalization_and_catalog_match():
    assert normalize_name("品名：ミネラルウォーター") == normalize_name("ﾐﾈﾗﾙｳｫｰﾀｰ")
    assert match_name("緑茶テイーバツグ", CAT) == "緑茶ティーバッグ"
    assert match_name("X", CAT) is None


def test_parse_colon_layout():
    f = parse_fields(L("品名：りんごジュース", "品番：AB-1024", "数量：24"))
    assert (f["name"], f["part_no"], f["quantity"]) == ("りんごジュース", "AB-1024", 24)


def test_parse_table_layout():
    lines = [("品名", 0.9, 10, 20), ("特選緑茶", 0.9, 120, 22), ("品番", 0.9, 10, 60), ("CD-2051", 0.9, 120, 61),
             ("数量", 0.9, 10, 100), ("6個", 0.9, 120, 99)]
    f = parse_fields(lines)
    assert (f["name"], f["part_no"], f["quantity"]) == ("特選緑茶", "CD-2051", 6)


def test_parse_without_keys():
    f = parse_fields(L("特選緑茶", "CD-2051", "12"))
    assert (f["name"], f["part_no"], f["quantity"]) == ("特選緑茶", "CD-2051", 12)


def test_accept_one_label_gives_the_tag():
    d = decide({"side1": lab(1), "side2": BARE, "side3": BARE, "side4": BARE}, catalog=CAT)
    assert d["decision"] == "accept" and d["tag"]["id"] == P[1]["tag"]["id"]


def test_accept_four_labels():
    d = decide({f"side{i}": lab(2) for i in range(1, 5)}, catalog=CAT)
    assert d["decision"] == "accept" and d["part_no"] == P[2]["part_no"]


def test_reject_on_part_no_name_quantity():
    base = {"side1": lab(0), "side2": BARE, "side3": BARE}
    assert decide({**base, "side4": lab(0, part_no="AB-1042")}, catalog=CAT)["decision"] == "reject"
    assert decide({**base, "side4": lab(0, name=P[1]["names"][0])}, catalog=CAT)["decision"] == "reject"
    assert decide({**base, "side4": lab(0, qty=10)}, catalog=CAT)["decision"] == "reject"
    assert decide({**base, "side4": lab(0, qty=10)}, catalog=CAT, compare=("part_no", "name"))["decision"] == "accept"


def test_reject_before_all_faces_are_seen():
    assert decide({"side1": lab(0), "side2": lab(1)}, catalog=CAT)["decision"] == "reject"


def test_reject_name_of_another_part_no_on_one_label():
    d = decide({"side1": lab(0, name=P[2]["names"][0]), "side2": BARE, "side3": BARE, "side4": BARE}, catalog=CAT)
    assert d["decision"] == "reject"


def test_unsure_cases():
    assert decide({"side1": lab(0), "side2": BARE, "side3": BARE}, catalog=CAT)["decision"] == "unsure"  # a face unseen
    assert decide({f"side{i}": BARE for i in range(1, 5)}, catalog=CAT)["decision"] == "unsure"  # no label at all
    unread = {"has_label": True, "name": None, "part_no": None, "quantity": None}
    assert decide({"side1": lab(0), "side2": unread, "side3": BARE, "side4": BARE}, catalog=CAT)["decision"] == "unsure"


def test_garbled_name_does_not_reject():
    d = decide({"side1": lab(2), "side2": lab(2, name="ミネラルウオター"), "side3": BARE, "side4": BARE}, catalog=CAT)
    assert d["decision"] == "accept"


def test_no_tag_for_unknown_part_no():
    d = decide({"side1": lab(0, part_no="ZZ-9999", name=None), "side2": BARE, "side3": BARE, "side4": BARE}, catalog=CAT)
    assert d["decision"] == "no_tag"


def test_without_catalog():
    empty = {"products": [], "decoys": []}
    assert decide({f"side{i}": lab(0) for i in range(1, 5)}, catalog=empty)["decision"] == "accept"
    r = {"side1": lab(0), "side2": lab(0, name="焙煎コーヒー豆"), "side3": BARE, "side4": BARE}
    assert decide(r, catalog=empty)["decision"] == "reject"


# ---- shipping tags scanned on the table ----------------------------------------------------------
def tag_lines(layout="colon", gap=110.0, column=False):
    """OCR lines of the three catalog tags in a row (or a column): (text, conf, x left, y centre)."""
    out = []
    for i, p in enumerate(P):
        x0, y0 = (40.0, 60.0 + i * (60 + gap)) if column else (40.0 + i * (90 + gap), 60.0)
        d, n = p["tag"]["destination"], p["part_no"]
        if layout == "colon":
            out += [(f"行き先：{d}", 0.95, x0, y0), (f"品番：{n}", 0.95, x0, y0 + 26)]
        elif layout == "table":
            out += [("行き先", 0.9, x0, y0), (d, 0.9, x0 + 22, y0 + 1), ("品番", 0.9, x0, y0 + 26), (n, 0.9, x0 + 22, y0 + 27)]
        else:  # the keys were lost
            out += [(d, 0.9, x0, y0), (n, 0.9, x0, y0 + 26)]
    return out


def test_tags_from_lines_all_layouts():
    from g1_box_flip.perception.label_check import tags_from_lines

    for layout in ("colon", "table", "bare"):
        for column in (False, True):
            tags = tags_from_lines(tag_lines(layout, column=column)[::-1])  # OCR order is arbitrary
            assert [(t["id"], t["part_no"], t["destination"]) for t in tags] == [
                (f"T{i + 1}", p["part_no"], p["tag"]["destination"]) for i, p in enumerate(P)], (layout, column)
            assert tags[0]["order"] == ("far_to_near" if column else "left_to_right")


def test_tags_close_together_and_a_box_label_in_view():
    from g1_box_flip.perception.label_check import tags_from_lines

    lines = tag_lines("colon", gap=10.0)  # cards 1 cm apart
    lines += [("品名：特選緑茶", 0.95, 500.0, 300.0), ("品番：CD-2051", 0.95, 500.0, 326.0), ("数量：6", 0.95, 500.0, 352.0)]
    tags = tags_from_lines(lines)
    assert [t["part_no"] for t in tags] == [p["part_no"] for p in P]  # the product label is not a tag
    assert tags_from_lines([("東京", 0.9, 10.0, 10.0)]) == []


def test_decide_with_scanned_tags():
    from g1_box_flip.perception.label_check import tags_from_lines, tags_to_catalog

    tags = tags_from_lines(tag_lines("colon")[::-1])
    cat = tags_to_catalog(tags)  # 品番 and destinations only: no product names
    d = decide({"a": lab(1), "b": BARE, "c": lab(1), "d": BARE}, catalog=cat)
    assert d["decision"] == "accept" and d["tag"]["id"] == "T2" and d["tag"]["destination"] == P[1]["tag"]["destination"]
    assert d["tag"]["slot"] == 1 and len(d["tag"]["uv"]) == 2
    # names are still compared, label against label
    assert decide({"a": lab(1), "b": lab(1, name="焙煎コーヒー豆"), "c": BARE, "d": BARE}, catalog=cat)["decision"] == "reject"
    assert decide({"a": lab(1), "b": lab(1, part_no="CD-2057")}, catalog=cat)["decision"] == "reject"  # before all faces
    assert decide({"a": lab(0, part_no="ZZ-9999"), "b": BARE, "c": BARE, "d": BARE}, catalog=cat)["decision"] == "no_tag"
    # with a catalog file behind it the names are a closed set again, and a name of another 品番 rejects
    cat2 = tags_to_catalog(tags, CAT)
    assert cat2["products"][0]["names"] == P[0]["names"]
    assert decide({"a": lab(0, name=P[1]["names"][0]), "b": BARE, "c": BARE, "d": BARE}, catalog=cat2)["decision"] == "reject"
    # two copies of a tag: the first one is the product's tag
    two = tags_to_catalog(tags + [{**tags[0], "id": "T4", "slot": 3}])
    assert two["products"][0]["tag"]["id"] == "T1" and two["products"][0]["copies"][0]["id"] == "T4"


def test_product_label_reads_are_unchanged_by_the_destination_key():
    f = parse_fields(L("品名：りんごジュース", "品番：AB-1024", "数量：24"))
    assert f["destination"] is None
    f = parse_fields(L("行き先：東京", "品番：AB-1024"))
    assert (f["destination"], f["part_no"], f["name"]) == ("東京", "AB-1024", None)


def test_tag_destination_when_its_key_was_misread():
    from g1_box_flip.perception.label_check import tags_from_lines

    lines = [("行志先", 0.9, 10.0, 10.0), ("東京", 0.9, 32.0, 11.0), ("品番", 0.9, 10.0, 36.0), ("AB-1024", 0.9, 32.0, 37.0),
             ("行き光：大阪", 0.9, 210.0, 10.0), ("品番：CD-2051", 0.9, 210.0, 36.0)]
    tags = tags_from_lines(lines)
    assert [(t["part_no"], t["destination"], t["keyed"]) for t in tags] == [("AB-1024", "東京", True), ("CD-2051", "大阪", True)]
    # a part-number-like string without its key (text read the wrong way up) is a tag, but not a keyed one
    assert tags_from_lines([("20T-8V", 0.8, 10.0, 10.0)])[0]["keyed"] is False


def test_tags_official_set_of_18_cards():
    """Condition sheet (12/18): 3 kinds x 6 cards. Every card is found, the catalog has one product per
    kind with the other five cards as copies, and a destination the scan lost comes from the catalog."""
    from g1_box_flip.perception.label_check import tags_from_lines, tags_to_catalog

    kinds = [("P-101", "東京センター行き"), ("P-202", "大阪センター行き"), ("P-303", "福岡センター行き")]
    lines = []
    for i in range(18):
        pn, dest = kinds[i % 3]
        x, y = 40 + 260 * (i % 6), 30 + 180 * (i // 6)
        lines += [("行き先：", 0.9, x, y), (dest, 0.9, x + 10, y + 45), (f"品番：{pn}", 0.9, x, y + 95)]
    tags = tags_from_lines(lines)
    assert len(tags) == 18 and all(t["destination"] == dict(kinds)[t["part_no"]] for t in tags)
    cat = tags_to_catalog(tags)
    assert sorted(p["part_no"] for p in cat["products"]) == ["P-101", "P-202", "P-303"]
    assert all(len(p["copies"]) == 5 for p in cat["products"])
    lost = [dict(next(t for t in tags if t["part_no"] == pn), destination=None) for pn, _ in kinds]
    base = {"products": [{"part_no": pn, "names": [], "tag": {"id": "T", "destination": d}} for pn, d in kinds], "decoys": []}
    assert {p["part_no"]: p["tag"]["destination"] for p in tags_to_catalog(lost, base)["products"]} == dict(kinds)
    assert all(p["tag"]["destination"] is None for p in tags_to_catalog(lost)["products"])


def test_quantity_with_a_misread_key():
    f = parse_fields(L("品名ポールペン", "品再P-303", "敌量10本"))
    assert (f["part_no"], f["quantity"]) == ("P-303", 10)
    f = parse_fields(L("品名", "緑茶イーバッグ", "品P-101", "政温20袋"))
    assert (f["part_no"], f["quantity"]) == ("P-101", 20)


def _q(part_no, qty, name="緑茶ティーバッグ"):
    return {"has_label": True, "part_no": part_no, "name": name, "quantity": qty}


def test_the_unit_glyph_read_as_a_digit_is_not_a_disagreement():
    """12/20 robot: '20袋' read as 206 on one face and 208 on another: the same label, not two quantities."""
    four = {"side1": _q("P-101", 206), "side2": _q("P-101", 208), "side3": _q("P-101", 20), "side4": _q("P-101", 200)}
    d = decide(four, catalog=CAT)
    assert d["decision"] == "accept", d


def test_real_quantity_disagreements_still_reject():
    assert decide({"side1": _q("P-101", 20), "side2": _q("P-101", 24)}, catalog=CAT)["decision"] == "reject"
    assert decide({"side1": _q("P-101", 20), "side2": _q("P-101", 12)}, catalog=CAT)["decision"] == "reject"
    # 100 on a product of 10 (P-303) is a quantity labels print: not a misread '10本'
    d = decide({"side1": _q("P-303", 10, "ボールペン"), "side2": _q("P-303", 100, "ボールペン")}, catalog=CAT)
    assert d["decision"] == "reject" and "数量" in d["why"]
    # without a catalog too: 206 / 208 are both 20 with the counter read as a digit
    assert decide({"side1": _q("P-101", 206), "side2": _q("P-101", 208)})["decision"] != "reject"


def test_a_part_no_off_a_product_is_that_product_and_two_products_stay_different():
    """The labels carry only P-101 / P-202 / P-303: a misread 品番 is the nearest product, two products differ."""
    same = {"side1": _q("P-101", 20), "side2": _q("P-181", 20), "side3": _q("P101", 20), "side4": _q("P-190", 20)}
    d = decide(same, catalog=CAT)
    assert d["decision"] == "accept" and d["part_no"] == "P-101", d
    assert decide({"side1": _q("P-101", 20), "side2": _q("P-202", 20)}, catalog=CAT)["decision"] == "reject"
    assert decide({"side1": _q("P-303", 10, "ボールペン"), "side2": _q("P-3O3", 10, "ボールペン")}, catalog=CAT)["decision"] != "reject"
    assert decide({"side1": _q("P-101", 20), "side2": _q("P-181", 20)})["decision"] == "reject"  # no catalog: as read


def test_missing_fields_are_completed_from_the_catalog():
    """品番 unreadable but 品名 or 数量 read: the product they name; 品名 / 数量 missing: the catalog's. Read values stay."""
    from g1_box_flip.perception.label_check import complete_read

    r = complete_read({"has_label": True, "part_no": None, "name": "緑茶ティーバッグ", "quantity": None}, CAT)
    assert (r["part_no"], r["quantity"], r["completed"]) == ("P-101", 20, ["part_no", "quantity"])
    r = complete_read({"has_label": True, "part_no": "P-2", "name": None, "quantity": 506}, CAT)  # 50袋 -> 506 ... 個
    assert r["part_no"] == "P-202" and r["name"] == "紙コップ"
    r = complete_read({"has_label": True, "part_no": "P-303", "name": None, "quantity": 12}, CAT)
    assert r["quantity"] == 12 and r["name"] == "ボールペン"  # a read quantity is never replaced
    assert complete_read({"has_label": True, "part_no": None, "name": None, "quantity": 7}, CAT)["part_no"] is None
    four = {"side1": _q("P-101", 20), "side2": {"has_label": True, "part_no": None, "name": "緑茶ティーバッグ", "quantity": None},
            "side3": {"has_label": True, "part_no": "P-1", "name": None, "quantity": 208}, "side4": _q("P-101", None, None)}
    assert decide(four, catalog=CAT)["decision"] == "accept"


def test_quantity_with_a_misread_counter():
    """12/20 robot: '20袋' read as '20楼' with the 数量 key lost; a 品番 line or a long number is not a quantity."""
    from g1_box_flip.perception.label_check import parse_fields

    L = lambda *ts: [(t, 0.9, 10.0, 30.0 * i) for i, t in enumerate(ts)]  # noqa: E731
    assert int(parse_fields(L("緑茶ティーバッグ", "P-202", "20楼"))["quantity"]) == 20
    assert parse_fields(L("緑茶ティーバッグ", "P-202"))["quantity"] is None
    assert parse_fields(L("緑茶ティーバッグ", "P-202", "2024年"))["quantity"] is None


def test_counter_read_as_digits_on_any_product():
    from g1_box_flip.perception.label_check import printed_quantity

    assert [printed_quantity(q) for q in (208, 2047, 206, 20, 506, 104, 100, 12, 7)] == [20, 20, 20, 20, 50, 10, 100, 12, 7]
    # P-202 labels printing 20袋 read as 208 and 20: the same quantity
    assert decide({"side1": _q("P-202", 208, "紙コップ"), "side2": _q("P-202", 20, "紙コップ")}, catalog=CAT)["decision"] != "reject"
    assert decide({"side1": _q("P-202", 50, "紙コップ"), "side2": _q("P-202", 208, "紙コップ")}, catalog=CAT)["decision"] == "reject"
