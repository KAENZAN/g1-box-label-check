from g1_box_flip.perception.label_check import decide


def face(part_no: str) -> dict:
    return {"has_label": True, "part_no": part_no, "name": None, "quantity": 10}


def test_a_one_digit_misread_does_not_reject_the_box():
    out = decide({"side1": face("P-303"), "side2": face("6")}, n_faces=2)

    assert out["decision"] == "unsure"


def test_two_real_part_numbers_that_differ_still_reject():
    out = decide({"side1": face("P-303"), "side2": face("P-330")}, n_faces=2)

    assert out["decision"] == "reject"
