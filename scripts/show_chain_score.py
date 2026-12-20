"""Score a scripts/show_chain_sim.py run: OCR each hold frame, compare with the label truth, make the
accept / reject decision per box and compare it with the truth. Run in the OCR environment."""
import json
import os
import sys

import cv2

from g1_box_flip.perception.label_check import decide, load_catalog, make_ocr, match_name, part_key, read_label
DEFAULT_CATALOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "catalog.yaml")

out = sys.argv[1]
T = json.load(open(os.path.join(out, "truth.json")))
cat, ocr = load_catalog(DEFAULT_CATALOG), make_ocr()
n_lab = n_full = n_part = boxes_ok = fallen = all_shown = phantom = 0
rows = []
for env in T["envs"]:
    gtb = T["labels"]["boxes"][env["variant"]]
    reads, shown, ok_reads, n_l = {}, set(), 0, 0
    for f in env["faces"]:
        img = cv2.cvtColor(cv2.imread(os.path.join(out, f"env{env['env']:02d}_face{f['face']}.png")), cv2.COLOR_BGR2RGB)
        if f.get("crop"):
            u0, v0, u1, v1 = f["crop"]
            H, W = img.shape[:2]
            img = img[max(0, int(v0)):min(H, int(v1)), max(0, int(u0)):min(W, int(u1))]
            f["cut_px"] = max(0.0, v1 - H)  # how far the face (+2 cm) runs below the image
        r = read_label(img, ocr) if img.size else {"has_label": False, "lines": []}
        gtf = gtb["faces"].get(f["shown"])
        shown.add(f["shown"])
        reads[f"side{f['face']}"] = r
        if gtf is None:
            phantom += bool(r.get("has_label"))
            continue
        n_l += 1
        p = part_key(r.get("part_no")) == part_key(gtf["part_no"])
        full = p and match_name(r.get("name"), cat) == gtf["name"] and r.get("quantity") == gtf["quantity"]
        n_part += p
        ok_reads += full
        f["read"] = {k: r.get(k) for k in ("name", "part_no", "quantity")}
        f["read_ok"] = bool(full)
    n_lab += n_l
    n_full += ok_reads
    dec = decide(reads, n_faces=4, catalog=cat)
    want = "accept" if gtb["consistent"] else "reject"
    right = dec["decision"] == want and (want == "reject" or (dec.get("tag") or {}).get("id") == gtb["tag"]["id"])
    fell = any(f.get("end_tilt_deg", 0) > 8 for f in env["faces"])
    four = len(shown) == 4
    ok = bool(right and not fell and four)
    boxes_ok += ok
    fallen += fell
    all_shown += four
    rows.append((env["env"], ok, want, dec["decision"], dec["why"][:60], f"labels read {ok_reads}/{n_l}", f"faces shown {len(shown)}",
                 "FELL" if fell else "", [round(f["tilt_deg"]) for f in env["faces"]]))
for r in rows:
    if not r[1]:
        print("  FAIL env", *r[:1], *r[2:])
n = len(T["envs"])
print(f"RESULT {out}: boxes fully right {boxes_ok}/{n}  (four faces shown {all_shown}, fallen over {fallen});  labels: 品番 {n_part}/{n_lab}, "
      f"all three fields {n_full}/{n_lab}, phantom labels {phantom};  {T['seconds_per_box']:.1f} s per box")
json.dump(T, open(os.path.join(out, "scored.json"), "w"), indent=1, ensure_ascii=False)
