"""Read one product-label image (or several) and print the result as JSON, one line per image.
Runs in the OCR venv (RapidOCR + onnxruntime), so the robot / sim code can call it as `ocr_cmd`:

  ../hht3/.venv-ocr/bin/python scripts/read_label.py face.png [more.png ...]
  ../hht3/.venv-ocr/bin/python scripts/read_label.py --tags table.png     # the shipping tags on the table

With --tags each line is {"image", "tags": [{"id", "slot", "part_no", "destination", "uv", ...}]}.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from PIL import Image  # noqa: E402
import numpy as np  # noqa: E402
from g1_box_flip.perception.label_check import make_ocr, read_label, scan_tags  # noqa: E402

paths = [a for a in sys.argv[1:] if a != "--tags"]
tags = "--tags" in sys.argv[1:]
ocr = make_ocr()
for path in paths:
    rgb = np.array(Image.open(path).convert("RGB"))
    r = {"tags": scan_tags(rgb, ocr)} if tags else read_label(rgb, ocr)
    print(json.dumps({"image": path, **r}, ensure_ascii=False), flush=True)
