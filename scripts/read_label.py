"""Read one product-label image (or several) and print the result as JSON, one line per image.
Runs in the OCR venv (RapidOCR + onnxruntime), so the robot / sim code can call it as `ocr_cmd`:

  ../hht3/.venv-ocr/bin/python scripts/read_label.py face.png [more.png ...]
  ../hht3/.venv-ocr/bin/python scripts/read_label.py --tags table.png     # the shipping tags on the table

With --tags each line is {"image", "tags": [{"id", "slot", "part_no", "destination", "uv", ...}]}.

Loading the OCR models takes about 1.4 s, the reading about 0.2 s. For a run, start the resident reader once
(`scripts/ocr_server.py`, in the OCR venv) and let the routine's command be the light client:

  python scripts/read_label.py --server tcp://127.0.0.1:5560 face.png ...    # needs only pyzmq, answers in ~0.2 s

If the server does not answer, the client reads in-process (slow start, same result).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def run(paths, tags, ocr):
    """The JSON lines (str) for `paths`: one {"image", ...fields} per label image, or {"image", "tags"} with tags."""
    import numpy as np
    from PIL import Image

    from g1_box_flip.perception.label_check import read_label, scan_tags

    out = []
    for path in paths:
        rgb = np.array(Image.open(path).convert("RGB"))
        r = {"tags": scan_tags(rgb, ocr)} if tags else read_label(rgb, ocr)
        out.append(json.dumps({"image": path, **r}, ensure_ascii=False))
    return out


def ask_server(url, paths, tags, timeout_s=5.0):
    """Lines from a running ocr_server.py, or None if it does not answer. Paths are sent absolute (the server may run elsewhere)."""
    import zmq

    sock = zmq.Context.instance().socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
    sock.connect(url)
    try:
        sock.send_json({"paths": [os.path.abspath(p) for p in paths], "tags": tags})
        rep = sock.recv_json()
    except zmq.ZMQError:
        return None
    finally:
        sock.close()
    if "error" in rep:
        print("ocr server:", rep["error"], file=sys.stderr, flush=True)
        return None
    lines = []
    for p, line in zip(paths, rep["lines"]):  # give the image field back as it was passed in
        j = json.loads(line)
        j["image"] = p
        lines.append(json.dumps(j, ensure_ascii=False))
    return lines


def main(argv):
    url = None
    if "--server" in argv:
        i = argv.index("--server")
        url = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    paths = [a for a in argv if a != "--tags"]
    tags = "--tags" in argv
    lines = ask_server(url, paths, tags) if url else None
    if lines is None:
        if url:
            print("ocr server did not answer: reading in-process", file=sys.stderr, flush=True)
        from g1_box_flip.perception.label_check import make_ocr

        lines = run(paths, tags, make_ocr())
    for line in lines:
        print(line, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
