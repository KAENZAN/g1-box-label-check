"""Resident label reader: loads the OCR models once and answers read_label.py --server requests over ZeroMQ.

  ../hht3/.venv-ocr/bin/python scripts/ocr_server.py --port 5560        # in the OCR venv (RapidOCR, onnxruntime, pyzmq)

Without it every face read starts a new Python and loads the models (1.4 s of 1.6 s on the Jetson, 12/20).
Request: {"paths": [...], "tags": false}. Reply: {"lines": [<JSON string per path>]} or {"error": "..."}.
Pickle is not used; the server only reads files that exist on this machine.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from read_label import run  # noqa: E402


def handle(req: dict, ocr, reader=run) -> dict:
    paths = req.get("paths")
    if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
        return {"error": "paths must be a list of file names"}
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        return {"error": f"no such file: {missing[0]}"}
    try:
        return {"lines": reader(paths, bool(req.get("tags")), ocr)}
    except Exception as e:  # report to the client instead of dying
        return {"error": repr(e)}


def serve(sock, ocr, reader=run, should_stop=lambda: False):
    while not should_stop():
        if not sock.poll(200):
            continue
        t0 = time.perf_counter()
        req = sock.recv_json()
        rep = handle(req, ocr, reader)
        sock.send_json(rep)
        print(f"{len(req.get('paths', []))} image(s): {1000 * (time.perf_counter() - t0):.0f} ms" + (f"  ERROR {rep['error']}" if "error" in rep else ""), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve another machine")
    ap.add_argument("--port", type=int, default=5560)
    a = ap.parse_args()
    import zmq

    from g1_box_flip.perception.label_check import make_ocr

    t0 = time.time()
    ocr = make_ocr()
    sock = zmq.Context.instance().socket(zmq.REP)
    sock.bind(f"tcp://{a.host}:{a.port}")
    print(f"ocr ready in {time.time() - t0:.1f} s, serving tcp://{a.host}:{a.port}", flush=True)
    serve(sock, ocr)
