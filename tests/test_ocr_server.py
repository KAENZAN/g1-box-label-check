"""The resident OCR reader: request handling and the client round trip (no OCR models needed)."""
import json
import os
import sys
import threading

import pytest

zmq = pytest.importorskip("zmq")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import ocr_server  # noqa: E402
import read_label  # noqa: E402


def fake_reader(paths, tags, ocr):
    return [json.dumps({"image": p, "has_label": True, "part_no": "AB-1024", "tags": tags}) for p in paths]


def test_handle_rejects_bad_requests(tmp_path):
    assert "error" in ocr_server.handle({"paths": "x.png"}, None, fake_reader)
    assert "no such file" in ocr_server.handle({"paths": [str(tmp_path / "nope.png")]}, None, fake_reader)["error"]


def test_handle_reads_existing_files(tmp_path):
    f = tmp_path / "a.png"
    f.write_bytes(b"x")
    rep = ocr_server.handle({"paths": [str(f)]}, None, fake_reader)
    assert json.loads(rep["lines"][0])["part_no"] == "AB-1024"


def test_client_round_trip_keeps_the_image_name_as_passed(tmp_path, monkeypatch):
    f = tmp_path / "a.png"
    f.write_bytes(b"x")
    sock = zmq.Context.instance().socket(zmq.REP)
    port = sock.bind_to_random_port("tcp://127.0.0.1")
    stop = threading.Event()
    t = threading.Thread(target=ocr_server.serve, args=(sock, None, fake_reader, stop.is_set), daemon=True)
    t.start()
    monkeypatch.chdir(tmp_path)
    lines = read_label.ask_server(f"tcp://127.0.0.1:{port}", ["a.png"], False)  # relative, as the routine passes it
    stop.set()
    t.join(2)
    assert json.loads(lines[0])["image"] == "a.png"


def test_client_gives_up_without_a_server():
    assert read_label.ask_server("tcp://127.0.0.1:9", ["a.png"], False, timeout_s=0.3) is None
