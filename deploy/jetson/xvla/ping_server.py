"""Send a few random requests to a running policy_server_trt.py and print the reply shape and timing.

Needs no samples file (unlike `policy_server_trt.py --selftest`, which needs the workstation chunks of
g1-box-flip-vla's deploy/jetson_check), so it works for any checkpoint. Checks only that the server answers with
finite actions; it says nothing about accuracy.

  python xvla/ping_server.py --port 5555 --n 5
"""
import argparse, io, pickle, time

import numpy as np
import zmq

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=5555)
ap.add_argument("--n", type=int, default=5, help="number of requests")
ap.add_argument("--state_dim", type=int, default=14)
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--task", default="show the next side face of the box to the camera")
a = ap.parse_args()


def pack(x):
    b = io.BytesIO(); np.save(b, x, allow_pickle=False); return {"__npy__": b.getvalue()}


s = zmq.Context.instance().socket(zmq.REQ); s.connect(f"tcp://{a.host}:{a.port}")
img = (np.random.rand(1, a.height, a.width, 3) * 255).astype(np.uint8)
st = np.zeros((1, a.state_dim), np.float32)
for i in range(a.n):
    t = time.perf_counter()
    s.send(pickle.dumps({"state": pack(st), "image": pack(img), "task": [a.task]}))
    r = pickle.loads(s.recv()); ms = (time.perf_counter() - t) * 1e3  # pickle: trusted local network only
    if "error" in r:
        print(i, "ERROR", r["error"]); continue
    act = np.load(io.BytesIO(r["actions"]["__npy__"]), allow_pickle=False)
    print(i, act.shape, f"{ms:.0f} ms round trip, server {r['infer_ms']:.0f} ms, finite={np.isfinite(act).all()}")
