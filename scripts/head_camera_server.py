"""Serve the G1's head RealSense from the robot's PC2 to another computer on the robot network.

PC2 has the camera but no internet and none of this project's packages; the computer that plans and
controls (e.g. a Jetson on 192.168.123.x) has the packages but not the camera. This file needs only
pyrealsense2 and numpy, so it runs on PC2 as it is:

  python3 head_camera_server.py                 # on PC2; listens on port 5601
  ... --camera remote:192.168.123.164:5601      # on the other computer (robot/camera.py RemoteCamera)

Protocol (one request per connection): the client sends one byte; the server answers with a 4-byte length,
a JSON header, then the raw colour frame (1920x1080 RGB) and the depth frame aligned to it (uint16).
Camera only: it reads no robot state and sends no commands.
"""
import argparse
import json
import socket
import struct
import threading

import numpy as np
import pyrealsense2 as rs

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=5601)
ap.add_argument("--bind", default="0.0.0.0")
args = ap.parse_args()

pipe, cfg = rs.pipeline(), rs.config()
cfg.enable_stream(rs.stream.color, 1920, 1080, rs.format.rgb8, 30)
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
prof = pipe.start(cfg)
align = rs.align(rs.stream.color)
i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
meta = {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "cx": i.ppx, "cy": i.ppy, "coeffs": list(i.coeffs),
        "depth_scale": prof.get_device().first_depth_sensor().get_depth_scale()}
lock, latest = threading.Lock(), [None]


def grab():
    while True:
        fr = align.process(pipe.wait_for_frames())
        c, d = fr.get_color_frame(), fr.get_depth_frame()
        if c and d:
            with lock:
                latest[0] = (np.asanyarray(c.get_data()).tobytes(), np.asanyarray(d.get_data()).tobytes(), c.get_timestamp())


threading.Thread(target=grab, daemon=True).start()
srv = socket.socket()
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind((args.bind, args.port))
srv.listen(4)
print(f"head camera on port {args.port}: colour {i.width}x{i.height} fx={i.fx:.1f}", flush=True)
while True:
    conn, _ = srv.accept()
    try:
        conn.settimeout(5.0)
        if conn.recv(1):
            with lock:
                f = latest[0]
            if f is not None:
                head = json.dumps({**meta, "stamp_ms": f[2], "colour_bytes": len(f[0]), "depth_bytes": len(f[1])}).encode()
                conn.sendall(struct.pack("<I", len(head)) + head + f[0] + f[1])
    except OSError:
        pass
    finally:
        conn.close()
