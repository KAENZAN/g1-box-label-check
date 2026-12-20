"""Head-camera sources for the real robot. All return RGB uint8 (480, 640, 3).

  realsense   pyrealsense2 on the machine the D435i is plugged into (the robot's PC2)
  teleimager  Unitree's image server (xr_teleoperate), e.g. head camera served from PC2 over ZeroMQ
  opencv      any V4L2/UVC device (bench tests with a webcam)
  remote      scripts/head_camera_server.py running on PC2: the same frames as `realsense`, over the robot network
"""
from __future__ import annotations

import time

import numpy as np

W, H, FPS = 640, 480, 30


class Camera:
    def read(self) -> np.ndarray:
        raise NotImplementedError

    def close(self):
        pass


def _resize(img: np.ndarray, w: int, h: int, nearest: bool = False) -> np.ndarray:
    if img.shape[1] == w and img.shape[0] == h:
        return img
    try:
        import cv2

        return cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
    except ImportError:
        from PIL import Image

        return np.asarray(Image.fromarray(img).resize((w, h), Image.NEAREST if nearest else Image.BILINEAR))


class RealSenseCamera(Camera):
    """D435(i) colour (+ depth aligned to it).

    hires=True streams colour at 1920x1080: the policy and the box estimator get the 4:3 centre crop
    (1440x1080) scaled to 640x480, which is what the 640x480 mode delivers (fx ~615, as in the sim),
    and `last_hires` keeps the full-resolution crop of the latest frame for OCR (2.25x the pixels on a
    label: a 3 cm QR code at 0.5 m is ~80 px instead of ~37 px)."""

    def __init__(self, serial: str | None = None, depth: bool = True, hires: bool = True):
        import pyrealsense2 as rs

        self.pipe = rs.pipeline()
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cw, ch = (1920, 1080) if hires else (W, H)
        cfg.enable_stream(rs.stream.color, cw, ch, rs.format.rgb8, FPS)
        if depth:
            cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
        prof = self.pipe.start(cfg)
        # depth is aligned to the colour image, so the box estimator uses the colour K and extrinsics
        self.align = rs.align(rs.stream.color) if depth else None
        self.depth_scale = prof.get_device().first_depth_sensor().get_depth_scale() if depth else None
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        crop_w = min(cw, ch * 4 // 3)
        self.x0, self.crop_w, self.crop_h = (cw - crop_w) // 2, crop_w, ch
        sc = W / crop_w
        self.K = np.array([[intr.fx * sc, 0, (intr.ppx - self.x0) * sc], [0, intr.fy * sc, intr.ppy * sc], [0, 0, 1]])
        self.last_hires = None
        self.last_full = None  # the whole 16:9 frame: the cups at the side are outside the 4:3 crop
        print(f"realsense colour {cw}x{ch} -> 640x480: fx={self.K[0, 0]:.1f} fy={self.K[1, 1]:.1f} "
              f"cx={self.K[0, 2]:.1f} cy={self.K[1, 2]:.1f} (sim uses fx=fy=615, cx=320, cy=240)", flush=True)

    def _crop(self, img: np.ndarray) -> np.ndarray:
        return img[:, self.x0:self.x0 + self.crop_w]

    def read(self) -> np.ndarray:
        frames = self.pipe.wait_for_frames()
        self.last_full = np.asanyarray(frames.get_color_frame().get_data()).copy()
        full = self._crop(self.last_full)
        self.last_hires = full
        return _resize(full, W, H).copy()

    def read_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        """RGB (H,W,3) uint8 and depth (H,W) in metres, aligned to the colour image (0 = no data)."""
        if self.align is None:
            raise RuntimeError("camera opened without depth")
        frames = self.align.process(self.pipe.wait_for_frames())
        self.last_full = np.asanyarray(frames.get_color_frame().get_data()).copy()
        full = self._crop(self.last_full)
        d = self._crop(np.asanyarray(frames.get_depth_frame().get_data()))
        self.last_hires = full
        rgb = _resize(full, W, H)
        depth = _resize(d, W, H, nearest=True).astype(np.float32) * self.depth_scale
        return rgb, depth

    def close(self):
        self.pipe.stop()


class RemoteCamera(Camera):
    """The head RealSense served by scripts/head_camera_server.py on PC2. Same outputs as RealSenseCamera
    (hires): 640x480 centre crop for the policy and the box estimator, `last_hires`, `last_full`, `K`."""

    def __init__(self, host: str, port: int = 5601):
        self.addr = (host, int(port))
        self.last_hires = self.last_full = None
        m, _, _ = self._fetch()
        cw, ch = m["width"], m["height"]
        crop_w = min(cw, ch * 4 // 3)
        self.x0, self.crop_w = (cw - crop_w) // 2, crop_w
        sc = W / crop_w
        self.K = np.array([[m["fx"] * sc, 0, (m["cx"] - self.x0) * sc], [0, m["fy"] * sc, m["cy"] * sc], [0, 0, 1]])
        print(f"remote head camera {host}:{port} colour {cw}x{ch} -> 640x480: fx={self.K[0, 0]:.1f} fy={self.K[1, 1]:.1f} "
              f"cx={self.K[0, 2]:.1f} cy={self.K[1, 2]:.1f}", flush=True)

    def _fetch(self):
        import json
        import socket
        import struct

        def recv(sock, n):
            buf = bytearray()
            while len(buf) < n:
                part = sock.recv(min(1 << 20, n - len(buf)))
                if not part:
                    raise ConnectionError("head camera server closed the connection")
                buf += part
            return bytes(buf)

        with socket.create_connection(self.addr, timeout=5.0) as sock:
            sock.sendall(b"f")
            m = json.loads(recv(sock, struct.unpack("<I", recv(sock, 4))[0]))
            colour = np.frombuffer(recv(sock, m["colour_bytes"]), np.uint8).reshape(m["height"], m["width"], 3)
            depth = np.frombuffer(recv(sock, m["depth_bytes"]), np.uint16).reshape(m["height"], m["width"])
        return m, colour, depth

    def _crop(self, img: np.ndarray) -> np.ndarray:
        return img[:, self.x0:self.x0 + self.crop_w]

    def read(self) -> np.ndarray:
        return self.read_rgbd()[0]

    def read_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        m, colour, depth = self._fetch()
        self.last_full = colour.copy()
        self.last_hires = self._crop(self.last_full)
        rgb = _resize(self.last_hires, W, H)
        return rgb, _resize(self._crop(depth), W, H, nearest=True).astype(np.float32) * m["depth_scale"]


class TeleImagerCamera(Camera):
    def __init__(self, host: str, port: int, topic: str = "head_camera"):
        from teleimager.client import TeleImageClient

        self.cli = TeleImageClient(topic, server_host=host, zmq_port=port, request_bgr=True)

    def read(self) -> np.ndarray:
        for _ in range(100):
            img = self.cli.get_frame().bgr  # TeleImage: decoded BGR or None
            if img is not None:
                img = np.asarray(img)
                if img.shape[1] > W * 1.5:  # binocular head camera: keep the left half
                    img = img[:, : img.shape[1] // 2]
                if img.shape[:2] != (H, W):
                    import cv2

                    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                return img[..., ::-1].copy()  # BGR -> RGB
            time.sleep(0.01)
        raise TimeoutError("no frame from teleimager")

    def close(self):
        self.cli.close()


class OpenCVCamera(Camera):
    def __init__(self, device: int | str = 0):
        import cv2

        self.cv2 = cv2
        self.cap = cv2.VideoCapture(device)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        self.cap.set(cv2.CAP_PROP_FPS, FPS)

    def read(self) -> np.ndarray:
        ok, img = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        if img.shape[:2] != (H, W):
            img = self.cv2.resize(img, (W, H), interpolation=self.cv2.INTER_AREA)
        return img[..., ::-1].copy()

    def close(self):
        self.cap.release()


def make_camera(spec: str) -> Camera:
    """spec: 'realsense[:serial]', 'remote:host[:port]', 'teleimager:host:port[:topic]', 'opencv:device'."""
    kind, _, rest = spec.partition(":")
    if kind == "realsense":
        return RealSenseCamera(rest or None)
    if kind == "remote":
        host, _, port = rest.partition(":")
        return RemoteCamera(host, int(port or 5601))
    if kind == "teleimager":
        parts = rest.split(":")
        return TeleImagerCamera(parts[0], int(parts[1]), *(parts[2:3] or []))
    if kind == "opencv":
        return OpenCVCamera(int(rest) if rest.isdigit() else (rest or 0))
    raise ValueError(f"unknown camera spec {spec!r}")
