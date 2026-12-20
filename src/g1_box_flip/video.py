"""H.264 mp4 writer fed with raw RGB frames through an ffmpeg pipe."""
from __future__ import annotations

import subprocess

import numpy as np


_X264 = None


def _has_x264() -> bool:
    global _X264
    if _X264 is None:
        try:
            out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
            _X264 = "libx264" in out
        except OSError:
            _X264 = False
    return _X264


class VideoWriter:
    """One ffmpeg per video. The generator keeps one open per env (64 at a time per process), so each
    encoder runs single-threaded: x264's default thread count (one per core) gave every encoder its
    own frame buffers, ~120 MB each, 30 GB for four generators (OOM kills on 12/17)."""

    def __init__(self, path: str, w: int, h: int, fps: int, crf: int = 20, threads: int = 1):
        self.path = path
        self.frames_dir = None
        if not _has_x264():
            # No libx264 (the Jetson's ffmpeg is a stripped build): keep the frames as jpg files in a folder named `path`
            # (a folder so that renaming it to *_failed.mp4 in the recorder still works).
            import os

            self.frames_dir, self.n = path, 0
            os.makedirs(path, exist_ok=True)
            return
        codec = ["-c:v", "libx264", "-preset", "veryfast", "-threads", str(threads), "-pix_fmt", "yuv420p", "-crf", str(crf)]
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-threads", str(threads), "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", *codec, path]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray):
        if self.frames_dir:
            import cv2

            cv2.imwrite(f"{self.frames_dir}/{self.n:05d}.jpg", np.ascontiguousarray(frame)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            self.n += 1
            return
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        if self.frames_dir:
            return
        self.p.stdin.close()
        self.p.wait()
