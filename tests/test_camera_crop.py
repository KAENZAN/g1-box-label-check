"""RealSense hires mode: the 4:3 centre crop of 1920x1080 scaled to 640x480 has the sim intrinsics."""
import sys
import types

import numpy as np


def test_hires_crop_intrinsics(monkeypatch):
    class Intr:  # typical D435 colour intrinsics at 1920x1080
        fx, fy, ppx, ppy = 1380.0, 1380.0, 960.0, 540.0

    class Prof:
        def get_stream(self, s):
            return self

        def as_video_stream_profile(self):
            return self

        def get_intrinsics(self):
            return Intr()

        def get_device(self):
            return self

        def first_depth_sensor(self):
            return self

        def get_depth_scale(self):
            return 0.001

    rs = types.SimpleNamespace(pipeline=lambda: types.SimpleNamespace(start=lambda cfg: Prof()),
                               config=lambda: types.SimpleNamespace(enable_device=lambda s: None,
                                                                    enable_stream=lambda *a: None),
                               stream=types.SimpleNamespace(color=0, depth=1),
                               format=types.SimpleNamespace(rgb8=0, z16=1), align=lambda s: None)
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    from g1_box_flip.robot.camera import RealSenseCamera, _resize

    cam = RealSenseCamera(depth=True, hires=True)
    assert (cam.x0, cam.crop_w, cam.crop_h) == (240, 1440, 1080)
    np.testing.assert_allclose(cam.K, [[613.3, 0, 320.0], [0, 613.3, 240.0], [0, 0, 1]], atol=0.1)
    img = np.random.randint(0, 255, (1080, 1920, 3), np.uint8)
    out = _resize(cam._crop(img), 640, 480)
    assert out.shape == (480, 640, 3)
