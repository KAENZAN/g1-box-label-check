"""Write a one-camera samples.npz for `xvla_trt.py --samples`, for checkpoints whose config lists more camera keys
than the robot sends.

Without --samples, xvla_trt.py traces with a random image for every camera key of the config, so a checkpoint that
lists `image`, `image2`, `image3` (as the X-VLA pretrained base does) gets engines for 3 real views. The robot sends
one head camera; the server then fails with "number of camera views differs from the engine's". With this file the
export sees one image under --cam (renamed by the checkpoint's preprocessor), LeRobot zero-pads the other views,
the image mask is [True, False, False] and the engines are built for 1 view.

The file holds state, image, task and noise only (no workstation chunks), so it works for export / build / bench,
not for `check` or `policy_server_trt.py --selftest`.

  python xvla/make_samples_1cam.py --ckpt <pretrained_model dir> --out samples_1cam.npz
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="pretrained_model dir (or HF id) of the X-VLA checkpoint")
ap.add_argument("--out", default="samples_1cam.npz")
ap.add_argument("--task", default="turn the box")
ap.add_argument("--state_dim", type=int, default=14, help="what the robot sends: 14 arm joint angles")
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

p = XVLAPolicy.from_pretrained(a.ckpt)
rng = np.random.default_rng(a.seed)
np.savez(a.out,
         state=np.zeros((1, a.state_dim), np.float32),
         image=rng.integers(0, 255, (1, a.height, a.width, 3), dtype=np.uint8),
         task=np.array([a.task]),
         noise=rng.standard_normal((1, p.config.chunk_size, p.model.dim_action)).astype(np.float32))
print(f"wrote {a.out}: 1 sample, image {a.height}x{a.width}, state {a.state_dim}, "
      f"noise {p.config.chunk_size} x {p.model.dim_action}; camera keys in the config: {list(p.config.image_features)}")
