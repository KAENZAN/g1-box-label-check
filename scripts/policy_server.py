"""Serve a trained LeRobot policy (GR00T, ACT, ...) over ZeroMQ. Run in the training venv.

The same server is used for closed-loop sim evaluation and for the real robot (the robot-side
client sends the head image + arm joint state, and executes the returned joint-target chunk).

Usage:
  python scripts/policy_server.py --ckpt outputs/train/<run>/checkpoints/last/pretrained_model --port 5555
  # one policy per task (ACT has no language input): route each request by its task string
  python scripts/policy_server.py --ckpt "rotate the box counter-clockwise=outputs/train/act_ccw_v3/..." \
      --ckpt "push the box away=outputs/train/act_push_v3/..." --port 5555
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import zmq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from g1_box_flip.policy_io import dumps, loads  # noqa: E402

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402

CAM = "observation.images.cam_left_high"


def load(ckpt: str, device: str, dtype: str | None = None, denoise_steps: int | None = None):
    """dtype: run the weights in another precision (e.g. bfloat16) than they were saved in.
    denoise_steps: flow-matching integration steps per chunk, for policies that have them."""
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = device
    if dtype and hasattr(cfg, "dtype"):
        cfg.dtype = dtype if isinstance(cfg.dtype, str) else getattr(torch, dtype)
    for key in ("num_denoising_steps", "num_inference_steps", "num_steps"):
        if denoise_steps and hasattr(cfg, key):
            setattr(cfg, key, denoise_steps)
    policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg)
    policy.to(device).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": device}})
    return cfg, policy, pre, post


@torch.no_grad()
def image_key(cfg) -> str:
    """The checkpoint's camera input: our head camera if it kept the name, else its first image slot (a run
    trained with --rename_map does not always save the rename in its preprocessor)."""
    feats = getattr(cfg, "input_features", None) or {}
    if CAM in feats or not feats:
        return CAM
    return next((k for k in feats if k.startswith("observation.images.")), CAM)


def infer_one(policy, pre, post, state: np.ndarray, image: np.ndarray, task: str, device: str, cam: str = CAM) -> np.ndarray:
    obs = {
        "observation.state": torch.from_numpy(state).float()[None],
        cam: torch.from_numpy(image).permute(2, 0, 1).float()[None] / 255.0,
        "task": [task],
    }
    batch = pre(obs)
    chunk = policy.predict_action_chunk(batch)
    out = post(chunk)
    return out[0].float().cpu().numpy()


@torch.no_grad()
def infer_batch(policy, pre, post, state: np.ndarray, image: np.ndarray, task: list[str], cam: str = CAM) -> np.ndarray:
    obs = {
        "observation.state": torch.from_numpy(np.asarray(state)).float(),
        cam: torch.from_numpy(np.asarray(image)).permute(0, 3, 1, 2).float() / 255.0,
        "task": list(task),
    }
    batch = pre(obs)
    chunk = policy.predict_action_chunk(batch)
    out = post(chunk)
    return out.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, action="append",
                    help="checkpoint dir, or TASK=DIR to route requests with that task string (repeatable)")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to serve the robot over the network")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=None, help="fix the inference noise (request n of every run draws the same)")
    ap.add_argument("--no_batch", action="store_true", help="run envs one by one (if batching misbehaves)")
    ap.add_argument("--dtype", default=None, help="override the weight precision, e.g. bfloat16 (X-VLA: 2.5x faster)")
    ap.add_argument("--denoise_steps", type=int, default=None,
                    help="override the flow-matching steps per chunk (X-VLA default 10)")
    args = ap.parse_args()

    models = {}  # task string (or None = any task) -> (cfg, policy, pre, post)
    for spec in args.ckpt:
        task, _, path = spec.rpartition("=") if "=" in spec else (None, None, spec)
        models[task or None] = load(path, args.device, args.dtype, args.denoise_steps)
        print(f"loaded {models[task or None][0].type} from {path} for task {task or 'any'!r}", flush=True)

    def run(state, image, task):
        """Group the batch by the policy that serves each task, keep the request order."""
        out = [None] * len(task)
        groups = {}
        for i, t in enumerate(task):
            key = t if t in models else None
            if key not in models:
                raise KeyError(f"no policy for task {t!r}; have {sorted(k for k in models if k)}")
            groups.setdefault(key, []).append(i)
        for key, idx in groups.items():
            cfg, policy, pre, post = models[key]
            cam = image_key(cfg)
            if args.no_batch or len(idx) == 1:
                acts = [infer_one(policy, pre, post, state[i], image[i], task[i], args.device, cam) for i in idx]
            else:
                acts = infer_batch(policy, pre, post, state[idx], image[idx], [task[i] for i in idx], cam)
            for j, i in enumerate(idx):
                out[i] = acts[j]
        return np.stack(out)

    sock = zmq.Context.instance().socket(zmq.REP)
    sock.bind(f"tcp://{args.host}:{args.port}")
    print(f"serving on tcp://{args.host}:{args.port}", flush=True)
    n_req = 0
    while True:
        req = loads(sock.recv())
        t0 = time.perf_counter()
        if args.seed is not None:
            # X-VLA draws noise at every inference: the same request number gets the same noise in every run
            torch.manual_seed(args.seed * 100003 + int(req.get("seed", n_req)))
        n_req += 1
        try:
            acts = run(np.asarray(req["state"]), np.asarray(req["image"]), list(req["task"]))
            rep = {"actions": acts.astype(np.float32), "infer_ms": (time.perf_counter() - t0) * 1000}
        except Exception as e:  # report the error to the client instead of dying
            rep = {"error": repr(e)}
            print("ERROR", repr(e), flush=True)
        sock.send(dumps(rep))


if __name__ == "__main__":
    main()
