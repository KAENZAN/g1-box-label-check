"""Serve an X-VLA checkpoint from the TensorRT engines built by xvla_trt.py, over the ZeroMQ interface of
KAENZAN/g1-box-flip-vla (scripts/policy_server.py, src/g1_box_flip/policy_io.py). The robot-side client of that
repository (robot_run.py --server tcp://HOST:5555) connects to it unchanged.

  Request:  {"state": (B,14) float32, "image": (B,H,W,3) uint8, "task": [str] * B}   (+ optional "noise": (B,T,A))
  Reply:    {"actions": (B,T,14) float32, "infer_ms": float}

The checkpoint is still loaded for its pre/post processors (tokenizer, image resize, normalization, action space);
the Florence-2 encoder and the transformer are dropped and replaced by the engines. Requests with B > 1 are run one
sample at a time (the engines are built for batch size 1).

  python policy_server_trt.py --ckpt <pretrained_model dir> --engines <dir from xvla_trt.py> --denoise_steps 5
  python policy_server_trt.py --selftest <samples.npz> --port 5555      # client: send the jetson_check samples
"""
import argparse, io, pickle, time, warnings

import numpy as np

warnings.filterwarnings("ignore")
CAM = "observation.images.cam_left_high"


def _pack(a):
    buf = io.BytesIO(); np.save(buf, np.ascontiguousarray(a), allow_pickle=False)
    return {"__npy__": buf.getvalue()}


def dumps(msg):
    return pickle.dumps({k: _pack(v) if isinstance(v, np.ndarray) else v for k, v in msg.items()})


def loads(data):  # pickle: only between our own processes on a trusted network (same as g1-box-flip-vla)
    return {k: np.load(io.BytesIO(v["__npy__"]), allow_pickle=False) if isinstance(v, dict) and "__npy__" in v else v
            for k, v in pickle.loads(data).items()}


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt")
ap.add_argument("--engines")
ap.add_argument("--precision", default="fp16")
ap.add_argument("--denoise_steps", type=int, default=5)
ap.add_argument("--port", type=int, default=5555)
ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to serve another machine")
ap.add_argument("--cam", default=CAM)
ap.add_argument("--selftest", default=None, help="act as a client: send the samples of this npz to a running server")
a = ap.parse_args()

import zmq

if a.selftest:
    z = np.load(a.selftest)
    sock = zmq.Context.instance().socket(zmq.REQ); sock.connect(f"tcp://127.0.0.1:{a.port}")
    cosn = lambda x, y: float(x.ravel().astype(np.float64) @ y.ravel().astype(np.float64) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
    ref, rt, cd, md = z[f"ref_bf16_d{a.denoise_steps}"], [], [], []
    for rep in range(3):
        for i in range(len(z["task"])):
            t0 = time.perf_counter()
            sock.send(dumps({"state": z["state"][i : i + 1], "image": z["image"][i : i + 1], "task": [str(z["task"][i])], "noise": z["noise"][i : i + 1]}))
            r = loads(sock.recv())
            if "error" in r: raise SystemExit(r["error"])
            if rep:
                rt.append((time.perf_counter() - t0) * 1e3)
                cd.append(cosn(r["actions"][0] - z["state"][i], ref[i] - z["state"][i])); md.append(np.abs(r["actions"][0] - ref[i]).max())
    print(f"SELFTEST {len(rt)} requests: round trip median {np.median(rt):.1f} ms (max {max(rt):.1f}), server infer_ms {r['infer_ms']:.1f}; "
          f"vs workstation ref_bf16_d{a.denoise_steps}: min cos_delta {min(cd):.6f}, max |diff| {max(md):.4f} rad; chunk {r['actions'].shape}")
    raise SystemExit

import tensorrt as trt
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy


class Engine:
    def __init__(self, path):
        self.eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(path, "rb").read())
        self.ctx = self.eng.create_execution_context()
        names = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        tdt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.INT64: torch.int64, trt.DataType.INT32: torch.int32}
        self.dt = {n: tdt[self.eng.get_tensor_dtype(n)] for n in names}
        self.shape = {n: tuple(self.eng.get_tensor_shape(n)) for n in names}
        out = next(n for n in names if self.eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self.out = torch.empty(self.shape[out], dtype=self.dt[out], device="cuda")
        self.ctx.set_tensor_address(out, self.out.data_ptr())
        self.stream = torch.cuda.Stream()

    def __call__(self, **inp):
        keep = []
        for n, v in inp.items():
            v = v.to(device="cuda", dtype=self.dt[n]).contiguous(); keep.append(v)
            assert tuple(v.shape) == self.shape[n], f"{n}: got {tuple(v.shape)}, the engine was built for {self.shape[n]}"
            self.ctx.set_tensor_address(n, v.data_ptr())
        torch.cuda.current_stream().synchronize()
        self.ctx.execute_async_v3(self.stream.cuda_stream); self.stream.synchronize()
        return self.out


t0 = time.time()
policy = XVLAPolicy.from_pretrained(a.ckpt)
cfg = policy.config
policy.to("cpu").float().eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=a.ckpt, preprocessor_overrides={"device_processor": {"device": "cpu"}})
space, n_out = policy.model.action_space, cfg.output_features["action"].shape[0]
del policy.model.vlm, policy.model.transformer
EA, EB = Engine(f"{a.engines}/vlm_ctx_{a.precision}.engine"), Engine(f"{a.engines}/denoise_{a.precision}.engine")
n_views = EA.shape["images"][1]
print(f"loaded in {time.time()-t0:.0f}s: {a.ckpt}, {a.denoise_steps} denoising steps, {n_views} camera view(s), chunk {cfg.chunk_size} x {n_out}", flush=True)


@torch.inference_mode()
def infer_one(state, image, task, noise=None):
    m = policy._build_model_inputs(pre({"observation.state": torch.from_numpy(state).float()[None],
                                         a.cam: torch.from_numpy(image).permute(2, 0, 1).float()[None] / 255.0, "task": [task]}))
    assert int(m["image_mask"].sum()) == n_views, "number of camera views differs from the engine's"
    ctx = EA(input_ids=m["input_ids"], images=m["image_input"][:, :n_views].float())
    proprio = m["proprio"].float().cuda()
    x1 = (torch.from_numpy(noise)[None].float() if noise is not None else torch.randn(1, cfg.chunk_size, policy.model.dim_action)).cuda()
    action, steps = torch.zeros_like(x1), a.denoise_steps
    for i in range(steps, 0, -1):  # same loop as XVLAModel.generate_actions
        t = torch.full((1,), i / steps, device="cuda")
        p_m, x_m = space.preprocess(proprio, x1 * t.view(-1, 1, 1) + action * (1 - t).view(-1, 1, 1))
        action = EB(ctx=ctx, x_t=x_m, proprio=p_m, t=t)
    return post(space.postprocess(action.float().clone()))[0].float().cpu().numpy()[:, :n_out]


sock = zmq.Context.instance().socket(zmq.REP)
sock.bind(f"tcp://{a.host}:{a.port}")
print(f"serving on tcp://{a.host}:{a.port}", flush=True)
while True:
    req = loads(sock.recv())
    t0 = time.perf_counter()
    try:
        state, image, task = np.asarray(req["state"]), np.asarray(req["image"]), list(req["task"])
        noise = req.get("noise")
        acts = np.stack([infer_one(state[i], image[i], task[i], None if noise is None else np.asarray(noise)[i]) for i in range(len(task))])
        rep = {"actions": acts.astype(np.float32), "infer_ms": (time.perf_counter() - t0) * 1000}
    except Exception as e:  # report the error to the client instead of dying
        rep = {"error": repr(e)}
        print("ERROR", repr(e), flush=True)
    sock.send(dumps(rep))
