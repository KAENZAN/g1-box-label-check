"""X-VLA (LeRobot) inference benchmark on Jetson: load a checkpoint, feed synthetic observations, time one action chunk."""
import argparse, time, warnings
import numpy as np, torch
warnings.filterwarnings("ignore")
import os
if os.environ.get('NO_CUDNN'): torch.backends.cudnn.enabled = False; print('cudnn disabled')
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
from lerobot.policies.factory import make_pre_post_processors

ap = argparse.ArgumentParser()
ap.add_argument("--path", default="lerobot/xvla-libero")
ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
ap.add_argument("--steps", type=int, default=None, help="override num_denoising_steps")
ap.add_argument("--n", type=int, default=20)
a = ap.parse_args()

t0 = time.time()
policy = XVLAPolicy.from_pretrained(a.path)
cfg = policy.config
if a.dtype == "bfloat16":
    cfg.dtype = torch.bfloat16
    policy.model._apply_dtype()
if a.steps: cfg.num_denoising_steps = a.steps
policy.to("cuda").eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=a.path)
print(f"load {time.time()-t0:.1f}s | params {sum(p.numel() for p in policy.parameters())/1e6:.0f}M | dtype {a.dtype} | "
      f"denoise steps {cfg.num_denoising_steps} | chunk {cfg.chunk_size} | action_mode {cfg.action_mode}")
print("inputs:", {k: tuple(v.shape) for k, v in cfg.input_features.items()})

def obs():
    o = {"task": "put the black bowl on the plate"}
    for k, f in cfg.input_features.items():
        if k.startswith("observation.images") and "empty_camera" not in k:
            o[k] = torch.rand(*f.shape)
        elif k == "observation.state":
            o[k] = torch.rand(*f.shape)
    return o

ts = []
with torch.inference_mode():
    for i in range(a.n + 3):
        if i==0: print('STAGE pre', flush=True)
        b = pre(obs())
        if i==0: print('STAGE predict', {k:(tuple(v.shape),str(v.dtype),str(v.device)) for k,v in b.items() if hasattr(v,'shape')}, flush=True)
        torch.cuda.synchronize(); t = time.perf_counter()
        act = policy.predict_action_chunk(b)
        torch.cuda.synchronize(); dt = time.perf_counter() - t
        if i < 3: print(f'STAGE done iter {i} {dt*1e3:.0f}ms', flush=True)
        if i >= 3: ts.append(dt)
    out = post(act)
ts = np.array(ts) * 1e3
print(f"action chunk {tuple(act.shape)} -> post {tuple(out.shape)} finite={bool(torch.isfinite(act.float()).all())}")
print(f"RESULT dtype={a.dtype} steps={cfg.num_denoising_steps} avg={ts.mean():.1f}ms p90={np.percentile(ts,90):.1f}ms min={ts.min():.1f}ms max={ts.max():.1f}ms "
      f"gpu_mem={torch.cuda.max_memory_allocated()/2**30:.2f}GB")
