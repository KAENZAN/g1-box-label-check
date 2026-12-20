"""pi0.5 (LeRobot) inference benchmark on Jetson: load a checkpoint, feed synthetic observations, time one action chunk.

Language tokens are synthetic ids, so the gated PaliGemma tokenizer is not needed for a latency measurement.
"""
import argparse, time, warnings
import numpy as np, torch
warnings.filterwarnings("ignore")
from lerobot.configs import PreTrainedConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

ap = argparse.ArgumentParser()
ap.add_argument("--path", default="lerobot/pi05_libero_finetuned_v044")
ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
ap.add_argument("--steps", type=int, default=None, help="override num_inference_steps")
ap.add_argument("--prompt-tokens", type=int, default=80, help="number of non-padded language tokens")
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--compile", action="store_true", help="keep torch.compile if the checkpoint enables it (very slow first call on Jetson)")
a = ap.parse_args()

t0 = time.time()
cfg = PreTrainedConfig.from_pretrained(a.path)
cfg.dtype = torch.bfloat16 if a.dtype == "bfloat16" else torch.float32
cfg.device = "cuda"
print("checkpoint compile_model =", cfg.compile_model, cfg.compile_mode)
if not a.compile: cfg.compile_model = False
if a.steps: cfg.num_inference_steps = a.steps
policy = PI05Policy.from_pretrained(a.path, config=cfg).to("cuda").eval()
print(f"load {time.time()-t0:.1f}s | params {sum(p.numel() for p in policy.parameters())/1e6:.0f}M | dtype {a.dtype} | "
      f"denoise steps {cfg.num_inference_steps} | chunk {cfg.chunk_size} | max tokens {cfg.tokenizer_max_length}", flush=True)
print("inputs:", {k: tuple(v.shape) for k, v in cfg.input_features.items()}, flush=True)

L = cfg.tokenizer_max_length
def batch():
    b = {}
    for k, f in cfg.input_features.items():
        if k.startswith("observation.images") and "empty_camera" not in k:
            b[k] = torch.rand(1, *f.shape, device="cuda")
        elif k == OBS_STATE:
            b[k] = torch.rand(1, *f.shape, device="cuda")
    b[OBS_LANGUAGE_TOKENS] = torch.randint(1000, 200000, (1, L), device="cuda")
    m = torch.zeros(1, L, dtype=torch.bool, device="cuda"); m[:, : a.prompt_tokens] = True
    b[OBS_LANGUAGE_ATTENTION_MASK] = m
    return b

import faulthandler, sys
faulthandler.dump_traceback_later(120, repeat=False, file=sys.stderr)  # shows where a stuck call is
ts = []
with torch.inference_mode():
    for i in range(a.n + 2):
        b = batch()
        torch.cuda.synchronize(); t = time.perf_counter()
        act = policy.predict_action_chunk(b)
        torch.cuda.synchronize(); dt = time.perf_counter() - t
        print(f"iter {i} {dt*1e3:.0f}ms", flush=True)
        if i >= 2: ts.append(dt)
ts = np.array(ts) * 1e3
print(f"action chunk {tuple(act.shape)} finite={bool(torch.isfinite(act.float()).all())}")
print(f"RESULT pi05 dtype={a.dtype} steps={cfg.num_inference_steps} avg={ts.mean():.1f}ms p90={np.percentile(ts,90):.1f}ms min={ts.min():.1f}ms max={ts.max():.1f}ms "
      f"gpu_mem={torch.cuda.max_memory_allocated()/2**30:.2f}GB")
