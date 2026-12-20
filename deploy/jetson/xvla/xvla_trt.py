"""X-VLA (LeRobot) -> TensorRT on Jetson. Two engines:
  vlm_ctx : images + text tokens -> context tokens (Florence-2 encoder, projections, positional emb and soft prompts
            folded in; runs once per inference)
  denoise : context + noisy action chunk + proprio + t -> action prediction (24-layer transformer; runs once per
            flow-matching step)
Usage: xvla_trt.py export|build|bench|check [--path CKPT] [--out DIR] [--precision fp16|fp32] [--samples NPZ]
--samples takes the file of g1-box-flip-vla's deploy/jetson_check (head image, 14 joint angles, task, noise and the
workstation's chunks): export then traces with a real sample instead of random inputs, and `check` compares the
engines with the workstation on every sample.
"""
import argparse, os, time, warnings
import numpy as np, torch
from torch import nn
warnings.filterwarnings("ignore")
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
from lerobot.policies.xvla.soft_transformer import timestep_embedding
from lerobot.policies.factory import make_pre_post_processors

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["export", "build", "bench", "check"])
ap.add_argument("--path", default="lerobot/xvla-libero")
ap.add_argument("--out", default="./xvla_trt")
ap.add_argument("--precision", default="fp16")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--steps", type=int, default=None, help="bench only: override the number of flow-matching steps")
ap.add_argument("--samples", default=None, help="samples.npz of g1-box-flip-vla deploy/jetson_check")
ap.add_argument("--cam", default="observation.images.cam_left_high", help="camera key of the samples")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


class VLMCtx(nn.Module):
    def __init__(self, m, domain_id, total_views):
        super().__init__()
        self.vlm, tr = m.vlm, m.transformer
        self.total_views = total_views  # LeRobot zero-pads missing camera views; their (zero) tokens stay in the sequence
        self.vlm_proj, self.aux_proj = tr.vlm_proj, tr.aux_visual_proj
        self.n_act = m.chunk_size
        self.register_buffer("pos", tr.pos_emb.detach().clone())
        self.register_buffer("soft", tr.soft_prompt_hub(domain_id).view(1, tr.len_soft_prompts, tr.hidden_size).detach().clone())

    def forward(self, input_ids, images):  # images [1, V, 3, H, W]
        feats = self.vlm.get_image_features(images.flatten(0, 1)).pooler_output  # [V, T, D]
        emb = self.vlm.get_input_embeddings()(input_ids)
        merged = torch.cat([feats[0:1], emb], dim=1)
        # BART encoder unrolled by hand (its all-ones attention mask is a no-op; the HF wrapper does not trace)
        e = self.vlm.language_model.encoder
        enc = e.layernorm_embedding(merged + e.embed_positions.weight[2 : 2 + merged.shape[1]].unsqueeze(0))
        for layer in e.layers:
            enc = layer(enc, None)
        n_pad = (self.total_views - feats.shape[0]) * feats.shape[1]
        parts = ([feats[1:].reshape(1, -1, feats.shape[-1])] if feats.shape[0] > 1 else []) + \
                ([feats.new_zeros(1, n_pad, feats.shape[-1])] if n_pad > 0 else [])
        aux = torch.cat(parts, dim=1)
        ctx = torch.cat([self.vlm_proj(enc), self.aux_proj(aux)], dim=1)
        ctx = ctx + self.pos[:, self.n_act : self.n_act + ctx.shape[1]]
        return torch.cat([ctx, self.soft], dim=1)


class Denoise(nn.Module):
    def __init__(self, m, domain_id):
        super().__init__()
        tr = m.transformer
        self.blocks, self.norm, self.dim_time, self.n_act = tr.blocks, tr.norm, tr.dim_time, m.chunk_size
        enc, dec = tr.action_encoder, tr.action_decoder  # DomainAwareLinear with the domain fixed -> plain matmul
        self.register_buffer("ew", enc.fc(domain_id).view(1, enc.input_size, enc.output_size).detach().clone())
        self.register_buffer("eb", enc.bias(domain_id).view(1, 1, enc.output_size).detach().clone())
        self.register_buffer("dw", dec.fc(domain_id).view(1, dec.input_size, dec.output_size).detach().clone())
        self.register_buffer("db", dec.bias(domain_id).view(1, 1, dec.output_size).detach().clone())
        self.register_buffer("pos", tr.pos_emb[:, : m.chunk_size].detach().clone())

    def forward(self, ctx, x_t, proprio, t):  # ctx [1,Tc,H], x_t [1,N,A], proprio [1,P], t [1]
        n = self.n_act
        te = timestep_embedding(t, self.dim_time).unsqueeze(1).expand(1, n, self.dim_time)
        pt = proprio.unsqueeze(1).expand(1, n, proprio.shape[-1])
        x = torch.matmul(torch.cat([x_t, pt, te], dim=-1), self.ew) + self.eb + self.pos
        x = torch.cat([x, ctx], dim=1)
        for b in self.blocks:
            x = b(x)
        return torch.matmul(self.norm(x[:, :n]), self.dw) + self.db


def sample_obs(z, i):
    return {"observation.state": torch.from_numpy(z["state"][i]).float()[None],
            a.cam: torch.from_numpy(z["image"][i]).permute(2, 0, 1).float()[None] / 255.0, "task": [str(z["task"][i])]}


def sample_inputs(policy, pre, seed=0):
    g = torch.Generator().manual_seed(seed)
    cfg = policy.config
    if a.samples:
        z = np.load(a.samples)
        return policy._build_model_inputs(pre(sample_obs(z, 0))), torch.from_numpy(z["noise"][0])[None].float()
    o = {"task": "put the black bowl on the plate"}
    for k, f in cfg.input_features.items():
        if (k.startswith("observation.images") and "empty_camera" not in k) or k == "observation.state":
            o[k] = torch.rand(*f.shape, generator=g)
    b = pre(o)
    m = policy._build_model_inputs(b)
    x1 = torch.randn(1, cfg.chunk_size, policy.model.dim_action, generator=g)
    return m, x1


def denoise_loop(step_fn, ctx, x1, proprio, space, steps):
    action = torch.zeros_like(x1)
    for i in range(steps, 0, -1):
        t = torch.full((1,), i / steps, device=x1.device, dtype=x1.dtype)
        x_t = x1 * t.view(-1, 1, 1) + action * (1 - t).view(-1, 1, 1)
        p_m, x_m = space.preprocess(proprio, x_t)
        action = step_fn(ctx, x_m, p_m, t)
    return space.postprocess(action.clone())


class Engine:
    def __init__(self, path):
        import tensorrt as trt
        self.trt = trt
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.eng = rt.deserialize_cuda_engine(open(path, "rb").read())
        self.ctx = self.eng.create_execution_context()
        self.names = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        npdt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.INT64: torch.int64, trt.DataType.INT32: torch.int32}
        self.dt = {n: npdt[self.eng.get_tensor_dtype(n)] for n in self.names}
        self.outs = {}
        for n in self.names:
            if self.eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT:
                self.outs[n] = torch.empty(tuple(self.eng.get_tensor_shape(n)), dtype=self.dt[n], device="cuda")
                self.ctx.set_tensor_address(n, self.outs[n].data_ptr())

    def __call__(self, **inp):
        keep = []
        for n, v in inp.items():
            v = v.to(device="cuda", dtype=self.dt[n]).contiguous(); keep.append(v)
            self.ctx.set_tensor_address(n, v.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return next(iter(self.outs.values()))


policy = XVLAPolicy.from_pretrained(a.path)
cfg = policy.config
assert not cfg.use_hetero_proj
policy.to("cpu").float().eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=a.path, preprocessor_overrides={"device_processor": {"device": "cpu"}})
m_in, x1 = sample_inputs(policy, pre)
dom = m_in["domain_id"].long().cpu()
ids, imgs, proprio = m_in["input_ids"].cpu(), m_in["image_input"].float().cpu(), m_in["proprio"].float().cpu()
print("domain", dom.tolist(), "images", tuple(imgs.shape), "ids", tuple(ids.shape), "proprio", tuple(proprio.shape), "mask", m_in["image_mask"].tolist(), flush=True)
full_imgs, full_mask = imgs, m_in["image_mask"].cpu()
assert bool(full_mask[0, : int(full_mask.sum())].all()), "valid views must come first"
imgs = imgs[:, : int(full_mask.sum())].contiguous()  # engine input: valid views only
with torch.no_grad():
    A, B = VLMCtx(policy.model, dom, full_imgs.shape[1]).eval(), Denoise(policy.model, dom).eval()
onnx_a, onnx_b = f"{a.out}/vlm_ctx.onnx", f"{a.out}/denoise.onnx"
eng_a, eng_b = f"{a.out}/vlm_ctx_{a.precision}.engine", f"{a.out}/denoise_{a.precision}.engine"
ref_path = f"{a.out}/reference.pt"

if a.cmd == "export":
    with torch.no_grad():
        t0 = time.time(); ctx = A(ids, imgs); print(f"ctx {tuple(ctx.shape)} cpu {time.time()-t0:.1f}s", flush=True)
        t0 = time.time(); ref = denoise_loop(B, ctx, x1, proprio, policy.model.action_space, cfg.num_denoising_steps)
        print(f"wrapper reference done, cpu {time.time()-t0:.1f}s", flush=True)
        # the untouched LeRobot path, same noise, to prove the wrappers are equivalent
        orig_randn = torch.randn; torch.randn = lambda *s, **k: x1.clone()
        try: orig = policy.model.generate_actions(ids, full_imgs, full_mask, dom, proprio, cfg.num_denoising_steps)
        finally: torch.randn = orig_randn
        print(f"WRAPPER_VS_LEROBOT max_abs_diff={float((ref-orig).abs().max()):.2e}", flush=True)
        torch.save({"ids": ids, "imgs": imgs, "proprio": proprio, "x1": x1, "ctx": ctx, "ref": orig}, ref_path)
        t = torch.full((1,), 1.0)
        torch.onnx.export(A, (ids, imgs), onnx_a, input_names=["input_ids", "images"], output_names=["ctx"], opset_version=19, do_constant_folding=True, dynamo=False)
        print("exported", onnx_a, flush=True)
        torch.onnx.export(B, (ctx, x1, proprio, t), onnx_b, input_names=["ctx", "x_t", "proprio", "t"], output_names=["action"], opset_version=19, do_constant_folding=True, dynamo=False)
        print("exported", onnx_b, flush=True)

elif a.cmd == "build":
    import tensorrt as trt
    for onnx_p, eng_p in ((onnx_a, eng_a), (onnx_b, eng_b)):
        if os.path.exists(eng_p): print('exists, skipping', eng_p, flush=True); continue
        t0 = time.time(); lg = trt.Logger(trt.Logger.WARNING); bld = trt.Builder(lg)
        net = bld.create_network(0); par = trt.OnnxParser(net, lg)
        if not par.parse_from_file(onnx_p):
            for i in range(par.num_errors): print(par.get_error(i))
            raise SystemExit("parse failed")
        c = bld.create_builder_config()
        if a.precision == "fp16": c.set_flag(trt.BuilderFlag.FP16)
        blob = bld.build_serialized_network(net, c)
        if blob is None: raise SystemExit("build failed " + onnx_p)
        open(eng_p + '.tmp', "wb").write(blob); os.replace(eng_p + '.tmp', eng_p)
        print(f"built {eng_p} {os.path.getsize(eng_p)/2**20:.0f}MB in {time.time()-t0:.0f}s", flush=True)

elif a.cmd == "check":
    del policy.model.vlm, policy.model.transformer  # engines replace them
    z = np.load(a.samples); EA, EB = Engine(eng_a), Engine(eng_b); space, nv = policy.model.action_space, imgs.shape[1]
    step = lambda ctx, x, p, t: EB(ctx=ctx, x_t=x, proprio=p, t=t)
    cosn = lambda x, y: float(x.ravel().astype(np.float64) @ y.ravel().astype(np.float64) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
    for steps in ([a.steps] if a.steps else [5, 10]):
        outs, ts = [], []
        for i in range(len(z["task"])):
            for k in range(4):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                with torch.inference_mode():
                    m = policy._build_model_inputs(pre(sample_obs(z, i)))
                    ctx = EA(input_ids=m["input_ids"].cuda(), images=m["image_input"][:, :nv].float().cuda())
                    act = denoise_loop(step, ctx, torch.from_numpy(z["noise"][i])[None].float().cuda(), m["proprio"].float().cuda(), space, steps)
                    o = post(act.float())[0].float().cpu().numpy()
                torch.cuda.synchronize()
                if k: ts.append((time.perf_counter() - t0) * 1e3)
            outs.append(o[:, : z["state"].shape[1]])
        out = np.stack(outs)
        print(f"\n== TensorRT {a.precision}, {steps} steps: {np.median(ts):.1f} ms per request (image + state + text -> chunk, median)")
        for ref_name in [f"ref_bf16_d{steps}"] + (["ref_fp32_d10"] if steps == 10 else []):
            ref, st = z[ref_name], z["state"][:, None]
            cd = [cosn(out[i] - st[i], ref[i] - st[i]) for i in range(len(out))]
            print(f"  vs workstation {ref_name}: min cos_delta {min(cd):.6f}  max |diff| {np.abs(out - ref).max():.4f} rad  per sample cos_delta " + " ".join(f"{c:.4f}" for c in cd))

else:
    del policy.model.vlm, policy.model.transformer  # engines replace them
    r = torch.load(ref_path)
    EA, EB = Engine(eng_a), Engine(eng_b)
    space, steps = policy.model.action_space, a.steps or cfg.num_denoising_steps
    if steps != cfg.num_denoising_steps: print(f"NOTE: {steps} steps; the reference below was computed with {cfg.num_denoising_steps}")
    step = lambda ctx, x, p, t: EB(ctx=ctx, x_t=x, proprio=p, t=t)
    def infer(ids, imgs, proprio, x1):
        ctx = EA(input_ids=ids, images=imgs)
        return denoise_loop(step, ctx, x1, proprio, space, steps)
    dev = lambda *xs: [x.cuda() for x in xs]
    ids, imgs, proprio, x1 = dev(r["ids"], r["imgs"], r["proprio"], r["x1"])
    with torch.inference_mode():
        out = infer(ids, imgs, proprio, x1).float().cpu()
        ref = r["ref"].float()
        cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
        ctx_cos = torch.nn.functional.cosine_similarity(EA(input_ids=ids, images=imgs).float().cpu().flatten(), r["ctx"].flatten(), dim=0).item()
        print(f"ACCURACY vs PyTorch float32: action cosine={cos:.6f} max_abs_diff={float((out-ref).abs().max()):.4f} mean_abs_diff={float((out-ref).abs().mean()):.5f} | ctx cosine={ctx_cos:.6f} | ref abs mean={float(ref.abs().mean()):.3f}", flush=True)
        ts, ta = [], []
        for i in range(a.n + 3):
            x1 = torch.randn_like(x1)
            torch.cuda.synchronize(); t = time.perf_counter()
            ctx = EA(input_ids=ids, images=imgs); torch.cuda.synchronize(); t1 = time.perf_counter()
            o = denoise_loop(step, ctx, x1, proprio, space, steps); torch.cuda.synchronize(); t2 = time.perf_counter()
            if i >= 3: ts.append(t2 - t); ta.append(t1 - t)
    ts, ta = np.array(ts) * 1e3, np.array(ta) * 1e3
    print(f"RESULT trt {a.precision} steps={steps} avg={ts.mean():.1f}ms p90={np.percentile(ts,90):.1f}ms min={ts.min():.1f}ms max={ts.max():.1f}ms | vlm_ctx={ta.mean():.1f}ms denoise_total={(ts-ta).mean():.1f}ms ({(ts-ta).mean()/steps:.1f}ms/step)")
