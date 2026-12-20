"""pi0.5 (LeRobot) -> TensorRT on Jetson. Three engines:
  vision  : camera images -> image tokens (SigLIP + projector; runs once per inference)
  prefix  : image tokens + language embeddings -> per-layer key/value cache of the PaliGemma LM (runs once)
  denoise : noisy action chunk + time embedding + cache -> velocity (action expert; runs once per flow-matching step;
            built in mixed precision, see below)
The joint PaliGemma / action-expert layers are unrolled by hand so that the graph traces cleanly and stays
FP16-safe (see rms(), attn() and mlp()). Things that FP16 cannot represent (rotary angles, the sinusoidal time
embedding, the 257k-row token embedding table) are computed outside the engines in float32.
Camera slots that are empty in the checkpoint config are dropped: their tokens are fully masked in the original
model, so removing them does not change the result.
Usage: pi05_trt.py export|build|bench [--path lerobot/pi05_libero_finetuned_v044] [--out DIR] [--precision fp16|fp32]
`bench` does not load the PyTorch policy; it only needs the files written by `export` and `build`.
"""
import argparse, gc, math, os, re, time, warnings
import numpy as np, torch
import torch.nn.functional as F
from torch import nn
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["export", "build", "bench"])
ap.add_argument("--path", default="lerobot/pi05_libero_finetuned_v044")
ap.add_argument("--out", default="./pi05_trt")
ap.add_argument("--precision", default="fp16")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--steps", type=int, default=None, help="bench only: override the number of flow-matching steps")
ap.add_argument("--max-tokens", type=int, default=None, help="export only: language token slots (default: tokenizer_max_length)")
ap.add_argument("--prompt-tokens", type=int, default=80, help="export only: valid tokens in the synthetic prompt")
ap.add_argument("--denoise-precision", default=None, help="precision of the denoise engine (default: mixed when --precision is fp16)")
ap.add_argument("--pin", default="[qkvo]_proj", help="build, mixed precision: regex of layer names pinned to FP32 on top of the elementwise ops")
ap.add_argument("--only", default=None, help="build only: comma-separated subset of vision,prefix,denoise")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
P = lambda n: f"{a.out}/{n}"
NAMES = ("vision", "prefix", "denoise")
MASK_NEG = -1.0e4  # additive key mask; finite in FP16 (the openpi constant -2.38e38 is not)
STAT = None  # dict -> record activation ranges during the float32 reference run
MLP_SCALE = 1.0  # see mlp()


def _stat(k, x):
    if STAT is not None: STAT[k] = max(STAT.get(k, 0.0), float(x.detach().abs().max()))


def rms(norm, x, cond=None):
    """PiGemmaRMSNorm, rewritten so that mean(x^2) cannot overflow FP16: normalise by max|x| first."""
    _stat("residual", x)
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-3)
    y = x / s
    normed = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + norm.eps / (s * s))
    if cond is None:
        return normed * (1.0 + norm.weight), None
    scale, shift, gate = norm.dense(cond).unsqueeze(1).chunk(3, dim=-1)
    return normed * (1.0 + scale) + shift, gate


def rot(x, cos, sin):
    h = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., h:], x[..., :h]), dim=-1) * sin


def attn(q, k, v, mask, c):
    """q [1,H,T,D] (rotated), k/v [1,S,D] shared by all heads, mask [1,1,S] additive -> [1,T,H*D]."""
    _, h, t, d = q.shape
    scores = torch.matmul(q.reshape(1, h * t, d) * c, (k * c).transpose(1, 2))  # scaling split over q and k
    _stat("scores", scores)
    w = torch.softmax(scores + mask, dim=-1)
    return torch.matmul(w, v).view(1, h, t, d).transpose(1, 2).reshape(1, t, h * d)


def mlp(m, x):
    """GemmaMLP. gelu(gate)*up can exceed the FP16 range, so one factor is scaled down and the (linear,
    bias-free) down projection is scaled back up."""
    g, u = m.act_fn(m.gate_proj(x)), m.up_proj(x)
    _stat("mlp_prod", g * u)
    out = m.down_proj(g * (u * (1.0 / MLP_SCALE))) * MLP_SCALE
    _stat("mlp_out", out)
    return out


def qkv(layer, x, cos, sin):
    sa, t = layer.self_attn, x.shape[1]
    q = rot(sa.q_proj(x).view(1, t, -1, sa.head_dim).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
    k = rot(sa.k_proj(x), cos, sin)  # one KV head
    v = sa.v_proj(x)
    _stat("qkv", torch.cat([q.flatten(), k.flatten(), v.flatten()]))
    return q, k, v


def rope(inv_freq, pos):
    """pos [T] -> cos, sin [1,T,D], float64 math."""
    fr = pos.double()[:, None] * inv_freq.double()[None, :]
    emb = torch.cat((fr, fr), dim=-1)[None]
    return emb.cos().float(), emb.sin().float()


def time_embedding(t, dim, min_period, max_period):
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64)
    period = min_period * (max_period / min_period) ** fraction
    x = t.double()[..., None] * (1.0 / period * 2 * math.pi)
    return torch.cat([torch.sin(x), torch.cos(x)], dim=-1).float()


class Vision(nn.Module):
    def __init__(self, pg):
        super().__init__()
        self.tower, self.proj = pg.vision_tower, pg.multi_modal_projector

    def forward(self, images):  # [V,3,H,W] in [-1,1] -> [1, V*256, W]
        f = self.proj(self.tower(images).last_hidden_state)
        return f.reshape(1, -1, f.shape[-1])


class Prefix(nn.Module):
    def __init__(self, lm, n_img, n_lang):
        super().__init__()
        self.layers, self.n_img = lm.layers, n_img
        self.c = float(lm.layers[0].self_attn.scaling) ** 0.5
        cos, sin = rope(lm.rotary_emb.inv_freq.detach().cpu(), torch.arange(n_img + n_lang))  # padding is on the right
        self.register_buffer("cos", cos); self.register_buffer("sin", sin)

    def forward(self, img_emb, lang_emb, lang_mask):  # [1,Ni,W], [1,L,W], [1,L] (1 = valid)
        h = torch.cat([img_emb, lang_emb], dim=1)
        mask = torch.cat([torch.zeros_like(img_emb[:, :, 0]), (1.0 - lang_mask) * MASK_NEG], dim=1)[:, None, :]
        ks, vs = [], []
        for i, layer in enumerate(self.layers):
            x, _ = rms(layer.input_layernorm, h)
            q, k, v = qkv(layer, x, self.cos, self.sin)
            ks.append(k); vs.append(v)
            if i == len(self.layers) - 1: break  # the last layer's output is never used, only its keys/values
            h = h + layer.self_attn.o_proj(attn(q, k, v, mask, self.c))
            x, _ = rms(layer.post_attention_layernorm, h)
            h = h + mlp(layer.mlp, x)
        return torch.cat(ks, dim=0), torch.cat(vs, dim=0)  # [layers, P, D]


class Denoise(nn.Module):
    def __init__(self, model):
        super().__init__()
        ex = model.paligemma_with_expert.gemma_expert.model
        self.layers, self.norm = ex.layers, ex.norm
        self.c = float(ex.layers[0].self_attn.scaling) ** 0.5
        self.a_in, self.a_out, self.t_in, self.t_out = model.action_in_proj, model.action_out_proj, model.time_mlp_in, model.time_mlp_out

    def forward(self, x_t, time_emb, K, V, prefix_pad, cos, sin):  # [1,N,A] [1,W] [layers,P,D] x2 [1,P] [1,N,D] x2
        cond = F.silu(self.t_out(F.silu(self.t_in(time_emb))))
        h = self.a_in(x_t)
        mask = torch.cat([(1.0 - prefix_pad) * MASK_NEG, torch.zeros_like(x_t[:, :, 0])], dim=1)[:, None, :]
        for i, layer in enumerate(self.layers):
            x, g = rms(layer.input_layernorm, h, cond)
            q, k, v = qkv(layer, x, cos, sin)
            o = attn(q, torch.cat([K[i : i + 1], k], dim=1), torch.cat([V[i : i + 1], v], dim=1), mask, self.c)
            h = h + layer.self_attn.o_proj(o) * g
            x, g = rms(layer.post_attention_layernorm, h, cond)
            h = h + mlp(layer.mlp, x) * g
        h, _ = rms(self.norm, h, cond)
        return self.a_out(h)


def run(vision, prefix, denoise, table, meta, images, tokens, lang_mask, noise, steps):
    """One inference. vision/prefix/denoise are callables taking keyword tensors and returning a dict."""
    dev = images.device
    img = vision(images=images)["img_emb"]
    lang = table(tokens)
    kv = prefix(img_emb=img, lang_emb=lang, lang_mask=lang_mask)
    K, V = kv["K"], kv["V"]
    pad = torch.cat([torch.ones(1, img.shape[1], device=dev), lang_mask], dim=1)
    n_valid = int(pad.sum().item())
    cos, sin = rope(meta["inv_freq"], n_valid + torch.arange(noise.shape[1]))
    cos, sin = cos.to(dev), sin.to(dev)
    dt, x = -1.0 / steps, noise
    te = time_embedding(torch.tensor([1.0 + s * dt for s in range(steps)]), meta["width"], meta["min_period"], meta["max_period"]).to(dev)
    for s in range(steps):
        v = denoise(x_t=x, time_emb=te[s : s + 1], K=K, V=V, prefix_pad=pad, cos=cos, sin=sin)["v_t"]
        x = x + dt * v.to(x.dtype)
    return x


class Engine:
    def __init__(self, path):
        import tensorrt as trt
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.eng = rt.deserialize_cuda_engine(open(path, "rb").read())
        self.ctx = self.eng.create_execution_context()
        names = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        tdt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.INT64: torch.int64, trt.DataType.INT32: torch.int32}
        self.dt = {n: tdt[self.eng.get_tensor_dtype(n)] for n in names}
        self.outs = {}
        for n in names:
            if self.eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT:
                self.outs[n] = torch.empty(tuple(self.eng.get_tensor_shape(n)), dtype=self.dt[n], device="cuda")
                self.ctx.set_tensor_address(n, self.outs[n].data_ptr())

    def __call__(self, **inp):
        keep = []
        for n, v in inp.items():
            v = v.to(device="cuda", dtype=self.dt[n]).contiguous(); keep.append(v)
            self.ctx.set_tensor_address(n, v.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self.outs


onnx_p = {n: P(f"{n}.onnx") for n in NAMES}
prec = {n: a.precision for n in NAMES}
# Pure FP16 breaks the action expert (action cosine vs float32 drops to -0.47). Bisection on the Orin showed that
# the attention projections (q/k/v/o) are the sensitive part; pinning them to FP32 restores cosine 0.999999 for
# +1.7 ms per step. The PaliGemma prefix and the vision tower are fine in pure FP16.
prec["denoise"] = a.denoise_precision or ("mixed" if a.precision == "fp16" else a.precision)
eng_p = {n: P(f"{n}_{prec[n]}.engine") for n in NAMES}
ref_path, table_path = P("reference.pt"), P("embed_tokens_fp16.npy")

if a.cmd == "export":
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    cfg = PreTrainedConfig.from_pretrained(a.path)
    cfg.dtype, cfg.device, cfg.compile_model = torch.float32, "cpu", False
    t0 = time.time(); policy = PI05Policy.from_pretrained(a.path, config=cfg).eval(); print(f"loaded in {time.time()-t0:.0f}s", flush=True)
    model = policy.model; pwe = model.paligemma_with_expert; pg = pwe.paligemma.model; lm = pg.language_model
    L = a.max_tokens or cfg.tokenizer_max_length
    g = torch.Generator().manual_seed(0)
    batch = {k: torch.rand(1, *f.shape, generator=g) for k, f in cfg.input_features.items() if k.startswith("observation.images") and "empty_camera" not in k}
    tokens = torch.zeros(1, L, dtype=torch.long); tokens[:, : a.prompt_tokens] = torch.randint(1000, 200000, (1, a.prompt_tokens), generator=g)
    tmask = torch.zeros(1, L, dtype=torch.bool); tmask[:, : a.prompt_tokens] = True
    noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=g)
    with torch.no_grad():
        images, img_masks = policy._preprocess_images(batch)
        n_valid = sum(int(m.all()) for m in img_masks)
        assert all(bool(m.all()) for m in img_masks[:n_valid]) and not any(bool(m.any()) for m in img_masks[n_valid:]), "valid views must come first"
        imgs = torch.cat(images[:n_valid], dim=0)
        emb = lm.get_input_embeddings(); print("embedding module:", type(emb).__name__, flush=True)
        full = torch.cat([emb(torch.arange(i, min(i + 32768, emb.num_embeddings))) for i in range(0, emb.num_embeddings, 32768)])  # includes any scaling
        assert torch.equal(pwe.embed_language_tokens(tokens), full[tokens])
        np.save(table_path, full.numpy().astype(np.float16)); print("saved", table_path, tuple(full.shape), "abs max", float(full.abs().max()), flush=True)
        meta = {"inv_freq": lm.rotary_emb.inv_freq.detach().clone(), "width": model.action_in_proj.out_features, "min_period": cfg.min_period,
                "max_period": cfg.max_period, "steps": cfg.num_inference_steps, "action_dim": cfg.output_features["action"].shape[0]}
        assert float(getattr(lm.rotary_emb, "attention_scaling", 1.0)) == 1.0
        VW, PW, DW = Vision(pg).eval(), Prefix(lm, n_valid * 256, L).eval(), Denoise(model).eval()
        wrap = lambda m, names: (lambda **kw: dict(zip(names, o if isinstance(o := m(**kw), tuple) else (o,))))
        table = lambda t: full[t]
        fm = tmask.float()
        STAT = {}
        t0 = time.time(); ours = run(wrap(VW, ["img_emb"]), wrap(PW, ["K", "V"]), wrap(DW, ["v_t"]), table, meta, imgs, tokens, fm, noise, meta["steps"])
        print(f"wrapper run on cpu {time.time()-t0:.0f}s; activation ranges (FP16 max is 65504): " + " ".join(f"{k}={v:.3g}" for k, v in STAT.items()), flush=True)
        prod = STAT["mlp_prod"]; STAT = None
        t0 = time.time(); orig = model.sample_actions(images, img_masks, tokens, tmask, noise=noise.clone()); print(f"lerobot run on cpu {time.time()-t0:.0f}s", flush=True)
        print(f"WRAPPER_VS_LEROBOT max_abs_diff={float((ours-orig).abs().max()):.2e} ref_abs_mean={float(orig.abs().mean()):.3f}", flush=True)
        while prod / MLP_SCALE > 2000.0: MLP_SCALE *= 2.0
        print("MLP_SCALE", MLP_SCALE, flush=True)
        if MLP_SCALE != 1.0:
            again = run(wrap(VW, ["img_emb"]), wrap(PW, ["K", "V"]), wrap(DW, ["v_t"]), table, meta, imgs, tokens, fm, noise, meta["steps"])
            print(f"SCALED_WRAPPER_VS_LEROBOT max_abs_diff={float((again-orig).abs().max()):.2e}", flush=True)
        img_emb = VW(imgs); lang_emb = full[tokens].clone(); K, V = PW(img_emb, lang_emb, fm)
        pad = torch.cat([torch.ones(1, img_emb.shape[1]), fm], dim=1)
        cos, sin = rope(meta["inv_freq"], int(pad.sum()) + torch.arange(cfg.chunk_size))
        te = time_embedding(torch.tensor([1.0]), meta["width"], meta["min_period"], meta["max_period"])
        torch.save({"meta": meta, "imgs": imgs, "tokens": tokens, "lang_mask": fm, "noise": noise, "ref": orig, "K": K, "V": V, "img_emb": img_emb}, ref_path)
        kw = dict(opset_version=19, do_constant_folding=True, dynamo=False)
        torch.onnx.export(DW, (noise, te, K, V, pad, cos, sin), onnx_p["denoise"], input_names=["x_t", "time_emb", "K", "V", "prefix_pad", "cos", "sin"], output_names=["v_t"], **kw)
        print("exported denoise", flush=True)
        torch.onnx.export(VW, (imgs,), onnx_p["vision"], input_names=["images"], output_names=["img_emb"], **kw)
        print("exported vision", flush=True)
        del VW, DW, table, emb, full, policy, model  # free everything but the language model before the big export
        pwe.gemma_expert = None; pg.vision_tower = None; pg.multi_modal_projector = None; lm.embed_tokens = None; gc.collect()
        torch.onnx.export(PW, (img_emb, lang_emb, fm), onnx_p["prefix"], input_names=["img_emb", "lang_emb", "lang_mask"], output_names=["K", "V"], **kw)
        print("exported prefix", flush=True)

elif a.cmd == "build":
    import tensorrt as trt
    for n in (a.only.split(",") if a.only else NAMES):
        if os.path.exists(eng_p[n]): print("exists, skipping", eng_p[n], flush=True); continue
        t0 = time.time(); lg = trt.Logger(trt.Logger.WARNING); bld = trt.Builder(lg)
        net = bld.create_network(0); par = trt.OnnxParser(net, lg)
        if not par.parse_from_file(onnx_p[n]):
            for i in range(par.num_errors): print(par.get_error(i))
            raise SystemExit("parse failed")
        c = bld.create_builder_config()
        if prec[n] != "fp32": c.set_flag(trt.BuilderFlag.FP16)
        if prec[n] not in ("fp16", "fp32"):
            # "mixed": FP16 engine with the layers matching --pin plus all elementwise arithmetic, normalisation
            # and softmax pinned to FP32.
            c.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
            pinned = (trt.LayerType.ELEMENTWISE, trt.LayerType.UNARY, trt.LayerType.REDUCE, trt.LayerType.SOFTMAX, trt.LayerType.ACTIVATION)
            cnt = 0
            for i in range(net.num_layers):
                l = net.get_layer(i)
                if (l.type in pinned or (a.pin and re.search(a.pin, l.name))) and all(l.get_output(j).dtype == trt.DataType.FLOAT for j in range(l.num_outputs)):
                    l.precision = trt.DataType.FLOAT; cnt += 1
                    for j in range(l.num_outputs): l.set_output_type(j, trt.DataType.FLOAT)
            print(f"{n}: pinned {cnt}/{net.num_layers} layers to FP32", flush=True)
        blob = bld.build_serialized_network(net, c)
        if blob is None: raise SystemExit("build failed " + onnx_p[n])
        open(eng_p[n] + ".tmp", "wb").write(blob); os.replace(eng_p[n] + ".tmp", eng_p[n])
        print(f"built {eng_p[n]} {os.path.getsize(eng_p[n])/2**20:.0f}MB in {time.time()-t0:.0f}s", flush=True)
        del blob, par, net, bld; gc.collect()

else:
    t0 = time.time()
    r = torch.load(ref_path); meta = r["meta"]
    emb = np.load(table_path, mmap_mode="r")
    table = lambda t: torch.from_numpy(np.ascontiguousarray(emb[t.cpu().numpy()])).cuda()
    EV, EP, ED = (Engine(eng_p[n]) for n in NAMES)
    torch.cuda.synchronize(); print(f"engines loaded in {time.time()-t0:.1f}s", flush=True)
    steps = a.steps or meta["steps"]
    if steps != meta["steps"]: print(f"NOTE: {steps} steps; the reference below was computed with {meta['steps']}")
    imgs, tokens, lm_, noise = r["imgs"].cuda(), r["tokens"], r["lang_mask"].cuda(), r["noise"].cuda()
    cosf = lambda x, y: F.cosine_similarity(x.flatten().float(), y.flatten().float(), dim=0).item()
    with torch.inference_mode():
        out = run(EV, EP, ED, table, meta, imgs, tokens, lm_, noise, steps).float().cpu()
        ref, d = r["ref"].float(), meta["action_dim"]
        nv = int(r["lang_mask"].sum()) + r["img_emb"].shape[1]
        print(f"ACCURACY vs LeRobot PyTorch float32: action cosine={cosf(out[..., :d], ref[..., :d]):.6f} max_abs_diff={float((out-ref)[..., :d].abs().max()):.4f} "
              f"mean_abs_diff={float((out-ref)[..., :d].abs().mean()):.5f} ref_abs_mean={float(ref[..., :d].abs().mean()):.3f} finite={bool(torch.isfinite(out).all())} | "
              f"img_emb cosine={cosf(EV.outs['img_emb'].cpu(), r['img_emb']):.6f} K cosine={cosf(EP.outs['K'].cpu()[:, :nv], r['K'][:, :nv]):.6f} V cosine={cosf(EP.outs['V'].cpu()[:, :nv], r['V'][:, :nv]):.6f}", flush=True)
        ts, tv, tp = [], [], []
        for i in range(a.n + 3):
            x1 = torch.randn_like(noise)
            torch.cuda.synchronize(); t = time.perf_counter()
            o = run(EV, EP, ED, table, meta, imgs, tokens, lm_, x1, steps); torch.cuda.synchronize(); t1 = time.perf_counter()
            EV(images=imgs); torch.cuda.synchronize(); t2 = time.perf_counter()
            EP(img_emb=EV.outs["img_emb"], lang_emb=table(tokens), lang_mask=lm_); torch.cuda.synchronize(); t3 = time.perf_counter()
            if i >= 3: ts.append(t1 - t); tv.append(t2 - t1); tp.append(t3 - t2)
    ts, tv, tp = (np.array(x) * 1e3 for x in (ts, tv, tp))
    dn = ts.mean() - tv.mean() - tp.mean()
    print(f"RESULT trt {a.precision}/{prec['denoise']} steps={steps} avg={ts.mean():.1f}ms ({1e3/ts.mean():.2f}Hz) p90={np.percentile(ts,90):.1f}ms min={ts.min():.1f}ms max={ts.max():.1f}ms | "
          f"vision={tv.mean():.1f}ms prefix={tp.mean():.1f}ms denoise_total={dn:.1f}ms ({dn/steps:.1f}ms/step) | gpu_mem={torch.cuda.mem_get_info()[1]/2**30 - torch.cuda.mem_get_info()[0]/2**30:.1f}GB used on device")
