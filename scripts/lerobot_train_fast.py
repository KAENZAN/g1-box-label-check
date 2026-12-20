"""`lerobot-train` with a vectorized GR00T relative-action statistics pass. Run in the training venv.

LeRobot 0.7.1 computes GR00T's horizon-preserving relative-action stats (40 steps x action dim) with a
Python loop over every frame; on our ~1M-frame dataset that keeps the GPU idle for well over half an
hour before the first training step. This wrapper replaces that one function with a numpy version
that gives the same numbers (checked by --check against the original on a small dataset) and then
runs the normal lerobot-train entry point with the same arguments.

  python scripts/lerobot_train_fast.py <lerobot-train args...>
  python scripts/lerobot_train_fast.py --check <dataset_root>   # compare with the original
"""
from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd


def _load_columns(root: Path):
    files = sorted((root / "data").glob("*/*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=["action", "observation.state", "episode_index", "index"])
                    for f in files], ignore_index=True)
    df = df.sort_values("index", kind="stable").reset_index(drop=True)
    act = np.stack(df["action"].to_numpy()).astype(np.float32)
    st = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
    ep = df["episode_index"].to_numpy()
    return act, st, ep


def relative_stats_fast(root: Path, horizon: int, mask: np.ndarray, base_stats: dict) -> dict:
    act, st, ep = _load_columns(root)
    n = len(act)
    last = np.empty(n, dtype=np.int64)  # last frame index of each frame's episode
    ends = np.r_[np.nonzero(np.diff(ep))[0], n - 1]
    starts = np.r_[0, ends[:-1] + 1]
    for s, e in zip(starts, ends):
        last[s:e + 1] = e
    idx = np.arange(n)
    out = {k: [] for k in ("min", "max", "mean", "std", "q01", "q99")}
    counts = []
    m = np.zeros(act.shape[1], dtype=np.float32)
    m[: len(mask)] = mask
    valid = idx + horizon - 1 <= last  # like LeRobot: only complete (unpadded) chunks count, at every step
    for h in range(horizon):
        j = idx[valid] + h
        vals = act[j] - st[valid] * m[None, :]
        out["min"].append(vals.min(0))
        out["max"].append(vals.max(0))
        out["mean"].append(vals.mean(0))
        out["std"].append(vals.std(0))
        out["q01"].append(np.quantile(vals, 0.01, axis=0).astype(np.float32))
        out["q99"].append(np.quantile(vals, 0.99, axis=0).astype(np.float32))
        counts.append(int(valid.sum()))
    stats = deepcopy(base_stats or {})
    stats["action"] = {k: np.stack(v, 0) for k, v in out.items()}
    stats["action"]["count"] = np.asarray(counts, dtype=np.int64)
    return stats


def _patch():
    from lerobot.policies.groot import processor_groot as pg
    from lerobot.processor.relative_action_processor import RelativeActionsProcessorStep

    def fast(config, dataset_meta):
        root = getattr(dataset_meta, "root", None)
        if dataset_meta is None or root is None:
            return None
        names = pg._resolve_action_feature_names_from_dataset_meta(dataset_meta)
        dim = dataset_meta.features["action"]["shape"][0]
        step = RelativeActionsProcessorStep(enabled=True, exclude_joints=list(config.relative_exclude_joints or []),
                                            action_names=names)
        mask = np.asarray(step._build_mask(dim), dtype=np.float32)
        print(f"[lerobot_train_fast] relative-action stats (vectorized) for {root}", flush=True)
        return relative_stats_fast(Path(root), pg.N1_7_NATIVE_ACTION_HORIZON, mask, dataset_meta.stats)

    pg._make_relative_action_training_stats_from_dataset_meta = fast
    return pg


def check(root: str):
    """Compare the vectorized stats with LeRobot's own loop on a (small) dataset."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.groot import processor_groot as pg

    root_p = Path(root).resolve()
    meta_ds = LeRobotDataset(f"local/{root_p.name}", root=root_p)
    fps = meta_ds.meta.fps
    ds = LeRobotDataset(f"local/{root_p.name}", root=root_p,
                        delta_timestamps={"action": [i / fps for i in range(pg.N1_7_NATIVE_ACTION_HORIZON)]},
                        download_videos=False, return_uint8=True)
    ref = pg._make_relative_action_training_stats(ds, exclude_joints=[], action_names=None, preserve_action_horizon=True)
    dim = meta_ds.meta.features["action"]["shape"][0]
    new = relative_stats_fast(root_p, pg.N1_7_NATIVE_ACTION_HORIZON, np.ones(dim, dtype=np.float32), meta_ds.meta.stats)
    for k in ("min", "max", "mean", "std", "q01", "q99", "count"):
        a, b = np.asarray(ref["action"][k], dtype=np.float64), np.asarray(new["action"][k], dtype=np.float64)
        print(f"{k:5s} shape {a.shape} vs {b.shape}  max abs diff {np.abs(a - b).max():.3g}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--check":
        check(sys.argv[2])
        sys.exit(0)
    _patch()
    if "--no_affine" in sys.argv:
        # Drop LeRobot's default RandomAffine (+-5 deg, +-5% shift) image augmentation: it moves the box in
        # the image by ~2-3 cm / 5 deg, the precision the primitives need. Camera pose randomization in
        # the sim data already covers the real camera mount, consistently with the robot.
        sys.argv.remove("--no_affine")
        from lerobot.transforms import transforms as _T

        _orig_init = _T.BatchedImageTransforms.__init__

        def _init(self, cfg, *a, **kw):
            cfg = deepcopy(cfg)
            if "affine" in cfg.tfs:
                cfg.tfs["affine"].weight = 0.0
            _orig_init(self, cfg, *a, **kw)

        _T.BatchedImageTransforms.__init__ = _init
        print("image augmentation: RandomAffine disabled", flush=True)
    import os

    if int(os.environ.get("DROP_LAST", "0")):
        # Never start a training sample in the last N frames of an episode (the action targets still run to the
        # end). For the pinch data: the last frames show the arms at the ready pose with the box turned out, which
        # is also the first frame of the next face; as observations they teach "stay" where "go" is wanted.
        from lerobot.policies.xvla.configuration_xvla import XVLAConfig

        XVLAConfig.drop_n_last_frames = int(os.environ["DROP_LAST"])
        print(f"sampler: no sample starts in the last {XVLAConfig.drop_n_last_frames} frames of an episode", flush=True)
    if int(os.environ.get("PAD_MASK", "0")):
        # X-VLA's loss ignores action_is_pad: near the end of an episode the 30-step target chunk is filled with
        # copies of the last action (11% of all target slots on the trimmed pinch data). Mean over valid slots only.
        import torch
        from lerobot.policies.xvla import action_hub
        from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

        _fwd = XVLAPolicy.forward

        def forward(self, batch):
            self.model.action_space._valid = None if batch.get("action_is_pad") is None else ~batch["action_is_pad"].bool()
            if not getattr(XVLAPolicy, "_pad_said", False):
                XVLAPolicy._pad_said = True
                v = self.model.action_space._valid
                print("loss mask: " + ("NO action_is_pad in the batch, mask not applied" if v is None else f"{float((~v).float().mean()):.3f} of the target slots in the first batch are padding"), flush=True)
            try:
                return _fwd(self, batch)
            finally:
                self.model.action_space._valid = None

        def patch_space(cls):
            _cl = cls.compute_loss

            def compute_loss(self, pred, target):
                valid = getattr(self, "_valid", None)
                if valid is None:
                    return _cl(self, pred, target)
                pred, target = self._pad_to_model_dim(pred), self._pad_to_model_dim(target)
                assert pred.shape == target.shape and valid.shape == pred.shape[:2], (pred.shape, target.shape, valid.shape)
                err = ((pred[:, :, : self.real_dim] - target[:, :, : self.real_dim]) ** 2).float().mean(-1)
                v = valid.to(err.dtype)
                return {"joints_loss": (err * v).sum() / v.sum().clamp(min=1.0) * self.JOINTS_SCALE}

            cls.compute_loss = compute_loss

        spaces = [c for c in vars(action_hub).values() if isinstance(c, type) and hasattr(c, "real_dim") is False
                  and "real_dim" in getattr(c.__init__, "__code__", type("x", (), {"co_varnames": ()})).co_varnames]
        assert len(spaces) == 1, [c.__name__ for c in spaces]
        patch_space(spaces[0])
        XVLAPolicy.forward = forward
        print(f"loss: padded target slots masked out ({spaces[0].__name__})", flush=True)
    from lerobot.scripts.lerobot_train import main

    sys.argv[0] = "lerobot-train"
    sys.exit(main())
