"""The simulation configuration: configs/sim.yaml, or the file named by $G1_SIM_CONFIG.

Pure Python (no Isaac imports), so it can be read before the Isaac Sim app starts.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "sim.yaml"


def _ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in obj.items()})
    return obj


def _apply_overrides(raw: dict, spec: str) -> None:
    """spec: "robot.hand_side=left,boxes.mass=0.5" (values parsed as YAML)."""
    for item in filter(None, (x.strip() for x in spec.split(","))):
        key, _, val = item.partition("=")
        node = raw
        *parents, leaf = key.strip().split(".")
        for k in parents:
            node = node[k]
        if leaf not in node:
            raise KeyError(f"G1_SIM_SET: unknown key {key!r}")
        node[leaf] = yaml.safe_load(val)


def load(path: str | os.PathLike | None = None, overrides: str | None = None) -> SimpleNamespace:
    """overrides (or $G1_SIM_SET): comma-separated dotted keys, e.g. "robot.hand_side=left"."""
    path = Path(path or os.environ.get("G1_SIM_CONFIG") or DEFAULT_PATH)
    with open(path) as f:
        raw = yaml.safe_load(f)
    _apply_overrides(raw, overrides if overrides is not None else os.environ.get("G1_SIM_SET", ""))
    cfg = _ns(raw)
    cfg.path = str(path)
    cfg.raw = raw
    if cfg.robot.hand not in ("dex3", "dex1", "rubber"):
        raise ValueError(f"{path}: robot.hand must be dex3, dex1 or rubber, not {cfg.robot.hand!r}")
    if getattr(cfg.robot, "other_hand", "bare") not in ("bare", "rubber"):
        raise ValueError(f"{path}: robot.other_hand must be bare or rubber, not {cfg.robot.other_hand!r}")
    if cfg.robot.hand_side not in ("left", "right"):
        raise ValueError(f"{path}: robot.hand_side must be left or right")
    for s in cfg.boxes.sizes:
        if len(s) != 3 or min(s) <= 0:
            raise ValueError(f"{path}: each box size is [x, y, z] > 0, got {s}")
    return cfg


CFG = load()
