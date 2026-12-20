"""Per-batch visual randomisation through USD attributes (lights, table and box colours)."""
from __future__ import annotations

import colorsys
import math
import random

import omni.usd
from pxr import Gf, UsdGeom, UsdLux, UsdShade

from g1_box_flip.sim_config import CFG

V = CFG.visual


def _shader_inputs(stage, num_envs: int, rel_path: str):
    """diffuseColor inputs of the PreviewSurface shaders under /World/envs/env_k/<rel_path>."""
    out = []
    for k in range(num_envs):
        root = stage.GetPrimAtPath(f"/World/envs/env_{k}/{rel_path}")
        found = None
        if root.IsValid():
            for prim in _descendants(root):
                if prim.IsA(UsdShade.Shader):
                    inp = UsdShade.Shader(prim).GetInput("diffuseColor")
                    if inp:
                        found = inp
                        break
        out.append(found)
    return out


def _first_shader(root):
    if not root.IsValid():
        return None
    for prim in _descendants(root):
        if prim.IsA(UsdShade.Shader):
            inp = UsdShade.Shader(prim).GetInput("diffuseColor")
            if inp:
                return inp
    return None


def _descendants(prim):
    stack = [prim]
    while stack:
        p = stack.pop()
        yield p
        stack.extend(p.GetChildren())


def _set_pose(prim, x: float, y: float, z: float, yaw: float):
    import math

    xf = UsdGeom.Xformable(prim)
    ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
    ops["xformOp:translate"].Set(Gf.Vec3d(x, y, z))
    orient = ops["xformOp:orient"]
    q = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    orient.Set(Gf.Quatd(*q) if orient.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Quatf(*q))


class VisualRandomizer:
    def __init__(self, num_envs: int, num_box_variants: int, seed: int = 0, clutter: int = 0,
                 table_top_z: float = 0.74):
        self.stage = omni.usd.get_context().get_stage()
        self.rng = random.Random(seed)
        self.n, self.table_top_z = num_envs, table_top_z
        self.clutter = [[self.stage.GetPrimAtPath(f"/World/envs/env_{k}/Clutter{j}") for j in range(clutter)]
                        for k in range(num_envs)]
        self.clutter_col = [[_shader_inputs(self.stage, 1, f"Clutter{j}/geometry")[0] if k == 0 else
                             _first_shader(self.stage.GetPrimAtPath(f"/World/envs/env_{k}/Clutter{j}/geometry"))
                             for j in range(clutter)] for k in range(num_envs)]
        bd = self.stage.GetPrimAtPath("/World/backdrop")
        self.backdrop = bd if bd.IsValid() else None
        self.backdrop_col = _first_shader(self.stage.GetPrimAtPath("/World/backdrop/geometry")) if self.backdrop else None
        self.table = _shader_inputs(self.stage, num_envs, "TableVis/geometry")
        self.table_vis = [self.stage.GetPrimAtPath(f"/World/envs/env_{k}/TableVis") for k in range(num_envs)]
        self.table_pose0 = None
        self.boxes = [_shader_inputs(self.stage, num_envs, f"Box{i}/geometry") for i in range(num_box_variants)]
        self.dome = UsdLux.DomeLight(self.stage.GetPrimAtPath("/World/dome"))
        self.sun = UsdLux.DistantLight(self.stage.GetPrimAtPath("/World/sun"))

    def _rgb(self, h, s, v):
        return Gf.Vec3f(*colorsys.hsv_to_rgb(h % 1.0, min(max(s, 0), 1), min(max(v, 0), 1)))

    def apply(self) -> dict:
        r = self.rng
        dome_i, sun_i = r.uniform(*V.dome_intensity), r.uniform(*V.sun_intensity)
        tint = self._rgb(r.uniform(0.05, 0.15), r.uniform(0.0, 0.25), 1.0)  # warm..neutral white
        self.dome.GetIntensityAttr().Set(dome_i)
        self.dome.GetColorAttr().Set(tint)
        self.sun.GetIntensityAttr().Set(sun_i)
        for inp in self.table:
            if not inp:
                continue
            hexc = getattr(V, "table_color", None)
            if hexc and r.random() < getattr(V, "table_color_probability", 1.0):
                # the venue's table as measured (sRGB hex -> linear), brightness varied a little for the lighting
                srgb = [int(hexc.lstrip("#")[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
                k = r.uniform(*getattr(V, "table_color_gain", (0.85, 1.15)))
                lin = [min(1.0, k * (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)) for c in srgb]
                inp.Set(Gf.Vec3f(*lin))
            elif r.random() < getattr(V, "white_table_probability", 0.0):  # a white cloth
                inp.Set(self._rgb(r.uniform(0.0, 1.0), r.uniform(0.0, 0.06), r.uniform(0.82, 0.97)))
            else:  # anything from light wood to dark grey / white laminate
                inp.Set(self._rgb(r.uniform(0.0, 1.0), r.uniform(0.0, 0.4), r.uniform(0.25, 0.95)))
        # the table as the camera sees it: turned and shifted to the side (the collider stays square)
        yaw_max, shift = math.radians(float(getattr(V, "table_yaw_deg", 0.0))), float(getattr(V, "table_shift_y", 0.0))
        if self.table_pose0 is None:
            t = UsdGeom.Xformable(self.table_vis[0]).GetOrderedXformOps()
            self.table_pose0 = tuple({op.GetOpName(): op for op in t}["xformOp:translate"].Get())
        for prim in self.table_vis:
            if prim.IsValid():
                _set_pose(prim, self.table_pose0[0], self.table_pose0[1] + r.uniform(-shift, shift), self.table_pose0[2], r.uniform(-yaw_max, yaw_max))
        for variant in self.boxes:
            for inp in variant:
                if inp:  # the venue's box colour (from the head-camera photo), occasionally white boxes
                    hexb = getattr(V, "box_color", None)
                    if hexb and r.random() >= V.white_box_probability:
                        srgb = [int(hexb.lstrip("#")[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
                        k = r.uniform(*getattr(V, "box_color_gain", (0.85, 1.0)))
                        tone = [r.uniform(0.97, 1.03) for _ in range(3)]  # a little warmer / cooler
                        inp.Set(Gf.Vec3f(*[min(1.0, k * t * (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)) for c, t in zip(srgb, tone)]))
                    elif r.random() < V.white_box_probability:
                        inp.Set(self._rgb(0.1, 0.05, r.uniform(0.8, 0.95)))
                    else:
                        inp.Set(self._rgb(r.uniform(0.06, 0.10), r.uniform(0.35, 0.6), r.uniform(0.45, 0.75)))
        for k, sheets in enumerate(self.clutter):
            for j, prim in enumerate(sheets):
                if not prim.IsValid():
                    continue
                if r.random() < V.clutter_hidden_probability:  # hidden
                    _set_pose(prim, 0.3, 0.0, -0.05, 0.0)
                    continue
                # beside the box's working area (|y| >= 0.2) or beyond it (x >= 0.6), on the table top
                if r.random() < 0.8:
                    x, y = r.uniform(0.12, 0.64), r.choice([-1, 1]) * r.uniform(0.2, 0.46)
                else:
                    x, y = r.uniform(0.6, 0.66), r.uniform(-0.4, 0.4)
                _set_pose(prim, x, y, self.table_top_z + 0.00075 + 0.0001 * j, r.uniform(-0.6, 0.6))
                col = self.clutter_col[k][j]
                if col:
                    col.Set(self._rgb(r.random(), r.uniform(0.0, 0.5) if r.random() < 0.4 else 0.0,
                                      r.uniform(0.75, 0.97)))
        if self.backdrop is not None:  # the floor: mostly the venue's grey carpet, else any colour or the grid
            show = r.random() < V.backdrop_probability
            _set_pose(self.backdrop, 0.0, 0.0, 0.0006 if show else -0.01, 0.0)
            if self.backdrop_col:
                if r.random() < float(getattr(V, "floor_grey_probability", 0.0)):
                    self.backdrop_col.Set(self._rgb(r.random(), r.uniform(0.0, 0.06), r.uniform(*getattr(V, "floor_grey_value", (0.12, 0.35)))))
                else:
                    self.backdrop_col.Set(self._rgb(r.random(), r.uniform(0.0, 0.5), r.uniform(0.2, 0.85)))
        return {"dome": dome_i, "sun": sun_i}
