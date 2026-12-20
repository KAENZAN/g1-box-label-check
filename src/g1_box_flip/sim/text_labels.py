"""Product labels and shipping tags of challenge 3 for the sim, as textures (PNG) + ground truth (JSON).

Official spec (condition sheet, 12/18): labels are printed on label paper, about 6 cm high x 9 cm wide,
with 品名 (name), 品番 (part number) and 数量 (quantity), text only (no QR code), characters 8 mm high or
more; each box carries 1-4 of them, one per face, on its four side faces only (never on the top or the
bottom). Some boxes have faces that disagree in 品番 or 数量: those are rejected. Shipping tags are
6 x 9 cm cards with 行き先 (destination) and 品番, 3 kinds x 6 cards; the top face has a 20 mm round
hook-and-loop dot in its centre where the tag goes. Products, quantities and destinations: configs/catalog.yaml.

make_label_set() draws the labels of a set of boxes (products from configs/catalog.yaml), make_tags()
the three tags, velcro_png() the dot. No Isaac needed: any simulator can use the PNGs and labels.json
(isaac_sim_vla_studio and Blender included). label_quad_cfgs() / tag_cfgs() spawn them in Isaac Lab.
"""
from __future__ import annotations

import json
import math
import os
import random
from dataclasses import MISSING

FACES = {"px": (0, 1), "nx": (0, -1), "py": (1, 1), "ny": (1, -1), "pz": (2, 1), "nz": (2, -1)}
SIDE_FACES = ("px", "nx", "py", "ny")
CATALOG = os.path.join(os.path.dirname(__file__), "..", "..", "..", "configs", "catalog.yaml")
FONTS = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"]
FONT_FALLBACK = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
PX_PER_M = 6000  # texture resolution: 6 px per mm
LABEL_W, LABEL_H = 0.09, 0.06   # official: about 9 cm wide, 6 cm high (labels and tags)
VELCRO_D = 0.02                 # hook-and-loop dot on the top face
MIN_TEXT_H = 0.008              # official: characters 8 mm high or more
# what a disagreeing label differs in (official: "品番 or 数量"): another product's whole label, only the
# 品番 (another product's or a near-miss one), only the 数量
MISMATCH_KINDS = ("product", "part_no", "quantity")
LAYOUTS = ("colon", "table", "plain", "bare")  # one per label set: all labels of a run are printed alike
# The real labels (photos, 12/19) start with a line naming the box and the face: 箱6・左側面
FACE_NAMES = {"nx": "正面", "px": "背面", "py": "左側面", "ny": "右側面"}


def catalog() -> dict:
    import yaml

    with open(CATALOG) as f:
        return yaml.safe_load(f)


def _font(rng: random.Random):
    c = [f for f in FONTS if os.path.exists(f)]
    return rng.choice(c) if c else FONT_FALLBACK


def _draw_card(path: str, rows: list[tuple[str, str]], w: float, h: float, layout: str, font: str,
               paper=(0.97, 0.97, 0.96), ink=(0.05, 0.05, 0.05), header: str | None = None) -> None:
    """A w x h metre card with one (field, value) row per line. layout: 'colon' = '品名：value',
    'table' = ruled table with the field names in a left column, 'plain' = 'field value' without colon,
    'bare' = the values only. header: a first line above the rows (箱6・左側面)."""
    from PIL import Image, ImageDraw, ImageFont

    W, H = int(w * PX_PER_M), int(h * PX_PER_M)
    im = Image.new("RGB", (W, H), tuple(int(255 * c) for c in paper))
    d = ImageDraw.Draw(im)
    col = tuple(int(255 * c) for c in ink)
    m = int(0.05 * H)
    # a CJK glyph fills about 0.92 of the font size: this size gives characters MIN_TEXT_H high
    min_px = int(round(MIN_TEXT_H * PX_PER_M / 0.92))

    def width(text, size):
        return d.textlength(text, font=ImageFont.truetype(font, size, index=0))

    def fit(text, max_w, size, floor=None):
        floor = min_px if floor is None else floor
        while size > floor and width(text, size) > max_w:
            size -= 2
        return ImageFont.truetype(font, max(size, floor), index=0)

    if layout == "table":
        key_w = int(max(width(k, min_px) for k, _ in rows) + 1.6 * m)
        lines = [(k, v) for k, v in rows]
    else:  # a row too long for one line at the smallest size continues on the next line (key / value)
        key_w, lines = 0, []
        for k, v in rows:
            text = f"{k}：{v}" if layout == "colon" else (v if layout == "bare" else f"{k} {v}")
            if width(text, min_px) <= W - 3.2 * m:
                lines.append((text, None))
            else:
                lines += [(f"{k}：" if layout == "colon" else k, None), (v, "cont")]
    top = m + (int(1.25 * min_px) if header else 0)
    row_h = (H - m - top) / len(lines)
    size = max(min_px, int(0.62 * row_h))
    if header:
        d.text((m * 1.6, 0.5 * (m + top)), header, fill=col, font=fit(header, W - 3.2 * m, min_px), anchor="lm")
    for i, (a, b) in enumerate(lines):
        y = top + i * row_h
        if layout == "table":
            d.text((m * 1.3, y + 0.5 * row_h), a, fill=col, font=fit(a, key_w - 1.4 * m, size), anchor="lm")
            d.text((key_w + m * 0.9, y + 0.5 * row_h), b, fill=col, font=fit(b, W - key_w - 2.0 * m, size, floor=int(0.8 * min_px)), anchor="lm")
            d.line([m, y, W - m, y], fill=col, width=max(2, H // 150))  # (a ruled cell cannot wrap: the
            # longest name may come out a little under MIN_TEXT_H in a wide font)
        else:
            x = m * (3.2 if b == "cont" else 1.6)
            d.text((x, y + 0.5 * row_h), a, fill=col, font=fit(a, W - 1.6 * m - x, size), anchor="lm")
    if layout == "table":
        d.line([m, H - m, W - m, H - m], fill=col, width=max(2, H // 150))
        d.line([key_w + m * 0.5, top, key_w + m * 0.5, H - m], fill=col, width=max(2, H // 150))
        d.line([m, top, m, H - m], fill=col, width=max(2, H // 150))
        d.line([W - m, top, W - m, H - m], fill=col, width=max(2, H // 150))
    else:
        d.rectangle([3, 3, W - 4, H - 4], outline=col, width=max(2, H // 120))
    im.save(path)


def _label(p: dict, qty: int | None = None) -> dict:
    """What a label of product p prints; quantity_text = the number with the product's counter (20袋)."""
    q = int(p.get("quantity", 1) if qty is None else qty)
    return {"name": p["names"][0], "part_no": str(p["part_no"]), "quantity": q, "quantity_text": f"{q}{p.get('unit', '')}"}


def make_label_set(out_dir: str, sizes, seed: int, mismatch_frac: float = 0.35) -> dict:
    """Labels for len(sizes) boxes. Each box: one of the catalog products, 1-4 labels on random side
    faces; with probability mismatch_frac (boxes with >= 2 labels) one label disagrees with the others
    (MISMATCH_KINDS). Writes <out_dir>/labels.json and one PNG per label; returns the JSON dict."""
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    cat = catalog()
    prods, decoys = cat["products"], cat.get("decoys") or []
    layout, font = rng.choice(LAYOUTS), _font(rng)
    boxes = []
    for i, size in enumerate(sizes):
        pc = rng.choice(prods)
        good = _label(pc)
        n_labels = rng.choice([1, 2, 2, 3, 3, 4, 4])
        on = rng.sample(SIDE_FACES, n_labels)
        bad_face = rng.choice(on) if n_labels >= 2 and rng.random() < mismatch_frac else None
        kind, bad = None, None
        if bad_face:
            kind = rng.choice(MISMATCH_KINDS)
            other = rng.choice([x for x in prods if x["part_no"] != pc["part_no"]])
            near = [x for x in decoys if x["names"][0] == good["name"] and x["part_no"] != good["part_no"]]
            bad = dict(good)
            if kind == "product":
                bad = _label(other)
            elif kind == "part_no":
                bad["part_no"] = str(rng.choice(near + [other])["part_no"])
            else:
                bad = _label(pc, rng.choice([q for q in (5, 10, 12, 20, 24, 30, 40, 50, 100) if q != good["quantity"]]))
        faces_out = {}
        for name in on:
            axis, _ = FACES[name]
            w = size[1] if axis == 0 else size[0]
            h = size[2]
            lab = bad if name == bad_face else good
            lw, lh = min(LABEL_W, 0.9 * w), min(LABEL_H, 0.9 * h)
            png = os.path.join(out_dir, f"box{i}_{name}.png")
            paper = (rng.uniform(0.93, 0.99),) * 3
            _draw_card(png, [("品名", lab["name"]), ("品番", lab["part_no"]), ("数量", lab["quantity_text"])], lw, lh,
                       layout, font, paper=paper, ink=(rng.uniform(0.0, 0.12),) * 3,
                       header=f"箱{i + 1}・{FACE_NAMES[name]}")
            du = rng.uniform(-1, 1) * max(0.0, w / 2 - lw / 2 - 0.004)
            dv = rng.uniform(-1, 1) * max(0.0, h / 2 - lh / 2 - 0.004)
            faces_out[name] = {**lab, "header": f"箱{i + 1}・{FACE_NAMES[name]}", "png": png, "w": lw, "h": lh, "du": du, "dv": dv}
        boxes.append({"box": i, "size": list(size), "product": good, "tag": pc["tag"], "labels": n_labels,
                      "mismatch_face": bad_face, "mismatch_kind": kind, "consistent": bad_face is None,
                      "faces": faces_out})
    vel = velcro_png(os.path.join(out_dir, "velcro.png"))
    data = {"seed": seed, "layout": layout, "velcro_png": vel, "boxes": boxes}
    with open(os.path.join(out_dir, "labels.json"), "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    return data


def make_tags(out_dir: str, seed: int = 0) -> list[dict]:
    """The three shipping tags (行き先 + 品番), one PNG each: [{id, part_no, destination, png, w, h}]."""
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    font = _font(rng)
    out = []
    for p in catalog()["products"]:
        t = p["tag"]
        png = os.path.join(out_dir, f"tag_{t['id']}.png")
        _draw_card(png, [("行き先", t["destination"]), ("品番", str(p["part_no"]))], LABEL_W, LABEL_H, "colon", font,
                   paper=(0.96, 0.93, 0.84))
        out.append({"id": t["id"], "part_no": str(p["part_no"]), "destination": t["destination"], "png": png,
                    "w": LABEL_W, "h": LABEL_H})
    return out


def velcro_png(path: str) -> str:
    """Texture of the 20 mm hook-and-loop dot of the top face. In the head-camera photo of 12/19 the dot is
    almost the colour of the box (dot 221/200/172, box top 220/197/166): a shade lighter and less yellow than
    the box material (visual.box_color). The dot is a round mesh (label_quad_cfgs), so there is no patch
    around it."""
    from PIL import Image

    from g1_box_flip.sim_config import CFG

    hexb = str(getattr(CFG.visual, "box_color", "#DCB893")).lstrip("#")
    r, g, b = (int(hexb[i:i + 2], 16) for i in (0, 2, 4))
    Image.new("RGB", (64, 64), (min(255, r + 2), min(255, g + 6), min(255, b + 12))).save(path)
    return path


def _face_frame(axis: int):
    return {0: (1, 2), 1: (0, 2), 2: (0, 1)}[axis]


def quad_corners(size, face: str, lw: float, lh: float, du: float, dv: float, lift: float = 0.0012):
    """Corners (bottom-left, bottom-right, top-right, top-left as seen from outside) in the box frame.
    Side faces: up = +z, right = up x n. Top face: up = +x (away from the robot), right = -y; the bottom
    face mirrors it."""
    import numpy as np

    axis, sign = FACES[face]
    n = np.zeros(3)
    n[axis] = sign
    up = np.array([0.0, 0.0, 1.0]) if axis != 2 else np.array([1.0, 0.0, 0.0])
    right = np.cross(up, n)
    c = n * (size[axis] / 2 + lift) + right * du + up * dv
    hw, hh = lw / 2, lh / 2
    return [c - right * hw - up * hh, c + right * hw - up * hh, c + right * hw + up * hh, c - right * hw + up * hh]


# ---- Isaac Lab spawner ---------------------------------------------------------------------------
def _spawner_classes():
    """Import Isaac Lab lazily (this module is also used without Isaac to make the label set)."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
    from isaaclab.sim.utils import clone, get_current_stage
    from isaaclab.utils import configclass

    @clone
    def spawn_textured_quad(prim_path, cfg, translation=None, orientation=None, **kwargs):
        stage = get_current_stage()
        xf = UsdGeom.Xform.Define(stage, prim_path)
        mesh = UsdGeom.Mesh.Define(stage, f"{prim_path}/quad")
        mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in cfg.corners])
        nc = len(cfg.corners)  # 4: a label; more: a polygon in one colour (the round hook-and-loop dot)
        mesh.CreateFaceVertexCountsAttr([nc])
        mesh.CreateFaceVertexIndicesAttr(list(range(nc)))
        mesh.CreateDoubleSidedAttr(False)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] if nc == 4 else [(0.5, 0.5)] * nc)
        mat = UsdShade.Material.Define(stage, f"{prim_path}/mat")
        sh = UsdShade.Shader.Define(stage, f"{prim_path}/mat/surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.75)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        reader = UsdShade.Shader.Define(stage, f"{prim_path}/mat/st_reader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, f"{prim_path}/mat/tex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(cfg.texture)
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        return xf.GetPrim()

    @configclass
    class TexturedQuadCfg(SpawnerCfg):
        func = spawn_textured_quad
        corners: list = MISSING   # 4 corners in the parent (box) frame
        texture: str = MISSING    # absolute path of the label image

    return TexturedQuadCfg


def label_quad_cfgs(data: dict) -> dict:
    """Scene fields: one textured quad per label, a child of the box prim (moves with it), plus the
    hook-and-loop dot in the centre of every top face."""
    from isaaclab.assets import AssetBaseCfg

    TexturedQuadCfg = _spawner_classes()
    out = {}
    for b in data["boxes"]:
        i = b["box"]
        for name, f in b["faces"].items():
            corners = [list(map(float, p)) for p in quad_corners(b["size"], name, f["w"], f["h"], f["du"], f["dv"])]
            out[f"box{i}_txt_{name}"] = AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Box{i}/txt_{name}",
                spawn=TexturedQuadCfg(corners=corners, texture=os.path.abspath(f["png"])),
            )
        if data.get("velcro_png"):
            sq = quad_corners(b["size"], "pz", VELCRO_D, VELCRO_D, 0.0, 0.0)  # the dot's bounding square: its plane and winding
            c, e1, e2 = (sq[0] + sq[2]) / 2, (sq[1] - sq[0]) / 2, (sq[3] - sq[0]) / 2
            corners = [list(map(float, c + math.cos(a) * e1 + math.sin(a) * e2)) for a in (2 * math.pi * k / 32 for k in range(32))]
            out[f"box{i}_velcro"] = AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Box{i}/velcro",
                spawn=TexturedQuadCfg(corners=corners, texture=os.path.abspath(data["velcro_png"])),
            )
    return out


def tag_cfgs(tags: list[dict], table_top_z: float, x: float, y0: float, dy: float = 0.11) -> dict:
    """Scene fields: the shipping tags lying face up on the table in a row along y, starting at (x, y0)."""
    from isaaclab.assets import AssetBaseCfg

    TexturedQuadCfg = _spawner_classes()
    out = {}
    for j, t in enumerate(tags):
        cx, cy, z = x, y0 - j * dy, table_top_z + 0.0015
        hw, hh = t["w"] / 2, t["h"] / 2  # text upright for the robot: image up = +x, image right = -y
        corners = [[cx - hh, cy + hw, z], [cx - hh, cy - hw, z], [cx + hh, cy - hw, z], [cx + hh, cy + hw, z]]
        out[f"tag{j}"] = AssetBaseCfg(prim_path=f"{{ENV_REGEX_NS}}/Tag{j}",
                                      spawn=TexturedQuadCfg(corners=corners, texture=os.path.abspath(t["png"])))
    return out
