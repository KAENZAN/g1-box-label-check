"""Challenge-3 scene: fixed-base G1 (one Dex1-1 gripper), table, labelled 12.5 cm boxes, shipping tags, head camera.

Frames: each env's robot sits at its env origin facing +x with the pelvis at PELVIS_Z.
Several box variants of different sizes exist per env; one is placed on the table each episode
and the rest are parked on the floor behind the robot, out of the camera's view.
"""
from __future__ import annotations

import os
import tempfile

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from .assets import robot_cfg

from g1_box_flip.sim_config import CFG  # noqa: E402  (configs/sim.yaml)

PELVIS_Z = CFG.robot.pelvis_height
TABLE_TOP_Z = CFG.table.top_height
TABLE_SIZE = tuple(CFG.table.size)
TABLE_FRONT_X = CFG.table.front_x  # table edge nearest to the robot

# (lx, ly, lz) in metres, one per box variant.
BOX_SIZES = [tuple(s) for s in CFG.boxes.sizes]
BOX_MASS = CFG.boxes.mass
BOX_FRICTION = tuple(CFG.boxes.friction)  # static, dynamic
PARK_X = -1.5  # behind the robot

# Intel RealSense D435(i) RGB stream at 640x480 (4:3 crop of the 16:9 sensor): fx = fy ~ 615 px.
_c = CFG.camera
HEAD_CAM_K = [_c.fx, 0.0, _c.cx, 0.0, _c.fy, _c.cy, 0.0, 0.0, 1.0]
HEAD_CAM_W, HEAD_CAM_H = _c.width, _c.height
_ROS_CAM_IN_XFWD_LINK = (-0.5, 0.5, -0.5, 0.5)  # xyzw, optical frame in an x-forward link


def _box_cfg(i: int) -> RigidObjectCfg:
    lx, ly, lz = BOX_SIZES[i]
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Box{i}",
        spawn=sim_utils.CuboidCfg(
            size=(lx, ly, lz),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16, solver_velocity_iteration_count=4, max_depenetration_velocity=0.5
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=BOX_MASS),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=BOX_FRICTION[0], dynamic_friction=BOX_FRICTION[1]),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.716, 0.558, 0.381), roughness=0.8),  # #DCC5A6, the venue's box
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(PARK_X, -0.6 + 0.25 * i, lz / 2)),
    )


CLUTTER_PARK_Z = -0.05  # hidden sheets sit just below the floor


def _clutter_cfgs(n: int, rng) -> dict:
    """Flat sheets (shipping tags, paper) lying on the table beside the box; visual only, no collision.
    Placed and coloured per batch by randomize.VisualRandomizer."""
    out = {}
    for j in range(n):
        a, b = rng.uniform(0.07, 0.15), rng.uniform(0.05, 0.11)
        out[f"clutter{j}"] = AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Clutter{j}",
            spawn=sim_utils.CuboidCfg(size=(a, b, 0.0015),
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.92, 0.9))),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.3, 0.0, CLUTTER_PARK_Z)),
        )
        out[f"clutter{j}_ink"] = AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Clutter{j}/ink",
            spawn=sim_utils.CuboidCfg(size=(0.6 * a, 0.25 * b, 0.0005),
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.1, 0.1))),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(rng.uniform(-0.1, 0.1) * a, rng.uniform(-0.25, 0.25) * b, 0.001)),
        )
    return out


_HEAD_CAM = CameraCfg(
    prim_path="{ENV_REGEX_NS}/Robot/d435_link/head_cam",
    update_period=0,
    width=HEAD_CAM_W,
    height=HEAD_CAM_H,
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(HEAD_CAM_K, HEAD_CAM_W, HEAD_CAM_H, clipping_range=(0.05, 20.0)),
    offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=_ROS_CAM_IN_XFWD_LINK, convention="ros"),
)


OVERVIEW_W, OVERVIEW_H = 1280, 720
_OVERVIEW_CAM = CameraCfg(  # third-person camera for demo videos only; posed with set_world_poses_from_view
    prim_path="{ENV_REGEX_NS}/OverviewCam",
    update_period=0,
    width=OVERVIEW_W,
    height=OVERVIEW_H,
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 20.0)),
)


HIRES_SCALE = CFG.camera.hires_scale  # 1440x1080: the 4:3 centre crop of the D435 1080p colour stream (robot/camera.py)


def _build_scene_cfg(overview: bool = False, depth: bool = False, label_seed: int | None = None, clutter: int = 0,
                     text_labels: dict | None = None, hires_head: bool = False):
    """Boxes always carry spec labels (sim/text_labels.py): `text_labels` = a label set from
    make_label_set, else one is drawn for `label_seed` (None: seed 0). clutter: number of flat sheets on
    the table plus a floor backdrop, both randomized per batch. hires_head: render the head camera at
    1440x1080 (same field of view) like the robot's OCR stream."""
    import random

    rng = random.Random(label_seed)
    fields = {
        "ground": AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg()),
        "dome": AssetBaseCfg(prim_path="/World/dome", spawn=sim_utils.DomeLightCfg(intensity=600.0, color=(1.0, 1.0, 1.0))),
        "sun": AssetBaseCfg(
            prim_path="/World/sun",
            spawn=sim_utils.DistantLightCfg(intensity=500.0, angle=5.0),
            init_state=AssetBaseCfg.InitialStateCfg(rot=(0.2, 0.3, 0.0, 0.93)),
        ),
        "table": AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.CuboidCfg(
                size=TABLE_SIZE,
                visible=False,  # the collider; what the camera sees is table_vis (turned / shifted per batch)
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.35),  # default colour: the venue table, sRGB #A0A4A4 in linear RGB (randomization.visual.table_color)
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.351, 0.371, 0.371), roughness=0.6),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(TABLE_FRONT_X + TABLE_SIZE[0] / 2, 0.0, TABLE_TOP_Z - TABLE_SIZE[2] / 2)
            ),
        ),
        # the table the camera sees: same size and height as the collider, but the venue table is not square
        # to the robot (photo 12/19: turned about 10 deg, centre about 15 cm to the side), so it is turned and
        # shifted per batch (randomization.visual.table_yaw_deg / table_shift_y). Colour: randomize.py.
        "table_vis": AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/TableVis",
            spawn=sim_utils.CuboidCfg(
                size=TABLE_SIZE,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.351, 0.371, 0.371), roughness=0.6),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(TABLE_FRONT_X + TABLE_SIZE[0] / 2, 0.0, TABLE_TOP_Z - TABLE_SIZE[2] / 2)
            ),
        ),
        # the floor the camera sees past the table (the venue: grey carpet); colour per batch
        "backdrop": AssetBaseCfg(
            prim_path="/World/backdrop",
            spawn=sim_utils.CuboidCfg(size=(200.0, 200.0, 0.001),
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.2), roughness=0.9)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0006)),
        ),
        "robot": robot_cfg(pelvis_height=PELVIS_Z),
    }
    from g1_box_flip.sim.text_labels import label_quad_cfgs, make_label_set, make_tags, tag_cfgs

    for i in range(len(BOX_SIZES)):
        fields[f"box{i}"] = _box_cfg(i)
    tex_dir = os.path.join(tempfile.gettempdir(), f"g1_labels_{os.getpid()}")
    if text_labels is None:
        text_labels = make_label_set(os.path.join(tex_dir, "labels"), BOX_SIZES, seed=label_seed or 0,
                                     mismatch_frac=CFG.labels.mismatch_fraction)
    fields.update(label_quad_cfgs(text_labels))
    if CFG.labels.tags:
        tx, ty = CFG.labels.tags_xy
        fields.update(tag_cfgs(make_tags(os.path.join(tex_dir, "tags"), seed=label_seed or 0), TABLE_TOP_Z, tx, ty))
    if clutter:
        fields.update(_clutter_cfgs(clutter, rng))
    # depth (metres along the optical axis) for the box-pose estimator; not used by the policy
    head = _HEAD_CAM.replace(data_types=["rgb", "distance_to_image_plane"]) if depth else _HEAD_CAM
    if hires_head:
        w, h = int(HEAD_CAM_W * HIRES_SCALE), int(HEAD_CAM_H * HIRES_SCALE)
        K = [k * HIRES_SCALE if j < 6 else k for j, k in enumerate(HEAD_CAM_K)]
        head = head.replace(width=w, height=h, spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            K, w, h, clipping_range=(0.05, 20.0)))
    fields["head_cam"] = head
    if overview:
        fields["overview_cam"] = _OVERVIEW_CAM
    ns = {"__annotations__": {k: type(v) for k, v in fields.items()}, **fields}
    return configclass(type("BoxSceneCfg", (InteractiveSceneCfg,), ns))


BoxSceneCfg = _build_scene_cfg()
BoxSceneOverviewCfg = _build_scene_cfg(overview=True)
BoxSceneDepthCfg = _build_scene_cfg(depth=True)
BoxSceneOverviewDepthCfg = _build_scene_cfg(overview=True, depth=True)
NUM_BOX_VARIANTS = len(BOX_SIZES)
