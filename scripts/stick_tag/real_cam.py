"""Make the simulated head camera and table look like the real ones (for scripts/stick_tag/*).

The real camera's pose in the pelvis frame and its lens come from the calibration file written on the robot
(G1_CALIB, default ~/robot/calib.json: K for the 640x480 crop, T_base_cam). On the venue robot (12/19) the camera sits
5 cm higher than the model, looks 0.4 deg steeper, 2.8 deg to the right and is rolled 2.5 deg, which is why the table
does not look level in its picture.
"""
import json
import os

import numpy as np

FULL = (1920, 1080)          # the colour stream; the calibrated K is for its 4:3 centre crop scaled to 640x480
CROP_SCALE = 2.25


def load(path=None):
    path = path or os.environ.get("G1_CALIB") or os.path.expanduser("~/robot/calib.json")
    c = json.load(open(path))
    return np.array(c["K"], float), np.array(c["T_base_cam"], float), float(c["table_z"])


def full_K(K, width):
    """K of the whole 16:9 frame rendered `width` wide."""
    Kf = K.copy()
    Kf[:2] *= CROP_SCALE
    Kf[0, 2] += (FULL[0] - 640 * CROP_SCALE) / 2
    Kf[:2] *= width / FULL[0]
    return Kf


def patch_scene(S, sim_utils, K, width=1280):
    """Before the scene is built: the head camera renders the whole frame with the real lens."""
    h = width * FULL[1] // FULL[0]
    Kf = full_K(K, width)
    S._HEAD_CAM = S._HEAD_CAM.replace(width=width, height=h, spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
        [float(v) for v in Kf.reshape(-1)], width, h, clipping_range=(0.05, 20.0)))
    return width, h


def place_camera(R, T_base_cam):
    """After reset: put the camera where the calibration says it is, in the pelvis frame."""
    import torch
    from scipy.spatial.transform import Rotation as Rot

    lp = (R.robot.data.body_pos_w.torch[:, R.d435_id] - R.origins - R.root_off)[0].cpu().numpy().astype(float)
    lq = R.robot.data.body_quat_w.torch[0, R.d435_id].cpu().numpy().astype(float)   # xyzw
    Rl = Rot.from_quat(lq).as_matrix()
    pos = Rl.T @ (T_base_cam[:3, 3] - lp)
    q = Rot.from_matrix(Rl.T @ T_base_cam[:3, :3]).as_quat()
    R._set_cam_local(torch.tensor(pos[None], device=R.dev, dtype=torch.float32), torch.tensor(q[None], device=R.dev, dtype=torch.float32))
    err = np.abs(R.cam_T_base()[0].cpu().numpy() - T_base_cam).max()
    return float(err)


def dress_table(stage, colour=(0.09, 0.095, 0.10), yaw_deg=0.0, env=0):
    """The venue table: dark grey. yaw: the table as the robot sees it is not square to it."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    prim = stage.GetPrimAtPath(f"/World/envs/env_{env}/TableVis")
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdShade.Shader):
            UsdShade.Shader(p).CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    if yaw_deg:
        import math

        from g1_box_flip.sim.randomize import _set_pose

        t = {o.GetOpName(): o for o in UsdGeom.Xformable(prim).GetOrderedXformOps()}["xformOp:translate"].Get()
        _set_pose(prim, t[0], t[1], t[2], math.radians(yaw_deg))
