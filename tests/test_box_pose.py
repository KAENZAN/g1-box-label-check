"""Box pose estimation on synthetic depth images rendered from the nominal head camera."""
import math

import numpy as np
import pytest

from g1_box_flip.perception.box_pose import estimate_box

K = np.array([[615.0, 0, 320.0], [0, 615.0, 240.0], [0, 0, 1]])
W, H = 640, 480
TABLE_Z = -0.02


def head_cam_T(pitch_deg=47.6, pos=(0.054, 0.018, 0.474)):
    s, c = math.sin(math.radians(pitch_deg)), math.cos(math.radians(pitch_deg))
    z = np.array([c, 0.0, -s])  # optical axis
    x = np.array([0.0, -1.0, 0.0])  # image right
    y = np.cross(z, x)  # image down
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = pos
    return T


def render_depth(T, center, yaw, size, table_z=TABLE_Z):
    v, u = np.mgrid[0:H, 0:W]
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    d = d_cam @ T[:3, :3].T  # base-frame direction with unit optical depth
    o = T[:3, 3]
    depth = np.full((H, W), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_tab = (table_z - o[2]) / d[..., 2]
    hit = (t_tab > 0) & np.isfinite(t_tab)
    px = o[0] + t_tab * d[..., 0]
    hit &= (px > 0.08) & (px < 0.68)
    depth[hit] = t_tab[hit]
    cy, sy = math.cos(yaw), math.sin(yaw)
    R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ob = R.T @ (o - center)
    db = d @ R
    half = np.asarray(size) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - ob) / db
        t2 = (half - ob) / db
    tmin = np.nanmax(np.minimum(t1, t2), -1)
    tmax = np.nanmin(np.maximum(t1, t2), -1)
    box_hit = (tmax >= tmin) & (tmin > 0)
    depth = np.where(box_hit & (tmin < depth), tmin, depth)
    depth[~np.isfinite(depth)] = 0.0
    return depth


@pytest.mark.parametrize("cx,cy,yaw_deg,size", [
    (0.25, 0.00, 0.0, (0.20, 0.16, 0.10)),
    (0.26, 0.04, 20.0, (0.18, 0.22, 0.14)),
    (0.42, -0.03, -8.0, (0.15, 0.15, 0.15)),
    (0.24, -0.05, 38.0, (0.14, 0.24, 0.10)),
])
def test_estimate_box(cx, cy, yaw_deg, size):
    T = head_cam_T()
    center = np.array([cx, cy, TABLE_Z + size[2] / 2])
    depth = render_depth(T, center, math.radians(yaw_deg), size)
    est = estimate_box(depth, K, T, known_footprint=size[:2])
    assert est.ok, est.reason
    assert abs(est.table_z - TABLE_Z) < 0.005
    assert np.linalg.norm(est.center[:2] - center[:2]) < 0.012
    assert abs(est.size[2] - size[2]) < 0.01
    yaw_true = (math.radians(yaw_deg) + math.pi / 4) % (math.pi / 2) - math.pi / 4
    err = (est.yaw - yaw_true + math.pi / 4) % (math.pi / 2) - math.pi / 4
    assert abs(math.degrees(err)) < 3.0
    # footprint, allowing the 90-degree ambiguity of a square-ish box
    fp_true = sorted(size[:2]) if abs(abs(yaw_deg) - 45) < 5 else None
    if fp_true is None:
        lx, ly = (size[0], size[1]) if abs(yaw_deg) < 45 else (size[1], size[0])
        assert abs(est.size[0] - lx) < 0.015 and abs(est.size[1] - ly) < 0.015


def test_truncated_without_known_size_reports_it():
    T = head_cam_T()
    size = (0.24, 0.16, 0.10)
    center = np.array([0.24, 0.0, TABLE_Z + size[2] / 2])
    est = estimate_box(render_depth(T, center, 0.0, size), K, T)
    assert est.ok and "truncated" in est.reason
    assert abs(est.size[1] - size[1]) < 0.015 and abs(math.degrees(est.yaw)) < 3.0


def test_refine_extrinsics_from_table():
    from g1_box_flip.perception.box_pose import refine_extrinsics_from_table

    T_true = head_cam_T(pitch_deg=50.0, pos=(0.054, 0.018, 0.485))  # real mount differs from nominal
    size = (0.10, 0.10, 0.05)
    depth = render_depth(T_true, np.array([0.45, 0.2, TABLE_Z + 0.025]), 0.0, size)
    T_nom = head_cam_T()
    T_fit, info = refine_extrinsics_from_table(depth, K, T_nom, TABLE_Z)
    est_nom = estimate_box(render_depth(T_true, np.array([0.30, 0.0, TABLE_Z + 0.05]), 0.0, (0.2, 0.16, 0.1)), K, T_nom)
    est_fit = estimate_box(render_depth(T_true, np.array([0.30, 0.0, TABLE_Z + 0.05]), 0.0, (0.2, 0.16, 0.1)), K, T_fit)
    assert abs(info["tilt_correction_deg"] - 2.4) < 0.5
    assert abs(est_fit.table_z - TABLE_Z) < 0.003
    assert abs(est_fit.size[2] - 0.10) < 0.006
    assert abs(est_fit.center[0] - 0.30) < abs(est_nom.center[0] - 0.30)


@pytest.mark.parametrize("cx,cy,yaw_deg", [(0.195, 0.0, 45.0), (0.19, 0.01, -40.0), (0.20, -0.02, 38.0), (0.185, 0.02, 5.0),
                                           (0.20, 0.0, -44.0), (0.18, -0.03, 20.0)])
def test_cube_close_to_the_robot_on_a_diagonal(cx, cy, yaw_deg):
    """The 12.5 cm cube in the rotation zone at the 70 cm desk: the near corner is cut off by the image."""
    T = head_cam_T()
    size, tz = (0.125, 0.125, 0.125), -0.06
    center = np.array([cx, cy, tz + size[2] / 2])
    est = estimate_box(render_depth(T, center, math.radians(yaw_deg), size, table_z=tz), K, T, known_footprint=size[:2])
    assert est.ok and "truncated" in est.reason
    assert np.linalg.norm(est.center[:2] - center[:2]) < 0.012
    yaw_true = (math.radians(yaw_deg) + math.pi / 4) % (math.pi / 2) - math.pi / 4
    err = (est.yaw - yaw_true + math.pi / 4) % (math.pi / 2) - math.pi / 4
    assert abs(math.degrees(err)) < 3.0


@pytest.mark.parametrize("yaw_deg", [0.0, -8.0, 8.0])
def test_a_cup_that_touches_the_box_in_the_picture_is_not_part_of_it(yaw_deg):
    """A paper cup with tags as high as the box top stands 5 cm behind the box; in the head camera's picture the two
    overlap (sim 12/19: box 50 mm and 17 deg off)."""
    T = head_cam_T()
    size, tz = (0.125, 0.125, 0.125), -0.048
    box = render_depth(T, np.array([0.33, 0.0, tz + 0.0625]), math.radians(yaw_deg), size, table_z=tz)
    cup = render_depth(T, np.array([0.48, -0.095, tz + 0.06]), 0.0, (0.065, 0.065, 0.12), table_z=tz)
    est = estimate_box(np.minimum(box, cup), K, T, known_footprint=size[:2])
    assert est.ok
    assert np.linalg.norm(est.center[:2] - [0.33, 0.0]) < 0.006
    assert abs(math.degrees(est.yaw) - yaw_deg) < 2.0
