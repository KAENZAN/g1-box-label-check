"""Box pose from the head depth camera: centre, yaw and size in the pelvis frame.

Used by the high-level loop (is the box square? where is it? did it move?) and by the rule-based
fallback, which runs the scripted primitives on this estimate instead of the sim's privileged pose.

The head camera looks down at the table, so the top face is always visible: the table plane is the
dominant height in the workspace, the box is the largest blob standing on it, and the top face's
minimum-area rectangle gives the centre, yaw (mod 90 deg) and footprint. Height = top - table.

Camera frame is the ROS optical frame (x right, y down, z forward); `T_base_cam` maps it into the
pelvis frame (x forward, y left, z up).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ROI = {"x": (0.10, 0.80), "y": (-0.40, 0.40)}  # workspace in the pelvis frame [m]
CELL = 0.005  # occupancy grid cell [m]


@dataclass
class BoxEstimate:
    ok: bool
    center: np.ndarray  # (3,) box centre in the pelvis frame
    yaw: float  # rad, in [-pi/4, pi/4): angle of the face nearest to "toward the robot"
    size: np.ndarray  # (3,) extent along the box axes at `yaw` (x', y') and height
    table_z: float
    n_points: int
    reason: str = ""  # failure reason, or a note ("truncated": near edge out of view)


def backproject(depth: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray, stride: int = 2) -> np.ndarray:
    """Depth image (H,W) in metres -> (M,3) points in the pelvis frame. Zero/NaN depth is dropped."""
    d = depth[::stride, ::stride].astype(np.float64)
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    u = u * stride
    v = v * stride
    ok = np.isfinite(d) & (d > 0.05) & (d < 3.0)
    z = d[ok]
    x = (u[ok] - K[0, 2]) / K[0, 0] * z
    y = (v[ok] - K[1, 2]) / K[1, 1] * z
    pc = np.stack([x, y, z, np.ones_like(z)], 0)
    return (T_base_cam @ pc)[:3].T


def estimate_table_z(pts: np.ndarray) -> float:
    """Table height = the most common height in the workspace (5 mm bins)."""
    m = _in_roi(pts)
    z = pts[m, 2]
    if len(z) < 100:
        return float("nan")
    hist, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.01, 0.005))
    i = int(np.argmax(hist))
    sel = z[(z >= edges[i] - 0.005) & (z < edges[i + 1] + 0.005)]
    return float(np.median(sel))


def _in_roi(pts):
    return (pts[:, 0] > ROI["x"][0]) & (pts[:, 0] < ROI["x"][1]) & (pts[:, 1] > ROI["y"][0]) & (pts[:, 1] < ROI["y"][1])


def _largest_in_plan(P: np.ndarray, blob: np.ndarray, cell: float = 2 * CELL) -> np.ndarray:
    """The part of `blob` (image mask) with the most pixels once things that only touch in the picture are taken
    apart: seen from above, a paper cup that overlaps the box's outline in the image stands centimetres behind it."""
    ij = np.floor(P[blob][:, :2] / cell).astype(int)
    ij -= ij.min(0)
    grid = np.zeros(ij.max(0) + 1, np.uint8)
    grid[ij[:, 0], ij[:, 1]] = 1
    n, lab = cv2.connectedComponents(grid, connectivity=8)
    if n <= 2:
        return blob
    of = lab[ij[:, 0], ij[:, 1]]
    out = np.zeros_like(blob)
    out[blob] = of == np.argmax(np.bincount(of))
    return out


def _fit_known_rect(bxy: np.ndarray, xy: np.ndarray, footprint) -> tuple | None:
    """Fit a rectangle of the known footprint to a top face whose near part is cut off by the image
    border. bxy: outline points not on the image border, xy: all top-face points (both (M,2), pelvis
    frame). Works at any yaw, e.g. a box resting on a diagonal close to the robot, where only the two
    far edges (and little of the others) are seen. Returns (yaw, centre xy, lx, ly) or None."""
    if len(xy) > 3000:
        xy = xy[:: len(xy) // 3000 + 1]
    k0, k1 = float(footprint[0]), float(footprint[1])
    sizes = [(k0, k1)] if abs(k0 - k1) < 0.004 else [(k0, k1), (k1, k0)]

    def cost_of(yaw, lx, ly):
        cs, sn = np.cos(yaw), np.sin(yaw)
        Rm = np.array([[cs, -sn], [sn, cs]])
        q, qa = bxy @ Rm, xy @ Rm  # into the box frame
        far = np.percentile(qa[:, 0], 99.5)
        best = (np.inf, None)
        for cy in (np.percentile(qa[:, 1], 99.5) - ly / 2, np.percentile(qa[:, 1], 0.5) + ly / 2):
            cx = far - lx / 2
            dx, dy = np.abs(q[:, 0] - cx) - lx / 2, np.abs(q[:, 1] - cy) - ly / 2
            # distance of the outline points to the rectangle's outline
            d_out = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.where((dx < 0) & (dy < 0), -np.maximum(dx, dy), 0.0)
            ax, ay = np.abs(qa[:, 0] - cx) - lx / 2, np.abs(qa[:, 1] - cy) - ly / 2
            outside = np.hypot(np.maximum(ax, 0), np.maximum(ay, 0))  # top-face points must lie inside
            c = float(np.mean(np.minimum(d_out, 0.02))) + 3.0 * float(np.mean(np.minimum(outside, 0.02)))
            if c < best[0]:
                best = (c, Rm @ np.array([cx, cy]))
        return best

    best = (np.inf, None)
    for lx, ly in sizes:
        for yaw in np.deg2rad(np.arange(-45.0, 45.0, 1.0)):
            c, cxy = cost_of(yaw, lx, ly)
            if c < best[0]:
                best = (c, (yaw, cxy, lx, ly))
    if best[1] is None:
        return None
    yaw0, _, lx, ly = best[1]
    for yaw in yaw0 + np.deg2rad(np.arange(-1.0, 1.01, 0.25)):
        c, cxy = cost_of(yaw, lx, ly)
        if c < best[0]:
            best = (c, (yaw, cxy, lx, ly))
    yaw, cxy, lx, ly = best[1]
    w = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    if abs(w - yaw) > 1e-6:  # refined past +-45 deg: the same box seen with its axes swapped
        lx, ly = ly, lx
    return w, cxy, lx, ly


def estimate_box(depth: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray, table_z: float | None = None,
                 min_height: float = 0.03, stride: int = 2, known_footprint: tuple[float, float] | None = None
                 ) -> BoxEstimate:
    """known_footprint: (lx, ly) of the box if known (organizers' spec or an earlier full view). Needed
    for an unbiased centre when the near part of the top face is cut off by the image's bottom edge
    (box close to the robot): then only the far and lateral edges are measured."""
    nan3 = np.full(3, np.nan)
    d = depth[::stride, ::stride].astype(np.float64)
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    valid = np.isfinite(d) & (d > 0.05) & (d < 3.0)
    dz = np.where(valid, d, 0.0)
    x = (u * stride - K[0, 2]) / K[0, 0] * dz
    y = (v * stride - K[1, 2]) / K[1, 1] * dz
    P = np.stack([x, y, dz, np.ones_like(dz)], -1) @ T_base_cam.T  # (h,w,4) pelvis frame
    P = P[..., :3]
    roi = valid & (P[..., 0] > ROI["x"][0]) & (P[..., 0] < ROI["x"][1]) & (P[..., 1] > ROI["y"][0]) & (P[..., 1] < ROI["y"][1])
    tz = estimate_table_z(P[roi]) if table_z is None else table_z
    if not np.isfinite(tz):
        return BoxEstimate(False, nan3, float("nan"), nan3, tz, 0, "no table")
    above = roi & (P[..., 2] > tz + min_height * 0.5) & (P[..., 2] < tz + 0.6)
    if above.sum() < 50:
        return BoxEstimate(False, nan3, float("nan"), nan3, tz, int(above.sum()), "nothing on the table")
    m = cv2.morphologyEx(above.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n_lab, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n_lab < 2:
        return BoxEstimate(False, nan3, float("nan"), nan3, tz, 0, "no blob")
    # the box: the biggest blob near the robot's centre line (hands at the ready pose sit at |y| ~ 0.24)
    areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
    cy_blob = np.array([np.median(P[lab == i, 1]) for i in range(1, n_lab)])
    best = 1 + int(np.argmax(np.where(np.abs(cy_blob) < 0.18, areas, areas * 1e-3)))
    blob = _largest_in_plan(P, lab == best)
    top_z = float(np.percentile(P[blob, 2], 95))
    top = blob & (P[..., 2] > top_z - 0.012)
    if top.sum() < 30:
        return BoxEstimate(False, nan3, float("nan"), nan3, tz, int(top.sum()), "top face too small")
    border = np.zeros_like(top)
    border[:2, :] = border[-2:, :] = True
    border[:, :2] = border[:, -2:] = True
    truncated = bool((top & border).any())
    height = top_z - tz
    xy = P[top][:, :2]
    if not truncated:
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(xy.astype(np.float32) * 1000.0)
        cx, cy, rw, rh = cx / 1000.0, cy / 1000.0, rw / 1000.0, rh / 1000.0
        a = np.deg2rad(ang)
        yaw = (a + np.pi / 4) % (np.pi / 2) - np.pi / 4
        along_w = abs(((a - yaw) + np.pi / 2) % np.pi - np.pi / 2) < 1e-3
        lx, ly = (rw, rh) if along_w else (rh, rw)
        return BoxEstimate(True, np.array([cx, cy, tz + height / 2]), float(yaw), np.array([lx, ly, height]), tz,
                           int(top.sum()))
    # Truncated: fit the far edge and the two lateral edges (a "U") to the top-face outline, ignoring
    # outline points on the image border.
    cnts, _ = cv2.findContours(top.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=len)[:, 0, :]  # (M,2) as (col,row)
    keep = (c[:, 0] > 2) & (c[:, 0] < w - 3) & (c[:, 1] > 2) & (c[:, 1] < h - 3)
    bxy = P[c[keep, 1], c[keep, 0], :2]
    if len(bxy) < 20:
        return BoxEstimate(False, nan3, float("nan"), nan3, tz, len(bxy), "outline too short")
    if known_footprint is not None:
        fit = _fit_known_rect(bxy, xy, known_footprint)
        if fit is not None:
            yaw, cxy, lx, ly = fit
            return BoxEstimate(True, np.array([cxy[0], cxy[1], tz + height / 2]), float(yaw), np.array([lx, ly, height]), tz,
                               int(top.sum()), "truncated")
    best_cost, best_fit = np.inf, None
    for yaw in np.deg2rad(np.arange(-45.0, 45.0, 0.5)):
        cs, sn = np.cos(yaw), np.sin(yaw)
        q = bxy @ np.array([[cs, -sn], [sn, cs]])  # into the box frame: x' = p . (cs, sn)
        far = np.percentile(q[:, 0], 99)
        y0, y1 = np.percentile(q[:, 1], 1), np.percentile(q[:, 1], 99)
        dist = np.minimum(np.minimum(np.abs(q[:, 0] - far), np.abs(q[:, 1] - y0)), np.abs(q[:, 1] - y1))
        cost = float(np.mean(np.minimum(dist, 0.02)))
        if cost < best_cost:
            best_cost, best_fit = cost, (yaw, far, y0, y1)
    yaw, far, y0, y1 = best_fit
    ly = y1 - y0
    if known_footprint is not None:
        k = np.asarray(known_footprint, float)
        lx = float(k[0] if abs(k[1] - ly) <= abs(k[0] - ly) else k[1])  # the footprint side that is not ly
    else:
        lx = float(far - np.percentile(xy @ np.array([np.cos(yaw), np.sin(yaw)]), 0.5))  # visible depth (a lower bound)
    cxp, cyp = far - lx / 2, (y0 + y1) / 2
    cs, sn = np.cos(yaw), np.sin(yaw)
    cxy = np.array([cs * cxp - sn * cyp, sn * cxp + cs * cyp])
    est = BoxEstimate(True, np.array([cxy[0], cxy[1], tz + height / 2]), float(yaw), np.array([lx, ly, height]), tz,
                      int(top.sum()), "truncated" + ("" if known_footprint is not None else ", depth is a lower bound"))
    return est


def refine_extrinsics_from_table(depth: np.ndarray, K: np.ndarray, T_nominal: np.ndarray, table_z: float,
                                 stride: int = 2, iters: int = 200, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Correct the camera's pitch, roll and height so the table comes out horizontal at `table_z`.

    The table plane fixes 3 of the 6 extrinsic DoF; yaw and x/y stay nominal (check them with a box at
    a marked position). Run with the table clear except for small objects. Returns (T_refined, info).
    """
    pts = backproject(depth, K, T_nominal, stride)
    pts = pts[_in_roi(pts)]
    tz0 = estimate_table_z(pts)
    cand = pts[np.abs(pts[:, 2] - tz0) < 0.04]
    if len(cand) < 200:
        raise ValueError("table not visible")
    rng = np.random.default_rng(seed)
    best, best_in = None, 0
    for _ in range(iters):  # RANSAC plane
        p = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((cand - p[0]) @ n) < 0.004
        if inl.sum() > best_in:
            best, best_in = inl, int(inl.sum())
    P = cand[best]
    c = P.mean(0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][-1]
    n = n if n[2] > 0 else -n
    # rotation taking the measured normal to +z (smallest rotation), applied to the camera pose
    v = np.cross(n, [0.0, 0.0, 1.0])
    s, cth = np.linalg.norm(v), n[2]
    if s < 1e-9:
        Rc = np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        Rc = np.eye(3) + vx + vx @ vx * ((1 - cth) / s**2)
    # rotate the camera about its own centre (its x/y position stays nominal) ...
    t0 = T_nominal[:3, 3]
    T = T_nominal.copy()
    T[:3, :3] = Rc @ T_nominal[:3, :3]
    # ... then shift it vertically so the table comes out at table_z
    z_meas = float(np.median(((P - t0) @ Rc.T + t0)[:, 2]))
    T[2, 3] += table_z - z_meas
    tilt = float(np.degrees(np.arccos(np.clip(cth, -1, 1))))
    return T, {"tilt_correction_deg": tilt, "dz": table_z - z_meas, "inliers": best_in}
