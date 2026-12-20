"""The label-check routine on the real robot (docs/design.md section 3), with the VLA or the scripted
experts executing each primitive.

  estimate the box (head depth) -> straighten if > 3 deg off -> push away -> save the face image (OCR)
  -> pull back -> rotate twice (+1 stroke if the turn fell short) ... four times: the four side faces.
  Then decide: accept + which tag / reject / unsure (perception/label_check.decide).

Executors
  vla     the policy server runs every primitive (closed loop on the head image)
  expert  scripted experts on the depth estimate (the rule-based fallback; also how we record real
          demonstrations without teleoperation)
  auto    VLA first; if the depth estimate says the primitive did not do its job, the expert redoes it
          (after straightening the box if the VLA left it turned)

vla_prims limits the VLA to some primitives (the others run the expert). While the VLA runs, a depth
guard stops it when the box slides sideways or out of the arms' reach, so a failed VLA attempt leaves a
box the expert can still handle.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import time
from dataclasses import asdict

import numpy as np
import pinocchio as pin

from g1_box_flip.robot.ik_cfg import ik_body_kw
import torch

from g1_box_flip.kinematics import NOMINAL_ARM_Q, quat_xyzw_to_mat
from g1_box_flip.perception.box_pose import BoxEstimate, estimate_box
from g1_box_flip.perception.show_frames import NEAR_USABLE_DEG, FrameBank, box_yaw_from_palms, merge_reads, read_score, visible_face_quads
from g1_box_flip.sim.constants import (
    INSTRUCTIONS,
    NEAR_ZONE,
    PLANAR_INSTRUCTIONS,
    STRAIGHTEN_INSTRUCTION,
    VIEW_NEAR_FACE,
)
from g1_box_flip.sim.planar_expert import PlanarTimeline, PullExpert, PushExpert
from g1_box_flip.sim_config import CFG
from g1_box_flip.sim.yaw_expert import Timeline, YawExpert, quat_from_euler_xyz

FPS = 30
READY_X, READY_Y, READY_DZ = 0.12, 0.24, 0.15  # same ready pose as the sim, relative to the table
INSTRUCTION = {"rotate_ccw": INSTRUCTIONS[1.0], "rotate_cw": INSTRUCTIONS[-1.0], "straighten": STRAIGHTEN_INSTRUCTION,
               "push": PLANAR_INSTRUCTIONS["push"], "pull": PLANAR_INSTRUCTIONS["pull"]}
ROS_OPTICAL_IN_XFWD = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # columns: optical x,y,z


def ready_pose(table_z: float):
    pos = torch.tensor([[[READY_X, READY_Y, table_z + READY_DZ], [READY_X, -READY_Y, table_z + READY_DZ]]])
    z = torch.zeros(1)
    q = quat_from_euler_xyz(z, z, z)
    return pos, torch.stack([q, q], 1)


def ik(kin, pos, quat, q_prev, iters=30, fps: float = 30.0, body: bool = True, slide: bool = True):
    """Tracking calls (iters <= 30, once per control step) keep every joint within robot.max_joint_speed /
    fps of q_prev, as in the sim demos (see G1ArmKinematics.solve)."""
    max_dq = float(CFG.robot.max_joint_speed) / fps if iters <= 30 else None
    q, res = kin.solve_batch(pos.numpy().astype(np.float64), quat_xyzw_to_mat(quat.numpy().astype(np.float64)),
                             np.asarray(q_prev)[None], iters=iters, max_dq=max_dq, **(ik_body_kw(slide) if body else {}))
    return q[0], float(res.max())


def head_cam_T_nominal(urdf=None) -> np.ndarray:
    """Head D435 colour camera (ROS optical frame) in the pelvis frame, from the URDF at zero waist angles."""
    import pinocchio as pin

    from g1_box_flip.kinematics import DEFAULT_URDF

    model = pin.buildModelFromUrdf(str(urdf or DEFAULT_URDF))
    data = model.createData()
    pin.forwardKinematics(model, data, pin.neutral(model))
    pin.updateFramePlacements(model, data)
    M = data.oMf[model.getFrameId("d435_link")]
    P = data.oMf[model.getFrameId("pelvis")]
    rel = P.inverse() * M
    T = np.eye(4)
    T[:3, :3] = rel.rotation @ ROS_OPTICAL_IN_XFWD
    T[:3, 3] = rel.translation
    return T


def landmark_stroke_deg(yaw_deg: float, direction: float) -> float:
    """Turn [deg] to the next 45 deg landmark (square or diagonal) in `direction` (+1 ccw), at least 8 deg
    away; the same rule as the rotation data (sim/runner.py, rotate.to_landmark)."""
    u = direction * yaw_deg  # along the turn; negative = behind
    if u >= 38.0:
        u -= 90.0  # nearly at the next diagonal already: count from the other face pair
    return (0.0 if u < -8.0 else 45.0) - u


def plan_expert(prim: str, est: BoxEstimate, table_z: float, kin, q_start, stroke_deg: float | None = 45.0,
                speed_deg: float = 20.0, push_v: float = 0.07, pull_v: float = 0.05, max_res: float = 0.12,
                max_res_free: float = math.inf):
    """Joint-target trajectory for one primitive on the estimated box. Raises if a target is out of reach
    by more than max_res while touching the box (max_res_free in the free-space phases: by default never;
    there the arm just stops at the closest reachable pose, e.g. when backing off a wide box).

    The thresholds are loose on purpose: at the far end of a stroke the palm often cannot reach its
    planned contact point, but the shortfall is mostly along the face, so the squeeze still holds. The
    sim experts (which generate the training data) have no such check, see residuals up to ~10 cm and
    still succeed 85-99%; what counts is the depth-estimate check after the primitive. 45 deg strokes: two of them turn the box 90 deg, the
    second starting at about -45 deg (from -50 deg or more it gets out of reach)."""
    size = torch.tensor([est.size.tolist()], dtype=torch.float32)
    center = torch.tensor([[est.center[0], est.center[1], table_z + est.size[2] / 2]], dtype=torch.float32)
    yaw = torch.tensor([est.yaw], dtype=torch.float32)
    rpos, rquat = ready_pose(table_z)
    if prim in ("rotate_ccw", "rotate_cw", "straighten"):
        if prim == "straighten":
            delta = -yaw
        else:
            d = 1.0 if prim == "rotate_ccw" else -1.0
            if stroke_deg is None:  # to the next 45 deg landmark, like the VLA data (rotate.to_landmark)
                stroke_deg = landmark_stroke_deg(math.degrees(float(yaw)), d)
            delta = torch.tensor([math.radians(stroke_deg) * d])
        tl = Timeline(rotate=max(abs(float(delta)) / math.radians(speed_deg), 0.3))
        ex = YawExpert(center, yaw, size, delta, table_z, rpos, rquat, tl)
        total = tl.bounds()[-1]
        contact_phases = (1, 2, 3)  # contact, squeeze, rotate
    else:
        hd = float(PushExpert(center, yaw, size, center[:, 0], table_z, rpos, rquat, PlanarTimeline()).hd[0])
        if prim == "push":
            target = torch.tensor([sum(VIEW_NEAR_FACE) / 2 + hd])
            tl = PlanarTimeline(move=abs(float(target - center[0, 0])) / push_v)
            ex = PushExpert(center, yaw, size, target, table_z, rpos, rquat, tl)
        else:
            target = torch.tensor([NEAR_ZONE[0] + 0.005])  # the near end: rotation reaches best there
            tl = PlanarTimeline(move=abs(float(target - center[0, 0])) / pull_v, approach=1.0)
            ex = PullExpert(center, yaw, size, target, table_z, rpos, rquat, tl)
        total = tl.bounds()[-1]
        contact_phases = (1, 2)  # approach, move
    traj, q, worst, worst_free = [], np.asarray(q_start, np.float64), 0.0, 0.0
    for k in range(int(math.ceil(total * FPS))):
        p, qu, phase = ex.targets(k / FPS)
        q, res = ik(kin, p, qu, q)
        if phase in contact_phases:
            worst = max(worst, res)
        else:
            worst_free = max(worst_free, res)
        lim = max_res if phase in contact_phases else max_res_free
        if res > lim:
            raise RuntimeError(f"{prim}: IK residual {res:.3f} m at t={k / FPS:.2f}s, phase {phase} (box out of reach)")
        traj.append(q.copy())
    if worst > 0.03:
        print(f"{prim}: contact IK residual up to {worst * 100:.1f} cm (box near the edge of reach)", flush=True)
    if worst_free > 0.06:
        print(f"{prim}: free-space IK residual up to {worst_free * 100:.1f} cm (arm stops short there)", flush=True)
    return traj


# box-centre x while tilted: the first the arms can track is used [m] (configs/sim.yaml primitives.show)
from g1_box_flip.sim.show_expert import SHOW_READ_X as _RX  # noqa: E402

SHOW_READ_X = (_RX, _RX - 0.02)
SHOW_MAX_RES_LOOSE = 0.06  # accepted with a warning when no reading distance tracks within SHOW_MAX_RES: the IK is
# erratic near the reach limit (1 of 36 off-line cases, 1 of 8 boxes in sim), the pinch tolerates it in physics,
# and the body clearance of the accepted plan is checked all the same
SHOW_LATE_START = float(CFG.raw["primitives"]["show"].get("late_start", 0.08))  # absolute residual limit for one late hand during turn in [m]
SHOW_MAX_RES = 0.02  # worst palm error while holding the box for a show: position [m] + 0.1 m per rad of rotation
_ref = CFG.raw["primitives"]["show"].get("grip_table_ref")
SHOW_GRIP_TABLE_REF = None if _ref is None else float(_ref)
SHOW_GRIP_TABLE_MAX = float(CFG.raw["primitives"]["show"].get("grip_table_max", 0.035))


SHOW_TURN_OUT = math.radians(float(CFG.raw["primitives"]["show"].get("turn_out_deg", 45.0)))  # commanded turn out [rad]
SHOW_TURN_OUT_EXTRA = math.radians(float(CFG.raw["primitives"]["show"].get("turn_out_extra_deg", 0.0)))


def show_turn_out(table_z: float) -> float:
    """Commanded turn out [rad]: turn_out_deg plus turn_out_extra_deg scaled with the table height, the same rule as
    the pinch_v3 demonstrations (scripts/gen_demos.py): the box follows the hands 5 deg short with the table 7 cm
    below the pelvis and 10 deg short at 4 cm and above."""
    scale = min(max(0.6 + (table_z + 0.07) / 0.03 * 0.4, 0.5), 1.0)
    return SHOW_TURN_OUT + SHOW_TURN_OUT_EXTRA * scale
SHOW_MIN_CLEAR = 0.02  # a planned show is refused when an arm comes closer than this to the robot's own body [m]
_BODY = {}


def _turn_in_ok(peaks):
    """Only one hand may lag during turn in, even on a fallback plan."""
    return np.isfinite(peaks).all() and max(peaks) <= SHOW_LATE_START and min(peaks) <= SHOW_MAX_RES


def _body_clearance(kin, traj):
    """Smallest distance between the arms / hands and the body over every step of a planned trajectory
    (sim/clearance_guard.py: exact meshes behind bounding-box and hull tests). The simulator does not stop
    arms passing through the torso, and neither do the real arms."""
    from g1_box_flip.sim.clearance_guard import ClearanceGuard

    if "g" not in _BODY:
        _BODY["g"] = ClearanceGuard(kin, CFG.robot.hand_side, SHOW_MIN_CLEAR)
    m = np.inf
    for q in traj:
        m = _BODY["g"].minimum(np.asarray(q), m)
    return m


def smooth_traj(traj: np.ndarray, sigma: float) -> np.ndarray:
    """(N, joints) trajectory through a Gaussian of `sigma` control steps, forward and back in time at once (no lag).
    The first and last rows are kept. A new array."""
    if sigma <= 0 or len(traj) < 3:
        return np.array(traj, dtype=np.float64)
    r = int(math.ceil(3 * sigma))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    w /= w.sum()
    # point reflection at both ends: the end rows come out unchanged
    padded = np.pad(np.asarray(traj, np.float64), ((r, r), (0, 0)), mode="reflect", reflect_type="odd")
    return np.stack([np.convolve(padded[:, j], w, mode="valid") for j in range(padded.shape[1])], axis=1)


def plan_show(est: BoxEstimate, table_z: float, kin, q_start, turn_in: float, turn_out: float, read: bool = True,
              read_x: float | None = None, timeline=None, check_zone: bool = True, **kw):
    """Joint targets for one "show the face" primitive on the estimated box (sim/show_expert.py): turn it
    by turn_in [rad] (a face square to the robot), tilt that face toward the head camera, lower it, turn
    on by turn_out. read False: turns only (no tilt). Returns (traj, k_hold, quad, read_x): the step of
    the read and the shown face's corners at that step (pelvis frame, as perception.face_quads).
    One hand can lag up to SHOW_LATE_START during turn in. The loose fallback applies only afterwards."""
    from g1_box_flip.sim.show_expert import HOLD, SHOW_TILT, SHOW_ZONE_X, SHOW_ZONE_Y, TILTED, ShowFaceExpert, ShowTimeline, in_zone

    if check_zone and not in_zone(float(est.center[0]), float(est.center[1])):
        raise RuntimeError(f"show: box at ({est.center[0]:.3f}, {est.center[1]:+.3f}) is outside the working zone "
                           f"x {SHOW_ZONE_X[0]:.2f}-{SHOW_ZONE_X[1]:.2f}, |y| <= {SHOW_ZONE_Y:.2f}: place it again")
    # pinch height: with primitives.show.grip_table_ref set, the hands stay at the height above the pelvis that they
    # have with the table at that reference height, i.e. they pinch a box on a lower table higher on its faces (at
    # most grip_table_max above the usual height). Off-line 12/19: with the table 7.3 cm below the pelvis the left
    # hand's first contact pose is out of reach by 0.7 / 2.1 / 3.6 cm with the box 33 / 35 / 37 cm ahead; 2.5 cm
    # higher it is in reach to 34 cm and 0.8 cm short at 35.
    if "rest_back" not in kw and float(CFG.raw["primitives"]["show"].get("routine_rest_back", 0.0)):
        kw = dict(kw, rest_back=float(CFG.raw["primitives"]["show"]["routine_rest_back"]))
    if "grip_up" not in kw and SHOW_GRIP_TABLE_REF is not None:
        from g1_box_flip.sim.show_expert import SHOW_GRIP_UP

        kw = dict(kw, grip_up=float(SHOW_GRIP_UP or 0.0) + float(np.clip(SHOW_GRIP_TABLE_REF - table_z, 0.0, SHOW_GRIP_TABLE_MAX)))
    # the box is read flat (fingertip pinch): the tilt phase is only a 0.5 s dwell before the read. The hands follow
    # the turn in late (rate limit, one hand starts late): read right after it and the face is 15-25 deg short.
    flat = kw.get("tilt", SHOW_TILT) == 0
    size = torch.tensor([est.size.tolist()], dtype=torch.float32)
    center = torch.tensor([[est.center[0], est.center[1], table_z + est.size[2] / 2]], dtype=torch.float32)
    yaw = torch.tensor([est.yaw], dtype=torch.float32)
    rpos, rquat = ready_pose(table_z)
    tl = timeline or (ShowTimeline(tilt=0.05, hold=0.05, lower=0.05) if not read else ShowTimeline(tilt=0.5, lower=0.05) if flat else ShowTimeline())
    last, best, kw_in = None, (9.0, None), dict(kw)
    for rx in ((read_x,) if read_x is not None or not read else SHOW_READ_X):
        if not read:
            kw = dict(kw, tilt=0.0, home_x=None)
            rx = None
        elif flat and "home_x" not in kw_in:
            # flat read: slide the box to the reading spot smoothly during the turn in (not in the 0.05 s tilt phase)
            kw = dict(kw_in, recenter=True, home_x=rx)
        ex = ShowFaceExpert(center, yaw, size, torch.tensor([turn_in], dtype=torch.float32), torch.tensor([turn_out], dtype=torch.float32),
                            table_z, rpos, rquat, tl, read_x=rx, **kw)
        b = tl.bounds()
        k_hold = int((b[HOLD] + b[HOLD + 1]) / 2 * FPS)
        # as in the sim (sim/free_motion.py): joint-space reach to the first contact pose and retreat to
        # the ready pose, rate-limited IK tracking only while the hands hold the box
        from g1_box_flip.sim.free_motion import ExpertJointPlan

        res_now = np.zeros(2)
        turn_in_peaks = np.zeros(2)

        def solve(p, qu, q):
            q1, _ = ik(kin, p, qu, np.asarray(q)[0], slide=getattr(ex, "last_phase", 0) not in TILTED)
            P, Rm = p[0].numpy().astype(np.float64), quat_xyzw_to_mat(qu[0].numpy().astype(np.float64))
            M = kin.palm_poses(q1)  # palm error of the rate-limited solution: position [m] + 0.1 m per rad
            for i in range(2):
                pos = np.linalg.norm(M[i].translation - P[i])
                rot = np.linalg.norm(pin.log3(Rm[i] @ M[i].rotation.T))
                res_now[i] = pos + 0.1 * rot
            return q1[None]

        def solve_reach(p, qu, q):
            return ik(kin, p, qu, np.asarray(q)[0], iters=300)[0][None]

        q0 = np.asarray(q_start, np.float64)[None]
        plan = ExpertJointPlan(ex, tl, solve, q0, FPS, solve_reach=solve_reach)
        traj, q, worst = [], q0, 0.0
        for k in range(int(math.ceil(tl.total * FPS))):
            res_now.fill(0.0)
            q, _, _, phase = plan.command(k / FPS, q)
            q = np.asarray(q, np.float64)
            if phase == 3:
                turn_in_peaks = np.maximum(turn_in_peaks, res_now)
            elif 3 < phase < plan.ret_ph - 1:
                worst = max(worst, float(res_now.max())) if np.isfinite(res_now).all() else math.inf
            traj.append(q[0].copy())
        sigma = float(CFG.raw["primitives"]["show"].get("smooth_steps", 0.0))
        if sigma > 0:
            traj = list(smooth_traj(np.array(traj), sigma))
        if not _turn_in_ok(turn_in_peaks):
            last = f"show: turn-in palm errors {turn_in_peaks * 100} cm with read_x {rx}"
            continue
        if True:
            # the shown face at the hold: the box tilted about its far bottom edge (as the expert commands it)
            hd, hz, hw = float(ex.hd[0]), est.size[2] / 2, float(ex.hw[0])
            phi, tilt = float(ex.phi0[0]) + turn_in, ex.tilt
            fwd, side, up = np.array([math.cos(phi), math.sin(phi), 0.0]), np.array([-math.sin(phi), math.cos(phi), 0.0]), np.array([0.0, 0.0, 1.0])
            fwd_t, up_t = fwd * math.cos(tilt) - up * math.sin(tilt), fwd * math.sin(tilt) + up * math.cos(tilt)
            if kw.get("recenter"):
                c0 = np.array([float(ex.c_end[0, 0]), float(ex.c_end[0, 1]), table_z + hz])
            else:
                c0 = np.array([max(est.center[0], rx) if rx is not None else est.center[0], 0.0 if rx is not None else est.center[1], table_z + hz])
            fc = c0 + fwd * hd - up * hz - fwd_t * 2 * hd + up_t * hz  # centre of the near face
            right = -side  # seen from the robot: right = up x n with n = -fwd
            quad = [fc - right * hw + up_t * hz, fc + right * hw + up_t * hz, fc + right * hw - up_t * hz, fc - right * hw - up_t * hz]
            out = (traj, k_hold, (quad, 2 * hw, 2 * hz), rx)
            clear = _body_clearance(kin, traj)
            if clear < SHOW_MIN_CLEAR:
                last = f"show: arm {clear * 100:+.1f} cm from the body with the box at ({est.center[0]:.3f}, {est.center[1]:+.3f}), yaw {math.degrees(est.yaw):.0f} deg"
                continue
            if worst <= SHOW_MAX_RES:
                return out
            if worst < best[0]:
                best = (worst, out)
        last = f"show: palm error {worst * 100:.1f} cm with read_x {rx} (box at x {est.center[0]:.3f}, yaw {math.degrees(est.yaw):.0f} deg)"
        if not read:
            break
    if best[0] <= SHOW_MAX_RES_LOOSE:
        print(f"show: accepted fallback with palm error {best[0] * 100:.1f} cm at read_x {best[1][3]}", flush=True)
        return best[1]
    raise RuntimeError(last + ": out of reach")


GATHER_MAX_RES = 0.015  # worst fingertip-hand position error while it comes down and pushes [m]


def plan_gather(est: BoxEstimate, table_z: float, kin, q_start, timeline=None, **kw):
    """Joint targets for one "gather" on the estimated box (sim/gather_expert.py): one hand slides the box
    to the reading spot. Raises when the hand cannot get behind the box or would come within SHOW_MIN_CLEAR
    of the body. Returns the trajectory (list of 14-vectors, one per control step)."""
    from g1_box_flip.sim.free_motion import ExpertJointPlan
    from g1_box_flip.sim.gather_expert import GatherExpert, GatherTimeline

    tl = timeline or GatherTimeline()
    rpos, rquat = ready_pose(table_z)
    center = torch.tensor([[est.center[0], est.center[1], table_z + est.size[2] / 2]], dtype=torch.float32)
    ex = GatherExpert(center, torch.tensor([est.size.tolist()], dtype=torch.float32), table_z, rpos, rquat, tl, **kw)
    arm, res_now = int(ex.arm[0]), [0.0]

    def solve(p, qu, q):
        q1, _ = ik(kin, p, qu, np.asarray(q)[0], slide=False)
        res_now[0] = float(np.linalg.norm(kin.palm_poses(q1)[arm].translation - p[0, arm].numpy().astype(np.float64)))
        return q1[None]

    q0 = np.asarray(q_start, np.float64)[None]
    plan = ExpertJointPlan(ex, tl, solve, q0, FPS, solve_reach=lambda p, qu, q: ik(kin, p, qu, np.asarray(q)[0], iters=300, slide=False)[0][None])
    traj, q, worst = [], q0, 0.0
    for k in range(int(math.ceil(tl.total * FPS))):
        res_now[0] = 0.0
        q, _, _, phase = plan.command(k / FPS, q)
        q = np.asarray(q, np.float64)
        if phase in (1, 2):  # coming down behind the box and pushing; the lift-off may lag
            worst = max(worst, res_now[0])
        traj.append(q[0].copy())
    where = f"box at ({est.center[0]:.3f}, {est.center[1]:+.3f})"
    if worst > GATHER_MAX_RES:
        raise RuntimeError(f"gather: hand {worst * 100:.1f} cm short of its path, {where}: out of reach")
    clear = _body_clearance(kin, traj)
    if clear < SHOW_MIN_CLEAR:
        raise RuntimeError(f"gather: arm {clear * 100:+.1f} cm from the body, {where}")
    return traj


def city_clip(part_no: str) -> str | None:
    """The voice clip with the city of this 品番's tag (configs/sim.yaml `point.city_clips`), None without one."""
    from g1_box_flip.perception.label_check import part_key

    return {part_key(k): v for k, v in CFG.raw["point"]["city_clips"].items()}.get(part_key(part_no))


def follow_point(robot, plan, stream, at_tag=None):
    """Run a PointPlan: out, hold, back on the same path. It starts in the ready pose, where every show (and raise_to_ready)
    ends, so the hand goes on without a stop. Ctrl-C goes back on that path too (a straight move to the
    ready pose could sweep the hand through the box) and is raised again afterwards.
    at_tag: called once when the finger is at the tag."""
    at = 0

    def out(k):
        nonlocal at
        at = k
        robot.set_arm_target(plan.path[k])

    stopped = None
    try:
        stream(None, out, len(plan.path))
        if at_tag is not None:
            at_tag()
        stream(None, lambda k: robot.set_arm_target(plan.path[-1]), int(float(CFG.point.hold_s) * FPS))
    except KeyboardInterrupt as e:
        stopped = e
        print("stopped: the hand goes back the way it came", flush=True)
    back = plan.path[at::-1]
    stream(None, lambda k: robot.set_arm_target(back[k]), len(back))
    if stopped is not None:
        raise stopped


# Reading while the policy holds the box (12/20): the labels may disagree before the box is put down. Then the routine stops
# the policy and hands the box over from the hands (robot_run --on_reject hand_over) instead of putting it down, letting go,
# and grasping it again (the turn out leaves the box 35-45 deg turned at x 0.35, where the hand-over's grasp is out of reach).
LIVE_START = 45      # steps after the arms leave ready: the box is up (the hold starts ~40-55 on the 12/20 recordings)
LIVE_GAP = 3         # steps between two reads started: the next read starts as soon as the server is free (12/20: one read
                     # 0.5-0.8 s from the control loop, 0.21 s in the server; two servers on the Jetson: 0.32 s each, no gain)
LIVE_MAX = 8         # reads per show
LIVE_AGREE = 2       # reads that agree on this face's 品番 before it may reject (and more than half of the reads with a 品番)
LIVE_OFF_MAX = 0.012  # hands this level at most [m] (palm x difference minus the bias): the face is square to the camera
LIVE_TIMEOUT_S = 3.0


def ocr_server_read(url: str, paths: list[str], timeout_s: float = LIVE_TIMEOUT_S) -> dict:
    """path -> read_label() result through the resident OCR server (scripts/ocr_server.py). Own socket per call: safe
    from a thread. {} when the server does not answer in time."""
    import zmq

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    try:
        sock.connect(url)
        sock.send_json({"paths": paths})
        if not sock.poll(int(timeout_s * 1000)):
            return {}
        rep = sock.recv_json()
    finally:
        sock.close()
    out = {}
    for line in rep.get("lines") or []:
        j = json.loads(line) if isinstance(line, str) else line
        out[j.get("image")] = j
    return out


class LiveJudge:
    """During one policy show: reads the face in view on level frames through the OCR server in a thread (the control
    loop never waits), merges the reads (perception/show_frames.merge_reads), and sets `reject` (the reason) once the
    labels disagree with the faces read before, or on this label itself (品番 vs 品名), with LIVE_AGREE reads agreeing on
    this face's 品番. One misread cannot throw a box away."""

    def __init__(self, url, name, prior, catalog, out_dir, K, T, reader=None):
        """url: one OCR server or several (list, or comma separated): each reads one frame at a time, in parallel."""
        import threading

        self.urls = [u for u in (url.split(",") if isinstance(url, str) else url) if u]
        self.name, self.prior, self.catalog, self.out_dir = name, dict(prior), catalog, out_dir
        self.K, self.T = np.asarray(K, float), np.asarray(T, float)
        self.reader = reader or ocr_server_read
        self.reads, self.reject, self.read, self.last_k, self.log = [], None, None, -10 ** 6, []
        self.threads = {u: None for u in self.urls}
        self.started, self.lock = 0, threading.Lock()

    def busy(self) -> bool:
        return any(t is not None and t.is_alive() for t in self.threads.values())

    def offer(self, k: int, rgb, hires, quad, block: bool = False):
        import threading

        if self.reject or self.started >= LIVE_MAX or k - self.last_k < LIVE_GAP:
            return
        free = next((u for u, t in self.threads.items() if t is None or not t.is_alive()), None)
        if free is None:
            return
        self.last_k, self.started = k, self.started + 1
        src = hires if hires is not None else rgb
        K = self.K.copy()
        K[:2] *= src.shape[1] / rgb.shape[1]
        t = threading.Thread(target=self._read, args=(k, src.copy(), K, quad, free), daemon=True)
        self.threads[free] = t
        t.start()
        if block:
            t.join()

    def _read(self, k, src, K, quad, url=None):
        from PIL import Image

        from g1_box_flip.perception.label_check import decide, quad_crop

        t0 = time.perf_counter()
        try:
            img = quad_crop(src, K, self.T, *quad, margin=0.03)
            if img is None:
                return
            path = os.path.join(self.out_dir, f"{self.name}_live{k}.png")
            Image.fromarray(img).save(path, compress_level=1)  # level 6 (default) took ~0.2 s of the 0.5-0.8 s per read
            r = self.reader(url or self.urls[0], [path]).get(path)
        except Exception as e:  # never let a read stop the show
            self.log.append({"k": k, "error": repr(e)})
            return
        with self.lock:  # reads finish in any order, from several threads
            ms = round(1000 * (time.perf_counter() - t0))
            self.log.append({"k": k, "ms": ms, "server": url, "read": None if r is None else
                             {f: r.get(f) for f in ("has_label", "part_no", "name", "quantity")}})
            what = "no answer" if r is None else (f"品番 {r.get('part_no')} / 品名 {r.get('name')} / 数量 {r.get('quantity')}" if r.get("has_label") else "no label")
            print(f"  live read {self.name} #{len(self.log)} (frame {k}, {ms} ms): {what}", flush=True)
            if not r or self.reject:
                return
            self.reads.append(r)
            m = merge_reads(self.reads)
            with_part = sum(1 for x in self.reads if x.get("has_label") and x.get("part_no"))
            if not m or not m.get("has_label") or m.get("votes", 0) < LIVE_AGREE or 2 * m["votes"] <= with_part:
                return
            d = decide({**self.prior, self.name: m}, n_faces=4, catalog=self.catalog)
            if d["decision"] == "reject":
                self.read, self.reject = m, d["why"]


def _accept_on_part_digits(reads: dict, catalog: dict | None) -> dict | None:
    """The user's rule (12/20): when every face whose 品番 could be read shows the same three digits, point at that tag.
    decide() said "unsure" (a face not read, a label without a readable 品番, fewer than four faces): those faces are left
    out; a disagreement found by decide() (品番, 品名, 数量) stays a reject. The 品番 are compared as product_key() makes
    them (P-30J, P-3O3 -> P-303). None when no face has a 品番 of a catalog product, or the faces differ."""
    import re

    from g1_box_flip.perception.label_check import _without_garbled_part_no, product_key

    if not catalog or not catalog.get("products"):
        return None
    prods = {product_key(p["part_no"], catalog): p for p in catalog["products"]}
    keys = {}
    for f, r in reads.items():
        if not r or not r.get("has_label") or f.startswith("adj:"):
            continue
        pn = _without_garbled_part_no(r).get("part_no")
        if pn:
            keys.setdefault(product_key(pn, catalog), []).append(f)
    if len(keys) != 1:
        return None
    (key, faces), = keys.items()
    if key not in prods or len(re.sub(r"\D", "", key)) != 3:
        return None
    p = prods[key]
    return {"decision": "accept", "part_no": p["part_no"], "tag": p.get("tag"),
            "why": f"品番 {p['part_no']} on every face where it was read ({', '.join(faces)}); the others not read"}


BOX_SIDE_RANGE = (0.09, 0.17)  # [m] a side of the boxes judged (12.5 cm cubes): an estimate outside this is something else
BOX_HEIGHT_RANGE = (0.08, 0.18)


def _sane_box(est: BoxEstimate) -> BoxEstimate:
    """est, or not ok when what was found does not measure like a box (12/20 robot: 3 x 5 x 2 cm at x 0.67 m after a show was
    taken for the box; its footprint was then remembered and the next estimates used it, the routine planned to a place
    out of reach and stopped). The routine then goes on as with no box seen."""
    if not est.ok:
        return est
    lo, hi = BOX_SIDE_RANGE
    if "truncated" in (est.reason or ""):  # the near edge out of view: one side may be short
        lo = 0.06
    if min(est.size[:2]) < lo or max(est.size[:2]) > hi or not BOX_HEIGHT_RANGE[0] <= est.size[2] <= BOX_HEIGHT_RANGE[1]:
        return BoxEstimate(False, est.center, est.yaw, est.size, est.table_z, est.n_points,
                           f"not the box: {np.round(np.asarray(est.size) * 100, 1).tolist()} cm")
    return est


class LabelCheckRoutine:
    def __init__(self, robot, cam, kin, table_z: float, T_base_cam: np.ndarray, K: np.ndarray, executor: str,
                 client=None, out_dir: str = "outputs/robot_faces", confirm: bool = True, exec_steps: int | None = None,
                 ocr_cmd: str | None = None, footprint=None, record: str | None = None, recorder_cls=None,
                 vla_prims=None, guard_every: int = 10, catalog: str | None = None, tags: str | None = None,
                 early_reject: bool = False, act_on_decision: bool = True, set_aside_on_reject: bool = True):
        self.robot, self.cam, self.kin = robot, cam, kin
        self.table_z, self.T, self.K = table_z, T_base_cam, K
        self.executor, self.client, self.exec_steps = executor, client, exec_steps
        self.out_dir, self.confirm, self.ocr_cmd = out_dir, confirm, ocr_cmd
        self.footprint = None if footprint is None else tuple(footprint)
        self.record, self.recorder_cls = record, recorder_cls
        self.vla_prims = set(vla_prims) if vla_prims else set(INSTRUCTION)
        self.guard_every = guard_every  # control steps between depth checks while the VLA runs (0 = off)
        from g1_box_flip.perception.label_check import load_catalog, tags_to_catalog

        self.catalog = load_catalog(catalog or DEFAULT_CATALOG)  # products and their shipping tags
        self.tags = None
        if tags:  # the tags scanned on the table (robot_run.py tags) replace the catalog's; --catalog adds names
            with open(tags) as f:
                self.tags = json.load(f)["tags"]
            self.catalog = tags_to_catalog(self.tags, load_catalog(catalog) if catalog else None)
            print("tags: " + ", ".join(f"{p['tag']['id']} {p['part_no']} -> {p['tag']['destination']}" for p in self.catalog["products"]),
                  flush=True)
        self.act_on_decision, self.acted = act_on_decision, None
        self._pointer = None  # point_tag.Pointer, made when the first box is accepted
        self.set_aside_on_reject = set_aside_on_reject
        # set_aside_on_reject False: robot_run --on_reject hand_over takes a rejected box instead. hand_over_cb(q_hold15) -> bool:
        # hands a box whose labels disagree over from the hands, during the policy show (LiveJudge)
        self.hand_over_cb, self.handed_over, self._live = None, None, None
        self.early_reject = early_reject  # stop turning the box once two labels disagree
        rpos, rquat = ready_pose(table_z)
        self.q_ready, _ = ik(kin, rpos, rquat, NOMINAL_ARM_Q, iters=300, body=False)
        self.log = []
        os.makedirs(out_dir, exist_ok=True)

    # ---- perception -----------------------------------------------------------------------
    def estimate(self, tag: str) -> tuple[BoxEstimate, np.ndarray]:
        rgb, depth = self.cam.read_rgbd()
        est = estimate_box(depth, self.K, self.T, known_footprint=self.footprint)
        for _ in range(2):  # a bad depth frame (noise, an arm still settling): look again before giving up
            if _sane_box(est).ok:
                break
            time.sleep(0.15)
            rgb, depth = self.cam.read_rgbd()
            est = estimate_box(depth, self.K, self.T, known_footprint=self.footprint)
        est = _sane_box(est)
        if est.ok and "truncated" not in est.reason:
            self.footprint = (float(est.size[0]), float(est.size[1]))  # full view: remember the footprint
        self.log.append({"t": time.time(), "tag": tag, **{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                         for k, v in asdict(est).items()}})
        print(f"[{tag}] box ok={est.ok} c=({est.center[0]:.3f},{est.center[1]:.3f}) yaw={math.degrees(est.yaw):.1f} "
              f"size={np.round(est.size, 3).tolist()} {est.reason}", flush=True)
        return est, rgb

    # ---- execution ------------------------------------------------------------------------
    def _ask(self, what: str) -> bool:
        return (not self.confirm) or input(f"run '{what}'? [Y/n] ").strip().lower() in ("", "y")

    def _stream(self, rec, step_fn, n_steps):
        t_next = time.perf_counter()
        for k in range(n_steps):
            if step_fn(k) is False:
                break
            t_next = _rate_sleep(t_next)

    def run_expert(self, prim: str, est: BoxEstimate):
        first = None if getattr(CFG.primitives.rotate, "to_landmark", False) else 45.0
        strokes = (first, 30.0, 20.0) if prim.startswith("rotate") else (45.0,)
        for i, stroke in enumerate(strokes):  # a shorter stroke if the full one is out of reach
            try:
                traj = plan_expert(prim, est, self.table_z, self.kin, self.robot.arm_q(), stroke_deg=stroke)
                break
            except RuntimeError as e:
                if i == len(strokes) - 1:
                    raise
                print(f"{e}; trying a {strokes[i + 1]:.0f} deg stroke", flush=True)  # noqa: E501
        rec = self.recorder_cls(self.record, INSTRUCTION[prim]) if self.record else None

        def step(k):
            img = self.cam.read() if rec else None
            state = self.robot.arm_q()
            self.robot.set_arm_target(traj[k])
            if rec:
                rec.add(img, state, traj[k])

        self._stream(rec, step, len(traj))
        return rec

    def _guard(self, prim: str, est0: BoxEstimate | None) -> str | None:
        """Depth check while the VLA runs: a reason to stop, or None. The box may move along x (push,
        pull) and turn (rotate, straighten); sliding sideways or leaving the arms' reach is a failure the
        expert could not undo."""
        if est0 is None or not est0.ok:
            return None
        _, depth = self.cam.read_rgbd()
        e = estimate_box(depth, self.K, self.T, known_footprint=self.footprint)
        if not e.ok:
            return None  # hands in front of the box: no estimate, keep going
        # An arm touching the box merges with it in depth and shifts the estimate: only trust an
        # estimate whose size matches the box's (in either orientation), and stop only on two
        # violations in a row.
        s0, s1 = np.sort(np.asarray(est0.size[:2])), np.sort(np.asarray(e.size[:2]))
        if np.abs(s0 - s1).max() > GUARD_SIZE_TOL or abs(e.size[2] - est0.size[2]) > GUARD_SIZE_TOL:
            return None
        why = None
        y_expect = est0.center[1]
        if prim == "pull":  # the pull slides the box back toward the centre line on purpose
            from g1_box_flip.sim.planar_expert import pull_recenter
            y_expect += float(pull_recenter(torch.tensor(est0.center[1])))
        lo, hi = sorted((est0.center[1], y_expect))
        dy = max(lo - e.center[1], e.center[1] - hi, 0.0)
        if dy > GUARD_DY:
            why = f"box slid {dy * 100:.0f} cm sideways"
        elif not (GUARD_X[0] <= e.center[0] <= GUARD_X[1]):
            why = f"box at x {e.center[0]:.2f} m, out of the working range"
        elif prim in ("push", "pull") and abs(_wrap90(e.yaw - est0.yaw)) > GUARD_TURN:
            why = f"box turned {math.degrees(_wrap90(e.yaw - est0.yaw)):.0f} deg during {prim}"
        strikes = self._guard_strikes + 1 if why else 0
        self._guard_strikes = strikes
        return why if strikes >= 2 else None

    def run_vla(self, prim: str, est0: BoxEstimate | None = None):
        from g1_box_flip.policy_io import LEFT_TOL, READY_TOL, STILL_SPEED, AsyncChunkExecutor, exec_steps_for, horizon_s

        instr = INSTRUCTION[prim]
        rec = self.recorder_cls(self.record, instr) if self.record else None
        st = {"still": 0, "prev": None, "left": False}
        self._guard_strikes = 0
        ex = AsyncChunkExecutor(self.client, instr, exec_steps=exec_steps_for(prim, self.exec_steps))

        def step(k):
            img = self.cam.read()
            state = self.robot.arm_q()
            q = st["ex"].step(state, img)
            self.robot.set_arm_target(q)
            st["q_cmd"] = np.asarray(q, np.float64).copy()
            if rec:
                rec.add(img, state, q)
            if self.guard_every and k and k % self.guard_every == 0:
                why = self._guard(prim, est0)
                if why:
                    print(f"{prim}: VLA stopped by the depth guard: {why}", flush=True)
                    self.log.append({"primitive": prim, "guard": why, "step": k})
                    return False
            # done once the arms have left the ready pose, are back near it and still
            dev = np.abs(state - self.q_ready).max()
            st["left"] = st["left"] or dev > LEFT_TOL
            prev = st["prev"]
            slow = prev is not None and np.abs(state - prev).max() * FPS < STILL_SPEED
            st["prev"] = state
            st["still"] = st["still"] + 1 if (st["left"] and dev < READY_TOL and slow) else 0
            return st["still"] < 10

        self._stream(rec, step, int(horizon_s(prim) * FPS))
        ex.close()
        if ex.latency_steps:
            print(f"{prim}: inference latency {np.mean(ex.latency_steps):.1f} control steps (mean)", flush=True)
        return rec

    def do(self, prim: str, est: BoxEstimate, check) -> BoxEstimate:
        """Run one primitive with the configured executor; `check(before, after)` says if it did its job."""
        if not self._ask(prim):
            raise KeyboardInterrupt
        use_vla = self.executor in ("vla", "auto") and prim in self.vla_prims
        rec = self.run_vla(prim, est) if use_vla else self.run_expert(prim, est)
        self.robot.move_to(self.q_ready, 1.0)
        after, _ = self.estimate(f"after {prim}")
        ok = bool(after.ok and check(est, after))
        if rec:
            rec.close(ok, executor="vla" if use_vla else "expert", box_before=_est_vec(est), box_after=_est_vec(after))
        self.log.append({"primitive": prim, "executor": "vla" if use_vla else "expert", "ok": ok})
        if not ok and use_vla and self.executor == "auto" and est.ok:
            print(f"{prim}: VLA result failed the check, redoing it with the expert", flush=True)
            cur, _ = self.estimate(f"before expert {prim}")
            if not cur.ok:
                raise RuntimeError(f"{prim}: box not found after the VLA attempt ({cur.reason}); place it again")
            if cur.ok and prim in ("push", "pull") and abs(cur.yaw) > math.radians(6):
                # the push/pull experts expect a square box: undo the turn first
                self.run_expert("straighten", cur)
                self.robot.move_to(self.q_ready, 1.0)
                cur, _ = self.estimate(f"straightened before expert {prim}")
                self.log.append({"primitive": "straighten", "executor": "expert-fallback", "ok": abs(cur.yaw) < math.radians(6)})
            rec = self.run_expert(prim, cur)
            self.robot.move_to(self.q_ready, 1.0)
            after, _ = self.estimate(f"after expert {prim}")
            ok = bool(after.ok and check(cur, after))
            if rec:
                rec.close(ok, executor="vla" if use_vla else "expert", box_before=_est_vec(cur), box_after=_est_vec(after))
            self.log.append({"primitive": prim, "executor": "expert-fallback", "ok": ok})
        return after

    def capture(self, name: str, rgb: np.ndarray, est: BoxEstimate | None = None, quad=None, hires=None, frames=None) -> dict:
        """Save the view; with an OCR command, read the label. With a box estimate the near face is cut
        out of the hi-res frame and rectified first (perception/label_check.face_crops), so only the box
        is read (not the tags on the table) and each read belongs to a face."""
        from PIL import Image

        path = os.path.join(self.out_dir, f"{name}.png")
        Image.fromarray(rgb).save(path)
        out = {"face": name, "image": path}
        hires = hires if hires is not None else getattr(self.cam, "last_hires", None)
        src, K = rgb, self.K
        if hires is not None:  # full-resolution crop of the same frame (RealSense hires mode): OCR reads this
            path = os.path.join(self.out_dir, f"{name}_hires.png")
            Image.fromarray(hires).save(path)
            out["image_hires"] = path
            src, K = hires, self.K.copy()
            K[:2] *= hires.shape[1] / rgb.shape[1]
        crops = {}
        if quad is not None:  # a face held tilted toward the camera (show): its corners come from the plan
            from g1_box_flip.perception.label_check import quad_crop

            img = quad_crop(src, K, self.T, *quad, margin=0.03)
            if img is not None:
                crops["near"] = os.path.join(self.out_dir, f"{name}_near.png")
                Image.fromarray(img).save(crops["near"])
            out["crops"] = crops
        elif est is not None and est.ok:
            from g1_box_flip.perception.label_check import face_crops

            for face, img in face_crops(src, K, self.T, est).items():
                if face != "near":
                    continue
                crops[face] = os.path.join(self.out_dir, f"{name}_{face}.png")
                Image.fromarray(img).save(crops[face])
            out["crops"] = crops
        if self.ocr_cmd:  # e.g. scripts/read_label.py: one JSON line (name / part number / quantity) per image
            paths = list(crops.values()) or [path]
            r = subprocess.run(self.ocr_cmd.split() + paths, capture_output=True, text=True, timeout=180)
            out["ocr"] = r.stdout.strip()
            reads = {}
            for line in out["ocr"].splitlines():
                try:
                    j = json.loads(line)
                except ValueError:
                    continue
                face = next((f for f, pth in crops.items() if pth == j.get("image")), "full")
                reads[face] = j
            out["reads"] = reads
            print(f"OCR {name}: " + "; ".join(
                f"{f}: " + (f"品名 {r.get('name')} / 品番 {r.get('part_no')} / 数量 {r.get('quantity')}" if r.get("has_label") else "no label")
                for f, r in reads.items()), flush=True)
            if frames:
                self._read_key_frames(name, out, frames)
        return out

    def _make_live(self, name: str, faces: list[dict]):
        """The live judge for the next policy show, or None: needs the hand-over (hand_over_cb) and the OCR server
        (--ocr_cmd with --server URL)."""
        if getattr(self, "hand_over_cb", None) is None or not self.ocr_cmd:
            return None
        parts = self.ocr_cmd.split()
        url = getattr(self, "ocr_live", None) or (parts[parts.index("--server") + 1] if "--server" in parts[:-1] else None)
        if not url:
            return None
        return LiveJudge(url, name, self.label_reads(faces) if faces else {}, self.catalog, self.out_dir, self.K, self.T)

    def _pop_show_frames(self):
        """The key frames of the last policy show (once), or None (scripted shows keep none)."""
        fr, self._show_frames = getattr(self, "_show_frames", None), None
        return fr

    def _run_ocr(self, paths: list[str]) -> dict:
        """path -> read_label() result for the images, through the OCR command (one call)."""
        r = subprocess.run(self.ocr_cmd.split() + paths, capture_output=True, text=True, timeout=180)
        reads = {}
        for line in r.stdout.splitlines():
            try:
                j = json.loads(line)
            except ValueError:
                continue
            reads[j.get("image")] = j
        return reads

    def _read_key_frames(self, name: str, out: dict, frames: list[dict]) -> None:
        """Read more of the frames kept during the show (perception/show_frames.py).
        - When the read of the face is missing or incomplete: its near face on up to KEY_NEAR_MAX other frames (the level
          frames first); the reads are merged (the part number most agree on, then the most complete).
        - Always: the faces beside it on the oblique frame with two faces in view (the face the next show brings round,
          seen at an angle), kept in out["reads_adj"] with the box and face name the label prints in its header line."""
        from PIL import Image

        from g1_box_flip.perception.label_check import quad_crop

        near = out.get("reads", {}).get("near")
        complete = bool(near and near.get("has_label") and near.get("part_no") and near.get("name") and near.get("quantity") is not None)
        jobs = []  # (frame, quad)
        if not complete:
            level = sorted((f for f in frames if f["kind"] == "level"), key=lambda f: abs(f["alpha"]))
            rest = sorted((f for f in frames if f["kind"] != "level" and abs(math.degrees(f["alpha"])) <= NEAR_USABLE_DEG), key=lambda f: abs(f["alpha"]))
            for f in (level + rest)[:KEY_NEAR_MAX]:
                q = next((q for q in f["quads"] if q["slot"] == "near"), None)
                if q is not None:
                    jobs.append((f, q))
        two = [f for f in frames if f["kind"] == "oblique" and any(q["slot"].startswith("adj") and q["cos"] >= KEY_ADJ_MIN_COS for q in f["quads"])]
        if two:
            f = min(two, key=lambda f: f["speed"])
            jobs += [(f, q) for q in f["quads"] if q["slot"].startswith("adj") and q["cos"] >= KEY_ADJ_MIN_COS]
        if not jobs:
            return
        paths = {}
        for f, q in jobs:
            src = f["hires"] if f["hires"] is not None else f["rgb"]
            K = self.K.copy()
            K[:2] *= src.shape[1] / f["rgb"].shape[1]
            img = quad_crop(src, K, self.T, q["corners"], q["w"], q["h"], margin=0.03)
            if img is None:
                continue
            path = os.path.join(self.out_dir, f"{name}_kf{f['k']}_{q['slot']}.png")
            Image.fromarray(img).save(path)
            paths[path] = (f, q)
        got = self._run_ocr(list(paths)) if paths else {}
        near_reads = [near] if near else []
        out["key_frames"], adj = [], {}
        for path, (f, q) in paths.items():
            r = got.get(path)
            out["key_frames"].append({"k": f["k"], "yaw_deg": round(math.degrees(f["alpha"]), 1), "slot": q["slot"], "cos": round(q["cos"], 2),
                                      "image": path, "read": {k: r.get(k) for k in ("has_label", "part_no", "name", "quantity", "box_id", "face")} if r else None})
            if r is None:
                continue
            if q["slot"] == "near":
                near_reads.append(r)
            elif r.get("has_label"):
                adj[q["slot"]] = max((adj.get(q["slot"]), r), key=read_score)
        merged = merge_reads(near_reads)
        if merged is not None and len(near_reads) > 1:
            out.setdefault("reads", {})["near"] = merged
            print(f"OCR {name}: {len(near_reads)} reads of the face merged: 品番 {merged.get('part_no')} ({merged['votes']} agree), "
                  f"品名 {merged.get('name')}, 数量 {merged.get('quantity')}", flush=True)
        if adj:
            out["reads_adj"] = adj
            print(f"OCR {name}: beside it: " + "; ".join(f"{k}: 箱{r.get('box_id')}・{r.get('face')} 品番 {r.get('part_no')}" for k, r in adj.items()), flush=True)

    def label_reads(self, faces: list[dict]) -> dict:
        """Per side face looked at, the read of its near-face crop (a face without a label reads as
        has_label False)."""
        reads = {}
        for f in faces:
            r = f.get("reads", {})
            if "near" in r or "full" in r:
                reads[f["face"]] = r.get("near") or r.get("full")
        # Faces seen beside the shown one while it turned (oblique, small): added only when the label's own header names a
        # face no near read has and its 品番 agrees with the near reads, so they cover a face but cannot make labels disagree.
        from g1_box_flip.perception.label_check import part_key

        keys = {part_key(r["part_no"]) for r in reads.values() if r and r.get("has_label") and r.get("part_no")}
        have = {(r.get("box_id"), r.get("face")) for r in reads.values() if r and r.get("face")}
        for f in faces:
            for slot, r in (f.get("reads_adj") or {}).items():
                tag = (r.get("box_id"), r.get("face"))
                if r.get("face") and r.get("part_no") and tag not in have and keys and part_key(r["part_no"]) in keys:
                    reads[f"adj:{r['face']}"] = r
                    have.add(tag)
        return reads

    def recentre(self, est: BoxEstimate) -> BoxEstimate:
        """A box that slid out of the rotation zone cannot be turned or straightened there (the arms
        run out of reach and push it farther, 12/17): pull it back and toward the centre line first."""
        x_hi = CFG.workspace.rotate_center_x[1] + RECENTRE_X_MARGIN
        for _ in range(2):  # the pull brings a box turned up to ~20 deg back in ~85% of tries (sim, 12/17)
            if not est.ok or (est.center[0] <= x_hi and abs(est.center[1]) <= RECENTRE_Y):
                return est
            print(f"box at ({est.center[0]:.3f}, {est.center[1]:+.3f}) is out of the rotation zone: pulling it back", flush=True)
            est = self.do("pull", est, lambda b, a: a.center[0] <= x_hi and abs(a.center[1]) <= RECENTRE_Y)
        return est

    # ---- show routine: one grasp per face (docs/show_face.md) -------------------------------
    def _policy_shows(self) -> bool:
        return self.executor in ("vla", "auto") and "show" in self.vla_prims and self.client is not None

    def _gather(self, est: BoxEstimate) -> bool:
        """Slide a box that lies beside the spot back to it with one hand (plan_gather). False: not possible."""
        try:
            traj = plan_gather(est, self.table_z, self.kin, self.robot.arm_q())
        except RuntimeError as e:
            print(f"gather: {e}", flush=True)
            return False
        if not self._ask("gather (one hand slides the box to the spot)"):
            raise KeyboardInterrupt
        self._stream(None, lambda k: self.robot.set_arm_target(traj[k]), len(traj))
        self.robot.move_to(self.q_ready, 0.3)
        self.log.append({"primitive": "gather", "executor": "expert", "box_before": [float(v) for v in est.center[:2]]})
        return True

    def _plan_show_or_recover(self, est: BoxEstimate, turn_in: float, turn_out: float, read: bool):
        """plan_show. When it refuses in the scripted routine (box off the spot or out of reach) the robot does not
        just stop: first it slides the box back with one hand, then it says where to move the box and looks again.
        Returns (plan, turn_in as used)."""
        def plan(e, t):
            return plan_show(e, self.table_z, self.kin, self.robot.arm_q(), t, turn_out, read=read), t

        if self._policy_shows():  # the policy routine has its own put-back and catches the refusal
            return plan(est, turn_in)
        for attempt in range(RECOVER_TRIES):
            try:
                return plan(est, turn_in)
            except RuntimeError as e:
                why = str(e)
            if attempt > 0 or not self._gather(est):
                print(f"show refused ({why}). {move_hint(est)} Looking again in {RECOVER_WAIT_S:.0f} s.", flush=True)
                time.sleep(RECOVER_WAIT_S)
            new, _ = self.estimate("recover")
            if new.ok:  # keep turning to the same face: correct the turn by how much the box turned meanwhile
                turn_in, est = turn_in - _wrap90(new.yaw - est.yaw), new
        raise RuntimeError(f"{why} (still refused after {RECOVER_TRIES} tries)")

    def run_show(self, est: BoxEstimate, turn_in: float, turn_out: float, read: bool = True):
        """Run one show on the estimated box. Returns (rgb, hires, quad) of the read (None, None, None
        for a turn without a read)."""
        if not self._ask("show" if read else "turn"):
            raise KeyboardInterrupt
        (traj, k_hold, quad, rx), turn_in = self._plan_show_or_recover(est, turn_in, turn_out, read)
        rec = self.recorder_cls(self.record, SHOW_INSTRUCTION) if self.record and read else None
        shot = {}

        def step(k):
            need = rec is not None or (read and k == k_hold)
            img = self.cam.read() if need else None
            state = self.robot.arm_q()
            self.robot.set_arm_target(traj[k])
            if rec:
                rec.add(img, state, traj[k])
            if read and k == k_hold:
                h = getattr(self.cam, "last_hires", None)
                shot["rgb"], shot["hires"] = img, (None if h is None else h.copy())

        self._stream(rec, step, len(traj))
        self.robot.move_to(self.q_ready, 0.3)
        self.log.append({"primitive": "show" if read else "turn", "executor": "expert", "read_x": rx,
                         "turn_in_deg": math.degrees(turn_in), "turn_out_deg": math.degrees(turn_out)})
        return shot.get("rgb"), shot.get("hires"), (quad if read else None), rec

    def run_show_vla(self, est: BoxEstimate, last: bool):
        """One show with the policy (fingertip pinch, read flat). Same return as run_show.

        The read: the policy holds the squared box still for about half a second between the turn in and the turn
        out. Counted from the moment the arms leave the ready pose, that is the second pause of the arms away from
        ready (squeeze, hold, release); the picture is taken SHOW_VLA_READ_STILL steps into each pause and the second
        one is used (the only one, if there was one; none: the last frame before the arms came back).
        The show ends when the arms are back near ready and still, or still anywhere after the read for a policy
        that leaves them at the box; the arms are then returned by rule."""
        from g1_box_flip.policy_io import LEFT_TOL, READY_TOL, STILL_SPEED, AsyncChunkExecutor, exec_steps_for
        from g1_box_flip.sim.constants import SHOW_INSTRUCTIONS

        if not self._ask("show (policy)"):
            raise KeyboardInterrupt
        instr = SHOW_INSTRUCTIONS[bool(last)]
        rec = self.recorder_cls(self.record, instr) if self.record else None
        ex = AsyncChunkExecutor(self.client, instr, exec_steps=exec_steps_for("show", self.exec_steps))
        st = {"prev": None, "left": None, "pause": 0, "still": 0, "shots": [], "fallback": None, "speeds": [], "best": 9.0, "hist": [], "ex": ex}
        live = getattr(self, "_live", None) if getattr(self, "hand_over_cb", None) is not None else None
        cam_pos0 = np.asarray(self.T, float)[:3, 3]
        bank = FrameBank()
        self._show_frames = None

        def step(k):
            img = self.cam.read()
            state = self.robot.arm_q()
            q = ex.step(state, img)
            self.robot.set_arm_target(q)
            if rec:
                rec.add(img, state, q)
            dev = np.abs(state - self.q_ready).max()
            prev = st["prev"]
            slow = prev is not None and np.abs(state - prev).max() * FPS < STILL_SPEED
            st["prev"] = state
            if st["left"] is None:
                if dev > LEFT_TOL:
                    st["left"] = k
                return k < SHOW_VLA_START_STEPS  # never started: give up, the caller may retry
            away = dev > LEFT_TOL
            # the read: the frame in which the two hands are level (same distance ahead of the robot). The fingertips
            # hold the box on two opposite sides, so the line between the hands turns with the box, and the box is
            # square when the hands are level. Tried and dropped (sim 12/19): a fixed step and the stillest moment
            # (the policy's timing of the hold varies), the depth estimate (with the hands on the box it reads a box
            # on the diagonal as square). SHOW_VLA_HAND_BIAS: gripper and rubber hand hold at slightly different x.
            rel = k - st["left"]
            if away and SHOW_VLA_BANK_WINDOW[0] <= rel <= SHOW_VLA_BANK_WINDOW[1]:
                # key frames for the whole window, the turn out included: the yaw from the palms says which side faces face the camera
                pl_, pr_ = (p_.translation for p_ in self.kin.palm_poses(np.asarray(state, dtype=np.float64)))
                apart_ = abs(pl_[1] - pr_[1])
                if 0.25 < apart_ < float(max(est.size[:2])) + SHOW_VLA_APART_MAX:
                    alpha_ = box_yaw_from_palms(pl_, pr_, SHOW_VLA_HAND_BIAS)
                    speed_ = 0.0 if prev is None else float(np.abs(state - prev).max() * FPS)
                    off_ = abs((pl_[0] - pr_[0]) - SHOW_VLA_HAND_BIAS)
                    h_ = getattr(self.cam, "last_hires", None)
                    bank.offer(k, alpha_, speed_, off_, 0.5 * (pl_[:2] + pr_[:2]),
                               lambda: (img.copy(), None if h_ is None else h_.copy()))
                    if live is not None and rel >= LIVE_START and off_ < LIVE_OFF_MAX and abs(alpha_) < math.radians(10):
                        # the face square to the camera: read it now (thread), cut out where the box is at this frame
                        c_ = np.array(est.center, float)
                        if bank.mid_ref is not None:
                            c_[:2] += np.clip(0.5 * (pl_[:2] + pr_[:2]) - bank.mid_ref, -0.08, 0.08)
                        nq_ = next((q_ for q_ in visible_face_quads(c_, est.size, alpha_, cam_pos0) if q_["slot"] == "near"), None)
                        if nq_ is not None:
                            live.offer(k, img, h_, (nq_["corners"].tolist(), nq_["w"], nq_["h"]))
                    if live is not None and live.reject:  # labels disagree, the box still in the hands: hand it over from here
                        st["abort"] = k
                        return False
            if away and SHOW_VLA_READ_WINDOW[0] <= rel <= SHOW_VLA_READ_WINDOW[1]:
                pl, pr = (p_.translation for p_ in self.kin.palm_poses(np.asarray(state, dtype=np.float64)))
                apart = abs(pl[1] - pr[1])
                off = abs((pl[0] - pr[0]) - SHOW_VLA_HAND_BIAS)
                # both hands at the box and no wider than on a square one (12.5 cm box: palms 0.337-0.346 m apart; hands
                # level across the diagonal, as while the policy closes on a box it has not squared yet: about 0.39)
                if 0.25 < apart < float(max(est.size[:2])) + SHOW_VLA_APART_MAX and off < st["best"]:
                    # the frame of this step: a second camera read would wait for the next frame (33 ms on the robot)
                    h = getattr(self.cam, "last_hires", None)
                    st["best"], st["fallback"] = off, (k, img.copy(), None if h is None else h.copy())
                    st["apart"] = apart
            # end of the show (as scripts/show_chain_sim.py --end still): the arms are back near ready and still, or,
            # for a policy trained on trimmed episodes (hands rest just off the box), no joint moved more than
            # SHOW_VLA_REST_RAD in the last 10 steps after step SHOW_VLA_END_STEPS[0], or step SHOW_VLA_END_STEPS[1].
            st["hist"].append(np.asarray(state, dtype=np.float64).copy())
            st["still"] = st["still"] + 1 if (slow and dev < READY_TOL) else 0
            if st["still"] >= 10 or rel >= SHOW_VLA_END_STEPS[1]:
                return False
            if rel >= SHOW_VLA_END_STEPS[0] and len(st["hist"]) > 10 and np.abs(st["hist"][-1] - st["hist"][-11]).max() < SHOW_VLA_REST_RAD:
                return False
            return True

        horizon = int(SHOW_VLA_HORIZON_S * FPS)
        self._stream(rec, step, horizon)
        st["ex"].close()
        if st["ex"].latency_steps:  # printed here, before a hand-over (it is about the policy's part of the show)
            print(f"show (policy): answers after {np.mean(st['ex'].latency_steps):.1f} control steps on average "
                  f"(max {max(st['ex'].latency_steps)}), {len(st['ex'].latency_steps) + 1} chunks", flush=True)
            st["latency_printed"] = True
        if st.get("abort") is not None:
            k_abort = st["abort"]
            q_hold = getattr(getattr(self.robot, "shaper", None), "q_cmd", None)
            q_hold = np.r_[np.asarray(q_hold if q_hold is not None else st["q_cmd"], np.float64)[:14], 0.0]
            print(f"show (policy): {live.reject} (read at step {k_abort - st['left']} while the box is held): handing it over from the hands", flush=True)
            if self.hand_over_cb(q_hold):
                self.handed_over = {"step": k_abort - st["left"], "why": live.reject, "read": {f: live.read.get(f) for f in ("part_no", "name", "quantity", "votes", "n_reads")}}
                self.log.append({"primitive": "hand_over", "executor": "expert", "from": "hold", **self.handed_over, "live": live.log})
            else:  # not planned / declined: the policy goes on with the show from the hold (it reacts to the state it sees)
                print("show (policy): no hand-over from the hands; the policy goes on", flush=True)
                self._live = live = None
                st["ex"] = AsyncChunkExecutor(self.client, instr, exec_steps=exec_steps_for("show", self.exec_steps))
                k0 = k_abort + 1
                self._stream(rec, lambda k: step(k0 + k), horizon - k0)
                st["ex"].close()
        if ex.latency_steps and not st.get("latency_printed"):  # on the robot: how late the policy's answers were (1 step = 33 ms)
            print(f"show (policy): answers after {np.mean(ex.latency_steps):.1f} control steps on average "
                  f"(max {max(ex.latency_steps)}), {len(ex.latency_steps) + 1} chunks", flush=True)
        # back to ready by rule. The arms are up to 1.85 rad from ready at this point (demonstrations): 1.0 s keeps
        # the peak speed of the cosine profile under 3 rad/s, the robot's command limit (0.7 s would be clipped and the
        # box estimate that follows would see arms still moving)
        self.robot.move_to(self.q_ready, SHOW_VLA_RETURN_S)  # after a hand-over: already at ready (turn_release's home)
        if live is not None and live.log:
            self.log.append({"primitive": "live_read", "face": live.name, "reads": live.log, "reject": live.reject})
        self._live_reads = list(live.reads) if live is not None else None
        shots = st["shots"]
        # a fixed step after the start is the rule (constant above); a detected pause is the fallback
        shot = st["fallback"]
        frames, cam_pos = [], np.asarray(self.T, float)[:3, 3]
        for fr in bank.frames():
            c = np.array(est.center, float)
            c[:2] += bank.shift(fr)
            frames.append({"k": fr.k, "alpha": fr.alpha, "kind": fr.kind, "speed": fr.speed, "rgb": fr.rgb, "hires": fr.hires,
                           "quads": visible_face_quads(c, est.size, fr.alpha, cam_pos)})
        from_bank = None
        if shot is None and frames:  # no level frame in the read window: the least turned key frame, cut out with its own yaw
            fb = min(frames, key=lambda f: (abs(f["alpha"]), f["speed"]))
            nq = next((q for q in fb["quads"] if q["slot"] == "near"), None)
            if nq is not None:
                shot = (fb["k"], fb["rgb"], fb["hires"])
                from_bank = (nq["corners"].tolist(), nq["w"], nq["h"])
                print(f"show (policy): no level frame, reading the key frame at step {fb['k']} (yaw {math.degrees(fb['alpha']):+.0f} deg)", flush=True)
        self._show_frames = frames or None
        self.last_show = {"started": st["left"], "pauses": [], "read_step": None if shot is None else shot[0], "read_off_cm": 100 * st["best"] if st["best"] < 9 else None,
                          "read_apart_cm": 100 * st["apart"] if st.get("apart") else None}
        self.log.append({"primitive": "show", "executor": "vla", "last": bool(last), **self.last_show})
        # the hands were level but far apart: they held the box across its diagonal, the face is not square (sim 12/19:
        # read at 42 deg). Palms on a square 12.5 cm box are 33.7-34.6 cm apart (sim), 33.7-34.1 (robot recording);
        # across the diagonal about 5 cm more. Such a read is dropped and the caller shows the face again.
        wide = st.get("apart") is not None and st["apart"] > float(max(est.size[:2])) + SHOW_VLA_APART_MAX
        if wide:
            print(f"show (policy): hands {100 * st['apart']:.1f} cm apart at the read, the box was not square: read dropped", flush=True)
            self.log[-1]["read_dropped"] = True
        if shot is None and not wide:
            why = ("the arms never left the ready pose" if st["left"] is None else
                   f"no frame with both hands on the box and level (steps {SHOW_VLA_READ_WINDOW[0]}-{SHOW_VLA_READ_WINDOW[1]} after the start)"
                   + ("" if frames else ", no key frame either"))
            print(f"show (policy): no read: {why}", flush=True)
        if shot is None or wide:
            self._show_frames = None if shot is None else self._show_frames
            return None, None, None, rec
        if from_bank is not None:
            return shot[1], shot[2], from_bank, rec
        # where the face is at the read: the box square at its place, flat on the table
        hz, hw, hd = est.size[2] / 2, float(max(est.size[:2])) / 2, float(min(est.size[:2])) / 2
        c_read = est.center
        c0 = np.array([c_read[0], c_read[1], self.table_z + hz])  # where the box was seen at the read
        fc = c0 - np.array([hd, 0.0, 0.0])
        right, up = np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])
        quad = ([fc - right * hw + up * hz, fc + right * hw + up * hz, fc + right * hw - up * hz, fc - right * hw - up * hz], 2 * hw, 2 * hz)
        return shot[1], shot[2], quad, rec

    def set_aside(self, est: BoxEstimate) -> bool:
        """A rejected box: slide it on the table to workspace.reject_xy (the gripper's side), out of the
        work area, so the next box can be placed. No lift. False when out of reach."""
        from g1_box_flip.sim.show_expert import ShowTimeline

        sgn = -1.0 if CFG.robot.hand_side == "right" else 1.0
        tx, ty = getattr(CFG.workspace, "reject_xy", REJECT_XY)
        tl = ShowTimeline(tilt=1.6, hold=0.1, lower=0.1, turn_out=0.1)
        try:
            traj, _, _, _ = plan_show(est, self.table_z, self.kin, self.robot.arm_q(), -_wrap90(est.yaw), 0.0, read=True,
                                      read_x=tx, timeline=tl, tilt=0.0, read_y=sgn * ty, home_x=tx, home_y=sgn * ty, exact=True, check_zone=False)
        except RuntimeError as e:
            print(f"set aside: {e}", flush=True)
            return False
        if not self._ask("set the rejected box aside"):
            raise KeyboardInterrupt
        self._stream(None, lambda k: self.robot.set_arm_target(traj[k]), len(traj))
        self.robot.move_to(self.q_ready, 0.3)
        self.log.append({"primitive": "set_aside", "executor": "expert", "target": [tx, sgn * ty]})
        return True

    def say(self, clip: str | None) -> None:
        if clip and getattr(self, "voice", None) is not None:
            self.voice.say(clip)

    def point_at_tag(self, part_no: str, box: BoxEstimate | None) -> bool:
        """An accepted box: one hand points at the matching tag on the table (point_tag.py: place from configs/sim.yaml
        `point`, path checked against the box, the table and the body), holds, and goes back the way it came.
        box: where the checked box stands now; not seen: looked for again, and no motion without it."""
        from g1_box_flip.point_tag import Pointer, PointError

        for _ in range(2):
            if box is not None and box.ok:
                break
            box, _ = self.estimate("before pointing")
        if not box.ok:
            print("point: the box is not seen, so the way to the tags cannot be checked: not pointing", flush=True)
            return False
        try:
            if self._pointer is None:
                self._pointer = Pointer(self.kin, self.table_z, self.q_ready)
            plan = self._pointer.plan(part_no, box.center[:2])
        except PointError as e:
            print(f"point: {e}; nothing moved", flush=True)
            return False
        print(plan.report(), flush=True)
        if not self._ask(f"point at tag {part_no}"):
            raise KeyboardInterrupt
        print(f"pointing at {part_no} ({plan.arm} hand)", flush=True)
        follow_point(self.robot, plan, self._stream, lambda: self.say(city_clip(part_no)))
        print(f"pointed at {part_no}, hand back", flush=True)
        self.log.append({"primitive": "point", "tag": part_no, "arm": plan.arm, "target": plan.target.tolist(), "gap": plan.gap})
        return True

    def run_show_routine(self) -> list[dict]:
        """Read the four side faces with one show per face. The box stays in the rotation zone; between
        shows it rests on a diagonal, so each grasp turns it 45 deg in and 45 deg out."""
        from g1_box_flip.perception.label_check import decide

        if getattr(self, "blind", False):
            return self.run_show_blind()
        d = -1.0 if getattr(CFG.primitives.rotate.routine_turn, CFG.robot.hand_side) == "cw" else 1.0
        q45 = math.pi / 4
        faces, tries, early, need, front_unread = [], 0, None, 4, False
        self._recentred, self._corrected = -1, -1
        est, _ = self.estimate("start")
        while len(faces) < need and tries < 12:  # 8 ran out at venue height (sim 12/20: a put-back and a turn before most faces)
            tries += 1
            if not est.ok:
                # with the policy doing the shows a missing estimate does not stop the box: this show runs as in the
                # blind mode (box taken as standing on the diagonal at the reading spot, no scripted corrections)
                if not (self.executor in ("vla", "auto") and "show" in self.vla_prims and self.client is not None):
                    raise RuntimeError(f"box not found ({est.reason}); place it again")
                print(f"show {len(faces) + 1}: box not found ({est.reason}): this show without the estimate", flush=True)
                est = BoxEstimate(True, np.array([_RX, 0.0, self.table_z + 0.0625]), -d * q45, np.array([0.125, 0.125, 0.125]), self.table_z, 0, "nominal")
            first = not faces
            off_diag = _wrap90(est.yaw + d * q45)  # 0 when the box rests on the diagonal after a turn out
            # short of the diagonal by more than 12 deg: the grasp would start beyond 45 deg, one hand between the box
            # and the robot (that arm folds into the body); far past it: the wrong face would come up
            # with the policy: also when the box is more than 3.5 cm off the reading spot (the demonstrations start
            # within 3 cm of it; sim 12/19: 88% of the shows turn the box inside that range, 44% outside)
            vla_show = self.executor in ("vla", "auto") and "show" in self.vla_prims and self.client is not None
            off_spot = float(np.hypot(est.center[0] - _RX, est.center[1])) if vla_show else 0.0
            # the range in which the policy's shows turn the box (sim 12/19): x 0.32-0.38, near the centre line
            # ... and only to x 0.352 with the table 6 cm or more below the pelvis: there the left hand reaches the box to
            # about 0.35 m, and the policy's hands closed beside boxes that had crept to 0.36 (sim 12/20, 3 of 16 boxes)
            # xvla_pinch_v3b (12/20) was trained on low-table starts 0.285-0.375 m: there 0.30-0.36 needs no put-back (sim: 7 of
            # 10 put-backs were of boxes placed at 0.30-0.31)
            x_lo, x_hi = (0.315, 0.38) if self.table_z > -0.06 else (0.30, 0.36)
            away = vla_show and not (x_lo <= est.center[0] <= x_hi and abs(est.center[1]) <= 0.035)
            # off the spot and off the diagonal: the corrective turn below carries the box to the spot as well (read=True),
            # so one scripted move does both (sim 12/20: a put-back left the box 30 deg off and a turn followed every time)
            # how far short of the diagonal is still left to the show: 12 deg for the scripted show; 7 deg for the policy,
            # which from 9-10 deg short turned the box back and showed the face just read again (sim 12/20, 2 of 8 boxes)
            short_max = math.radians(7 if vla_show else 12)
            off_diag_now = not first and not front_unread and (d * off_diag < -short_max or abs(off_diag) > math.radians(28))
            if away and not off_diag_now and not front_unread and getattr(self, "_recentred", -1) != len(faces):
                # the scripted show grasps the box as it lies and carries it to the spot without turning it (squaring
                # the nearest face first could pick the next, unread face from a diagonal and turn past it)
                self._recentred = len(faces)  # once per face: no endless loop if it does not help
                print(f"show {len(faces) + 1}: box at ({est.center[0]:.3f}, {est.center[1]:.3f}), {100 * off_spot:.1f} cm off the spot: scripted show to put it back", flush=True)
                try:
                    rec_ = self.run_show(est, 0.0, 0.0)[3]  # read=True: only then the planner carries the box to the spot
                except RuntimeError as e:  # the scripted grasp is out of reach there: the policy tries from where it is
                    print(f"show {len(faces) + 1}: not put back ({str(e)[:80]}); the policy goes on from here", flush=True)
                else:
                    if rec_:
                        rec_.close(True, executor="expert")
                    est, _ = self.estimate("after recentre")
                    continue
            front_unread = front_unread and abs(_wrap90(est.yaw)) < math.radians(15)
            if not first and not front_unread and getattr(self, "_corrected", -1) != tries - 1 and (d * off_diag < -short_max or abs(off_diag) > math.radians(28)):
                # the turn out did not happen (the hands slipped): the face just read is still in front
                print(f"show {len(faces) + 1}: box at {math.degrees(est.yaw):.0f} deg, not on the diagonal: turning on first", flush=True)
                # Always the scripted show here: it squares the nearest face (back, if the box is short of the diagonal)
                # and turns out 45 deg. The policy cannot do that: it only turns forward, and from 14 deg short of the
                # diagonal it either stalls or goes past the next face (sim 12/19: 3 of 4 boxes lost a face this way).
                # with the policy doing the shows the box must end near the reading spot: read=True makes the planner
                # carry it there (sim 12/19: a turn in place left the box at x 0.388, outside the working zone)
                self._corrected = tries  # not twice in a row: if it did not help, the show is tried as the box lies
                try:
                    # read=True also for the scripted routine (12/20): with the table 7.3 cm below the pelvis a turn in place
                    # left the box at x 0.358 and the next grasp was out of the left hand's reach
                    rec_ = self.run_show(est, -_wrap90(est.yaw), d * show_turn_out(self.table_z), read=True)[3]
                except RuntimeError as e:
                    if not vla_show:
                        raise
                    print(f"show {len(faces) + 1}: no scripted turn ({str(e)[:80]}); the policy goes on from here", flush=True)
                else:
                    if rec_:
                        rec_.close(True, executor="expert")
                    est, _ = self.estimate("after turn")
                    continue
            turn_in = -_wrap90(est.yaw) if (first or front_unread) else -(off_diag - d * q45)
            last = len(faces) == need - 1
            use_vla = self.executor in ("vla", "auto") and "show" in self.vla_prims and self.client is not None and not front_unread
            front_unread = False
            if use_vla:
                self._live = self._make_live(f"side{len(faces) + 1}", faces)
                rgb, hires, quad, rec = self.run_show_vla(est, last)
                self._live = None
                if rgb is None:  # the policy did not start or never held the box
                    if self.executor == "auto":
                        print(f"show {len(faces) + 1}: no read from the policy, doing it with the expert", flush=True)
                        rgb, hires, quad, rec = self.run_show(est, turn_in, 0.0 if last else d * show_turn_out(self.table_z))
                    else:
                        if rec:
                            rec.close(False, executor="vla")
                        dropped = bool(self.log and self.log[-1].get("read_dropped"))
                        est, _ = self.estimate("after a show without a read")
                        if est.ok and abs(_wrap90(est.yaw)) < math.radians(15):
                            # the box stands square: the unread face is in front. The scripted show reads it.
                            front_unread = True
                            print(f"show {len(faces) + 1}: no read, the box stands square: scripted show for this face", flush=True)
                        elif dropped and need == 4:
                            # the face that was up was turned on unread: one more show, so that it comes round again
                            need = 5
                            print("a face went by unread: five shows for this box", flush=True)
                        continue
            else:
                try:
                    rgb, hires, quad, rec = self.run_show(est, turn_in, 0.0 if last else d * show_turn_out(self.table_z))
                except RuntimeError as e:  # out of reach / not planned: with the policy it goes on from where the box is
                    if not vla_show:
                        raise
                    print(f"show {len(faces) + 1}: no scripted show ({str(e)[:90]}); the policy goes on from here", flush=True)
                    est, _ = self.estimate("after a scripted show that did not run")
                    continue
            if getattr(self, "handed_over", None):
                print(f"side{len(faces) + 1}: full read of the frames kept while the box was held (for the record; the box is handed over)", flush=True)
            faces.append(self.capture(f"side{len(faces) + 1}", rgb, quad=quad, hires=hires, frames=self._pop_show_frames()))
            live_reads = getattr(self, "_live_reads", None) or []
            self._live_reads = None
            if live_reads and self.ocr_cmd:  # the reads made while the box was held count too (12/20: 3 x P-303 there, garbage after)
                near = faces[-1].setdefault("reads", {}).get("near")
                m = merge_reads(([near] if near else []) + list(live_reads))
                if m is not None:
                    faces[-1]["reads"]["near"] = m
                    print(f"OCR {faces[-1]['face']}: with the {len(live_reads)} reads in the hold: 品番 {m.get('part_no')} ({m['votes']} agree), "
                          f"品名 {m.get('name')}, 数量 {m.get('quantity')}", flush=True)
            if getattr(self, "handed_over", None):  # the box is gone: no more faces
                if rec:
                    rec.close(True, executor="vla")
                print(f"face {len(faces)}: {self.handed_over['why']}; handed over from the hands", flush=True)
                break
            after, _ = self.estimate(f"after show {len(faces)}")
            ok = bool(after.ok and _moved(est, after) < 0.08)
            if rec:
                rec.close(ok, executor="vla" if use_vla else "expert", box_before=_est_vec(est), box_after=_est_vec(after))
            est = after
            if self.early_reject and not last and any("reads" in f for f in faces):
                early = decide(self.label_reads(faces), n_faces=4, catalog=self.catalog)
                if early["decision"] == "reject":  # more faces cannot make disagreeing labels agree
                    print(f"face {len(faces)}: {early['why']}; skipping the other faces", flush=True)
                    break
        faces = self._finish(faces)
        if self.decision and self.act_on_decision:
            if getattr(self, "handed_over", None):
                self.acted = "hand_over"
                if self.decision["decision"] != "reject":  # the reads after the show (more frames) did not confirm the live one
                    print(f"NOTE: handed over on the live read ({self.handed_over['why']}); all reads say {self.decision['decision']}: {self.decision['why']}", flush=True)
            elif self.decision["decision"] == "reject":
                self.acted = "set_aside" if getattr(self, "set_aside_on_reject", True) and self.set_aside(est) else None
            elif self.decision["decision"] == "accept" and self.decision.get("tag"):
                self.acted = "point" if self.point_at_tag(self.decision["part_no"], est) else None
            print(f"ACTED: {self.acted or 'nothing'}", flush=True)
            self._save_json(faces)  # again, with what was done (point / hand over / set aside) in the log
        return faces

    def run_show_blind(self) -> list[dict]:
        """The four faces with the policy alone: three "next" shows and one "last", no box estimate from the depth
        camera (so no camera calibration is needed), no corrective turns. The person puts the box at the reading
        spot (33 cm ahead of the hip axis, centre line), best on the diagonal. The read picture is the frame in
        which the hands are level. Sim, chained test of 12/19: four different faces on 24 of 32 boxes."""
        from g1_box_flip.perception.label_check import decide

        hz = 0.0625
        nom = BoxEstimate(True, np.array([_RX, 0.0, self.table_z + hz]), 0.0, np.array([0.125, 0.125, 0.125]), self.table_z, 0, "nominal")
        faces = []
        for i in range(4):
            last = i == 3
            rgb, hires, quad, rec = self.run_show_vla(nom, last)
            if rgb is None:  # the policy did not start or the hands never met the box: once more
                print(f"show {i + 1}: no read, once more", flush=True)
                if rec:
                    rec.close(False, executor="vla")
                rgb, hires, quad, rec = self.run_show_vla(nom, last)
            if rec:
                rec.close(rgb is not None, executor="vla")
            if rgb is None:
                print(f"show {i + 1}: no read again, stopping", flush=True)
                break
            faces.append(self.capture(f"side{i + 1}", rgb, quad=quad, hires=hires, frames=self._pop_show_frames()))
            if self.early_reject and not last and any("reads" in f for f in faces):
                early = decide(self.label_reads(faces), n_faces=4, catalog=self.catalog)
                if early["decision"] == "reject":
                    print(f"face {len(faces)}: {early['why']}; skipping the other faces", flush=True)
                    break
        faces = self._finish(faces)
        if self.decision and self.act_on_decision and self.decision["decision"] == "accept" and self.decision.get("tag"):
            self.acted = "point" if self.point_at_tag(self.decision["part_no"], nom) else None
        return faces

    def _finish(self, faces: list[dict]) -> list[dict]:
        self.decision = None
        if any("reads" in f for f in faces):
            from g1_box_flip.perception.label_check import decide

            self.reads = self.label_reads(faces)
            self.decision = decide(self.reads, n_faces=4, catalog=self.catalog)
            if self.decision["decision"] == "unsure":
                self.decision = _accept_on_part_digits(self.reads, self.catalog) or self.decision
            t = self.decision.get("tag")
            tag = f", tag {t['id']} ({t['destination']})" if t else ""
            print(f"DECISION {self.decision['decision']}{tag}: {self.decision['why']}", flush=True)
            if not getattr(self, "handed_over", None):  # handed over from the hands: said when that began
                self.say({"accept": "match", "reject": "mismatch"}.get(self.decision["decision"]))
        self._save_json(faces)
        return faces

    def _save_json(self, faces: list[dict]) -> None:
        with open(os.path.join(self.out_dir, "routine.json"), "w") as f:
            json.dump({"faces": faces, "log": self.log, "reads": getattr(self, "reads", None), "decision": self.decision,
                       "acted": getattr(self, "acted", None), "tags": self.tags},
                      f, indent=1, default=float)

    # ---- the routine ----------------------------------------------------------------------
    def run(self, mode: str = "show") -> list[dict]:
        """mode "show": one grasp per face (docs/show_face.md, the 70 cm desk); "pushpull": push the box
        into view, read, pull it back, rotate (needs a table near pelvis height)."""
        if mode == "show":
            return self.run_show_routine()
        faces = []  # the four side faces only: the spec puts no label on the top or the bottom
        # Turn direction per gripper arm (configs/sim.yaml, primitives.rotate.routine_turn).
        turn = "rotate_" + getattr(CFG.primitives.rotate.routine_turn, CFG.robot.hand_side)
        sgn = -1.0 if turn == "rotate_cw" else 1.0
        turned = lambda b, a: _turned(b, a) if sgn > 0 else _turned(a, b)  # noqa: E731  (in the turn direction)
        if getattr(CFG.primitives.rotate, "to_landmark", False):
            # landmark rotations: the box must stop at a 45 deg landmark (square or diagonal, +-12 deg) after
            # turning at least 5 deg the commanded way; a stroke from just short of a landmark is short
            def rot_ok(b, a):
                off = abs(a.yaw) % (math.pi / 4)
                at_landmark = min(off, math.pi / 4 - off) < math.radians(12)
                return at_landmark and turned(b, a) > math.radians(5) and _moved(b, a) < 0.06
        else:
            rot_ok = lambda b, a: math.radians(15) < turned(b, a) < math.radians(70) and _moved(b, a) < 0.06  # noqa: E731
        straight_ok = lambda b, a: abs(a.yaw) < math.radians(6) and _slid(b, a) < 0.05  # noqa: E731
        last_read = None
        for i in range(4):
            est, _ = self.estimate(f"face {i + 1}")
            est = self.recentre(est)
            if est.ok and abs(est.yaw) > math.radians(3):
                est = self.do("straighten", est, straight_ok)
            # A non-square box shows its other side length toward the robot after a quarter turn. If the
            # depth is still the one of the face just read, a stroke went wrong (e.g. the box slid and the
            # turn is unknown mod 90 deg) and the same face pair is in front: turn on (12/17, left gripper).
            for _ in range(2):
                if not (last_read is not None and est.ok and _same_pair(last_read, est)):
                    break
                print(f"face {i + 1}: same face pair as the last reading (depth {est.size[0]:.3f} m), turning on", flush=True)
                for _ in range(2):
                    est = self.do(turn, self.recentre(est), rot_ok)
                est = self.recentre(est)
                if est.ok and abs(est.yaw) > math.radians(3):
                    est = self.do("straighten", est, straight_ok)
            for attempt in range(2):  # push (again) until the near face is in the view zone
                est = self.do("push", est, lambda b, a: (_near_face_x(a) > VIEW_NEAR_FACE[0] - 0.02
                                                         and abs(a.yaw) < math.radians(10) and _slid(b, a) < 0.05))
                if est.ok and _near_face_x(est) > VIEW_NEAR_FACE[0] - 0.02:
                    break
            if est.ok and abs(est.yaw) > math.radians(10):  # read the face square-on
                est = self.do("straighten", est, lambda b, a: abs(a.yaw) < math.radians(6) and _slid(b, a) < 0.05)
            est, rgb = self.estimate(f"read face {i + 1}")
            faces.append(self.capture(f"side{i + 1}", rgb, est))
            last_read = est if est.ok else last_read
            early = None
            if self.early_reject and i < 3 and any("reads" in f for f in faces):
                from g1_box_flip.perception.label_check import decide

                early = decide(self.label_reads(faces), n_faces=4, catalog=self.catalog)
                early = early if early["decision"] == "reject" else None
            est = self.do("pull", est, lambda b, a: (a.center[0] < NEAR_ZONE[1] + 0.03
                                                     and abs(a.yaw) < math.radians(10) and _slid(b, a) < 0.05))
            if early is not None:  # more faces cannot make disagreeing labels agree
                print(f"face {i + 1}: {early['why']}; skipping the other faces", flush=True)
                break
            if i == 3:
                break
            # Sum the turn stroke by stroke: the depth estimate gives the yaw only mod 90 deg, so a total
            # read from the final yaw is ambiguous (two 55 deg strokes read as -70 deg; a square box was
            # then turned a third time and the routine read two faces twice, 12/17).
            prev, total = est, 0.0
            for _ in range(2):
                est = self.do(turn, self.recentre(est), rot_ok)
                if est.ok and prev.ok and _moved(prev, est) < 0.06:  # a stroke that threw the box: turn unknown
                    total += turned(prev, est)
                prev = est
            # the next straighten squares the box to the nearest face: below ~55 deg in total that is
            # still the face just read, so one more stroke (the footprint check above catches the rest)
            if est.ok and total < math.radians(55):
                est = self.do(turn, self.recentre(est), rot_ok)
        return self._finish(faces)

SHOW_INSTRUCTION = "show the next side face of the box to the camera"
REJECT_XY = (0.33, 0.15)   # where a rejected box is slid to: ahead, and sideways toward the gripper arm [m]
RECOVER_TRIES = 8      # scripted routine: tries before it gives up on a refused show
RECOVER_WAIT_S = 3.0   # time for the operator to move the box between tries [s]
SHOW_VLA_HORIZON_S = 10.0   # longest show with the policy [s]
SHOW_VLA_START_STEPS = 120  # the arms have to leave the ready pose within this many steps (4 s)
SHOW_VLA_READ_STEP = 90     # steps after the arms left ready (about step 8) at which the picture is taken: the
                            # demonstrations hold the box square and still in steps 84-113 (84-94 when trained with --cut 90:110: use 80)
SHOW_VLA_HAND_BIAS = 0.018  # left palm x - right palm x while a square box is held [m] (sim demos and robot recording 12/19: 0.016-0.020)
SHOW_VLA_READ_WINDOW = (40, 130)  # steps after the arms left ready in which the read is looked for
SHOW_VLA_END_STEPS = (120, 145)  # earliest / latest end of a show, in steps after the arms left ready
SHOW_VLA_REST_RAD = 0.04
SHOW_VLA_RETURN_S = 1.0
SHOW_VLA_APART_MAX = 0.24  # palm separation at the read minus the box width: 0.21-0.22 m on a square box
SHOW_VLA_READ_STILL = 4     # steps into a pause of the arms at which the picture is taken
KEY_ADJ_MIN_COS = 0.2  # a side face is read beside the shown one when the camera sees it this squarely (at 45 deg: 0.22 and 0.27, an attempt only)
KEY_NEAR_MAX = 4  # most extra frames of the shown face read when its first read is incomplete
SHOW_VLA_BANK_WINDOW = (40, 150)  # steps after the arms left ready in which key frames are kept (the turn out comes last: 12/20 recording)
DEFAULT_CATALOG = os.path.join(os.path.dirname(__file__), "..", "..", "..", "configs", "catalog.yaml")
RECENTRE_X_MARGIN = 0.03   # box centre beyond the rotation zone by more than this: pull back before turning [m]
RECENTRE_Y = 0.06          # ... or this far off the centre line [m]
GUARD_DY = 0.06            # VLA depth guard: max sideways slide of the box during one primitive [m]
GUARD_SIZE_TOL = 0.03  # an estimate whose size differs more than this from the box's is not trusted [m]
GUARD_X = (0.14, 0.52)     # box centre x the arms can still work with [m]
GUARD_TURN = math.radians(20)  # max turn during a push or pull


def _slid(b: BoxEstimate, a: BoxEstimate) -> float:
    """Sideways (y) displacement between two estimates."""
    return abs(float(a.center[1] - b.center[1]))


def _moved(b: BoxEstimate, a: BoxEstimate) -> float:
    return float(np.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]))


def move_hint(est: BoxEstimate) -> str:
    """Where the operator should move the box so that it is back on the spot (robot's left is +y)."""
    dx, dy = 100 * (float(est.center[0]) - _RX), 100 * float(est.center[1])
    parts = []
    if abs(dx) >= 1:
        parts.append(f"{abs(dx):.0f} cm {'toward the robot' if dx > 0 else 'away from the robot'}")
    if abs(dy) >= 1:
        parts.append(f"{abs(dy):.0f} cm to the robot's {'right' if dy > 0 else 'left'}")
    return ("Move the box " + " and ".join(parts) + ".") if parts else "Put the box down again on the spot, a corner toward the robot."


def _wrap90(a: float) -> float:
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _turned(b: BoxEstimate, a: BoxEstimate) -> float:
    """Counter-clockwise turn between two estimates, assuming less than 90 deg (mod 90 like the box)."""
    d = (a.yaw - b.yaw) % (math.pi / 2)
    return d if d < math.radians(80) else d - math.pi / 2


def _same_pair(read: BoxEstimate, now: BoxEstimate, min_diff: float = 0.025) -> bool:
    """True if a non-square box shows the same pair of faces toward the robot as at `read` (both
    estimates near square: size[0] is the depth). Square boxes (sides within min_diff): always False."""
    diff = abs(float(read.size[0] - read.size[1]))
    return diff > min_diff and abs(float(now.size[0] - read.size[0])) < diff / 2


def _near_face_x(e: BoxEstimate) -> float:
    return float(e.center[0] - e.size[0] / 2) if e.ok else -1.0


def _est_vec(e: BoxEstimate) -> np.ndarray:
    return np.r_[e.center, e.yaw, e.size].astype(np.float32)


def _rate_sleep(t_next: float) -> float:
    now = time.perf_counter()
    if t_next > now:
        time.sleep(t_next - now)
    return t_next + 1.0 / FPS
