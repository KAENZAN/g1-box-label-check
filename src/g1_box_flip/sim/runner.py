"""Shared episode machinery for demo generation and closed-loop policy evaluation.

Create inside `launch_simulation(...)`. All poses returned are in the robot root (pelvis) frame.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from isaaclab.utils import instantiate
import warp as wp
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul

import isaaclab.sim as sim_utils
from g1_box_flip.kinematics import NOMINAL_ARM_Q, G1ArmKinematics, quat_xyzw_to_mat
from g1_box_flip.sim_config import CFG

from . import scene as S
from .ik import DualArmIK
from .randomize import VisualRandomizer
from .yaw_expert import tilt_of, yaw_of
from ..robot.ik_cfg import ik_body_kw

from .constants import (  # noqa: F401  (re-exported)
    INSTRUCTIONS,
    NEAR_ZONE,
    PHYSICS_HZ,
    PLANAR_INSTRUCTIONS,
    SHOW_INSTRUCTIONS,
    STRAIGHTEN_INSTRUCTION,
    TILT_INSTRUCTION,
    VIEW_NEAR_FACE,
)


@dataclass
class EpisodeSpec:
    var: torch.Tensor  # (N,) box variant index
    size: torch.Tensor  # (N,3)
    direction: torch.Tensor  # (N,) +1 ccw / -1 cw
    mag: torch.Tensor  # (N,) stroke magnitude [rad]
    ready_pos: torch.Tensor  # (N,2,3)
    ready_quat: torch.Tensor  # (N,2,4)
    start: torch.Tensor  # (N,7) box pose after settling
    vis: dict
    dyn: dict
    primitive: str = "yaw"
    target: torch.Tensor | None = None  # push/pull: desired box-centre x at the end
    show_first: torch.Tensor | None = None  # show: (N,) bool, the box starts near square (first face)
    show_last: torch.Tensor | None = None  # show: (N,) bool, no turn out after the read (last face)

    @property
    def delta(self) -> torch.Tensor:
        return self.direction * self.mag

    def instructions(self) -> list[str]:
        if self.primitive == "show":
            return [SHOW_INSTRUCTIONS[bool(x)] for x in self.show_last.tolist()]
        if self.primitive == "tilt":
            return [TILT_INSTRUCTION] * len(self.direction)
        if self.primitive == "straighten":
            return [STRAIGHTEN_INSTRUCTION] * len(self.direction)
        if self.primitive in PLANAR_INSTRUCTIONS:
            return [PLANAR_INSTRUCTIONS[self.primitive]] * len(self.direction)
        return [INSTRUCTIONS[float(d)] for d in self.direction.tolist()]


class BoxSimRunner:
    def __init__(self, sim_cfg, num_envs: int, fps: int = 30, seed: int = 0, randomize: bool = True,
                 dyn_randomize: bool = False, cam_jitter: tuple[float, float] = (0.0, 0.0), overview: bool = False,
                 mass_range: tuple[float, float] = (0.2, 0.8), hand_friction: float | None = None,
                 table_dz: float = 0.0, lateral: float = 0.02, depth: bool = False,
                 label_seed: int | None = None, clutter: int = 0, text_labels: dict | None = None,
                 hires_head: bool = False):
        """dyn_randomize: per-episode box mass/friction. cam_jitter: (pos [m], rot [rad]) half-ranges of
        a per-episode head-camera pose offset, to cover the unknown real camera mount.
        table_dz: half-range [m] of a per-episode table height change relative to the pelvis (done by
        moving the fixed robot base; on site the gantry height sets it). lateral: half-range [m] of the
        box's lateral (y) placement."""
        self.n, self.fps = num_envs, fps
        self.decim = PHYSICS_HZ // fps
        self.sim = sim_utils.SimulationContext(sim_cfg)
        self.sim.set_camera_view([1.6, 1.2, 1.6], [0.2, 0.0, 0.8])
        cfg_cls = S._build_scene_cfg(overview=overview, depth=depth, label_seed=label_seed, clutter=clutter,
                                     text_labels=text_labels, hires_head=hires_head)
        self.scene = instantiate(cfg_cls(num_envs=num_envs, env_spacing=3.0))
        self.sim.reset()
        self.dev = self.sim.device
        self.robot, self.cam = self.scene["robot"], self.scene["head_cam"]
        self.overview_cam = self.scene["overview_cam"] if overview else None
        self.boxes = [self.scene[f"box{i}"] for i in range(S.NUM_BOX_VARIANTS)]
        self.sizes_all = torch.tensor(S.BOX_SIZES, device=self.dev)
        self.ik_meas = DualArmIK(self.robot, num_envs, self.dev)  # measurement helpers + arm joint ids
        self.arm_ids = self.ik_meas.arm_ids
        self.kin = G1ArmKinematics()
        self.origins = self.scene.env_origins
        self.root_off = torch.tensor([0.0, 0.0, S.PELVIS_Z], device=self.dev).repeat(num_envs, 1)  # (N,3)
        self.table_dz, self.lateral = table_dz, lateral
        # standing distance: the table edge is table.front_x + [table_dx_closer, table_dx_farther] ahead of the pelvis [m]
        self.table_dx_range = (-float(getattr(CFG.randomization, "table_dx_closer", 0.0)), float(getattr(CFG.randomization, "table_dx_farther", 0.0)))
        self.table_dx = max(abs(v) for v in self.table_dx_range)
        self.root_pose0 = self.robot.data.default_root_pose.torch.clone()  # (N,7) env-local
        self.randomize = randomize
        self.randomizer = VisualRandomizer(num_envs, S.NUM_BOX_VARIANTS, seed=seed, clutter=clutter,
                                           table_top_z=S.TABLE_TOP_Z)
        self.q_all = self.robot.data.default_joint_pos.torch.clone()
        self.var = torch.zeros(num_envs, dtype=torch.long, device=self.dev)
        self.arm_kp0 = self.robot.data.default_joint_stiffness.torch[:, self.arm_ids].clone()
        self.arm_kd0 = self.robot.data.default_joint_damping.torch[:, self.arm_ids].clone()
        self.table_z_b = torch.full((num_envs,), S.TABLE_TOP_Z - S.PELVIS_Z, device=self.dev)  # (N,) pelvis frame
        self.table_front_b = torch.full((num_envs,), S.TABLE_FRONT_X, device=self.dev)  # (N,) table edge ahead of the pelvis
        self.dyn_randomize, self.cam_jitter, self.mass_range = dyn_randomize, cam_jitter, mass_range
        if hand_friction is not None:
            # rubber-like hands (on the real robot: anti-slip gloves); applies to all robot shapes
            mats = wp.to_torch(self.robot.root_view.get_material_properties()).clone()
            mats[..., 0] = hand_friction
            mats[..., 1] = 0.9 * hand_friction
            self.robot.root_view.set_material_properties(wp.from_torch(mats.contiguous()),
                                                         wp.from_torch(torch.arange(num_envs, dtype=torch.int32)))
        # nominal head-camera pose (head is fixed: base is fixed and waist joints are held)
        self.d435_id = self.robot.body_names.index("d435_link")
        self.cam_local_pos = torch.zeros(num_envs, 3, device=self.dev)
        self.cam_local_q_ros = torch.tensor(S._ROS_CAM_IN_XFWD_LINK, device=self.dev,
                                            dtype=torch.float32).repeat(num_envs, 1)
        self.scene.update(self.sim.get_physics_dt())
        self.cam_pos0 = self.cam.data.pos_w.torch.clone()
        self.cam_quat0 = self.cam.data.quat_w_ros.torch.clone()

    # ---- randomisation -------------------------------------------------------------------
    def _randomize_dynamics(self) -> dict:
        n = self.n
        info = {}
        for b in self.boxes:
            mats = wp.to_torch(b.root_view.get_material_properties()).clone()  # (N, shapes, 3) on CPU
            f_lo, f_hi = CFG.randomization.box_friction
            mu_s = f_lo + (f_hi - f_lo) * torch.rand(n)
            mats[..., 0] = mu_s[:, None]
            mats[..., 1] = (0.8 + 0.15 * torch.rand(n))[:, None] * mu_s[:, None]
            b.root_view.set_material_properties(wp.from_torch(mats.contiguous()),
                                                wp.from_torch(torch.arange(n, dtype=torch.int32)))
            lo, hi = self.mass_range
            mass = (lo + (hi - lo) * torch.rand(n, 1, device=self.dev)).float()
            b.set_masses_index(masses=mass, body_ids=torch.tensor([0], device=self.dev),
                               env_ids=torch.arange(n, device=self.dev))
            info.setdefault("mu_s", []).append(mu_s.to(self.dev))
            info.setdefault("mass", []).append(mass[:, 0])
        return {k: torch.stack(v) for k, v in info.items()}  # (variants, N)

    def _move_base(self):
        """Raise/lower the fixed base: the table top moves by -dz in the pelvis frame."""
        n, dev = self.n, self.dev
        dz = self.table_dz * (2 * torch.rand(n, device=dev) - 1)
        # how close the robot stands: the table edge is front_x + dx ahead of the pelvis (the base moves back by dx)
        lo, hi = self.table_dx_range
        dx = lo + (hi - lo) * torch.rand(n, device=dev)
        pose = self.root_pose0.clone()
        pose[:, 2] += dz
        pose[:, 0] -= dx
        self.root_off[:, 0] = -dx
        self.table_front_b = S.TABLE_FRONT_X + dx
        pose[:, :3] += self.origins
        self.robot.write_root_pose_to_sim_index(root_pose=pose)
        self.root_off[:, 2] = S.PELVIS_Z + dz
        self.table_z_b = S.TABLE_TOP_Z - self.root_off[:, 2]
        self.base_dz = dz
        # The head camera is a child of d435_link and follows the base when rendered. (Its cached
        # cam.data.pos_w does not; use cam_T_base(). Setting its *world* pose here, as an earlier version
        # did, used the parent's pre-move transform: the rendered camera then sat (dz - previous dz) off.)

    def _jitter_camera(self):
        """Per-episode camera mount error, set as the camera's pose relative to d435_link."""
        dp, dr = self.cam_jitter
        n, dev = self.n, self.dev
        pos = dp * (2 * torch.rand(n, 3, device=dev) - 1)
        rpy = dr * (2 * torch.rand(n, 3, device=dev) - 1)
        # The venue photos put the camera up to ~7 cm higher above the table and ~4 deg steeper than the model
        # (12/19): a one-sided extra range, straight up in the world and pitch down, on top of the jitter.
        u = torch.rand(n, device=dev)  # one draw for both: in the photos the higher camera is also the steeper one
        up = float(getattr(CFG.randomization, "camera_up_extra", 0.0)) * u
        p0 = math.radians(float(getattr(CFG.randomization, "camera_nominal_pitch_deg", 47.6)))
        pos[:, 0] -= up * math.sin(p0)  # world up, written in the pitched camera link (x along the view, z up)
        pos[:, 2] += up * math.cos(p0)
        rpy[:, 0] -= float(getattr(CFG.randomization, "camera_pitch_down_extra", 0.0)) * u
        dq = quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])
        q0 = torch.tensor(S._ROS_CAM_IN_XFWD_LINK, device=dev, dtype=torch.float32).repeat(n, 1)
        self._set_cam_local(pos, quat_mul(q0, dq))  # small rotation in the camera (ros) frame

    def _set_cam_local(self, pos: torch.Tensor, q_ros: torch.Tensor):
        from isaaclab.utils.math import convert_camera_frame_orientation_convention

        q_gl = convert_camera_frame_orientation_convention(q_ros, origin="ros", target="opengl")
        self.cam._view.set_local_poses(wp.from_torch(pos.contiguous(), dtype=wp.vec3f),
                                       wp.from_torch(q_gl.contiguous(), dtype=wp.vec4f))
        self.cam_local_pos, self.cam_local_q_ros = pos.clone(), q_ros.clone()

    # ---- low-level -----------------------------------------------------------------------
    def solve_ik(self, tgt_p, tgt_q, q_prev, iters=30, track: bool | None = None, body: bool = True, slide: bool = True):
        """track (default: iters <= 30, i.e. following a moving target each control step): no joint moves
        more than robot.max_joint_speed / fps from q_prev, so the solution stays on its branch."""
        p = tgt_p.cpu().numpy().astype(np.float64)
        R = quat_xyzw_to_mat(tgt_q.cpu().numpy().astype(np.float64))
        track = iters <= 30 if track is None else track
        max_dq = float(CFG.robot.max_joint_speed) / self.fps if track else None
        return self.kin.solve_batch(p, R, q_prev, iters=iters, max_dq=max_dq, **(ik_body_kw(slide) if body else {}))

    def limit_arm(self, q_arm) -> torch.Tensor:
        """q_arm moved toward from the last arm target by at most robot.max_joint_speed / fps per joint, the
        direction kept (the real robot's command shaper does the same)."""
        q = torch.as_tensor(q_arm, device=self.dev, dtype=self.q_all.dtype)
        prev = self.q_all[:, self.arm_ids]
        d = q - prev
        lim = float(CFG.robot.max_joint_speed) / self.fps
        scale = (d.abs().max(-1, keepdim=True).values / lim).clamp(min=1.0)
        return prev + d / scale

    def step(self, q_arm: torch.Tensor | np.ndarray | None = None, render: bool = True) -> torch.Tensor:
        """Hold the arm targets (rate-limited, see limit_arm) for one control period (decimation physics
        steps); returns the arm targets applied."""
        if q_arm is not None:
            self.q_all[:, self.arm_ids] = self.limit_arm(q_arm)
        for k in range(self.decim):
            self.robot.set_joint_position_target_index(target=self.q_all)
            self.scene.write_data_to_sim()
            self.sim.step(render=render and k == self.decim - 1)
            self.scene.update(self.sim.get_physics_dt())
        return self.q_all[:, self.arm_ids].clone()

    def nudge_box(self, env_ids: torch.Tensor, dxy: torch.Tensor):
        """Move the active box of env_ids by dxy (K,2) [m] on the table (a bump during the approach)."""
        for b_i, b in enumerate(self.boxes):
            sel = env_ids[self.var[env_ids] == b_i]
            if len(sel) == 0:
                continue
            pose = b.data.root_pose_w.torch[sel].clone()
            pose[:, :2] += dxy[(self.var[env_ids] == b_i)]
            b.write_root_pose_to_sim_index(root_pose=pose, env_ids=sel)
            b.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(sel), 6, device=self.dev), env_ids=sel)

    def rgb(self) -> torch.Tensor:
        return self.cam.data.output["rgb"][..., :3]

    def depth(self) -> torch.Tensor:
        """(N,H,W) metres along the optical axis (needs depth=True)."""
        return self.cam.data.output["distance_to_image_plane"][..., 0]

    def cam_T_base(self) -> torch.Tensor:
        """(N,4,4) head-camera (ROS optical frame) pose in the pelvis frame: d435_link pose from the
        articulation, composed with the camera's pose relative to the link (nominal + jitter)."""
        lp = self.robot.data.body_pos_w.torch[:, self.d435_id] - self.origins - self.root_off
        lq = self.robot.data.body_quat_w.torch[:, self.d435_id].cpu().numpy().astype(np.float64)  # xyzw
        cq = self.cam_local_q_ros.cpu().numpy().astype(np.float64)
        R_l = torch.tensor(quat_xyzw_to_mat(lq), device=self.dev, dtype=torch.float32)
        R_c = torch.tensor(quat_xyzw_to_mat(cq), device=self.dev, dtype=torch.float32)
        T = torch.eye(4, device=self.dev).repeat(self.n, 1, 1)
        T[:, :3, :3] = R_l @ R_c
        T[:, :3, 3] = lp + (R_l @ self.cam_local_pos[:, :, None])[:, :, 0]
        return T

    def overview_rgb(self) -> torch.Tensor:
        return self.overview_cam.data.output["rgb"][..., :3]

    def set_overview_view(self, eye, target):
        """eye/target in the env frame (robot base on the floor at the env origin)."""
        e = torch.tensor(eye, device=self.dev, dtype=torch.float32).expand(self.n, 3) + self.origins
        t = torch.tensor(target, device=self.dev, dtype=torch.float32).expand(self.n, 3) + self.origins
        self.overview_cam.set_world_poses_from_view(e, t)

    def arm_q(self) -> torch.Tensor:
        return self.robot.data.joint_pos.torch[:, self.arm_ids].clone()

    def box_pose(self) -> torch.Tensor:
        p = torch.zeros(self.n, 7, device=self.dev)
        for b_i, b in enumerate(self.boxes):
            m = self.var == b_i
            p[m] = b.data.root_pose_w.torch[m]
        p[:, :3] -= self.origins + self.root_off
        return p

    # ---- episode reset ---------------------------------------------------------------------
    def reset(self, primitive: str = "yaw", yaw_span_deg: float | None = None,
              yaw_start_deg: tuple[float, float] | None = None, yaw_dir: str = "both") -> tuple[EpisodeSpec, np.ndarray]:
        """Randomise and reset all envs. Returns the spec and the ready-pose arm command (N,14)."""
        n, dev = self.n, self.dev
        vis = self.randomizer.apply() if self.randomize else {}
        dyn = self._randomize_dynamics() if self.dyn_randomize else {}
        if self.table_dz > 0 or self.table_dx > 0:
            self._move_base()
        if any(self.cam_jitter):
            self._jitter_camera()
        var = torch.randint(0, S.NUM_BOX_VARIANTS, (n,), device=dev)
        self.var = var
        size = self.sizes_all[var]
        if primitive == "yaw":
            p_ccw = {"both": 0.5, "ccw": 1.0, "cw": 0.0}[yaw_dir]
            direction = torch.where(torch.rand(n, device=dev) < p_ccw, 1.0, -1.0)  # +1 = ccw
            if getattr(CFG.primitives.rotate, "to_landmark", False):
                # Turn to the next 45 deg landmark (box square, or a corner toward the robot): the end of
                # the stroke is visible in the image. u = start angle along the turn direction (negative =
                # behind); half the episodes start near a landmark (as in the routine: square -> diagonal ->
                # square), half anywhere in [-52, 8] deg so a short or long previous turn is recovered.
                rc = CFG.primitives.rotate
                u_lo, u_hi = getattr(rc, "landmark_u", (-52.0, 8.0))
                p_near = float(getattr(rc, "landmark_p_near", 0.5))
                k = torch.randint(0, 2, (n,), device=dev).float()
                u_near = -45.0 * k + 6.0 * (2 * torch.rand(n, device=dev) - 1)
                u_any = u_lo + (u_hi - u_lo) * torch.rand(n, device=dev)
                u = torch.where(torch.rand(n, device=dev) < p_near, u_near, u_any)
                target = torch.where(u < -8.0, 0.0, 45.0)
                mag = torch.deg2rad(target - u)
                phi_start = direction * torch.deg2rad(u)
            else:
                lo_s, hi_s = CFG.primitives.rotate.stroke
                mag = torch.deg2rad(lo_s + (hi_s - lo_s) * torch.rand(n, device=dev))
                # start face angle so that the stroke ends within +-45 deg (reachable)
                lo, hi = yaw_start_deg if yaw_start_deg is not None else tuple(CFG.primitives.rotate.start)
                phi_start = -direction * torch.deg2rad(lo + (hi - lo) * torch.rand(n, device=dev))
        elif primitive == "straighten":
            # box 3-40 deg off square; turn it back so a face points at the robot (the push needs < ~12 deg)
            sgn = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0)
            lo_s, hi_s = CFG.primitives.straighten.start
            phi_start = sgn * torch.deg2rad(lo_s + (hi_s - lo_s) * torch.rand(n, device=dev))
            direction = -sgn
            mag = phi_start.abs()
        elif primitive == "show":
            # one grasp per face (docs/show_face.md). Turn direction by gripper side, as in the routine. The
            # box starts near square (the first face of a box, any angle up to 40 deg) or resting on the
            # diagonal where the last show left it (+-14 deg); a quarter of the shows are the last face.
            d = -1.0 if CFG.raw["primitives"]["rotate"]["routine_turn"][CFG.robot.hand_side] == "cw" else 1.0
            direction = torch.full((n,), d, device=dev)
            show_first = torch.rand(n, device=dev) < 0.3
            show_last = torch.rand(n, device=dev) < 0.25
            near_sq = torch.deg2rad(40.0 * (2 * torch.rand(n, device=dev) - 1))
            on_diag = -d * torch.deg2rad(45.0 + 14.0 * (2 * torch.rand(n, device=dev) - 1))
            phi_start = torch.where(show_first, near_sq, on_diag)
            mag = torch.where(show_last, 0.0, math.pi / 4)  # the turn out
        elif primitive == "tilt":
            direction = torch.ones(n, device=dev)
            mag = torch.deg2rad(35 + 15 * torch.rand(n, device=dev))  # tilt angle
            phi_start = torch.deg2rad(15 * (2 * torch.rand(n, device=dev) - 1))  # roughly facing the robot
        elif primitive in ("push", "pull"):
            direction = torch.ones(n, device=dev)
            mag = torch.zeros(n, device=dev)
            # a face roughly toward the robot; after a push the box is squared, so pulls start near 0
            span = yaw_span_deg if yaw_span_deg is not None else (CFG.primitives.push.start_yaw if primitive == "push" else CFG.primitives.pull.start_yaw)
            phi_start = torch.deg2rad(span * (2 * torch.rand(n, device=dev) - 1))
        else:
            raise ValueError(primitive)
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=dev)  # noqa: E731
        k_face = torch.randint(0, 4, (n,), device=dev)
        box_yaw = phi_start + (math.pi / 2) * k_face
        hd = torch.where(torch.remainder(k_face, 2) == 0, size[:, 0], size[:, 1]) / 2  # half-depth toward the robot
        target = None
        if primitive == "push":
            cx, target = u(*NEAR_ZONE), u(*VIEW_NEAR_FACE) + hd
        elif primitive == "pull":
            cx, target = u(*VIEW_NEAR_FACE) + hd, u(*NEAR_ZONE)
        else:
            cx = u(*CFG.workspace.rotate_center_x)
        lat = self.lateral
        if primitive == "pull":  # boxes that drifted sideways over earlier faces: the pull re-centres them
            lat = max(lat, CFG.primitives.pull.lateral)
        cy = lat * (2 * torch.rand(n, device=dev) - 1)
        if primitive == "show" or getattr(self, "place_show", False):
            # where a show put it down (primitives.show.home) or a person placed it: +-3 cm
            from .show_expert import SHOW_HOME

            sc = float(CFG.raw["primitives"]["show"].get("start_scatter", 0.03))  # how far from the reading spot the box is put down [m]
            cx, cy = u(SHOW_HOME[0] - sc, SHOW_HOME[0] + sc), u(SHOW_HOME[1] - sc, SHOW_HOME[1] + sc)
        cz = self.table_z_b + size[:, 2] / 2
        if getattr(self, "place_range", None) is not None:  # anywhere in (x lo, x hi, y lo, y hi): a box put down carelessly
            cx, cy = u(self.place_range[0], self.place_range[1]), u(self.place_range[2], self.place_range[3])
        if getattr(self, "place_xy", None) is not None:  # a fixed spot +-2 cm (e.g. the dial turn's reading distance)
            cx, cy = u(self.place_xy[0] - 0.02, self.place_xy[0] + 0.02), u(self.place_xy[1] - 0.02, self.place_xy[1] + 0.02)
        center_b = torch.stack([cx, cy, cz], -1)

        # Safe ready pose well above the table: joints are teleported here, so nothing may overlap.
        ready_z = self.table_z_b + 0.15
        jitter = 0.02 * (2 * torch.rand(n, 2, 3, device=dev) - 1)
        ready_pos = torch.stack(
            [torch.stack([torch.full_like(cx, 0.12), torch.full_like(cx, 0.24), ready_z], -1),
             torch.stack([torch.full_like(cx, 0.12), torch.full_like(cx, -0.24), ready_z], -1)], 1) + jitter
        zero = torch.zeros(n, device=dev)
        q_ready = quat_from_euler_xyz(zero, zero, zero)
        ready_quat = torch.stack([q_ready, q_ready], 1)

        self.q_all = self.robot.data.default_joint_pos.torch.clone()
        self.robot.write_joint_position_to_sim_index(position=self.q_all)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(self.q_all))
        for b_i, b in enumerate(self.boxes):  # park everything first
            park = torch.zeros(n, 7, device=dev)
            park[:, 0] = S.PARK_X
            park[:, 1] = -0.6 + 0.25 * b_i
            park[:, 2] = self.sizes_all[b_i, 2] / 2
            park[:, 6] = 1.0
            park[:, :3] += self.origins
            b.write_root_pose_to_sim_index(root_pose=park)
            b.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev))
        q_cmd, res = self.solve_ik(ready_pos, ready_quat, np.tile(NOMINAL_ARM_Q, (n, 1)), iters=300, body=False)
        if res.max() > 5e-3:
            print(f"WARN ready-pose IK residual max {res.max():.4f}", flush=True)
        self.q_all[:, self.arm_ids] = torch.tensor(q_cmd, device=dev, dtype=self.q_all.dtype)
        if self.dyn_randomize:
            # the arms start a little off the ready pose (the first command brings them back), and their PD
            # gains vary: the real arms' tracking differs from the sim's
            g, jq = CFG.randomization.arm_gain, CFG.randomization.arm_q_jitter
            self.q_all[:, self.arm_ids] += jq * (2 * torch.rand(n, len(self.arm_ids), device=dev) - 1)
            scale = 1 + g * (2 * torch.rand(n, len(self.arm_ids), device=dev) - 1)
            self.robot.write_joint_stiffness_to_sim_index(stiffness=self.arm_kp0 * scale, joint_ids=self.arm_ids)
            self.robot.write_joint_damping_to_sim_index(damping=self.arm_kd0 * scale.sqrt(), joint_ids=self.arm_ids)
        self.robot.write_joint_position_to_sim_index(position=self.q_all)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(self.q_all))
        for _ in range(5):
            self.step(render=False)

        box_q = quat_from_euler_xyz(zero, zero, box_yaw)
        for b_i, b in enumerate(self.boxes):
            ids = torch.nonzero(var == b_i).squeeze(-1)
            if len(ids) == 0:
                continue
            pose = torch.cat([center_b[ids] + self.root_off[ids] + self.origins[ids], box_q[ids]], -1)
            b.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            b.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(ids), 6, device=dev), env_ids=ids)
        for _ in range(10):
            self.step(render=False)
        # one rendered step so the first camera frame shows the new scene
        self.step(render=True)
        # report the mass/friction of each env's active box
        dyn_env = {k: v[var, torch.arange(n, device=dev)] for k, v in dyn.items()}
        spec = EpisodeSpec(var, size, direction, mag, ready_pos, ready_quat, self.box_pose(), vis, dyn_env, primitive,
                           target)
        if primitive == "show":
            spec.show_first, spec.show_last = show_first, show_last
        return spec, q_cmd

    def evaluate(self, spec: EpisodeSpec) -> dict[str, torch.Tensor]:
        end = self.box_pose()
        start = spec.start
        dyaw = torch.remainder(yaw_of(end[:, 3:]) - yaw_of(start[:, 3:]) + math.pi, 2 * math.pi) - math.pi
        target = spec.delta if spec.primitive in ("yaw", "straighten") else torch.zeros_like(spec.delta)
        yaw_err = torch.rad2deg((dyaw - target).abs())
        if spec.primitive in ("push", "pull"):
            tilt = torch.rad2deg(tilt_of(end[:, 3:]))
            dz = (end[:, 2] - start[:, 2]).abs()
            x_err = (end[:, 0] - spec.target).abs()
            target_y = start[:, 1]
            if spec.primitive == "pull":  # the pull also re-centres the box laterally
                from g1_box_flip.sim.planar_expert import pull_recenter
                target_y = start[:, 1] + pull_recenter(start[:, 1])
            dy = (end[:, 1] - target_y).abs()
            # the box must end squared to the robot (a face toward it), not necessarily at its start yaw
            align = torch.rad2deg(torch.remainder(yaw_of(end[:, 3:]) + math.pi / 4, math.pi / 2) - math.pi / 4).abs()
            if spec.primitive == "push":  # pushing squares the box up
                ok_yaw = align < 10
            else:  # pulling keeps the yaw
                ok_yaw = yaw_err < 10
            dy_tol = 0.03 if spec.primitive == "pull" else 0.05
            success = (x_err < 0.03) & (dy < dy_tol) & ok_yaw & (tilt < 5) & (dz < 0.015)
            return {"success": success, "x_err_cm": x_err * 100, "dy_cm": dy * 100, "yaw_err_deg": yaw_err, "align_deg": align,
                    "dyaw_deg": torch.rad2deg(dyaw), "tilt_deg": tilt, "dz_cm": dz * 100, "end_x": end[:, 0]}
        tilt = torch.rad2deg(tilt_of(end[:, 3:]))
        dz = (end[:, 2] - start[:, 2]).abs()
        dxy = (end[:, :2] - start[:, :2]).norm(dim=-1)
        align = torch.rad2deg(torch.remainder(yaw_of(end[:, 3:]) + math.pi / 4, math.pi / 2) - math.pi / 4).abs()
        success = (yaw_err < 10) & (tilt < 8) & (dz < 0.015) & (dxy < 0.05)
        if spec.primitive == "straighten":
            success = success & (align < 8)
        # Random strokes (rotate.to_landmark false): what the label-check routine needs is a turn of 25-55 deg
        # the right way, box not slid or tipped; the exact stroke cannot be seen in the image.
        turned = torch.rad2deg(dyaw * torch.sign(spec.delta))
        task_ok = (turned > 25) & (turned < 55) & (tilt < 8) & (dz < 0.015) & (dxy < 0.05)
        if spec.primitive == "yaw" and getattr(CFG.primitives.rotate, "to_landmark", False):
            # landmark rotations: the end is visible, so the bar is where the box stops: within 15 deg of
            # the target landmark (the routine squares the box up after every second rotation)
            task_ok = (yaw_err < 15) & (tilt < 8) & (dz < 0.015) & (dxy < 0.06)
        if spec.primitive == "straighten":
            task_ok = success
        return {"success": success, "task_ok": task_ok, "yaw_err_deg": yaw_err, "dyaw_deg": torch.rad2deg(dyaw), "tilt_deg": tilt,
                "dz_cm": dz * 100, "dxy_cm": dxy * 100, "align_deg": align}
