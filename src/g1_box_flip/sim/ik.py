"""Batched dual-arm differential IK on the G1 palm links (Isaac Lab 3.0 API)."""
from __future__ import annotations

import torch
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import quat_apply, subtract_frame_transforms

from .assets import ARM_JOINTS

PALM_BODIES = ("left_hand_palm_link", "right_hand_palm_link")


class DualArmIK:
    """Maps palm-link pose targets (in the robot root frame) to the 14 arm joint targets."""

    def __init__(self, robot, num_envs: int, device: str, lambda_val: float = 0.05):
        self.robot = robot
        cfg = DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=False, ik_method="dls", ik_params={"lambda_val": lambda_val}
        )
        self.ctrl = [DifferentialIKController(cfg, num_envs=num_envs, device=device) for _ in range(2)]
        names = robot.joint_names
        self.arm_ids = [names.index(j) for j in ARM_JOINTS]  # 14, Unitree order
        self.side_ids = [self.arm_ids[:7], self.arm_ids[7:]]
        # The targets are for the Dex3 palm-link frame = wrist_yaw_link + (0.0415, +-0.003, 0), same
        # orientation. A robot without that link (Dex1 / bare wrist) is measured at its wrist + offset.
        if all(b in robot.body_names for b in PALM_BODIES):
            self.body_ids = [robot.body_names.index(b) for b in PALM_BODIES]
            self.palm_off = None
        else:
            self.body_ids = [robot.body_names.index(b) for b in ("left_wrist_yaw_link", "right_wrist_yaw_link")]
            self.palm_off = torch.tensor([[0.0415, 0.003, 0.0], [0.0415, -0.003, 0.0]], device=device)
        offset = 0 if robot.is_fixed_base else 1
        self.jac_body_ids = [b - 1 + offset for b in self.body_ids]
        limits = robot.data.soft_joint_pos_limits.torch[0, self.arm_ids]
        self.q_lo, self.q_hi = limits[:, 0], limits[:, 1]

    def palm_poses_b(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Current palm poses in the root frame: (pos (N,2,3), quat_xyzw (N,2,4))."""
        root = self.robot.data.root_pose_w.torch
        out_p, out_q = [], []
        for s, b in enumerate(self.body_ids):
            ee = self.robot.data.body_pose_w.torch[:, b]
            p, q = subtract_frame_transforms(root[:, 0:3], root[:, 3:7], ee[:, 0:3], ee[:, 3:7])
            if self.palm_off is not None:
                p = p + quat_apply(q, self.palm_off[s].expand_as(p))
            out_p.append(p)
            out_q.append(q)
        return torch.stack(out_p, 1), torch.stack(out_q, 1)

    def compute(self, target_pos_b: torch.Tensor, target_quat_b: torch.Tensor) -> torch.Tensor:
        """target_*: (N, 2, 3) / (N, 2, 4) for [left, right]. Returns (N, 14) arm joint targets."""
        pos, quat = self.palm_poses_b()
        jac_all = self.robot.data.body_link_jacobian_w.torch
        q = self.robot.data.joint_pos.torch
        out = []
        for s in range(2):
            joint_cols = [j + self.robot.num_base_dofs for j in self.side_ids[s]]
            jac = jac_all[:, self.jac_body_ids[s], :, :][:, :, joint_cols]
            self.ctrl[s].set_command(torch.cat([target_pos_b[:, s], target_quat_b[:, s]], dim=-1))
            out.append(self.ctrl[s].compute(pos[:, s], quat[:, s], jac, q[:, self.side_ids[s]]))
        q_des = torch.cat(out, dim=-1)
        return torch.clamp(q_des, self.q_lo, self.q_hi)
