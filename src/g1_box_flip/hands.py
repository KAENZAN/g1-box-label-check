"""Contact geometry of the hands, per arm, for the scripted experts (pure Python + math).

All targets the experts send to IK are for the "palm frame" T of each arm: wrist_yaw_link + (0.0415,
+-0.003, 0) with the wrist's orientation (= Dex3's hand_palm_link = Dex1's hand_base_link origin), so
the IK and the arm kinematics are the same for every hand. In T: x along the hand (forward when the
hand points ahead), y to the arm's left, z up. Only where the hand touches the box changes.

Dimensions of Dex1-1 and the bare wrist are from Unitree's G1 + Dex1 USD (gripper closed); see
docs/design.md (hands).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from g1_box_flip.sim_config import CFG


@dataclass(frozen=True)
class HandGeom:
    name: str
    side_thick: float  # T origin to the squeeze contact surface, along the inward lateral normal [m]
    side_reach: float  # T origin to the squeeze contact centre along the hand's x axis [m]
    below: float  # lowest hand point below the T origin at zero pitch [m]
    tip_reach: float  # T origin to the hand's farthest point along x [m]
    max_pitch: float  # largest hand tilt (fingers down) the squeeze may use [rad]
    push_tips: tuple  # contact points used for pushing, (x, y, z) in T [m]
    tip_r: float  # rounding of those points [m]
    pull_max_x: float  # farthest squeeze contact x for pulling (checked with IK at the pull height) [m]
    push_pitch: float = math.radians(30.0)  # hand tilt (down) while pushing [rad]
    # Fingertip pinch (pinch_toe > 0): the hand keeps a fixed yaw, turned inward by pinch_toe, and pitch
    # pinch_pitch; only its inner fingertip (pinch_tip: x ahead of / y inward of the palm frame) touches the face.
    pinch_toe: float = 0.0
    pinch_pitch: float = 0.0
    pinch_tip: tuple = (0.0, 0.0)
    toe: float = 0.0  # squeeze: the hand is turned outward by this about the vertical so its contact line lies on the face [rad]


DEX3 = HandGeom("dex3", side_thick=0.05, side_reach=0.07, below=0.04, tip_reach=0.14, max_pitch=math.radians(30.0),
                push_tips=((0.16, 0.0, 0.029), (0.16, 0.0, -0.029)), tip_r=0.008, pull_max_x=0.37)
# Dex1-1 held closed: the side of the gripper housing (T x 0..0.074, |y| 0.035) squeezes; the two
# closed fingertips (T x 0.145, z +-0.014) push. The numbers live in configs/sim.yaml
# (robot.gripper_geometry) so another gripper can be measured and entered on site.
_gg = CFG.robot.gripper_geometry
DEX1 = HandGeom("dex1", side_thick=_gg.side_thick, side_reach=_gg.side_reach, below=_gg.below,
                tip_reach=_gg.tip_reach, max_pitch=math.radians(30.0),
                push_tips=((_gg.push_tip_x, 0.0, _gg.push_tip_z), (_gg.push_tip_x, 0.0, -_gg.push_tip_z)),
                tip_r=0.004, pull_max_x=_gg.pull_max_x,
                # pinch: the closed fingertips; y = the housing's half width, so the hand lying along a face just touches it
                pinch_toe=math.radians(float(getattr(CFG.robot, "pinch_toe_deg", 45.0))), pinch_pitch=math.radians(20.0),
                pinch_tip=(_gg.push_tip_x, _gg.side_thick))
# Bare wrist (wrist_yaw_link, ~6 cm long, ~6 cm across; its end face is at T x = 0): the side of the
# link squeezes near its end, the end face pushes. Reaches ~10 cm less than a hand.
BARE = HandGeom("bare", side_thick=0.028, side_reach=-0.015, below=0.03, tip_reach=0.0, max_pitch=math.radians(40.0),
                push_tips=((0.0, 0.0, 0.022), (0.0, 0.0, -0.022)), tip_r=0.006, pull_max_x=0.30)

# Unitree's fixed rubber hand (both arms; g1_29dof_rev_1_0.urdf, left_rubber_hand.STL): 13.2 cm long, cupped,
# the fingertips 3.5 cm further inward than the heel of the palm. Turned outward by 15.5 deg, the heel
# (T x 0.01) and the fingertips (T x 0.125) touch a flat face together: that line is the squeeze contact,
# 1.3 cm from the T origin, its middle 7.4 cm ahead. Lowest point 4.3 cm below T, the thumb 6.3 cm above.
RUBBER = HandGeom("rubber", side_thick=0.013, side_reach=0.074, below=0.043, tip_reach=0.132, max_pitch=math.radians(30.0),
                  push_tips=((0.128, 0.0, 0.015), (0.128, 0.0, -0.015)), tip_r=0.008, pull_max_x=0.37, toe=math.radians(15.5),
                  pinch_toe=math.radians(float(getattr(CFG.robot, "pinch_toe_deg", 45.0))), pinch_pitch=math.radians(20.0), pinch_tip=(0.125, 0.045))


def hand_pair(hand: str | None = None, hand_side: str | None = None) -> tuple[HandGeom, HandGeom]:
    """(left arm, right arm) geometry for the robot in configs/sim.yaml (or the arguments)."""
    hand = hand or CFG.robot.hand
    hand_side = hand_side or CFG.robot.hand_side
    if hand == "dex3":
        return DEX3, DEX3
    if hand == "rubber":
        return RUBBER, RUBBER
    other = RUBBER if getattr(CFG.robot, "other_hand", "bare") == "rubber" else BARE
    return (DEX1, other) if hand_side == "left" else (other, DEX1)


def squeeze_pitch(clearance, g: HandGeom):
    """Hand tilt (fingers down) for a squeeze contact `clearance` above the table margin: tilting frees
    reach, but the lowest point (below*cos p + tip_reach*sin p) must stay above the table."""
    import torch

    if g.tip_reach <= 0.0:  # nothing ahead of T: tilting never lowers the hand below `below`
        return torch.where(clearance >= g.below, torch.full_like(clearance, g.max_pitch), torch.zeros_like(clearance))
    r = math.hypot(g.below, g.tip_reach)
    beta = math.atan2(g.below, g.tip_reach)
    p = torch.asin(torch.clamp(clearance / r, -1.0, 1.0)) - beta
    return torch.clamp(p, 0.0, g.max_pitch)
