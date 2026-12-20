"""G1 robot config for the box task, built on unitree_sim_isaaclab's USD assets.

Set UNITREE_SIM_ROOT to the unitree_sim_isaaclab checkout (default: ../hht3/unitree_sim_isaaclab
next to this repo). Must be imported after the Isaac Sim app is launched.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_DEFAULT_ROOT = Path(__file__).resolve().parents[4] / "hht3" / "unitree_sim_isaaclab"
UNITREE_SIM_ROOT = Path(os.environ.get("UNITREE_SIM_ROOT", _DEFAULT_ROOT))
os.environ.setdefault("PROJECT_ROOT", str(UNITREE_SIM_ROOT))
if str(UNITREE_SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(UNITREE_SIM_ROOT))

from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import ArticulationCfg  # noqa: E402

from robots.unitree import G129_CFG_WITH_DEX1_BASE_FIX, G129_CFG_WITH_DEX3_BASE_FIX  # noqa: E402

# Unitree joint order of the 14 arm joints (matches rt/lowstate indices 15..28 and the
# Unitree LeRobot datasets' kLeftShoulderPitch ... kRightWristYaw).
ARM_JOINTS = [
    f"{side}_{name}_joint"
    for side in ("left", "right")
    for name in (
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_roll",
        "wrist_pitch",
        "wrist_yaw",
    )
]

# Arm PD gains. Unitree's sim default (kp 300-400) is far stiffer than what we will run on
# the real robot; pushing a box with it gives unrealistic forces. These are starting values
# to be matched to the on-site step-response test.
from g1_box_flip.sim_config import CFG  # noqa: E402

_kp, _kd = CFG.robot.arm_kp, CFG.robot.arm_kd
ARM_KP = {".*_shoulder_.*_joint": _kp.shoulder, ".*_elbow_joint": _kp.elbow, ".*_wrist_.*_joint": _kp.wrist}
ARM_KD = {".*_shoulder_.*_joint": _kd.shoulder, ".*_elbow_joint": _kd.elbow, ".*_wrist_.*_joint": _kd.wrist}


def g1_dex3_fixed_cfg(prim_path: str = "{ENV_REGEX_NS}/Robot", pelvis_height: float = CFG.robot.pelvis_height) -> ArticulationCfg:
    """Fixed-base G1-29 with Dex3 hands; robot faces +x at the env origin."""
    from g1_box_flip.kinematics import DEX3_PUSH_POSE

    cfg = G129_CFG_WITH_DEX3_BASE_FIX.replace(prim_path=prim_path)
    joint_pos = dict(cfg.init_state.joint_pos)
    joint_pos.update(DEX3_PUSH_POSE)
    cfg.init_state = cfg.init_state.replace(pos=(0.0, 0.0, pelvis_height), rot=(0.0, 0.0, 0.0, 1.0), joint_pos=joint_pos)
    # No gravity on the robot = ideal gravity compensation. The real robot gets the same through
    # a feed-forward torque from G1ArmKinematics.gravity_torque, so joint PD only handles contact.
    cfg.spawn = cfg.spawn.replace(rigid_props=cfg.spawn.rigid_props.replace(disable_gravity=True))
    actuators = dict(cfg.actuators)
    actuators["arms"] = ImplicitActuatorCfg(
        joint_names_expr=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"],
        effort_limit_sim=None,
        stiffness=ARM_KP,
        damping=ARM_KD,
    )
    cfg.actuators = actuators
    return cfg


# ---- Dex1-1: one two-finger gripper, the other arm bare ------------------------------------------
# The venue G1s carry one hand on one arm (Unitree Dex1-1 on two robots, a Manmaru AI gripper on the
# third); the organizers asked sim users to model Dex1-1. Unitree's USD has a Dex1 on both arms; a
# small wrapper layer deactivates the bare side's gripper links and joints.
DEX1_USD = UNITREE_SIM_ROOT / "assets/robots/g1-29dof-dex1-base-fix-usd/g1_29dof_with_dex1_base_fix1.usd"
_DEX1_ROOT_PRIM = "/g1_29dof_with_hand_rev_1_0"
DEX1_LINKS = ("hand_base_link", "hand_Link1_1", "hand_Link1_2", "hand_Link1_3", "hand_Link2_1", "hand_Link2_2", "hand_Link2_3")
DEX1_JOINTS = ("hand_palm_joint", "hand_Joint1_1", "hand_Joint1_2", "hand_Joint1_3", "hand_Joint2_1", "hand_Joint2_2", "hand_Joint2_3")
DEX1_FINGER_JOINTS = ("hand_Joint1_1", "hand_Joint2_1")  # prismatic, limits [-0.02, 0.0245] m
DEX1_CLOSED = 0.024  # finger joint position held during the task: closed (Unitree: 0.024 closed, -0.02 open; real command q = 0)


RUBBER_NPZ = Path(__file__).resolve().parents[3] / "assets/rubber_hand/rubber_hands.npz"


# The head shell and the sensors mounted in it are not drawn. The head camera sits inside the head; with the
# per-episode camera mount error (randomization.camera_jitter_pos) the simulated camera moved up to 3 cm into the
# shell, which then covered the lower part of the image as a black shape (in a quarter of the episodes). The real
# camera looks out of a window and never sees the head.
_HIDDEN_VISUALS = "".join(f'    over "{n}"\n    {{\n        over "visuals"\n        {{\n            token visibility = "invisible"\n        }}\n    }}\n'
                          for n in ("head_link", "d435_link", "mid360_link", "logo_link"))


def _one_gripper_usd(hand_side: str) -> str:
    """A USD layer referencing Unitree's G1 + 2x Dex1 with the gripper of the other arm removed."""
    bare = "left" if hand_side == "right" else "right"
    rubber = getattr(CFG.robot, "other_hand", "bare") == "rubber"  # Unitree's fixed rubber hand on the other wrist
    out = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "g1_box_flip" / f"g1_29dof_dex1_{hand_side}{'_rubber' if rubber else ''}_nohead.usda"
    out.parent.mkdir(parents=True, exist_ok=True)
    off = lambda name: f'    over "{name}" (\n        active = false\n    )\n    {{\n    }}\n'  # noqa: E731
    links = "".join(off(f"{bare}_{n}") for n in DEX1_LINKS)
    joints = "".join("    " + line + "\n" for n in DEX1_JOINTS for line in off(f"{bare}_{n}").splitlines())
    text = (f'#usda 1.0\n(\n    defaultPrim = "Robot"\n)\n\ndef Xform "Robot" (\n'
            f'    prepend references = @{DEX1_USD}@<{_DEX1_ROOT_PRIM}>\n)\n{{\n{links}{_HIDDEN_VISUALS}{_rubber_hand_prims((bare,)) if rubber else ""}'
            f'    over "joints"\n    {{\n{joints}    }}\n}}\n')
    if not out.exists() or out.read_text() != text:
        out.write_text(text)
    return str(out)


def g1_dex1_fixed_cfg(hand_side: str = "right", prim_path: str = "{ENV_REGEX_NS}/Robot", pelvis_height: float = CFG.robot.pelvis_height) -> ArticulationCfg:
    """Fixed-base G1-29 with one Dex1-1 gripper (held closed) on `hand_side`; the other arm ends at the wrist."""
    cfg = G129_CFG_WITH_DEX1_BASE_FIX.replace(prim_path=prim_path)
    bare = "left" if hand_side == "right" else "right"
    joint_pos = {k: v for k, v in cfg.init_state.joint_pos.items() if not k.startswith(f"{bare}_hand")}
    for j in DEX1_FINGER_JOINTS:
        joint_pos[f"{hand_side}_{j}"] = DEX1_CLOSED
    cfg.init_state = cfg.init_state.replace(pos=(0.0, 0.0, pelvis_height), rot=(0.0, 0.0, 0.0, 1.0), joint_pos=joint_pos)
    cfg.spawn = cfg.spawn.replace(usd_path=_one_gripper_usd(hand_side),
                                  rigid_props=cfg.spawn.rigid_props.replace(disable_gravity=True))
    actuators = dict(cfg.actuators)
    actuators["arms"] = ImplicitActuatorCfg(
        joint_names_expr=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"],
        effort_limit_sim=None,
        stiffness=ARM_KP,
        damping=ARM_KD,
    )
    actuators["hands"] = actuators["hands"].replace(joint_names_expr=[f"{hand_side}_{j}" for j in DEX1_FINGER_JOINTS])
    cfg.actuators = actuators
    return cfg




def _rubber_hand_prims(sides) -> str:
    """USD text: Unitree's rubber hand (surface + convex-hull collider) under the wrist of each side in `sides`."""
    import numpy as np

    d = np.load(RUBBER_NPZ)

    def mesh(name, v, f, collide):
        pts = ", ".join(f"({a:.5f}, {b:.5f}, {c:.5f})" for a, b, c in v)
        api = ' (\n            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]\n        )' if collide else ""
        extra = '            uniform token physics:approximation = "convexHull"\n            token visibility = "invisible"\n' if collide else \
                '            color3f[] primvars:displayColor = [(0.12, 0.12, 0.12)]\n'
        return (f'        def Mesh "{name}"{api}\n        {{\n            int[] faceVertexCounts = [{", ".join(["3"] * len(f))}]\n'
                f'            int[] faceVertexIndices = [{", ".join(str(int(i)) for i in f.reshape(-1))}]\n            point3f[] points = [{pts}]\n'
                f'            uniform token subdivisionScheme = "none"\n{extra}        }}\n')

    hands = ""
    for s, y in ((s_, 0.003 if s_ == "left" else -0.003) for s_ in sides):
        hands += (f'    over "{s}_wrist_yaw_link"\n    {{\n        def Xform "rubber_hand"\n        {{\n            double3 xformOp:translate = (0.0415, {y}, 0)\n'
                  f'            uniform token[] xformOpOrder = ["xformOp:translate"]\n'
                  + mesh("visual", d[f"{s}_vis_v"], d[f"{s}_vis_f"], False).replace("\n        ", "\n            ").replace("        def", "            def", 1)
                  + mesh("collision", d[f"{s}_hull_v"], d[f"{s}_hull_f"], True).replace("\n        ", "\n            ").replace("        def", "            def", 1)
                  + "        }\n    }\n")
    return hands


def _rubber_usd() -> str:
    """A USD layer referencing Unitree's G1 + 2x Dex1 with both grippers removed and Unitree's fixed rubber
    hand (g1_29dof_rev_1_0.urdf) on each wrist: the surface for looks, its convex hull as the collider."""
    import numpy as np

    d = np.load(RUBBER_NPZ)
    out = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "g1_box_flip" / "g1_29dof_rubber_nohead.usda"
    out.parent.mkdir(parents=True, exist_ok=True)
    off = lambda name: f'    over "{name}" (\n        active = false\n    )\n    {{\n    }}\n'  # noqa: E731
    links = "".join(off(f"{s}_{n}") for s in ("left", "right") for n in DEX1_LINKS)
    joints = "".join("    " + line + "\n" for s in ("left", "right") for n in DEX1_JOINTS for line in off(f"{s}_{n}").splitlines())

    hands = _rubber_hand_prims(("left", "right"))
    text = (f'#usda 1.0\n(\n    defaultPrim = "Robot"\n)\n\ndef Xform "Robot" (\n'
            f'    prepend references = @{DEX1_USD}@<{_DEX1_ROOT_PRIM}>\n)\n{{\n{links}{_HIDDEN_VISUALS}{hands}'
            f'    over "joints"\n    {{\n{joints}    }}\n}}\n')
    if not out.exists() or out.read_text() != text:
        out.write_text(text)
    return str(out)


def g1_rubber_fixed_cfg(prim_path: str = "{ENV_REGEX_NS}/Robot", pelvis_height: float = CFG.robot.pelvis_height) -> ArticulationCfg:
    """Fixed-base G1-29 with Unitree's fixed rubber hand on both arms (no hand joints)."""
    cfg = G129_CFG_WITH_DEX1_BASE_FIX.replace(prim_path=prim_path)
    joint_pos = {k: v for k, v in cfg.init_state.joint_pos.items() if "_hand" not in k}
    cfg.init_state = cfg.init_state.replace(pos=(0.0, 0.0, pelvis_height), rot=(0.0, 0.0, 0.0, 1.0), joint_pos=joint_pos)
    cfg.spawn = cfg.spawn.replace(usd_path=_rubber_usd(), rigid_props=cfg.spawn.rigid_props.replace(disable_gravity=True))
    actuators = {k: v for k, v in cfg.actuators.items() if k != "hands"}
    actuators["arms"] = ImplicitActuatorCfg(
        joint_names_expr=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"],
        effort_limit_sim=None,
        stiffness=ARM_KP,
        damping=ARM_KD,
    )
    cfg.actuators = actuators
    return cfg


def robot_cfg(pelvis_height: float = CFG.robot.pelvis_height) -> ArticulationCfg:
    """The robot named in configs/sim.yaml (robot.hand, robot.hand_side)."""
    if CFG.robot.hand == "rubber":
        return g1_rubber_fixed_cfg(pelvis_height=pelvis_height)
    if CFG.robot.hand == "dex1":
        return g1_dex1_fixed_cfg(CFG.robot.hand_side, pelvis_height=pelvis_height)
    return g1_dex3_fixed_cfg(pelvis_height=pelvis_height)
