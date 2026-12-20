"""IK options from configs/sim.yaml robot.ik, shared by the sim experts and the robot routine."""
from g1_box_flip.sim_config import CFG


def ik_body_kw(slide: bool = True) -> dict:
    """Keyword arguments for G1ArmKinematics.solve that keep the arms off the body (robot.ik)."""
    ik = getattr(CFG.robot, "ik", None)
    if ik is None:
        return {}
    out = {}
    if float(getattr(ik, "clear_gain", 0.0)) > 0:
        out["clear_gain"] = float(ik.clear_gain)
    if float(getattr(ik, "posture_roll", 0.0)) != 0.0:
        out["posture_roll"] = float(ik.posture_roll)
        out["posture_gain"] = float(getattr(ik, "posture_gain", 0.05))
    if getattr(ik, "roll_min", None) is not None:
        out["roll_min"] = float(ik.roll_min)
    fs = getattr(ik, "face_slide", None)
    if fs and slide:
        out["face_slide"] = tuple(float(v) for v in fs)
    return out
