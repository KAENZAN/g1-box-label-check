"""Constants importable before the Isaac Sim app starts."""
from g1_box_flip.sim_config import CFG

PHYSICS_HZ = 120

# Instructions (the VLA's language conditioning) and placement zones, shared by sim and robot code.
INSTRUCTIONS = {1.0: "rotate the box counter-clockwise", -1.0: "rotate the box clockwise"}
TILT_INSTRUCTION = "tilt the box up to show its front face"
PLANAR_INSTRUCTIONS = {"push": "push the box away", "pull": "pull the box back"}
STRAIGHTEN_INSTRUCTION = "straighten the box"
# show (sim/show_expert.py): False = turn on 45 deg after the read, True = leave the box square (last face)
SHOW_INSTRUCTIONS = {False: "show the next side face of the box to the camera", True: "show the last side face of the box to the camera"}
NEAR_ZONE = tuple(CFG.workspace.near_zone_x)  # box-centre x where the hands can squeeze and rotate it
VIEW_NEAR_FACE = tuple(CFG.workspace.view_near_face_x)  # near-face x where the head camera sees that face and the squeeze pull still reaches
