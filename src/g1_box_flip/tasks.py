"""Task strings sent to the VLA.

With one gripper and one bare wrist the hand trajectories differ by side (the squeeze contacts sit
~5 cm apart along the hand), and the hands are outside the head camera's view when a primitive
starts, so nothing in the image or the joint state tells the policy which arm carries the gripper.
The task string says it. The data converter (scripts/to_lerobot.py) and every policy client
(policy_io.PolicyClient) apply the same rule. No dependencies: the training venv imports this too.
"""
from __future__ import annotations


def task_text(base: str, hand: str, hand_side: str | None) -> str:
    """'rotate the box clockwise' -> 'rotate the box clockwise, gripper on the right arm' for a
    one-gripper robot; unchanged for Dex3 on both arms (the data those models were trained on)."""
    if hand == "dex3" or not hand_side:
        return base
    suffix = f", gripper on the {hand_side} arm"
    return base if base.endswith(suffix) else base + suffix
