"""Shared motion-only criteria for four reads of one box."""
import numpy as np


def score_box(episode, align=15., drift=.06):
    """Return (success, four distinct faces, upright at every end pose)."""
    fs = episode["faces"]
    if not fs:
        return False, False, False
    x0, y0 = fs[0]["x"], fs[0]["y"]
    f4 = len({f["shown"] for f in fs}) == 4 and len(fs) == 4
    sq = all(abs(f["align_deg"]) <= align for f in fs)
    up = all(f.get("end_tilt_deg", 0) <= 8 for f in fs)
    near = all(np.hypot(f["end_x"] - x0, f["end_y"] - y0) <= drift for f in fs)
    good = f4 and sq and up and near and "stop_step" not in episode
    return bool(good), f4, up
