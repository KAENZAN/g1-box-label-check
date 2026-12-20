import importlib.util
import os

import numpy as np

SPEC = importlib.util.spec_from_file_location("attach_cli", os.path.join(os.path.dirname(__file__), "..", "scripts", "attach_tag.py"))
CLI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLI)


def test_camera_shift_moves_only_y_and_keeps_the_input():
    calib = {"K": [[1, 0, 0]], "T_base_cam": np.eye(4).tolist()}

    out = CLI.shifted_calib(calib, 0.035)

    assert np.isclose(out["T_base_cam"][1][3], 0.035)
    assert calib["T_base_cam"][1][3] == 0.0
    assert out["K"] == calib["K"]


def test_grasp_raise_returns_a_copy():
    tag = np.eye(4)

    out = CLI.raised(tag, 0.005)

    assert np.isclose(out[2, 3], 0.005) and tag[2, 3] == 0.0
