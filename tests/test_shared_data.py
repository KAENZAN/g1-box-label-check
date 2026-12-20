"""Offline checks for the shared pinch recipe. Never call Isaac or Hugging Face."""
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest


def test_clearance_checks_skipped_frames_and_noisy_last_target():
    from g1_box_flip.sim.clearance_guard import trajectory_clearance

    class Guard:
        def minimum(self, q, upper):
            return min(q[0], upper)

    labels = np.full((5, 1), .03)
    targets = labels.copy()
    labels[1] = .019
    assert trajectory_clearance(Guard(), labels, targets) == .019
    targets[-1] = .015
    assert trajectory_clearance(Guard(), labels, targets) == .015
    with pytest.raises(ValueError):
        trajectory_clearance(Guard(), labels, targets[:-1])


def test_turn_in_limit_independent_of_fallback():
    pytest.importorskip("torch")
    pytest.importorskip("pinocchio")
    from g1_box_flip.robot.routine import _turn_in_ok

    assert _turn_in_ok([.08, .02])
    assert _turn_in_ok([.01, .08])
    assert not _turn_in_ok([.081, .01])
    assert not _turn_in_ok([.03, .04])
    assert not _turn_in_ok([np.nan, .01])


def test_upload_retry_without_regeneration(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = scripts / "gen_share.sh"
    shutil.copy(Path(__file__).parents[1] / "scripts/gen_share.sh", script)
    (scripts / "isaac_env.sh").write_text('export PATH="$PWD/scripts:$PATH"\n')

    def stub(name, code):
        path = scripts / name
        path.write_text("#!/bin/bash\nset -e\n" + code)
        path.chmod(0o755)

    stub("git", "echo test-revision")
    stub("python", """
        [[ " $* " == *" --success_only "* ]]
        echo generate >> calls
        echo '[{"success":true}]' > "${!#}/stats.json"
        echo 'TOTAL success 1/1'
        exit "${GEN_RC:-0}"
    """)
    stub("hf", 'echo upload >> calls; exit "${HF_RC:-0}"')

    def run(**env):
        return subprocess.run(["bash", script, "tester", "31000", "1"], cwd=tmp_path,
                              env={**os.environ, "UPLOAD": "1", **env}, capture_output=True, text=True)

    assert run(GEN_RC="1").returncode != 0
    result = run(HF_RC="42")
    assert result.returncode != 0 and "DONE" not in result.stdout
    assert run().returncode == 0
    assert run().returncode == 0
    assert (tmp_path / "calls").read_text().splitlines() == ["generate", "generate", "upload", "upload"]
