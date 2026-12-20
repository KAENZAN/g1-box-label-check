import pytest

from g1_box_flip import sim_config


def test_default_config_loads():
    cfg = sim_config.load()
    assert cfg.robot.hand in ("dex3", "dex1", "rubber")
    assert len(cfg.boxes.sizes) >= 1 and all(len(s) == 3 for s in cfg.boxes.sizes)
    lo, hi = cfg.randomization.box_mass
    assert 0 < lo <= hi
    assert cfg.table.top_height < cfg.robot.pelvis_height + 0.1


def test_bad_values_are_rejected(tmp_path):
    raw = sim_config.load().raw
    raw["robot"]["hand"] = "inspire"
    import yaml

    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError):
        sim_config.load(p)


def test_overrides():
    cfg = sim_config.load(overrides="robot.hand_side=left,boxes.mass=0.9")
    assert cfg.robot.hand_side == "left" and cfg.boxes.mass == 0.9
    with pytest.raises(KeyError):
        sim_config.load(overrides="robot.no_such_key=1")


def test_task_text_names_the_gripper_arm():
    from g1_box_flip.tasks import task_text

    assert task_text("rotate the box clockwise", "dex1", "right") == "rotate the box clockwise, gripper on the right arm"
    once = task_text("pull the box back", "dex1", "left")
    assert task_text(once, "dex1", "left") == once  # idempotent
    assert task_text("push the box away", "dex3", None) == "push the box away"


def test_exec_steps_per_primitive():
    from g1_box_flip.policy_io import exec_steps_for

    assert exec_steps_for("push") == 10          # configs/sim.yaml policy.exec_steps
    assert exec_steps_for("rotate_ccw") is None  # whole chunk
    assert exec_steps_for("yaw") is None
    assert exec_steps_for("push", 0) is None     # command line: 0 = whole chunk
    assert exec_steps_for("pull", 8) == 8
