import numpy as np
import pytest

pin = pytest.importorskip("pinocchio")

from g1_box_flip.kinematics import NOMINAL_ARM_Q, G1ArmKinematics, quat_xyzw_to_mat  # noqa: E402

K = G1ArmKinematics()


def test_zero_pose_palms_match_measured_sim_pose():
    left, right = K.palm_poses(np.zeros(14))
    # Measured in Isaac with gravity disabled would match exactly; URDF values for reference.
    assert np.allclose(left.translation, [0.241, 0.152, 0.095], atol=5e-3)
    assert np.allclose(right.translation, [0.241, -0.152, 0.095], atol=5e-3)


def test_ik_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q_true = np.clip(NOMINAL_ARM_Q + rng.uniform(-0.4, 0.4, 14), K.q_lo, K.q_hi)
        poses = K.palm_poses(q_true)
        pos = np.stack([p.translation for p in poses])
        rot = np.stack([p.rotation for p in poses])
        q, res = K.solve(pos, rot, NOMINAL_ARM_Q.copy(), iters=200)
        got = K.palm_poses(q)
        for g, p in zip(got, poses):
            assert np.linalg.norm(g.translation - p.translation) < 2e-3
            assert np.linalg.norm(pin.log3(g.rotation @ p.rotation.T)) < 1e-2


def test_quat_to_mat_identity_and_yaw():
    assert np.allclose(quat_xyzw_to_mat(np.array([0, 0, 0, 1.0])), np.eye(3))
    s = np.sin(np.pi / 4)
    R = quat_xyzw_to_mat(np.array([0, 0, s, s]))
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-9)


def test_gravity_torque_nonzero_on_shoulders():
    tau = K.gravity_torque(NOMINAL_ARM_Q)
    assert tau.shape == (14,)
    assert abs(tau[0]) > 0.1 and abs(tau[7]) > 0.1
