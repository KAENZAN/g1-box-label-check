"""Offline regression tests for the optional scripted show controls."""

import unittest
from importlib.util import find_spec

import numpy as np


class TestShow(unittest.TestCase):
    def test_stop_invalidates_even_four_correct_reads(self):
        from scripts.motion_score import score_box

        faces = [dict(x=.32, y=0., end_x=.32, end_y=0., shown=i, align_deg=0.) for i in range(4)]
        self.assertTrue(score_box(dict(faces=faces))[0])
        self.assertFalse(score_box(dict(faces=faces, stop_step=600))[0])

    @unittest.skipUnless(find_spec("torch"), "needs torch")
    def test_flat_recenter_is_continuous(self):
        import torch
        from g1_box_flip.sim.show_expert import ShowFaceExpert, ShowTimeline

        tl = ShowTimeline(tilt=.05, lower=.05)
        center = torch.tensor([[.36, .02, .0025], [.30, -.02, .0025]])
        args = dict(center=center, box_yaw=torch.zeros(2), size=torch.full_like(center, .125),
                    turn_in=torch.zeros(2), turn_out=torch.zeros(2), table_z=torch.full((2,), -.06),
                    ready_pos=torch.zeros((2, 2, 3)), ready_quat=torch.tensor([0., 0., 0., 1.]).repeat(2, 2, 1),
                    timeline=tl, home_x=.32, recenter=True)
        with self.assertRaises(ValueError):
            ShowFaceExpert(**args, tilt=.1)
        ex = ShowFaceExpert(**args, tilt=0.)
        bounds = tl.bounds()
        for boundary in bounds[1:-1]:
            p, q, _ = ex.targets(boundary - 1e-5)
            pp, qq, _ = ex.targets(boundary + 1e-5)
            torch.testing.assert_close(p, pp, atol=1e-5, rtol=0.)
            torch.testing.assert_close(q, qq, atol=1e-5, rtol=0.)
        before = ex.targets(bounds[3])[0]
        after = ex.targets(bounds[5])[0]
        expected = torch.tensor([.32, 0.]) - center[:, :2]
        torch.testing.assert_close((after - before)[:, :, :2], expected[:, None, :].expand(-1, 2, -1))

    @unittest.skipUnless(find_spec("coal") and find_spec("pinocchio"), "needs coal and pinocchio")
    def test_guard_agrees_with_original_mesh_check(self):
        from g1_box_flip.kinematics import G1ArmKinematics, NOMINAL_ARM_Q
        from g1_box_flip.sim.clearance_guard import ClearanceGuard

        guard = ClearanceGuard(G1ArmKinematics(), "right", .022)
        assert not guard.safe(np.full(14, np.nan))
        samples = [NOMINAL_ARM_Q, np.array([.55, .3, .02, -.08, -.31, -.07, -.5,
                                          .22, .09, .01, -.04, .55, -.34, .22])]
        for q in samples:
            d, _ = guard.bc.min_clearance(q, table=False)
            self.assertAlmostEqual(guard.minimum(q), d, places=6)
            self.assertEqual(guard.safe(q), d >= guard.threshold)
