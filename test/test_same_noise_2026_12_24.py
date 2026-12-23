"""CPU checks for same-noise rollback with the three-input B corrector."""
import unittest

import torch

from test import test_models_ProMoE_TC_corr_router as h
from test.test_align_loss_and_no_align_2026_12_21 import DELTA_PARENT, load_yaml, tiny_model
from test.test_clean_route_mechanisms import record_runs


SAME_NOISE = DELTA_PARENT.replace("_s1_null_", "_") + "_same_noise"


class SameNoiseRollbackTests(unittest.TestCase):
    def test_only_s1_changes(self):
        expected = load_yaml(DELTA_PARENT)
        expected["DiT_B_config"]["corr_router_config"].update(
            previous_state_mode="same_noise", previous_state_null_class=False,
        )
        self.assertEqual(load_yaml(SAME_NOISE), expected)

    def test_interpolate_original_pair_before_null_s2_and_clean_teacher(self):
        x, _, z, noise, sigma = h.batch()
        labels = h.dropped_labels()
        cond = labels != 1000
        n = int(cond.sum())
        _, prev_sigma = h.expected_draws(1.0, sigma, labels)
        s = prev_sigma[cond].view(n, 1, 1, 1, 1)
        previous = (1 - s) * z[cond] + s * noise[cond]

        model = tiny_model(SAME_NOISE)
        with record_runs(model) as calls:
            output, grads = h.train_step(model, "clean_corr")
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads.values()))
        self.assertEqual([call["grad"] for call in calls], [False, True])
        fused, student = calls
        self.assertIsNone(fused["reference"])
        torch.testing.assert_close(fused["x"], torch.cat((previous, z[cond])))
        torch.testing.assert_close(fused["labels"], torch.cat((torch.full_like(labels[cond], 1000), labels[cond])))
        torch.testing.assert_close(fused["t"], torch.cat((prev_sigma[cond] * 1000, torch.zeros(n))))

        torch.testing.assert_close(student["x"], x)
        torch.testing.assert_close(student["labels"], labels)
        x0, ref_sigma, has_ref, _ = student["reference"]
        torch.testing.assert_close(has_ref, cond)
        torch.testing.assert_close(ref_sigma[cond], prev_sigma[cond])
        velocity = model._velocity(fused["result"], previous)
        torch.testing.assert_close(x0[cond], previous - s * velocity)


if __name__ == "__main__":
    unittest.main()
