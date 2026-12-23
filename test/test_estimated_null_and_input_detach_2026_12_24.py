"""Single-variable checks for the three December 24 B/L additions."""
import unittest

import torch

from test import test_models_ProMoE_TC_corr_router as h
from test.test_align_loss_and_no_align_2026_12_21 import DELTA_PARENT, load_yaml
from test.test_clean_route_mechanisms import record_runs
from test.test_corr_router_detach_inputs_2026_12_22 import L_PARENT, tiny_model, training_step


ESTIMATED = {
    parent: parent.replace("clean_route_student_ratio0", "estimated_null_route_student")
    for parent in (DELTA_PARENT, L_PARENT)
}
ATTACHED = DELTA_PARENT + "_no_input_detach"


class ThreeInputAblations(unittest.TestCase):
    def test_only_the_intended_field_changes(self):
        for parent, stem in ESTIMATED.items():
            with self.subTest(stem=stem):
                expected = load_yaml(parent)
                net = expected[f"DiT_{stem[0]}_config"]
                net["clean_route_config"]["teacher_input"] = "estimated_null"
                self.assertEqual(load_yaml(stem), expected)

        expected = load_yaml(DELTA_PARENT)
        expected["DiT_B_config"]["corr_router_config"]["detach_inputs"] = False
        self.assertEqual(load_yaml(ATTACHED), expected)

    def test_null_estimate_shared_with_class_conditioned_teacher(self):
        labels = h.dropped_labels()
        cond = labels != 1000
        for stem in ESTIMATED.values():
            with self.subTest(stem=stem):
                model = tiny_model(stem, full_depth=True)
                with record_runs(model) as calls:
                    output, grads = h.train_step(model, "clean_corr", sigma_value=0.5)
                self.assertTrue(torch.isfinite(output).all())
                self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads.values()))
                self.assertEqual([c["grad"] for c in calls], [False, False, False, True])
                s1, s2, teacher, student = calls
                for aux in (s1, s2, teacher):
                    self.assertIsNone(aux["reference"])
                for aux in (s1, s2):
                    torch.testing.assert_close(aux["labels"], torch.full_like(labels[cond], 1000))
                torch.testing.assert_close(teacher["labels"], labels[cond])
                self.assertFalse(teacher["t"].any())
                x0, levels, active, _ = student["reference"]
                torch.testing.assert_close(active, cond)
                velocity = model._velocity(s2["result"], s2["x"])
                estimate = s2["x"] - levels[cond].view(-1, 1, 1, 1, 1) * velocity
                torch.testing.assert_close(x0[cond], estimate)
                torch.testing.assert_close(teacher["x"], estimate)

    def test_kl_input_gradient_changes_without_changing_forward(self):
        outputs = []
        for stem in (DELTA_PARENT, ATTACHED):
            # Isolate KL and perturb the zero-initialized corrector output to expose its input path.
            model = tiny_model(stem, seed=9, perturb=True, moe_overrides={"routing_contrastive_lam": 0.0})
            outputs.append(training_step(model, zero_fm=True))
            for param in (model.x_embedder.proj.weight, model.blocks[0].attn.qkv.weight):
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertEqual(bool(param.grad.any()), stem == ATTACHED)
        torch.testing.assert_close(*outputs, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
