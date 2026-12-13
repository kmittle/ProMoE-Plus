"""Compatibility of clean-route + corr_router training paths and checkpoints."""

import unittest

import torch

from test import test_models_ProMoE_TC_corr_router as h


class CombinedTeacherCompatibilityTests(unittest.TestCase):
    def test_omitted_and_explicit_defaults_match_forward_backward_and_rng(self):
        for teacher, settings in (
            ("clean", {}),
            ("clean", dict(previous_state_mode="same_noise")),
            ("estimated", dict(reference_dropout_mode="null_class", no_reference_prob=0.75)),
            ("estimated", dict(reference_mode="current_history")),
        ):
            with self.subTest(teacher=teacher, settings=settings):
                route = {} if teacher == "clean" else dict(teacher_input=teacher)
                original = h.build_clean_corr(settings, align_lam=5e-4, **route)
                h.perturb_correctors(h.perturb(original))
                explicit = h.build_clean_corr(
                    dict(settings, previous_state_null_class=False), align_lam=5e-4, teacher_input=teacher,
                )
                explicit.load_state_dict(original.state_dict(), strict=True)
                self.assertEqual(original.teacher_input, teacher)
                self.assertIs(original.previous_state_null_class, False)
                for autocast in (False, True):
                    pred, grads = h.train_step(original, "clean_corr", autocast=autocast)
                    rng = torch.get_rng_state()
                    actual, actual_grads = h.train_step(explicit, "clean_corr", autocast=autocast)
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    self.assertTrue(torch.equal(actual, pred))
                    self.assertEqual(actual_grads.keys(), grads.keys())
                    for name, grad in grads.items():
                        self.assertTrue(torch.equal(actual_grads[name], grad), name)

    def test_training_options_keep_initialization_and_checkpoint_layout(self):
        control = h.build_clean_corr()
        rng = torch.get_rng_state()
        for teacher, rollback in (("estimated_null", False), ("clean", True), ("estimated_null", True)):
            with self.subTest(teacher=teacher, rollback=rollback):
                model = h.build_clean_corr(
                    dict(reference_dropout_mode="null_class", no_reference_prob=1.0,
                         previous_state_null_class=rollback),
                    teacher_input=teacher,
                )
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                torch.testing.assert_close(model.state_dict(), control.state_dict(), rtol=0, atol=0)
                model.load_state_dict(control.state_dict(), strict=True)
                control.load_state_dict(model.state_dict(), strict=True)


if __name__ == "__main__":
    unittest.main()
