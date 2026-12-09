"""Numerical equivalence and pass-count tests for batch-fused clean teacher forwards."""

import copy
import unittest
from unittest import mock

import torch

from models import models_ProMoE_TC_clean_route_corr_router as clean_corr
from test import test_models_ProMoE_TC_corr_router as h
from test.test_clean_route_mechanisms import record_runs


def _unfused_clean_forward(model, x, timestep, *, context, clean_route_z, clean_route_noise,
                           clean_route_sigma, corr_router_sigma, corr_router_generator, training_step=0):
    """Exact pre-fusion 4-pass reference execution for teacher_input='clean'."""
    sigma = clean_route_sigma.reshape(-1).float()
    align_scale = clean_corr.clean_route_align_scale(training_step, model.align_start_step, model.align_warmup_steps)
    for block in model.moe_blocks():
        block.align_scale = align_scale
    y, labels = model.y_embedder(context, True)
    routed_images = labels != clean_corr.UNCOND_LABEL
    try:
        reference = model._training_reference(
            x, timestep, sigma, y, labels, corr_router_generator, z=clean_route_z, noise=clean_route_noise,
        )
        if bool(routed_images.any()):
            ratio = model.teacher_sigma_ratio
            teacher_sigma = (ratio * sigma)[routed_images]
            shape = (-1,) + (1,) * (clean_route_z.dim() - 1)
            teacher_x = (
                (1.0 - teacher_sigma).view(shape) * clean_route_z[routed_images]
                + teacher_sigma.view(shape) * clean_route_noise[routed_images]
            )
            teacher_t = timestep[routed_images] * ratio
            with torch.no_grad():
                model._set_phase("teacher")
                model._run(teacher_x, teacher_t, y[routed_images], labels[routed_images], final_layer=False)
        torch.clear_autocast_cache()
        model._set_phase("student", sample_sigma=sigma)
        return model._run(x, timestep, y, labels, reference, record=True)
    finally:
        model._last_corr_null_reference_mask = None
        model._set_phase(None)


def _run_pair(model_kwargs, *, autocast=False, labels=None, training_step=10):
    """Run identical fused and unfused clean_route_corr_router steps and return outputs, grads, stats, calls."""
    fused = h.perturb_correctors(h.perturb(h.build_clean_corr(**model_kwargs)))
    ref = copy.deepcopy(fused)
    x, t, z, noise, sigma = h.batch()
    lbls = h.LABELS if labels is None else labels

    fused_inputs = h.model_inputs("clean_corr", lbls, z, noise, sigma)
    ref_inputs = h.model_inputs("clean_corr", lbls, z, noise, sigma)
    fused_inputs["training_step"] = training_step
    ref_inputs["training_step"] = training_step

    fused.zero_grad(set_to_none=True)
    torch.manual_seed(h.DROPOUT_SEED)
    with record_runs(fused) as fused_calls, torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        fused_out = fused(x, t, **fused_inputs)
        fused_loss = fused_out.float().square().mean()
    fused_loss.backward()
    fused_grads = {n: p.grad.detach().clone() for n, p in fused.named_parameters() if p.grad is not None}
    fused_stats = _snapshot_stats(fused)

    ref.zero_grad(set_to_none=True)
    torch.manual_seed(h.DROPOUT_SEED)
    with record_runs(ref) as ref_calls, torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        ref_out = _unfused_clean_forward(ref, x, t, **ref_inputs)
        ref_loss = ref_out.float().square().mean()
    ref_loss.backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in ref.named_parameters() if p.grad is not None}
    ref_stats = _snapshot_stats(ref)

    return (fused, fused_out, fused_grads, fused_stats, fused_calls), (ref, ref_out, ref_grads, ref_stats, ref_calls)


def _snapshot_stats(model):
    snap = {"last_corr_reference": model.last_corr_reference.detach().clone()}
    for idx, block in enumerate(model.moe_blocks()):
        for attr in (
            "last_kl",
            "last_align_loss",
            "last_contrastive_loss",
            "last_agreement",
            "last_teacher_entropy",
            "last_teacher_load",
            "last_teacher_image_dominance",
            "last_student_entropy",
            "last_student_load",
            "last_corr_bins",
        ):
            val = getattr(block, attr, None)
            if val is not None:
                snap[f"b{idx}.{attr}"] = val.detach().clone()
    return snap


class CleanTeacherFusedForwardTests(unittest.TestCase):
    def _assert_equivalent(self, fused_res, ref_res, *, autocast=False):
        fused_model, fused_out, fused_grads, fused_stats, _ = fused_res
        ref_model, ref_out, ref_grads, ref_stats, _ = ref_res
        rtol, atol = (1e-2, 1e-5) if autocast else (1e-4, 1e-5)

        torch.testing.assert_close(fused_out, ref_out, rtol=rtol, atol=atol)
        self.assertEqual(set(fused_grads), set(ref_grads))
        for name in ref_grads:
            torch.testing.assert_close(fused_grads[name], ref_grads[name], rtol=rtol, atol=atol, msg=name)
        self.assertEqual(set(fused_stats), set(ref_stats))
        for key in ref_stats:
            torch.testing.assert_close(fused_stats[key], ref_stats[key], rtol=rtol, atol=atol, msg=key)
        for block in fused_model.moe_blocks():
            self.assertIsNone(block._phase)
            self.assertIsNone(block._teacher)
            self.assertIsNone(block._corr_context)
            self.assertIsNone(block._router_output)
            self.assertEqual(block._teacher_batch_offset, 0)

    def test_clean_teacher_reduces_pass_count_and_matches_unfused_across_mechanisms(self):
        cases = [
            (
                "previous_zero_ref_vel_corr_true",
                dict(align_lam=5e-4, align_detach_base=True, corr_overrides=dict(no_reference_prob=0.5)),
                3,
            ),
            (
                "previous_zero_ref_vel_corr_false",
                dict(
                    align_lam=5e-4,
                    align_detach_base=True,
                    corr_overrides=dict(no_reference_prob=0.5, reference_velocity_use_corrector=False),
                ),
                3,
            ),
            (
                "previous_null_class_0p25",
                dict(
                    align_lam=5e-4,
                    align_detach_base=True,
                    corr_overrides=dict(reference_dropout_mode="null_class", no_reference_prob=0.25),
                ),
                3,
            ),
            (
                "previous_null_class_all_dropped_prefix",
                dict(
                    align_lam=5e-4,
                    align_detach_base=True,
                    corr_overrides=dict(reference_dropout_mode="null_class", no_reference_prob=0.999999),
                ),
                3,
            ),
            (
                "previous_base_gate_log_gap",
                dict(
                    align_lam=5e-4,
                    align_detach_base=True,
                    corr_overrides=dict(
                        reference_dropout_mode="null_class",
                        no_reference_prob=0.25,
                        gate_score_source="base",
                        reference_time_mode="log_gap",
                    ),
                ),
                3,
            ),
            (
                "previous_bounded_dwconv_token_input",
                dict(
                    align_lam=5e-4,
                    align_detach_base=True,
                    corr_overrides=dict(
                        no_reference_prob=0.25,
                        delta_bound=2.0,
                        delta_zero_mean=True,
                        use_reference_dwconv=True,
                        use_token_input=True,
                    ),
                ),
                3,
            ),
            (
                "previous_detach_correction_teacher_contrastive",
                dict(
                    align_lam=5e-4,
                    align_detach_correction=True,
                    contrastive_source="teacher",
                    corr_overrides=dict(no_reference_prob=0.5),
                ),
                3,
            ),
            (
                "same_noise_fuses_to_two_passes",
                dict(
                    align_lam=5e-4,
                    corr_overrides=dict(previous_state_mode="same_noise", no_reference_prob=0.5),
                ),
                2,
            ),
            (
                "current_mode_fuses_to_two_passes",
                dict(
                    align_lam=5e-4,
                    align_detach_base=True,
                    corr_overrides=dict(reference_mode="current", no_reference_prob=0.5),
                ),
                2,
            ),
            (
                "current_refined_fuses_to_three_passes",
                dict(
                    align_lam=5e-4,
                    align_detach_base=True,
                    corr_overrides=dict(reference_mode="current_refined", no_reference_prob=0.5),
                ),
                3,
            ),
            (
                "current_history_fuses_to_four_passes",
                dict(
                    align_lam=5e-4,
                    align_detach_base=True,
                    corr_overrides=dict(reference_mode="current_history", no_reference_prob=0.5),
                ),
                4,
            ),
        ]
        for name, kwargs, expected_passes in cases:
            for autocast in (False, True):
                with self.subTest(case=name, autocast=autocast):
                    fused_res, ref_res = _run_pair(kwargs, autocast=autocast)
                    fused_calls = fused_res[4]
                    ref_calls = ref_res[4]
                    self.assertEqual(len(fused_calls), expected_passes)
                    self.assertEqual(len(ref_calls), expected_passes + 1)
                    self.assertEqual([c["grad"] for c in fused_calls], [False] * (expected_passes - 1) + [True])
                    self._assert_equivalent(fused_res, ref_res, autocast=autocast)

    def test_edge_cases_all_dropped_zero_all_uncond_and_estimated_unchanged(self):
        # 1. All references dropped under zero mode -> standalone clean teacher + student (2 passes).
        fused_res, ref_res = _run_pair(
            dict(align_lam=5e-4, align_detach_base=True, corr_overrides=dict(no_reference_prob=0.999999)),
            autocast=False,
        )
        self.assertEqual([c["grad"] for c in fused_res[4]], [False, True])
        self._assert_equivalent(fused_res, ref_res, autocast=False)

        # 2. All images unconditional -> student only (1 pass).
        fused_res, ref_res = _run_pair(
            dict(align_lam=5e-4, align_detach_base=True),
            labels=torch.full_like(h.LABELS, 1000),
            autocast=False,
        )
        self.assertEqual([c["grad"] for c in fused_res[4]], [True])
        self._assert_equivalent(fused_res, ref_res, autocast=False)

        # 3. teacher_input='estimated' remains 4 passes (cannot fuse teacher before Pass #2 completes).
        est_model = h.perturb_correctors(h.perturb(h.build_clean_corr(
            teacher_input="estimated",
            align_lam=5e-4,
            align_detach_base=True,
            corr_overrides=dict(reference_dropout_mode="null_class", no_reference_prob=0.25),
        )))
        with record_runs(est_model) as est_calls:
            out, _ = h.train_step(est_model, "clean_corr", autocast=True)
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertEqual([c["grad"] for c in est_calls], [False, False, False, True])

    def test_4d_and_5d_clean_inputs_match_and_exception_cleans_block_state(self):
        model = h.perturb_correctors(h.perturb(h.build_clean_corr(align_lam=5e-4, align_detach_base=True)))
        x, t, z, noise, sigma = h.batch()
        torch.manual_seed(h.DROPOUT_SEED)
        out_5d = model(x, t, **h.model_inputs("clean_corr", h.LABELS, z, noise, sigma)).detach()
        torch.manual_seed(h.DROPOUT_SEED)
        out_4d = model(
            x.squeeze(2), t, **h.model_inputs("clean_corr", h.LABELS, z.squeeze(2), noise.squeeze(2), sigma)
        ).detach()
        torch.testing.assert_close(out_5d, out_4d, rtol=0, atol=0)

        # Simulated failure mid-fused-pass (after the first MoE block has already recorded
        # teacher state) must still reset _phase, _teacher, _teacher_batch_offset, _corr_context.
        first_moe = model.moe_blocks()[0]
        orig_last_forward = model.blocks[-1].forward
        fired_in_fused = False

        def boom(*args, **kwargs):
            nonlocal fired_in_fused
            if first_moe._phase == "teacher" and first_moe._teacher_batch_offset > 0:
                self.assertIsNotNone(first_moe._teacher)
                self.assertIsNotNone(first_moe._corr_context)
                fired_in_fused = True
                raise RuntimeError("injected fused-pass failure")
            return orig_last_forward(*args, **kwargs)

        torch.manual_seed(h.DROPOUT_SEED)
        with mock.patch.object(model.blocks[-1], "forward", side_effect=boom):
            with self.assertRaisesRegex(RuntimeError, "injected fused-pass failure"):
                model(x, t, **h.model_inputs("clean_corr", h.LABELS, z, noise, sigma))
        self.assertTrue(fired_in_fused)
        for block in model.moe_blocks():
            self.assertIsNone(block._phase)
            self.assertIsNone(block._teacher)
            self.assertIsNone(block._corr_context)
            self.assertIsNone(block._router_output)
            self.assertEqual(block._teacher_batch_offset, 0)

    def test_guardrails_reject_invalid_fused_arguments(self):
        model = h.build_clean_corr(align_lam=5e-4)
        block = model.moe_blocks()[0]
        with self.assertRaisesRegex(ValueError, "teacher_batch_offset"):
            block.set_phase("student", teacher_batch_offset=1)
        with self.assertRaisesRegex(ValueError, "teacher_batch_offset"):
            block.set_phase("teacher", teacher_batch_offset=-1)
        with self.assertRaisesRegex(ValueError, "teacher_batch_offset"):
            block.set_phase("teacher", teacher_batch_offset=True)

        x, t, z, noise, sigma = h.batch()
        y, labels = model.y_embedder(h.LABELS, False)
        with self.assertRaisesRegex(ValueError, "output_batch_limit"):
            with torch.no_grad():
                model._run(x, t, y, labels, output_batch_limit=0)
        with self.assertRaisesRegex(ValueError, "corrector_batch_limit"):
            with torch.no_grad():
                model._run(x, t, y, labels, None, corrector_batch_limit=2)
        with self.assertRaisesRegex(RuntimeError, "no-grad"):
            model._run(x, t, y, labels, model._no_reference(x[:2]), corrector_batch_limit=2)
        with self.assertRaisesRegex(ValueError, "final_reference_run"):
            model._training_reference_with_estimate(
                x, t, sigma, y, labels, torch.Generator().manual_seed(0),
                estimate_all=True, final_reference_run=lambda *a: None,
            )


if __name__ == "__main__":
    unittest.main()
