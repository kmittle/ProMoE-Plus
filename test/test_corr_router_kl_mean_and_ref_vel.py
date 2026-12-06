"""CPU coverage for clean-route block reduction and reference velocity routing."""

import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

from models import models_ProMoE_TC_clean_route as clean_route
from models import models_ProMoE_TC_corr_router as corr_router
from test import test_models_ProMoE_TC_corr_router as h


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25.yaml"
MEAN_CONFIG = ROOT / "configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_kl_block_mean.yaml"
NO_CORR_CONFIG = ROOT / "configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr.yaml"


def _build_clean(depth, reduction, routing_contrastive_lam=0):
    kwargs = dict(h.MODEL_KWARGS)
    kwargs["depth"] = depth
    moe = h.moe_config(routing_contrastive_lam=routing_contrastive_lam, interleave=False)
    torch.manual_seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        return clean_route.DiT(
            MoE_config=moe,
            clean_route_config=h.route_config(align_lam=1.0, align_block_reduction=reduction),
            **kwargs,
        )


def _clean_loss_only(model):
    model.train()
    model.zero_grad(set_to_none=True)
    x, t, z, noise, sigma = h.batch()
    torch.manual_seed(h.DROPOUT_SEED)
    output = model(
        x,
        t,
        context=h.LABELS,
        clean_route_z=z,
        clean_route_noise=noise,
        clean_route_sigma=sigma,
    )
    # AddAuxiliaryLoss carries the model's auxiliary losses through a zero
    # upstream gradient, isolating their injected backward signal.
    (output.float().sum() * 0.0).backward()
    return model


def _flat_diff(left, right, prefix=""):
    differences = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                differences.append(f"{prefix}.{key}".strip("."))
            else:
                differences.extend(_flat_diff(left[key], right[key], f"{prefix}.{key}".strip(".")))
        return differences
    if left != right:
        differences.append(prefix)
    return differences


class ConfigTests(unittest.TestCase):
    def test_new_flags_validate_and_default_to_the_explicit_values(self):
        clean_default = clean_route.parse_clean_route_config(h.route_config())
        clean_explicit = clean_route.parse_clean_route_config(h.route_config(align_block_reduction="sum"))
        self.assertEqual(clean_default, clean_explicit)
        self.assertEqual(clean_default["align_block_reduction"], "sum")
        for invalid in (None, False, 1, ["sum"], "median"):
            with self.subTest(clean_invalid=invalid), self.assertRaisesRegex(ValueError, "align_block_reduction"):
                clean_route.parse_clean_route_config(h.route_config(align_block_reduction=invalid))

        corr_default = corr_router.parse_corr_router_config(h.corr_config())
        corr_explicit = corr_router.parse_corr_router_config(h.corr_config(reference_velocity_use_corrector=True))
        self.assertEqual(corr_default, corr_explicit)
        self.assertIs(corr_default["reference_velocity_use_corrector"], True)
        for invalid in (None, 0, 1, "true"):
            with self.subTest(corr_invalid=invalid), self.assertRaisesRegex(
                ValueError, "reference_velocity_use_corrector"
            ):
                corr_router.parse_corr_router_config(
                    h.corr_config(reference_velocity_use_corrector=invalid)
                )

    def test_explicit_defaults_preserve_clean_route_and_corrector_steps_bitwise(self):
        default_route = h.perturb_correctors(h.perturb(h.build_clean_corr(align_lam=5e-4)))
        explicit_route = h.perturb_correctors(
            h.perturb(h.build_clean_corr(align_lam=5e-4, align_block_reduction="sum"))
        )
        explicit_route.load_state_dict(default_route.state_dict(), strict=True)
        default_output, default_gradients = h.train_step(default_route, "clean_corr")
        rng_state = torch.get_rng_state()
        explicit_output, explicit_gradients = h.train_step(explicit_route, "clean_corr")
        self.assertTrue(torch.equal(default_output, explicit_output))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))
        self.assertEqual(set(default_gradients), set(explicit_gradients))
        for name in default_gradients:
            self.assertTrue(torch.equal(default_gradients[name], explicit_gradients[name]), name)

        default_corr = h.perturb_correctors(h.perturb(h.build_corr()))
        explicit_corr = h.perturb_correctors(
            h.perturb(h.build_corr(reference_velocity_use_corrector=True))
        )
        explicit_corr.load_state_dict(default_corr.state_dict(), strict=True)
        default_output, default_gradients = h.train_step(default_corr, "corr")
        rng_state = torch.get_rng_state()
        explicit_output, explicit_gradients = h.train_step(explicit_corr, "corr")
        self.assertTrue(torch.equal(default_output, explicit_output))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))
        self.assertEqual(set(default_gradients), set(explicit_gradients))
        for name in default_gradients:
            self.assertTrue(torch.equal(default_gradients[name], explicit_gradients[name]), name)

    def test_yaml_arms_change_exactly_one_nested_value(self):
        parent = yaml.safe_load(PARENT.read_text())
        mean = yaml.safe_load(MEAN_CONFIG.read_text())
        no_corr = yaml.safe_load(NO_CORR_CONFIG.read_text())
        self.assertEqual(_flat_diff(parent, mean), ["DiT_B_config.clean_route_config.align_block_reduction"])
        self.assertEqual(_flat_diff(parent, no_corr), ["DiT_B_config.corr_router_config.reference_velocity_use_corrector"])
        self.assertEqual(mean["DiT_B_config"]["clean_route_config"]["align_block_reduction"], "mean")
        self.assertIs(no_corr["DiT_B_config"]["corr_router_config"]["reference_velocity_use_corrector"], False)


class BlockReductionTests(unittest.TestCase):
    def test_mean_injects_one_over_n_per_block_and_preserves_contrastive_diagnostics(self):
        for depth, expected_blocks in ((2, 2), (4, 4)):
            with self.subTest(depth=depth):
                summed = _clean_loss_only(_build_clean(depth, "sum"))
                averaged = _build_clean(depth, "mean")
                averaged.load_state_dict(summed.state_dict(), strict=True)
                # Keep a separate pair with the contrastive term enabled. Its
                # diagnostic must be independent of the KL reduction.
                contrastive_sum = _clean_loss_only(_build_clean(depth, "sum", routing_contrastive_lam=1))
                contrastive_mean = _build_clean(depth, "mean", routing_contrastive_lam=1)
                contrastive_mean.load_state_dict(contrastive_sum.state_dict(), strict=True)
                _clean_loss_only(averaged)
                _clean_loss_only(contrastive_mean)
                self.assertEqual(len(averaged.moe_blocks()), expected_blocks)
                for sum_block, mean_block in zip(summed.moe_blocks(), averaged.moe_blocks()):
                    self.assertEqual(mean_block.align_block_count, expected_blocks)
                    torch.testing.assert_close(
                        mean_block.last_align_weight,
                        sum_block.last_align_weight / expected_blocks,
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        mean_block.last_align_loss,
                        sum_block.last_align_loss / expected_blocks,
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        mean_block.cluster_centers.grad,
                        sum_block.cluster_centers.grad / expected_blocks,
                        rtol=2e-6,
                        atol=1e-8,
                    )
                sum_total = sum(block.last_align_loss for block in averaged.moe_blocks())
                expected_total = sum(
                    block.last_kl for block in averaged.moe_blocks()
                ) / expected_blocks
                torch.testing.assert_close(sum_total, expected_total, rtol=0, atol=0)
                contrastive_sum_loss = [block.last_contrastive_loss for block in contrastive_sum.moe_blocks()]
                contrastive_mean_loss = [block.last_contrastive_loss for block in contrastive_mean.moe_blocks()]
                for left, right in zip(contrastive_sum_loss, contrastive_mean_loss):
                    torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_clean_corr_subclasses_accept_the_reduction(self):
        model = h.build_clean_corr(align_lam=1.0, align_block_reduction="mean")
        self.assertTrue(all(block.align_block_reduction == "mean" for block in model.moe_blocks()))
        self.assertTrue(all(block.align_block_count == len(model.moe_blocks()) for block in model.moe_blocks()))


class ReferenceVelocityTests(unittest.TestCase):
    def test_false_uses_none_and_skips_nonzero_corrector_and_reference_dwconv(self):
        model = h.perturb_correctors(
            h.perturb(
                h.build_corr(
                    reference_velocity_use_corrector=False,
                    use_reference_dwconv=True,
                )
            )
        )
        with torch.no_grad():
            model.corr_ref_dwconv.weight.fill_(0.25)
            model.corr_ref_dwconv.bias.fill_(0.1)
        x, t, _, _, _ = h.batch()
        x = x.squeeze(2)
        y = model.y_embedder.embedding_table(h.LABELS)
        seen = []
        original_run = model._run

        def recording_run(*args, **kwargs):
            reference = args[4] if len(args) > 4 else kwargs.get("reference")
            seen.append(reference)
            return original_run(*args, **kwargs)

        model._run = recording_run
        with patch.object(corr_router.RoutingCorrector, "forward", side_effect=AssertionError("corrector called")):
            with torch.no_grad():
                actual = model._reference_velocity(x, t, y, h.LABELS)
        self.assertEqual(seen, [None])
        with torch.no_grad():
            expected = model._velocity(model._run(x, t, y, h.LABELS, None), x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_default_and_explicit_true_keep_reference_and_sampling_bitwise_equal(self):
        default = h.perturb_correctors(h.perturb(h.build_corr(use_reference_dwconv=True)))
        explicit = h.perturb_correctors(
            h.perturb(h.build_corr(use_reference_dwconv=True, reference_velocity_use_corrector=True))
        )
        explicit.load_state_dict(default.state_dict(), strict=True)
        x, t, _, _, _ = h.batch()
        x = x.squeeze(2)
        y = default.y_embedder.embedding_table(h.LABELS)
        with torch.no_grad():
            left = default._reference_velocity(x, t, y, h.LABELS)
            right = explicit._reference_velocity(x, t, y, h.LABELS)
        self.assertTrue(torch.equal(left, right))
        default.eval()
        explicit.eval()
        sampler = h.SamplerLoopTests()
        left = sampler.run_loop(default, True, guide_scale=1.5, reference_velocity="cfg")[-1]
        right = sampler.run_loop(explicit, True, guide_scale=1.5, reference_velocity="cfg")[-1]
        self.assertTrue(torch.equal(left, right))

    def test_training_and_sampling_forward_backward_for_each_switch(self):
        cases = (
            ("mean", dict(align_block_reduction="mean"), {}),
            ("reference_without_corrector", {}, {"reference_velocity_use_corrector": False}),
        )
        for name, route_overrides, corr_overrides in cases:
            with self.subTest(name=name):
                model = h.perturb_correctors(
                    h.perturb(
                        h.build_clean_corr(
                            align_lam=5e-4,
                            corr_overrides=corr_overrides,
                            **route_overrides,
                        )
                    )
                )
                output, gradients = h.train_step(model, "clean_corr")
                self.assertTrue(bool(torch.isfinite(output).all()))
                self.assertTrue(gradients)
                model.eval()
                sampled = h.SamplerLoopTests().run_loop(
                    model, True, guide_scale=1.0, reference_velocity="cfg"
                )[-1]
                self.assertTrue(bool(torch.isfinite(sampled).all()))


if __name__ == "__main__":
    unittest.main()
