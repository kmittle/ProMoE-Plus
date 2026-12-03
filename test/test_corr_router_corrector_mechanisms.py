"""CPU tests for the optional correction-router mechanisms."""

import contextlib
import copy
from fractions import Fraction
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
import yaml

from models.models_ProMoE_TC_corr_router import RoutingCorrector, parse_corr_router_config
from test import test_models_ProMoE_TC_corr_router as h


ROOT = Path(__file__).resolve().parents[1]
PARENT = "B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25"
ARMS = (
    ("delta_tanh1_zm", {"delta_bound": 1.0, "delta_zero_mean": True}),
    ("delta_tanh2_zm", {"delta_bound": 2.0, "delta_zero_mean": True}),
    ("delta_tanh2_zm_ref_dwconv3", {"delta_bound": 2.0, "delta_zero_mean": True, "use_reference_dwconv": True}),
    ("delta_tanh2_zm_token_input", {"delta_bound": 2.0, "delta_zero_mean": True, "use_token_input": True}),
)


def load_config(name):
    return yaml.safe_load((ROOT / "configs" / f"004_ProMoE_{name}.yaml").read_text())


def assert_same_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    torch.testing.assert_close(
        actual.reshape(-1).contiguous().view(torch.uint8),
        expected.reshape(-1).contiguous().view(torch.uint8),
        rtol=0, atol=0,
    )


class CorrectorConfigTests(unittest.TestCase):
    def test_config_types_and_incompatible_embedding_mask(self):
        for flag in ("delta_zero_mean", "use_reference_dwconv", "use_token_input"):
            self.assertIs(parse_corr_router_config(h.corr_config())[flag], False)
            self.assertIs(parse_corr_router_config(h.corr_config(**{flag: True}))[flag], True)
            for invalid in (None, 1, "false"):
                with self.subTest(flag=flag, value=invalid), self.assertRaisesRegex(ValueError, flag):
                    parse_corr_router_config(h.corr_config(**{flag: invalid}))
        self.assertIsNone(parse_corr_router_config(h.corr_config())["delta_bound"])
        for value, expected in ((1, 1.0), (Fraction(3, 2), 1.5)):
            bound = parse_corr_router_config(h.corr_config(delta_bound=value))["delta_bound"]
            self.assertIs(type(bound), float)
            self.assertEqual(bound, expected)
        for invalid in (True, False, 0, -1, float("inf"), float("-inf"), float("nan"), "1.0", 1j, 10**400):
            with self.subTest(bound=invalid), self.assertRaisesRegex(ValueError, "delta_bound"):
                parse_corr_router_config(h.corr_config(delta_bound=invalid))
        with self.assertRaisesRegex(ValueError, "use_reference_dwconv requires use_reference_embedding"):
            parse_corr_router_config(h.corr_config(use_reference_dwconv=True, use_reference_embedding=False))

    def test_explicit_defaults_preserve_state_rng_output_and_gradients(self):
        default = h.build_corr()
        init_rng = torch.get_rng_state()
        explicit = h.build_corr(
            delta_bound=None, delta_zero_mean=False, use_reference_dwconv=False, use_token_input=False
        )
        assert_same_bits(torch.get_rng_state(), init_rng)
        self.assertEqual(set(default.state_dict()), set(explicit.state_dict()))
        self.assertIsNone(default.corr_ref_dwconv)
        self.assertTrue(all(block.corrector.token_proj is None for block in default.moe_blocks()))
        for name, value in default.state_dict().items():
            with self.subTest(parameter=name):
                assert_same_bits(explicit.state_dict()[name], value)

        h.perturb_correctors(h.perturb(default))
        explicit.load_state_dict(default.state_dict(), strict=True)
        output, gradients = h.train_step(default, "corr", autocast=True)
        train_rng = torch.get_rng_state()
        actual, actual_gradients = h.train_step(explicit, "corr", autocast=True)
        assert_same_bits(actual, output)
        assert_same_bits(torch.get_rng_state(), train_rng)
        self.assertEqual(set(actual_gradients), set(gradients))
        for name, gradient in gradients.items():
            with self.subTest(gradient=name):
                assert_same_bits(actual_gradients[name], gradient)

    def test_four_configs_only_add_the_intended_options(self):
        source = load_config(PARENT)
        for suffix, options in ARMS:
            with self.subTest(arm=suffix):
                expected = copy.deepcopy(source)
                expected["DiT_B_config"]["corr_router_config"].update(options)
                self.assertEqual(load_config(f"{PARENT}_{suffix}"), expected)


class DeltaTransformTests(unittest.TestCase):
    def test_transform_order_and_bounds_in_float32(self):
        ref = torch.ones(2, 5)
        scores = torch.ones(2, 4)
        condition = torch.ones(2, 6)
        for bound in (None, 1.0, 2.0):
            for center in (False, True):
                with self.subTest(bound=bound, center=center):
                    corrector = RoutingCorrector(5, 4, 6, delta_bound=bound, delta_zero_mean=center)
                    corrector.reset_parameters(torch.Generator().manual_seed(3))
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        fresh = corrector(ref, scores, condition)
                    self.assertTrue(torch.equal(fresh, torch.zeros_like(fresh)))
                    with torch.no_grad():
                        corrector.out.bias.copy_(torch.tensor([50.0, -50.0, -50.0, -50.0]))
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        raw = corrector.out(F.silu(
                            corrector.reference_proj(ref) + corrector.score_proj(scores) + condition
                        ))
                        actual = corrector(ref, scores, condition)
                    if bound is None and not center:
                        assert_same_bits(actual, raw)
                        continue
                    expected = raw.float()
                    if bound is not None:
                        expected = bound * torch.tanh(expected / bound)
                        self.assertLessEqual(expected.abs().max().item(), bound)
                    if center:
                        expected = expected - expected.mean(dim=-1, keepdim=True)
                        torch.testing.assert_close(actual.mean(dim=-1), torch.zeros(2), rtol=0, atol=4e-6)
                    assert_same_bits(actual, expected)
                    if bound is not None and center:
                        # One saturated positive and three negative logits.
                        # Centering can reach 2 * B * (1 - 1 / 4).
                        self.assertEqual(actual.abs().max().item(), 1.5 * bound)

    def test_extreme_valid_bounds_keep_zero_output_and_finite_gradients(self):
        for bound in (5e-324, 1e-300, 1e300):
            with self.subTest(bound=bound):
                corrector = RoutingCorrector(5, 4, 6, delta_bound=bound, delta_zero_mean=True)
                corrector.reset_parameters(torch.Generator().manual_seed(3))
                delta = corrector(torch.ones(2, 5), torch.ones(2, 4), torch.ones(2, 6))
                assert_same_bits(delta, torch.zeros_like(delta))
                gradient, = torch.autograd.grad(delta[:, 0].sum(), corrector.out.bias)
                self.assertTrue(bool(torch.isfinite(gradient).all()))
                self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_centering_when_float32_sum_overflows(self):
        for bound in (None, 1e38, 1e300):
            with self.subTest(bound=bound):
                corrector = RoutingCorrector(5, 4, 6, delta_bound=bound, delta_zero_mean=True)
                corrector.reset_parameters(torch.Generator().manual_seed(3))
                with torch.no_grad():
                    corrector.out.bias.fill_(3e38)
                delta = corrector(torch.ones(2, 5), torch.ones(2, 4), torch.ones(2, 6))
                assert_same_bits(delta, torch.zeros_like(delta))
                grad_sum, = torch.autograd.grad(delta.sum(), corrector.out.bias, retain_graph=True)
                torch.testing.assert_close(grad_sum, torch.zeros_like(grad_sum), rtol=0, atol=0)
                gradient, = torch.autograd.grad(delta[:, 0].sum(), corrector.out.bias)
                self.assertTrue(bool(torch.isfinite(gradient).all()))
                self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_fm_and_kl_each_reach_the_transformed_corrector(self):
        x, t, z, noise, sigma = h.batch()
        for bound in (1.0, 2.0):
            for objective in ("fm", "kl"):
                with self.subTest(bound=bound, objective=objective):
                    model = h.build_clean_corr(
                        corr_overrides={"delta_bound": bound, "delta_zero_mean": True},
                        teacher_input="estimated", align_detach_base=True,
                        align_lam=5e-4 if objective == "kl" else 0.0,
                    )
                    h.perturb_correctors(h.perturb(model))
                    blocks = model.moe_blocks()
                    for block in blocks:
                        block.routing_contrastive_lam = 0.0
                    torch.manual_seed(h.DROPOUT_SEED)
                    output = model(x, t, **h.model_inputs("clean_corr", h.LABELS, z, noise, sigma))
                    # AddAuxiliaryLoss still sends the KL gradient when the
                    # upstream FM gradient is zero.
                    if objective == "kl":
                        loss = output.sum() * 0.0
                    else:
                        loss = F.mse_loss(output[:, :4].reshape_as(noise), noise - z)
                    gradients = torch.autograd.grad(loss, tuple(b.corrector.out.weight for b in blocks))
                    for gradient in gradients:
                        self.assertTrue(bool(torch.isfinite(gradient).all()))
                        self.assertGreater(gradient.abs().sum().item(), 0.0)


class CorrectorInputTests(unittest.TestCase):
    def test_zero_initialized_depthwise_residual_preserves_reference_and_prediction_bits(self):
        base = h.build_corr().eval()
        init_rng = torch.get_rng_state()
        model = h.build_corr(use_reference_dwconv=True).eval()
        assert_same_bits(torch.get_rng_state(), init_rng)
        conv = model.corr_ref_dwconv
        self.assertEqual(conv.groups, h.MODEL_KWARGS["hidden_size"])
        self.assertEqual(conv.kernel_size, (3, 3))
        self.assertEqual(conv.padding, (1, 1))
        assert_same_bits(conv.weight, torch.zeros_like(conv.weight))
        assert_same_bits(conv.bias, torch.zeros_like(conv.bias))

        h.perturb_correctors(h.perturb(base))
        incompatible = model.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(set(incompatible.missing_keys), {"corr_ref_dwconv.weight", "corr_ref_dwconv.bias"})
        self.assertFalse(incompatible.unexpected_keys)
        x, t, z, _, _ = h.batch()
        inputs = dict(context=h.LABELS, corr_reference_x0=z, corr_reference_sigma=t / 1000)
        for autocast in (False, True):
            precision = torch.autocast("cpu", dtype=torch.bfloat16) if autocast else contextlib.nullcontext()
            with self.subTest(autocast=autocast), precision, torch.no_grad():
                reference = model._eval_reference(x, z, t / 1000)
                c = torch.zeros(h.BATCH, h.MODEL_KWARGS["hidden_size"])
                assert_same_bits(
                    model._corr_context(reference, c)["reference_embed"],
                    base._corr_context(reference, c)["reference_embed"],
                )
                assert_same_bits(model(x, t, **inputs), base(x, t, **inputs))

    def test_depthwise_residual_precedes_position_and_has_isolated_gradient(self):
        model = h.perturb_correctors(h.build_corr(use_reference_dwconv=True))
        with torch.no_grad():
            model.corr_ref_dwconv.weight.fill_(0.25)
        x, t, z, _, _ = h.batch()
        z.requires_grad_()
        hidden = h.MODEL_KWARGS["hidden_size"]
        reference = model._eval_reference(x, z, t / 1000)
        c = torch.zeros(h.BATCH, hidden)
        with h.captured_outputs(model.corr_ref_dwconv) as conv_outputs:
            model._corr_context(reference, c)
            with torch.no_grad():
                model.pos_embed.add_(1.0)
            context = model._corr_context(reference, c)
        assert_same_bits(conv_outputs[0], conv_outputs[1])
        patch_ref = model.x_embedder(z.squeeze(2)).detach()
        expected = patch_ref + conv_outputs[1].flatten(2).transpose(1, 2) + model.pos_embed
        assert_same_bits(context["reference_embed"], expected)

        block = model.moe_blocks()[0]
        block.set_corr_context(context)
        try:
            block.compute_router(torch.randn(h.BATCH, h.SEQ_LEN, hidden), h.LABELS)
            block._corr_delta.square().mean().backward()
        finally:
            block.set_corr_context(None)
        for parameter in model.corr_ref_dwconv.parameters():
            self.assertGreater(parameter.grad.abs().sum().item(), 0.0)
        self.assertIsNone(z.grad)
        self.assertTrue(all(p.grad is None for p in model.x_embedder.parameters()))

        with patch.object(model.x_embedder, "forward", return_value=patch_ref[:, :-1]):
            with self.assertRaisesRegex(ValueError, "patch grid"):
                model._corr_context(reference, c)

    def test_current_token_projection_uses_detached_inputs(self):
        model = h.perturb_correctors(h.build_corr(use_token_input=True))
        block = model.moe_blocks()[0]
        self.assertIsNone(block.corrector.token_proj.bias)
        with torch.no_grad():
            block.corrector.score_proj.weight.zero_()
        x, _, _, _, _ = h.batch()
        hidden = h.MODEL_KWARGS["hidden_size"]
        tokens = torch.randn(h.BATCH, h.SEQ_LEN, hidden, requires_grad=True)
        context = model._corr_context(model._no_reference(x), torch.zeros(h.BATCH, hidden))
        block.set_corr_context(context)
        try:
            block.compute_router(torch.zeros_like(tokens), h.LABELS)
            without_token = block._corr_delta.detach().clone()
            block.compute_router(tokens, h.LABELS)
            self.assertFalse(torch.equal(without_token, block._corr_delta))
            block._corr_delta.square().mean().backward()
        finally:
            block.set_corr_context(None)
        self.assertIsNone(tokens.grad)
        self.assertGreater(block.corrector.token_proj.weight.grad.abs().sum().item(), 0.0)
        with self.assertRaisesRegex(ValueError, "requires hidden_tokens"):
            block.corrector(torch.zeros(2, hidden), torch.zeros(2, 4), torch.zeros(2, 16))

    def test_all_unconditional_batch_keeps_optional_parameters_in_the_graph(self):
        model = h.build_clean_corr(corr_overrides={
            "use_reference_dwconv": True, "use_token_input": True, "delta_bound": 2.0, "delta_zero_mean": True,
        })
        output, gradients = h.train_step(model, "clean_corr", labels=torch.full_like(h.LABELS, 1000), autocast=True)
        self.assertTrue(bool(torch.isfinite(output).all()))
        self.assertEqual(set(gradients), {name for name, p in model.named_parameters() if p.requires_grad})
        optional = [grad for name, grad in gradients.items() if "corr_ref_dwconv" in name or ".token_proj." in name]
        self.assertEqual(len(optional), 2 + len(model.moe_blocks()))
        self.assertTrue(all(bool((grad == 0).all()) for grad in optional))

    def test_combined_experiments_train_and_infer(self):
        from config import cfg
        from sample import model_dict
        from utils import deep_update

        x, t, z, _, _ = h.batch()
        for suffix in ("delta_tanh2_zm_ref_dwconv3", "delta_tanh2_zm_token_input"):
            with self.subTest(arm=suffix):
                data = load_config(f"{PARENT}_{suffix}")
                merged = copy.deepcopy(cfg)
                deep_update(merged, data)
                cls, key = model_dict[data["model_name"]]
                kwargs = dict(merged[key], **h.MODEL_KWARGS)
                kwargs["MoE_config"].moe_intermediate_size = 32
                kwargs["MoE_config"].shared_expert_intermediate_size = 32
                model = cls(**kwargs)
                output, gradients = h.train_step(model, "clean_corr", autocast=True)
                self.assertTrue(bool(torch.isfinite(output).all()))
                self.assertEqual(set(gradients), {name for name, p in model.named_parameters() if p.requires_grad})
                self.assertTrue(all(bool(torch.isfinite(gradient).all()) for gradient in gradients.values()))
                with torch.no_grad():
                    result = model.eval()(x, t, h.LABELS, corr_reference_x0=z, corr_reference_sigma=t / 1000)
                self.assertEqual(result.shape, output.shape)
                self.assertTrue(bool(torch.isfinite(result).all()))
