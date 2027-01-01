"""CPU checks for the B and L token-only LayerNorm ablations."""
import math
import unittest

import torch
import torch.nn.functional as F

from models import models_ProMoE_TC_corr_router as router
from models.auxiliary_loss import suppress_auxiliary_loss_backward
from test.test_align_loss_and_no_align_2026_12_21 import load_yaml, make_batch
from test.test_corr_router_detach_inputs_2026_12_22 import capture_corrector_deltas, tiny_model, training_step
from test.test_models_ProMoE_TC_corr_router import captured_inputs


PREFIX = (
    "B_clean_route_student_ratio0_corr_router_kl_no_detach_base_ref_null_"
    "drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma"
)
PARENT = f"{PREFIX}_ln3_no_input_detach"
TOKEN_LN = f"{PREFIX}_token_ln_no_input_detach"
NO_ALIGN = f"{TOKEN_LN}_no_align"
B_KL_SWEEP = (
    (f"{TOKEN_LN}_align_lam0p000005", 0.000005),
    (f"{TOKEN_LN}_align_lam0p00005", 0.00005),
    (f"{TOKEN_LN}_align_lam0p005", 0.005),
)
B_INPUT_PARENT = f"{TOKEN_LN}_align_lam0p00005"
B_INPUT_ABLATIONS = (
    (B_INPUT_PARENT.replace("ref_token_delta_sigma", "ref_only"), False),
    (B_INPUT_PARENT.replace("ref_token_delta_sigma", "ref_token_only"), True),
)
L_PARENT = PARENT.replace("B_", "L_", 1)
L_TOKEN_LN = TOKEN_LN.replace("B_", "L_", 1)
L_KL_SWEEP = (
    (f"{L_TOKEN_LN}_no_align", 0.0),
    (f"{L_TOKEN_LN}_align_lam0p00005", 0.00005),
    (f"{L_TOKEN_LN}_align_lam0p000005", 0.000005),
)


class TokenLayerNormTests(unittest.TestCase):
    def test_strict_boolean_and_default(self):
        config = load_yaml(PARENT)["DiT_B_config"]["corr_router_config"]
        self.assertNotIn("normalize_delta_sigma", config)
        settings = router.parse_corr_router_config(config)
        self.assertIs(settings["normalize_delta_sigma"], True)
        self.assertEqual(settings, router.parse_corr_router_config(dict(config, normalize_delta_sigma=True)))
        for value in (None, 0, 1, 0.0, "false", [], {}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "normalize_delta_sigma"):
                router.parse_corr_router_config(dict(config, normalize_delta_sigma=value))

    def test_legacy_forward_is_bit_identical(self):
        # Nonzero output projections make a change to the time features observable.
        for mode, normalize in (("delta_sigma", True), ("sigma_ref", False), ("log_gap", False)):
            with self.subTest(mode=mode):
                options = dict(reference_time_mode=mode)
                default = tiny_model(PARENT, corr_overrides=options)
                explicit = tiny_model(PARENT, corr_overrides=dict(options, normalize_delta_sigma=normalize))
                self.assertIs(default.normalize_delta_sigma, True)
                self.assertTrue(torch.equal(training_step(default), training_step(explicit)))

    def test_only_reference_and_current_tokens_are_normalized(self):
        model = tiny_model(TOKEN_LN, perturb=False)
        self.assertIs(model.normalize_delta_sigma, False)
        gaps = torch.tensor([0., 1., 5., 20., 50.])
        width = model.pos_embed.shape[-1]
        z = torch.randn(len(gaps), 4, 8, 8)
        cond = torch.randn(len(gaps), width)
        ref = z, gaps / 1000, gaps > 0, None
        ctx = model._corr_context(ref, cond, timestep=torch.zeros_like(gaps))
        expected_ref = F.layer_norm(model.x_embedder(z) + model.pos_embed, (width,), eps=1e-6)
        self.assertTrue(torch.equal(ctx["reference_embed"], expected_ref))
        raw = router.TimestepEmbedder.timestep_embedding(gaps, dim=width)
        time = ctx["reference_sigma_embed"]
        self.assertTrue(torch.equal(time, raw))
        torch.testing.assert_close(time.square().mean(-1).sqrt(), torch.full_like(gaps, math.sqrt(0.5)))

        tokens = torch.randn_like(expected_ref.flatten(0, 1))
        scores = torch.randn(len(tokens), 12)
        for block in model.moe_blocks():
            m = block.corrector
            self.assertIsNone(m.hidden_norm)
            self.assertEqual(m.post_act_norm, "none")
            self.assertFalse(any("norm" in name for name, _ in m.named_parameters()))
            hidden = m.sample_hidden(cond, time)
            self.assertTrue(torch.equal(hidden, m.reference_sigma_proj(raw)))
            self.assertTrue(torch.equal(m._activate(hidden), F.silu(hidden)))
            with captured_inputs(m.token_proj) as projected:
                delta = m(
                    ctx["reference_embed"].flatten(0, 1), scores, hidden,
                    hidden_tokens=tokens, tokens_per_image=expected_ref.shape[1],
                )
            self.assertTrue(torch.equal(projected[0], F.layer_norm(tokens, (width,), eps=1e-6)))
            self.assertEqual(delta.count_nonzero().item(), 0)

    def test_yaml_changes_only_normalization_and_kl_weight(self):
        expected = load_yaml(PARENT)
        config = expected["DiT_B_config"]
        config["corr_router_config"].update(
            input_norm="layernorm", normalize_delta_sigma=False, hidden_norm="none", post_act_norm="none",
        )
        for stem, weight in ((TOKEN_LN, 0.0005), (NO_ALIGN, 0.0)):
            with self.subTest(stem=stem):
                actual = load_yaml(stem)
                config["clean_route_config"]["align_lam"] = weight
                self.assertEqual(actual, expected)
                self.assertIsInstance(actual["DiT_B_config"]["clean_route_config"]["align_lam"], float)

    def test_b_kl_sweep_changes_only_float_align_lam(self):
        parent = load_yaml(TOKEN_LN)
        base_weight = parent["DiT_B_config"]["clean_route_config"]["align_lam"]
        self.assertEqual(base_weight, 0.0005)
        for stem, weight in B_KL_SWEEP:
            with self.subTest(stem=stem):
                actual = load_yaml(stem)
                clean = actual["DiT_B_config"]["clean_route_config"]
                self.assertIsInstance(clean["align_lam"], float)
                self.assertEqual(clean["align_lam"], weight)
                clean["align_lam"] = base_weight
                self.assertEqual(actual, parent)

    def test_b_kl_sweep_scales_alignment_at_fixed_initialization(self):
        parent = tiny_model(TOKEN_LN, seed=9)
        prediction = training_step(parent)
        for stem, weight in B_KL_SWEEP:
            with self.subTest(stem=stem):
                model = tiny_model(stem, seed=9)
                self.assertTrue(torch.equal(training_step(model), prediction))
                self.assert_routing_gradients(model)
                for block, ref in zip(model.moe_blocks(), parent.moe_blocks()):
                    self.assertEqual(block.align_lam, weight)
                    self.assertGreater(block.last_kl.item(), 0.)
                    self.assertTrue(torch.equal(block.last_kl, ref.last_kl))
                    torch.testing.assert_close(block.last_align_loss, weight * ref.last_kl, atol=0, rtol=1e-6)

    def test_b_input_ablation_yaml_changes_only_input_controls(self):
        for stem, use_token in B_INPUT_ABLATIONS:
            with self.subTest(stem=stem):
                expected = load_yaml(B_INPUT_PARENT)
                corr = expected["DiT_B_config"]["corr_router_config"]
                self.assertIs(corr["use_token_input"], True)
                self.assertNotIn("use_reference_sigma_input", corr)
                self.assertEqual(corr["reference_time_mode"], "delta_sigma")
                corr.update(use_reference_sigma_input=False, reference_time_mode="sigma_ref")
                if not use_token:
                    corr["use_token_input"] = False
                self.assertEqual(load_yaml(stem), expected)

    def test_b_input_ablation_normalizes_only_active_tokens(self):
        _, t, labels, z, _, sigma = make_batch()
        for stem, use_token in B_INPUT_ABLATIONS:
            with self.subTest(stem=stem):
                model = tiny_model(stem)
                width = model.pos_embed.shape[-1]
                cond = torch.randn(len(z), width)
                ctx = model._corr_context((z, sigma + 0.02, labels != 1000, sigma), cond, t)
                e = F.layer_norm(model.x_embedder(z) + model.pos_embed, (width,), eps=1e-6)
                self.assertTrue(torch.equal(ctx["reference_embed"], e))
                h = torch.randn_like(e.flatten(0, 1))
                for block in model.moe_blocks():
                    m = block.corrector
                    self.assertEqual(m.token_proj is not None, use_token)
                    self.assertIsNone(m.hidden_norm)
                    self.assertEqual(m.post_act_norm, "none")
                    self.assertFalse(any("norm" in name for name, _ in m.named_parameters()))
                    with captured_inputs(m.reference_sigma_proj) as time_inputs:
                        hidden = m.sample_hidden(cond, ctx["reference_sigma_embed"])
                    self.assertEqual(time_inputs[0].count_nonzero().item(), 0)
                    self.assertEqual(hidden.count_nonzero().item(), 0)
                    if use_token:
                        scores = torch.randn(len(h), m.out.out_features)
                        with captured_inputs(m.token_proj) as tokens:
                            m(e.flatten(0, 1), scores, hidden, hidden_tokens=h, tokens_per_image=e.shape[1])
                        self.assertTrue(torch.equal(tokens[0], F.layer_norm(h, (width,), eps=1e-6)))

    def test_b_input_ablation_gradient_paths(self):
        def check_active(parameter):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(parameter.grad.abs().max().item(), 0.)

        for stem, use_token in B_INPUT_ABLATIONS:
            with self.subTest(stem=stem):
                model = tiny_model(stem, full_depth=True, seed=9)
                # Isolate the correction from the backbone's direct FM and auxiliary gradients.
                deltas = capture_corrector_deltas(model, *make_batch(seed=43))
                self.assertEqual(len(deltas), 6)
                with suppress_auxiliary_loss_backward():
                    sum(delta.square().mean() for delta in deltas).backward()
                check_active(model.x_embedder.proj.weight)
                earlier = model.blocks[0].attn.qkv.weight
                if use_token:
                    check_active(earlier)
                else:
                    self.assertIsNone(earlier.grad)

                model.zero_grad(set_to_none=True)
                self.assertTrue(training_step(model).isfinite().all())
                for block in model.moe_blocks():
                    m = block.corrector
                    check_active(m.reference_proj.weight)
                    if use_token:
                        check_active(m.token_proj.weight)
                    else:
                        self.assertIsNone(m.token_proj)
                    self.assertIsNotNone(m.reference_sigma_proj.weight.grad)
                    self.assertEqual(m.reference_sigma_proj.weight.grad.count_nonzero().item(), 0)

    def test_l_yaml_changes_only_three_normalization_settings(self):
        expected = load_yaml(L_PARENT)
        corr = expected["DiT_L_config"]["corr_router_config"]
        self.assertNotIn("normalize_delta_sigma", corr)
        self.assertEqual(corr["hidden_norm"], "layernorm")
        self.assertEqual(corr["post_act_norm"], "layernorm")
        corr.update(normalize_delta_sigma=False, hidden_norm="none", post_act_norm="none")
        actual = load_yaml(L_TOKEN_LN)
        self.assertEqual(actual, expected)
        self.assertIs(actual["DiT_L_config"]["corr_router_config"]["normalize_delta_sigma"], False)

    def test_l_kl_sweep_changes_only_float_align_lam(self):
        expected = load_yaml(L_TOKEN_LN)
        clean = expected["DiT_L_config"]["clean_route_config"]
        self.assertEqual(clean["align_lam"], 0.0005)
        for stem, weight in L_KL_SWEEP:
            with self.subTest(stem=stem):
                actual = load_yaml(stem)
                self.assertIsInstance(actual["DiT_L_config"]["clean_route_config"]["align_lam"], float)
                clean["align_lam"] = weight
                self.assertEqual(actual, expected)

    def test_l_kl_sweep_scales_alignment_and_keeps_teacher_diagnostics(self):
        parent = tiny_model(L_TOKEN_LN, full_depth=True, seed=9)
        prediction = training_step(parent)
        for stem, weight in L_KL_SWEEP:
            with self.subTest(stem=stem):
                model = tiny_model(stem, full_depth=True, seed=9)
                self.assertTrue(torch.equal(training_step(model), prediction))
                self.assertEqual(len(model.moe_blocks()), 12)
                self.assert_routing_gradients(model)
                for block, ref in zip(model.moe_blocks(), parent.moe_blocks()):
                    self.assertEqual(block.align_lam, weight)
                    self.assertGreater(block.last_kl.item(), 0.)
                    self.assertTrue(torch.equal(block.last_kl, ref.last_kl))
                    torch.testing.assert_close(block.last_align_loss, weight * ref.last_kl, atol=0, rtol=1e-6)
                    if weight == 0.0:
                        self.assertEqual(block.last_align_weight.item(), 0.)
                        self.assertEqual(block.last_align_loss.item(), 0.)
                        self.assertGreater(block.last_teacher_load.sum().item(), 0)
                        self.assertTrue(torch.equal(block.last_teacher_load, ref.last_teacher_load))
                        self.assertTrue(torch.equal(block.last_teacher_entropy, ref.last_teacher_entropy))
                        self.assertTrue(torch.equal(block.last_agreement, ref.last_agreement))

    def test_l_full_depth_gradients_and_affine_free_norms(self):
        model = tiny_model(L_TOKEN_LN, full_depth=True, seed=9)
        self.assertEqual(len(model.blocks), 24)
        self.assertEqual(len(model.moe_blocks()), 12)
        self.assertIs(model.normalize_delta_sigma, False)
        self.assertTrue(training_step(model).isfinite().all())
        self.assert_routing_gradients(model)
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(param.grad.isfinite().all(), name)
        for index, block in enumerate(model.moe_blocks()):
            with self.subTest(moe_block=index):
                self.assertEqual(block.align_lam, 0.0005)
                self.assertGreater(block.last_align_loss.item(), 0.)
                self.assertIs(block.align_detach_base, False)
                self.assertIs(block.detach_inputs, False)
                m = block.corrector
                self.assertEqual(m.input_norm, "layernorm")
                self.assertIsNone(m.hidden_norm)
                self.assertEqual(m.post_act_norm, "none")
                self.assertFalse(any("norm" in name for name, _ in m.named_parameters()))

    def assert_routing_gradients(self, model):
        def check(parameter):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(parameter.grad.abs().max().item(), 0.)

        check(model.x_embedder.proj.weight)
        check(model.blocks[0].attn.qkv.weight)
        for index, block in enumerate(model.moe_blocks()):
            with self.subTest(moe_block=index):
                check(block.cluster_centers)
                check(block.corrector.out.weight)
                check(block.corrector.reference_proj.weight)
                check(block.corrector.token_proj.weight)

    def test_kl_only_reaches_both_routing_paths(self):
        # Disable student contrastive loss and backpropagate zero FM through AddAuxiliaryLoss.
        model = tiny_model(TOKEN_LN, full_depth=True, seed=9, moe_overrides={"routing_contrastive_lam": 0.0})
        training_step(model, zero_fm=True)
        for block in model.moe_blocks():
            self.assertEqual(block.last_contrastive_loss.item(), 0.)
            self.assertGreater(block.last_align_loss.item(), 0.)
        self.assert_routing_gradients(model)

    def test_fm_only_and_teacher_diagnostics(self):
        def fm_step(model):
            x, t, y, z, noise, sigma = make_batch(seed=43)
            out = model(
                x, t, y, clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(19),
                training_step=1, record_diagnostics=True,
            )
            with suppress_auxiliary_loss_backward():
                F.mse_loss(model._velocity(out, x), noise - z).backward()
            return out.detach()

        for stem in (TOKEN_LN, NO_ALIGN):
            with self.subTest(stem=stem):
                model = tiny_model(stem, full_depth=True, seed=9)
                out = fm_step(model)
                self.assert_routing_gradients(model)
                for block in model.moe_blocks():
                    self.assertGreater(block.last_teacher_load.sum().item(), 0)
                    self.assertGreater(block.last_kl.item(), 0.)
                    if stem == NO_ALIGN:
                        self.assertEqual(block.last_align_loss.item(), 0.)
                    else:
                        self.assertGreater(block.last_align_loss.item(), 0.)

                # Same forward, but cutting the two inputs removes their FM gradient contributions.
                control = tiny_model(stem, full_depth=True, seed=9, corr_overrides={"detach_inputs": True})
                self.assertTrue(torch.equal(out, fm_step(control)))
                for a, b in ((model.x_embedder.proj, control.x_embedder.proj),
                             (model.blocks[0].attn.qkv, control.blocks[0].attn.qkv)):
                    self.assertFalse(torch.equal(a.weight.grad, b.weight.grad))


if __name__ == "__main__":
    unittest.main()
