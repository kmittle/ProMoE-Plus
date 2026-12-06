"""CPU coverage for corrected gates and continuous reference-time inputs."""

import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
import yaml

from models import models_ProMoE_TC_clean_route_corr_router as clean_corr
from models import models_ProMoE_TC_corr_router as corr_router
from models.modules import TimestepEmbedder
from test import test_models_ProMoE_TC_corr_router as h


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25.yaml"
BASE_GATE = ROOT / "configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_base_gate.yaml"
LOG_GAP = ROOT / "configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_log_gap.yaml"


def build_clean_corr(*, align_lam=5e-4, routing_contrastive_lam=1, align_detach_base=False,
                     gate_score_source="corrected", reference_time_mode="sigma_ref", reference_mode="previous"):
    torch.manual_seed(0)
    route = h.route_config(align_lam=align_lam, align_detach_base=align_detach_base)
    corr = h.corr_config(
        gate_score_source=gate_score_source,
        reference_time_mode=reference_time_mode,
        reference_mode=reference_mode,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        return clean_corr.DiT(
            MoE_config=h.moe_config(routing_contrastive_lam=routing_contrastive_lam),
            corr_router_config=corr,
            clean_route_config=route,
            **h.MODEL_KWARGS,
        )


def flatten_config(value, prefix=()):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            result.update(flatten_config(item, prefix + (key,)))
        return result
    return {prefix: value}


class ConfigTests(unittest.TestCase):
    def test_new_options_validate_and_plain_corr_router_rejects_base_gates(self):
        defaults = corr_router.parse_corr_router_config(h.corr_config())
        explicit = corr_router.parse_corr_router_config(
            h.corr_config(gate_score_source="corrected", reference_time_mode="sigma_ref")
        )
        self.assertEqual(defaults, explicit)
        self.assertEqual(defaults["gate_score_source"], "corrected")
        self.assertEqual(defaults["reference_time_mode"], "sigma_ref")
        for key, invalid in (
            ("gate_score_source", (None, False, 1, "raw")),
            ("reference_time_mode", (None, False, 1, "timestep")),
        ):
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    corr_router.parse_corr_router_config(h.corr_config(**{key: value}))
        with self.assertRaisesRegex(ValueError, "gate_score_source"):
            h.build_corr(gate_score_source="base")

    def test_explicit_defaults_preserve_initialization_forward_and_gradients(self):
        default = h.perturb_correctors(h.perturb(build_clean_corr()))
        explicit = h.perturb_correctors(
            h.perturb(build_clean_corr(gate_score_source="corrected", reference_time_mode="sigma_ref"))
        )
        explicit.load_state_dict(default.state_dict(), strict=True)
        output, gradients = h.train_step(default, "clean_corr")
        rng_state = torch.get_rng_state()
        explicit_output, explicit_gradients = h.train_step(explicit, "clean_corr")
        self.assertTrue(torch.equal(output, explicit_output))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))
        self.assertEqual(set(gradients), set(explicit_gradients))
        for name in gradients:
            self.assertTrue(torch.equal(gradients[name], explicit_gradients[name]), name)

    def test_each_new_yaml_has_only_its_declared_difference(self):
        parent = flatten_config(yaml.safe_load(PARENT.read_text()))
        for path, key, value in (
            (BASE_GATE, ("DiT_B_config", "corr_router_config", "gate_score_source"), "base"),
            (LOG_GAP, ("DiT_B_config", "corr_router_config", "reference_time_mode"), "log_gap"),
        ):
            with self.subTest(path=path.name):
                child = flatten_config(yaml.safe_load(path.read_text()))
                differences = {
                    name: (parent.get(name), child.get(name))
                    for name in set(parent) | set(child)
                    if parent.get(name) != child.get(name)
                }
                self.assertEqual(differences, {key: (None, value)})


class GateScoreTests(unittest.TestCase):
    def test_base_gates_use_selected_raw_cosines_and_record_them(self):
        model = h.perturb_correctors(h.perturb(build_clean_corr(gate_score_source="base"))).eval()
        block = model.moe_blocks()[0]
        x, timestep, _, _, sigma = h.batch()
        hidden = torch.randn(h.BATCH, h.SEQ_LEN, block.hidden_size, generator=torch.Generator().manual_seed(31))
        labels = h.LABELS.clone()
        y = torch.randn(h.BATCH, block.hidden_size, generator=torch.Generator().manual_seed(32))
        reference = model._no_reference(x, sample_sigma=sigma.reshape(-1))
        context = model._corr_context(reference, y, timestep)
        block.set_corr_context(context, record=True)
        try:
            with torch.no_grad():
                weights, indices, _ = block.compute_router(hidden, labels, timestep)
                delta = block._corr_delta
        finally:
            block.set_corr_context(None)

        flat_labels = labels.view(-1, 1).expand(-1, h.SEQ_LEN).reshape(-1)
        cond = flat_labels != h.corr_router.UNCOND_LABEL
        flat_hidden = hidden.reshape(-1, block.hidden_size)
        cosines = F.normalize(flat_hidden[cond], p=2, dim=1) @ F.normalize(
            block.cluster_centers, p=2, dim=1
        ).T
        selected = indices.reshape(-1, block.top_k)[cond]
        expected = cosines.gather(1, selected)
        actual = weights.reshape(-1, block.top_k)[cond]
        self.assertTrue(torch.equal(actual, expected.to(actual.dtype)))
        self.assertIsNotNone(delta)
        expected_gate_sum = expected[:, 0].sum()
        expected_negative = (expected[:, 0] < 0).float().sum()
        torch.testing.assert_close(block.last_corr_bins[6].sum(), expected_gate_sum.float(), rtol=0, atol=1e-6)
        torch.testing.assert_close(block.last_corr_bins[7].sum(), expected_negative, rtol=0, atol=0)

    def test_base_gates_keep_corrector_gradients_zero_without_kl(self):
        for labels in (
            h.LABELS,
            torch.tensor([3, 7, 7, 42, 5, 6]),
            torch.full_like(h.LABELS, h.corr_router.UNCOND_LABEL),
        ):
            with self.subTest(all_unconditional=bool((labels == h.corr_router.UNCOND_LABEL).all())):
                model = h.perturb_correctors(
                    h.perturb(
                        build_clean_corr(
                            align_lam=0.0,
                            routing_contrastive_lam=0.0,
                            gate_score_source="base",
                        )
                    )
                )
                _, gradients = h.train_step(model, "clean_corr", labels=labels)
                corrector_gradients = [
                    gradient for name, gradient in gradients.items() if ".corrector." in name
                ]
                self.assertTrue(corrector_gradients)
                self.assertEqual(sum(float(gradient.abs().sum()) for gradient in corrector_gradients), 0.0)

    def test_base_gates_still_receive_the_detached_base_kl_gradient(self):
        model = h.perturb_correctors(
            h.perturb(
                build_clean_corr(
                    align_lam=1.0,
                    routing_contrastive_lam=0.0,
                    align_detach_base=True,
                    gate_score_source="base",
                )
            )
        )
        _, gradients = h.train_step(model, "clean_corr")
        corrector_gradients = [gradient for name, gradient in gradients.items() if ".corrector." in name]
        self.assertGreater(sum(float(gradient.abs().sum()) for gradient in corrector_gradients), 0.0)


class LogGapTests(unittest.TestCase):
    def _context(self, model, current_sigma, reference_sigma):
        x, _, _, _, _ = h.batch()
        timestep = torch.full((h.BATCH,), current_sigma * 1000.0)
        c = torch.randn(h.BATCH, model.blocks[0].norm1.normalized_shape[0], generator=torch.Generator().manual_seed(91))
        reference = (
            torch.zeros_like(x),
            torch.full((h.BATCH,), reference_sigma),
            torch.ones(h.BATCH, dtype=torch.bool),
            torch.full((h.BATCH,), current_sigma),
        )
        return model._corr_context(reference, c, timestep), timestep

    def test_log_gap_uses_fixed_66d_encoding_without_timestep_mlp(self):
        model = build_clean_corr(reference_time_mode="log_gap")
        block = model.moe_blocks()[0]
        self.assertEqual(block.corrector.reference_sigma_proj.in_features, 66)
        current = 0.5
        gaps = (0.0, 0.0033, 0.004, 0.05, 0.5)
        with patch.object(model.t_embedder, "forward", side_effect=AssertionError("sigma MLP called")):
            contexts = [self._context(model, current, current + gap)[0] for gap in gaps]
        embeddings = torch.stack([context["reference_sigma_embed"][0] for context in contexts])
        self.assertTrue(bool(torch.isfinite(embeddings).all()))
        self.assertGreater(torch.unique(embeddings, dim=0).shape[0], 3)
        for gap, context in zip(gaps, contexts):
            delta = (torch.tensor(current + gap) - torch.tensor(current)).clamp_min(0.0)
            u = torch.log1p(delta * 1000.0)
            expected = torch.cat((
                TimestepEmbedder.timestep_embedding(u.view(1) * 4.0, dim=64, max_period=100),
                torch.tensor([[delta, u / torch.log(torch.tensor(1001.0))]]),
            ), dim=1)
            torch.testing.assert_close(context["reference_sigma_embed"][0], expected[0], rtol=0, atol=0)

    def test_log_gap_handles_current_and_no_reference_boundaries(self):
        current_model = build_clean_corr(reference_time_mode="log_gap", reference_mode="current")
        context, _ = self._context(current_model, 0.5, 0.5)
        self.assertTrue(torch.equal(context["reference_sigma_embed"][:, 64:], torch.zeros(h.BATCH, 2)))

        model = build_clean_corr(reference_time_mode="log_gap")
        context, _ = self._context(model, 1.0, 1.0)
        self.assertTrue(torch.equal(context["reference_sigma_embed"][:, 64:], torch.zeros(h.BATCH, 2)))
        context, _ = self._context(model, 0.5, 1.0)
        self.assertTrue(bool(torch.isfinite(context["reference_sigma_embed"]).all()))

    def test_fresh_log_gap_model_matches_conference_forward_and_runs_end_to_end(self):
        conference = h.perturb(h.build_conference())
        log_gap = h.perturb(build_clean_corr(reference_time_mode="log_gap"))
        expected, _ = h.train_step(conference, "conference")
        actual, gradients = h.train_step(log_gap, "clean_corr")
        self.assertTrue(torch.equal(expected, actual))
        self.assertTrue(gradients)
        log_gap.eval()
        sample = h.SamplerLoopTests().run_loop(log_gap, True, guide_scale=1.0, reference_velocity="cfg")[-1]
        self.assertTrue(bool(torch.isfinite(sample).all()))

    def test_base_gate_arm_runs_end_to_end_without_combining_switches(self):
        model = h.perturb_correctors(h.perturb(build_clean_corr(gate_score_source="base")))
        output, gradients = h.train_step(model, "clean_corr")
        self.assertTrue(bool(torch.isfinite(output).all()))
        self.assertTrue(gradients)
        model.eval()
        sample = h.SamplerLoopTests().run_loop(model, True, guide_scale=1.0, reference_velocity="cfg")[-1]
        self.assertTrue(bool(torch.isfinite(sample).all()))


if __name__ == "__main__":
    unittest.main()
