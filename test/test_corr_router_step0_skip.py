"""CPU coverage for the first-step sampling opt-in and December 3 configs."""

import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from easydict import EasyDict
import torch
import yaml

import sample
from config import cfg
from test import test_models_ProMoE_TC_corr_router as h
from test.test_clean_route_mechanisms import record_runs
from utils import deep_update


ROOT = Path(__file__).resolve().parents[1]
CLEAN = "B_clean_route_student_ratio0_corr_router_kl_detach_base"
ESTIMATED = "B_estimated_route_student_corr_router_kl_detach_base"
SOURCE = f"{ESTIMATED}_ref_null_drop0p25"
INFERENCE = f"{SOURCE}_skip_step0_500k"
MODEL = "ProMoE_TC_B_clean_route_corr_router"
TRAIN_ARMS = (
    (CLEAN, "0p25", 0.25),
    (CLEAN, "0p5", 0.5),
    (ESTIMATED, "0p5", 0.5),
    (CLEAN, "0p1", 0.1),
    (CLEAN, "0p75", 0.75),
    (ESTIMATED, "0p75", 0.75),
    (CLEAN, "0p35", 0.35),
    (ESTIMATED, "0p35", 0.35),
)


def load_config(name):
    return yaml.safe_load((ROOT / "configs" / f"004_ProMoE_{name}.yaml").read_text())


class StepZeroModelTests(unittest.TestCase):
    @torch.no_grad()
    def test_skip_matches_base_with_nonzero_corrector_and_default_keeps_zero_reference(self):
        x, t, _, _, _ = h.batch(sigma_value=1.0)
        base = h.build_conference().eval()
        for build_model in (h.build_corr, h.build_clean_corr):
            with self.subTest(model=build_model.__name__):
                model = h.perturb_correctors(h.perturb(build_model())).eval()
                state = model.state_dict()
                base.load_state_dict({key: state[key] for key in base.state_dict()})
                y, labels = model.y_embedder(h.LABELS, False)
                legacy = model._run(x, t, y, labels, model._no_reference(x))
                raw = base(x, t, h.LABELS)
                self.assertFalse(torch.equal(legacy, raw))
                torch.testing.assert_close(model(x, t, h.LABELS), legacy, rtol=0, atol=0)
                torch.testing.assert_close(
                    model(x, t, h.LABELS, corr_skip_no_ref_corrector=False), legacy, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    model(x, t, h.LABELS, corr_skip_no_ref_corrector=True), raw, rtol=0, atol=0
                )

    def test_model_rejects_invalid_mode_and_reference_conflicts(self):
        x, t, _, _, _ = h.batch()
        for build_model in (h.build_corr, h.build_clean_corr):
            with self.subTest(model=build_model.__name__):
                model = build_model().eval()
                with self.assertRaisesRegex(ValueError, "must be a boolean"):
                    model(x, t, h.LABELS, corr_skip_no_ref_corrector="false")
                reference = {"corr_reference_x0": x, "corr_reference_sigma": torch.ones(h.BATCH)}
                for inputs in ({"corr_reference_x0": x}, {"corr_reference_sigma": torch.ones(h.BATCH)}, reference):
                    with self.assertRaisesRegex(ValueError, "both reference inputs to be absent"):
                        model(x, t, h.LABELS, corr_skip_no_ref_corrector=True, **inputs)
                with self.assertRaisesRegex(ValueError, "corr_skip_no_ref_corrector is for sampling only"):
                    model.train()(x, t, h.LABELS, corr_skip_no_ref_corrector=True)


class StepZeroSamplerTests(unittest.TestCase):
    def test_only_first_conditional_pass_skips_and_next_pass_uses_cfg_reference(self):
        x = torch.ones(2, 4, 1, 4, 4)
        y = torch.tensor([3, 7])
        y_null = torch.full_like(y, 1000)
        settings = EasyDict(h.SamplerLoopTests.SAMPLER)
        settings.corr_reference_velocity = "cfg"
        settings.corr_skip_first_step_corrector = True

        for guide_scale in (1.0, 1.5):
            with self.subTest(guide_scale=guide_scale):
                calls = []

                def predict(latents, timestep, **kwargs):
                    calls.append(kwargs)
                    uncond = kwargs["context"] == 1000
                    velocity = torch.where(uncond, 1.0, 3.0)
                    return velocity.view(-1, 1, 1, 1).expand_as(latents.squeeze(2))

                sample.denoise_latents(predict, x, y, y_null, settings, guide_scale, "cpu", True)
                cond = [call for call in calls if call["context"] is y]
                uncond = [call for call in calls if call["context"] is y_null]
                self.assertEqual(len(cond), settings.sample_steps)
                self.assertEqual(len(uncond), settings.sample_steps if guide_scale > 1 else 0)
                self.assertIs(cond[0]["corr_skip_no_ref_corrector"], True)
                self.assertNotIn("corr_reference_x0", cond[0])
                self.assertNotIn("corr_reference_sigma", cond[0])
                for call in cond[1:]:
                    self.assertNotIn("corr_skip_no_ref_corrector", call)
                    self.assertIn("corr_reference_x0", call)
                    self.assertIn("corr_reference_sigma", call)
                torch.testing.assert_close(cond[1]["corr_reference_x0"], x - (1 + 2 * guide_scale))
                torch.testing.assert_close(cond[1]["corr_reference_sigma"], torch.ones(2))
                for call in uncond:
                    self.assertFalse(any(key.startswith("corr_") for key in call))

    def test_sampler_entrypoints_reject_non_boolean_non_router_and_current_modes(self):
        cases = (
            (True, "previous", 1, "must be a boolean"),
            (False, "previous", True, "requires a correction-router model"),
            *((True, mode, True, "reference_mode='previous'") for mode in ("current", "current_history", "current_refined")),
        )
        for uses_reference, ref_mode, skip, message in cases:
            with self.subTest(mode=ref_mode, uses_reference=uses_reference, skip=skip):
                settings = EasyDict(corr_skip_first_step_corrector=skip)
                with self.assertRaisesRegex(ValueError, message):
                    model = EasyDict(reference_mode=ref_mode)
                    sample.denoise_latents(model, None, None, None, settings, 1.0, "cpu", uses_reference)
                with patch.object(sample, "cfg", copy.deepcopy(cfg)), self.assertRaisesRegex(ValueError, message):
                    sample.main(
                        model_name=MODEL if uses_reference else "ProMoE_TC_B",
                        corr_skip_first_step_corrector=skip,
                        DiT_B_config={"corr_router_config": {"reference_mode": ref_mode}},
                    )

    def test_skip_folder_suffix_only_when_sharing_the_experiment_output(self):
        settings = EasyDict(load_config(INFERENCE))
        standard = "img256_cfg1.5_seed0_FID50K_bs128_ema"
        self.assertEqual(sample.sampling_folder_name(settings, 1.5), standard)
        settings.corr_reference_separate_output = False
        self.assertEqual(sample.sampling_folder_name(settings, 1.5), f"{standard}_corr_ref_cfg_skip_step0")
        settings.corr_skip_first_step_corrector = False
        self.assertEqual(sample.sampling_folder_name(settings, 1.5), f"{standard}_corr_ref_cfg")

    def test_restarted_cfg_replays_the_source_noise_and_class_stream(self):
        batches_per_scale = 3
        args = (batches_per_scale, 2, (4, 1, 8, 8), 1000, "cpu")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            first_guide = list(sample._sampling_input_batches(*args))
            second_guide = list(sample._sampling_input_batches(*args))
            torch.manual_seed(0)
            replayed = list(sample._sampling_input_batches(*args, prefix_batches=batches_per_scale))
        self.assertEqual(len(replayed), batches_per_scale)
        self.assertFalse(torch.equal(first_guide[0][0], second_guide[0][0]))
        for (noise, labels), (want_noise, want_labels) in zip(replayed, second_guide):
            torch.testing.assert_close(noise, want_noise, rtol=0, atol=0)
            torch.testing.assert_close(labels, want_labels, rtol=0, atol=0)


class December3ConfigTests(unittest.TestCase):
    def test_training_matrix_changes_only_the_teacher_and_probability(self):
        source = load_config(SOURCE)
        for prefix, tag, rate in TRAIN_ARMS:
            name = f"{prefix}_ref_null_drop{tag}"
            with self.subTest(name=name):
                expected = copy.deepcopy(source)
                teacher = expected["DiT_B_config"]["clean_route_config"]
                teacher["teacher_input"] = "clean" if prefix == CLEAN else "estimated"
                expected["DiT_B_config"]["corr_router_config"]["no_reference_prob"] = rate
                self.assertEqual(load_config(name), expected)

        inference = load_config(INFERENCE)
        self.assertEqual(inference["DiT_B_config"], source["DiT_B_config"])
        self.assertEqual(inference["sample_checkpoint_dir"], f"outputs/{MODEL}/004_ProMoE_{SOURCE}/checkpoints")
        self.assertEqual(inference["step_list_for_sample"], [500000])
        self.assertEqual(inference["guide_scale_list"], [1.0, 1.5])
        self.assertIs(inference["corr_skip_first_step_corrector"], True)
        self.assertIs(inference["corr_reference_separate_output"], True)

    def test_clean_teacher_null_class_config_trains_one_cpu_batch(self):
        merged = copy.deepcopy(cfg)
        deep_update(merged, load_config(f"{CLEAN}_ref_null_drop0p75"))
        cls, key = sample.model_dict[merged.model_name]
        settings = dict(merged[key], **h.MODEL_KWARGS)
        settings["MoE_config"].moe_intermediate_size = 32
        settings["MoE_config"].shared_expert_intermediate_size = 32
        model = h.perturb_correctors(h.perturb(cls(**settings)))
        with record_runs(model) as calls:
            output, gradients = h.train_step(model, "clean_corr", autocast=True)

        self.assertEqual(model.teacher_input, "clean")
        self.assertEqual(model.reference_dropout_mode, "null_class")
        self.assertGreater(model.last_corr_null_ref_count.item(), 0)
        self.assertTrue(bool(torch.isfinite(output).all()))
        self.assertEqual(set(gradients), {name for name, p in model.named_parameters() if p.requires_grad})
        self.assertTrue(all(bool(torch.isfinite(gradient).all()) for gradient in gradients.values()))
        self.assertEqual([call["grad"] for call in calls], [False, False, True])
        cond = h.dropped_labels() != 1000
        teacher_count = int(cond.sum())
        ref_count = len(calls[1]["x"]) - teacher_count
        self.assertGreater(ref_count, 0)
        self.assertEqual(len(calls[1]["result"]), ref_count)
        torch.testing.assert_close(calls[1]["x"][ref_count:], h.batch()[2][cond], rtol=0, atol=0)
        torch.testing.assert_close(calls[1]["t"][ref_count:], torch.zeros(teacher_count), rtol=0, atol=0)
