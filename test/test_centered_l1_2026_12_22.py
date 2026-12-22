"""CPU checks for the 2026-12-22 B per-token centered L1 ablation."""
import copy
import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch
import torch.nn.functional as F

from config import cfg
from models.auxiliary_loss import backward_with_auxiliary_loss
from models import models_ProMoE_TC_clean_route as clean_route
from models import models_ProMoE_TC_clean_route_dual_teacher as dual_teacher
from models import models_ProMoE_TC_clean_route_projector as projector
import sample
from test import test_models_ProMoE_TC_corr_router as h
from test.test_align_loss_and_no_align_2026_12_21 import (
    DELTA_PARENT, EXPECTED_LATENT_PATH, MODEL_NAME, load_yaml, make_batch, tiny_model,
)
import train
from utils import deep_update


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("scripts/_run_times/2026_12_22")
CENTERED_MSE_PARENT = f"{DELTA_PARENT}_align_centered_mse"
STEM = f"{DELTA_PARENT}_align_centered_l1"
CONFIG = f"configs/004_ProMoE_{STEM}.yaml"
SEMANTIC = f"scripts/corr_router/run_{STEM}_train_sample_eval.sh"
OUTPUT = f"outputs/{MODEL_NAME}/004_ProMoE_{STEM}/"
ALIGN_LAM = 0.001


def training_step(model, *, labels=(0, 1000, 2, 3), diagnostics=True, zero_fm=False):
    x, t, y, z, noise, sigma = make_batch(seed=43, labels=labels)
    model.train()
    torch.manual_seed(53)
    out = model(
        x, t, y, clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
        corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(19),
        training_step=1, record_diagnostics=diagnostics,
    )
    loss = out.sum() * 0.0 if zero_fm else out.square().mean()
    backward_with_auxiliary_loss(loss, torch.amp.GradScaler("cpu", enabled=False), 1)
    return out.detach()


class CenteredL1Tests(unittest.TestCase):
    def test_config_and_kl_only_subclasses(self):
        route = h.route_config(align_lam=ALIGN_LAM, align_loss_type="centered_l1")
        self.assertEqual(clean_route.parse_clean_route_config(route)["align_loss_type"], "centered_l1")
        self.assertEqual(clean_route.parse_clean_route_config(h.route_config())["align_loss_type"], "kl")
        for bad in ("l1", "centered", "centered_L1", 1):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "align_loss_type"):
                clean_route.parse_clean_route_config({**route, "align_loss_type": bad})
        with self.assertRaisesRegex(ValueError, "align_loss_type='kl'"):
            dual_teacher.DiT(
                **h.MODEL_KWARGS, MoE_config=h.moe_config(),
                clean_route_config={**route, "estimated_align_lam": 0.0005},
                reference_config={"skip_intervals": [1, 4]},
            )
        with self.assertRaisesRegex(ValueError, "align_loss_type='kl'"):
            projector.DiT(
                **h.MODEL_KWARGS, MoE_config=h.moe_config(), clean_route_config=route,
                alignment_projector_config={"hidden_dim": 8},
            )

    def test_initial_parameters_match_centered_mse_and_delta_sigma_kl(self):
        actual = dict(tiny_model(STEM, full_depth=True, seed=23, perturb=False).named_parameters())
        for stem in (CENTERED_MSE_PARENT, DELTA_PARENT):
            with self.subTest(control=stem):
                control = dict(tiny_model(stem, full_depth=True, seed=23, perturb=False).named_parameters())
                self.assertEqual(list(actual), list(control))
                for name, param in actual.items():
                    self.assertEqual(param.shape, control[name].shape, name)
                    self.assertTrue(torch.equal(param, control[name]), name)

    def test_per_token_shifts_analytic_subgradient_and_zero_residual(self):
        # Isolate the alignment term. A shared offset can still affect the FM gate.
        block = tiny_model(STEM).moe_blocks()[0]
        generator = torch.Generator().manual_seed(37)
        base, delta, teacher = torch.randint(
            -8, 9, (3, 5, block.num_routed_experts), generator=generator,
        ).float() / 16
        # Keep every coordinate strictly off the abs(0) kink so shift invariance of
        # both loss and gradient is well-defined under float32 1/12 mean rounding.
        residual_check = base + delta - teacher
        centered_check = residual_check - residual_check.mean(dim=1, keepdim=True)
        base = base + torch.where(centered_check.abs() < 1e-3, torch.full_like(base, 0.0625), torch.zeros_like(base))
        offsets = torch.tensor([[0.25], [-0.5], [0.125], [0.0], [-0.25]])

        def loss_and_grad(scores, target):
            block.set_phase("teacher", record_diagnostics=False)
            block._record_teacher(None, None, target, seq_len=len(target))
            block.set_phase("student", record_diagnostics=False)
            correction = delta.clone().requires_grad_()
            block._corr_delta = correction
            loss = block._student_losses(None, None, None, scores, None, seq_len=len(target))
            return loss.detach(), torch.autograd.grad(loss, correction)[0]

        loss, grad = loss_and_grad(base, teacher)
        residual = base + delta - teacher
        centered = residual - residual.mean(dim=1, keepdim=True)
        self.assertTrue((centered.abs() > 1e-4).all())
        signs = torch.sign(centered)
        expected_grad = ALIGN_LAM * (signs - signs.mean(dim=1, keepdim=True)) / len(base)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(grad).all())
        torch.testing.assert_close(loss, ALIGN_LAM * centered.abs().sum(dim=1).mean())
        torch.testing.assert_close(grad, expected_grad, atol=1e-9, rtol=1e-6)
        torch.testing.assert_close(grad.sum(dim=1), torch.zeros(len(base)), atol=1e-8, rtol=0)
        for scores, target in ((base + offsets, teacher), (base, teacher + offsets)):
            shifted_loss, shifted_grad = loss_and_grad(scores, target)
            torch.testing.assert_close(shifted_loss, loss, atol=1e-8, rtol=1e-6)
            torch.testing.assert_close(shifted_grad, grad, atol=1e-9, rtol=1e-6)

        # Explicit exact-zero residual check: finite zero loss and finite zero-sum subgradient at abs(0).
        zero_loss, zero_grad = loss_and_grad(base, base + delta)
        torch.testing.assert_close(zero_loss, torch.zeros_like(zero_loss), atol=1e-9, rtol=0)
        self.assertTrue(torch.isfinite(zero_grad).all())
        torch.testing.assert_close(zero_grad, torch.zeros_like(zero_grad), atol=1e-9, rtol=0)
        shifted_zero_loss, shifted_zero_grad = loss_and_grad(base + offsets, base + delta)
        torch.testing.assert_close(shifted_zero_loss, torch.zeros_like(shifted_zero_loss), atol=1e-7, rtol=0)
        self.assertTrue(torch.isfinite(shifted_zero_grad).all())
        torch.testing.assert_close(shifted_zero_grad.sum(dim=1), torch.zeros(len(base)), atol=1e-8, rtol=0)

    def assert_same_gradients(self, model, other):
        other_params = dict(other.named_parameters())
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, name)
                self.assertIsNotNone(other_params[name].grad, name)
                self.assertTrue(torch.equal(param.grad, other_params[name].grad), name)

    def test_formula_temperature_and_diagnostics(self):
        model = tiny_model(STEM, seed=9)
        warmer = tiny_model(STEM, seed=9, clean_overrides={"align_temperature": 0.5})
        quiet = tiny_model(STEM, seed=9)
        for block in model.moe_blocks():
            block.keep_cosines = True
        out = training_step(model)
        self.assertTrue(torch.equal(out, training_step(warmer)))
        # No analysis override on the non-logging path: the loss must retain its own targets.
        self.assertTrue(torch.equal(out, training_step(quiet, diagnostics=False)))
        self.assert_same_gradients(model, warmer)
        self.assert_same_gradients(model, quiet)
        for block, warm, silent in zip(model.moe_blocks(), warmer.moe_blocks(), quiet.moe_blocks()):
            student, teacher = block.last_student_cosines, block.last_teacher_cosines
            student_centered = student - student.mean(dim=1, keepdim=True)
            teacher_centered = teacher - teacher.mean(dim=1, keepdim=True)
            expected = ALIGN_LAM * (student_centered - teacher_centered).abs().sum(dim=1).mean()
            self.assertTrue(torch.equal(block.last_align_loss, expected))
            self.assertTrue(torch.equal(block.last_align_loss, warm.last_align_loss))
            log_q = F.log_softmax(teacher / 0.07, dim=1)
            log_p = F.log_softmax(student / 0.07, dim=1)
            kl_per_token = (log_q.exp() * (log_q - log_p)).sum(dim=1)
            torch.testing.assert_close(block.last_kl, kl_per_token.mean())
            torch.testing.assert_close(block.last_sigma_bins[0].sum(), kl_per_token.sum())
            self.assertFalse(block.last_kl.requires_grad)
            self.assertFalse(torch.allclose(block.last_kl, warm.last_kl))
            self.assertIsNone(silent.last_kl)
            self.assertIsNone(silent.last_align_loss)

    def test_alignment_only_updates_correctors(self):
        model = tiny_model(STEM, seed=9, moe_overrides={"routing_contrastive_lam": 0.0})
        training_step(model, zero_fm=True)
        self.assertEqual(model.x_embedder.proj.weight.grad.abs().max().item(), 0.0)
        self.assertEqual(model.blocks[0].attn.qkv.weight.grad.abs().max().item(), 0.0)
        for block in model.moe_blocks():
            self.assertTrue(block.align_detach_base)
            self.assertEqual(block.cluster_centers.grad.abs().max().item(), 0.0)
            corr = block.corrector
            for layer in (corr.out, corr.reference_proj, corr.token_proj, corr.reference_sigma_proj):
                self.assertGreater(layer.weight.grad.abs().max().item(), 0.0)
            for layer in (corr.score_proj, corr.condition_proj):
                self.assertEqual(layer.weight.grad.abs().max().item(), 0.0)

    def test_standalone_clean_route_supports_centered_l1(self):
        torch.manual_seed(11)
        model = h.perturb(clean_route.DiT(
            **h.MODEL_KWARGS,
            MoE_config=h.moe_config(routing_contrastive_lam=0.0),
            clean_route_config=h.route_config(align_lam=ALIGN_LAM, align_loss_type="centered_l1"),
        ))
        for block in model.moe_blocks():
            block.keep_cosines = True
        x, t, y, z, noise, sigma = make_batch(seed=43)
        model.train()
        out = model(x, t, y, clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma)
        backward_with_auxiliary_loss(out.sum() * 0.0, torch.amp.GradScaler("cpu", enabled=False), 1)
        for block in model.moe_blocks():
            student, teacher = block.last_student_cosines, block.last_teacher_cosines
            sc = student - student.mean(dim=1, keepdim=True)
            tc = teacher - teacher.mean(dim=1, keepdim=True)
            torch.testing.assert_close(block.last_align_loss, ALIGN_LAM * (sc - tc).abs().sum(dim=1).mean())
            self.assertGreater(block.cluster_centers.grad.abs().max().item(), 0.0)
            self.assertTrue(torch.isfinite(block.cluster_centers.grad).all())

    def test_six_blocks_mixed_and_unconditional_batches(self):
        for labels in ((0, 1000, 2, 3), (1000, 1000)):
            with self.subTest(labels=labels):
                model = tiny_model(STEM, full_depth=True, seed=7)
                self.assertEqual(len(model.moe_blocks()), 6)
                self.assertEqual(model.reference_time_mode, "delta_sigma")
                out = training_step(model, labels=labels)
                self.assertTrue(torch.isfinite(out).all())
                control = tiny_model(CENTERED_MSE_PARENT, full_depth=True, seed=7)
                self.assertTrue(torch.equal(out, training_step(control, labels=labels)))
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        self.assertIsNotNone(param.grad, name)
                        self.assertTrue(torch.isfinite(param.grad).all(), name)
                for block in model.moe_blocks():
                    if all(label == 1000 for label in labels):
                        self.assertEqual(block.last_align_loss.item(), 0.0)
                        self.assertEqual(block.corrector.out.weight.grad.abs().max().item(), 0.0)
                    else:
                        self.assertGreater(block.last_align_loss.item(), 0.0)
                        self.assertGreater(block.corrector.reference_sigma_proj.weight.grad.abs().max().item(), 0.0)

    @torch.no_grad()
    def test_two_step_cfg_sampling_matches_centered_mse(self):
        torch.manual_seed(31)
        noise = torch.randn(2, 4, 1, 8, 8)

        def denoise(stem):
            model = tiny_model(stem, full_depth=True, seed=7).eval()
            settings = copy.deepcopy(cfg)
            deep_update(settings, load_yaml(stem))
            settings.sample_steps = 2
            settings.use_gradient_checkpointing = False
            return sample.denoise_latents(
                model, noise.clone(), torch.tensor([1, 2]), torch.tensor([1000, 1000]),
                settings, 1.5, torch.device("cpu"), uses_corr_reference=True,
            )

        latents = denoise(STEM)
        self.assertTrue(torch.isfinite(latents).all())
        self.assertTrue(torch.equal(latents, denoise(CENTERED_MSE_PARENT)))


class CenteredL1ManifestTests(unittest.TestCase):
    def test_two_key_change_and_output_guard(self):
        actual = load_yaml(STEM)
        expected_from_cmse = load_yaml(CENTERED_MSE_PARENT)
        clean_cmse = expected_from_cmse["DiT_B_config"]["clean_route_config"]
        self.assertEqual(clean_cmse["align_loss_type"], "centered_mse")
        self.assertEqual(clean_cmse["align_lam"], 0.005)
        clean_cmse["align_loss_type"] = "centered_l1"
        clean_cmse["align_lam"] = ALIGN_LAM
        self.assertEqual(actual, expected_from_cmse)

        expected_from_kl = load_yaml(DELTA_PARENT)
        clean_kl = expected_from_kl["DiT_B_config"]["clean_route_config"]
        self.assertEqual(clean_kl.get("align_loss_type", "kl"), "kl")
        self.assertEqual(clean_kl["align_lam"], 0.0005)
        clean_kl["align_loss_type"] = "centered_l1"
        clean_kl["align_lam"] = ALIGN_LAM
        self.assertEqual(actual, expected_from_kl)

        self.assertEqual(actual["model_name"], MODEL_NAME)
        self.assertEqual(train.model_dict[MODEL_NAME], sample.model_dict[MODEL_NAME])
        self.assertEqual(actual["gpu_ids"], [0, 1, 2, 3])
        self.assertEqual(actual["total_train_batch_size"], 256)
        self.assertEqual(actual["latent_data_path"], EXPECTED_LATENT_PATH)
        self.assertEqual(actual["step_list_for_sample"], [300000, 500000])
        self.assertEqual(actual["guide_scale_list"], [1.0, 1.5])
        self.assertEqual(actual["corr_reference_velocity"], "cfg")
        guard = subprocess.run(
            [sys.executable, "scripts/check_output_dir.py", "--config", CONFIG],
            cwd=ROOT, text=True, capture_output=True, check=True,
        )
        self.assertIn("RESULT        : OK", guard.stdout)
        self.assertIn(OUTPUT, guard.stdout)

    def test_launch_chain_and_description(self):
        wrapper = RUNS / f"{STEM}.sh"
        desc = RUNS / f"{STEM}-describe.txt"
        self.assertIn(ROOT / wrapper, list((ROOT / RUNS).glob("*.sh")))
        self.assertIn(ROOT / desc, list((ROOT / RUNS).glob("*-describe.txt")))
        for path in (ROOT / wrapper, ROOT / SEMANTIC):
            self.assertTrue(os.access(path, os.X_OK), path)
            subprocess.run(["bash", "-n", str(path)], check=True)
        launch = (ROOT / wrapper).read_text()
        self.assertIn("Date group: 2026_12_22   GPUs needed: 4", launch)
        self.assertIn("promoe_claim_gpus 4", [line.strip() for line in launch.splitlines()])
        self.assertIn(f'exec bash "${{REPO_ROOT}}/{SEMANTIC}"', launch)
        script = (ROOT / SEMANTIC).read_text().splitlines()
        self.assertIn(f'CONFIG="{CONFIG}"', script)
        self.assertIn(f'LOG="${{REPO_ROOT}}/logs/log_{STEM}_train_sample_eval.log"', script)
        self.assertIn('source "${SCRIPT_DIR}/_reference_dropout_train_sample_eval.sh"', script)

        table = (ROOT / RUNS / "commands.md").read_text()
        self.assertNotIn("`", table)
        lines = table.split("\n\n")[0].splitlines()
        self.assertEqual(lines[0], "| 实验描述 | git分支 | 启动命令 | 输出位置 |")
        self.assertEqual(lines[1], "|---|---|---|---|")
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]
        matches = [cells for cells in rows if cells[2] == f"bash {wrapper}"]
        self.assertEqual(len(matches), 1)
        cells = matches[0]
        self.assertEqual(cells[1:], ["repa", f"bash {wrapper}", OUTPUT])
        self.assertIn("去均值 L1", cells[0])
        self.assertIn("0.001", cells[0])
        self.assertIn("4 卡", cells[0])
        description = (ROOT / desc).read_text()
        for value in (
            f"Experiment: {STEM}", f"model_name: {MODEL_NAME}  |  config: {CONFIG}",
            "ProMoE-TC B", f"Parent: {CENTERED_MSE_PARENT}", "centered_l1", "0.001",
            "4 卡", "300K", "30.86", "9.73", "500K", OUTPUT,
        ):
            self.assertIn(value, description)


if __name__ == "__main__":
    unittest.main()
