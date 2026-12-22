"""CPU checks for the 2026-12-22 B {e, h, delta_sigma} x10 KL align_lam sweep."""
import copy
import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch

from config import cfg
from models.auxiliary_loss import backward_with_auxiliary_loss
import sample
from test.test_align_loss_and_no_align_2026_12_21 import (
    DELTA_PARENT, EXPECTED_LATENT_PATH, MODEL_NAME, load_yaml, make_batch, tiny_model,
)
import train
from utils import deep_update


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("scripts/_run_times/2026_12_22")
SWEEP_ARMS = (
    ("align_lam0p005", 0.005, "0.005", "×10"),
    ("align_lam0p00005", 0.00005, "0.00005", "÷10"),
)


def training_step(model, *, labels=(0, 1000, 2, 3), zero_fm=False):
    x, t, y, z, noise, sigma = make_batch(seed=43, labels=labels)
    model.train()
    torch.manual_seed(53)
    out = model(
        x, t, y, clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
        corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(19),
        training_step=1, record_diagnostics=True,
    )
    loss = out.sum() * 0.0 if zero_fm else out.square().mean()
    backward_with_auxiliary_loss(loss, torch.amp.GradScaler("cpu", enabled=False), 1)
    return out.detach()


class KLLamSweepModelTests(unittest.TestCase):
    def test_initial_parameters_and_sampling_match_delta_sigma_control(self):
        control_model = tiny_model(DELTA_PARENT, full_depth=True, seed=23, perturb=False)
        control_params = dict(control_model.named_parameters())

        torch.manual_seed(31)
        noise = torch.randn(2, 4, 1, 8, 8)

        @torch.no_grad()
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

        control_latents = denoise(DELTA_PARENT)
        for suffix, lam, _, _ in SWEEP_ARMS:
            stem = f"{DELTA_PARENT}_{suffix}"
            with self.subTest(stem=stem):
                arm = tiny_model(stem, full_depth=True, seed=23, perturb=False)
                for block in arm.moe_blocks():
                    self.assertEqual(block.align_loss_type, "kl")
                    self.assertAlmostEqual(block.align_lam, lam, places=12)
                    self.assertTrue(block.align_detach_base)
                actual_params = dict(arm.named_parameters())
                self.assertEqual(list(actual_params), list(control_params))
                for name, param in actual_params.items():
                    self.assertTrue(torch.equal(param, control_params[name]), name)
                latents = denoise(stem)
                self.assertTrue(torch.isfinite(latents).all())
                self.assertTrue(torch.equal(latents, control_latents))

    def test_pure_kl_loss_and_corrector_gradients_scale_linearly_with_align_lam(self):
        ref = tiny_model(DELTA_PARENT, seed=9, moe_overrides={"routing_contrastive_lam": 0.0})
        ref_out = training_step(ref, zero_fm=True)
        ref_grads = [block.corrector.out.weight.grad.clone() for block in ref.moe_blocks()]
        ref_losses = [block.last_align_loss.clone() for block in ref.moe_blocks()]
        for grad, loss in zip(ref_grads, ref_losses):
            self.assertGreater(grad.abs().max().item(), 0.0)
            self.assertGreater(loss.item(), 0.0)

        for suffix, lam, _, _ in SWEEP_ARMS:
            stem = f"{DELTA_PARENT}_{suffix}"
            ratio = lam / 0.0005
            with self.subTest(stem=stem, ratio=ratio):
                arm = tiny_model(stem, seed=9, moe_overrides={"routing_contrastive_lam": 0.0})
                out = training_step(arm, zero_fm=True)
                self.assertTrue(torch.equal(out, ref_out))
                self.assertEqual(arm.x_embedder.proj.weight.grad.abs().max().item(), 0.0)
                self.assertEqual(arm.blocks[0].attn.qkv.weight.grad.abs().max().item(), 0.0)
                for block, ref_grad, ref_loss in zip(arm.moe_blocks(), ref_grads, ref_losses):
                    self.assertEqual(block.cluster_centers.grad.abs().max().item(), 0.0)
                    torch.testing.assert_close(block.last_align_loss, ref_loss * ratio, atol=1e-7, rtol=1e-5)
                    torch.testing.assert_close(
                        block.corrector.out.weight.grad, ref_grad * ratio, atol=1e-7, rtol=1e-5,
                    )

    def test_six_blocks_mixed_and_unconditional_batches_finite(self):
        for suffix, _, _, _ in SWEEP_ARMS:
            stem = f"{DELTA_PARENT}_{suffix}"
            for labels in ((0, 1000, 2, 3), (1000, 1000)):
                with self.subTest(stem=stem, labels=labels):
                    model = tiny_model(stem, full_depth=True, seed=7)
                    self.assertEqual(len(model.moe_blocks()), 6)
                    out = training_step(model, labels=labels)
                    self.assertTrue(torch.isfinite(out).all())
                    for name, param in model.named_parameters():
                        if param.requires_grad:
                            self.assertIsNotNone(param.grad, name)
                            self.assertTrue(torch.isfinite(param.grad).all(), name)


class KLLamSweepManifestTests(unittest.TestCase):
    def test_single_key_diffs_output_guards_and_launch_chains(self):
        table = (ROOT / RUNS / "commands.md").read_text()
        self.assertNotIn("`", table)
        lines = table.split("\n\n")[0].splitlines()
        self.assertEqual(lines[:2], ["| 实验描述 | git分支 | 启动命令 | 输出位置 |", "|---|---|---|---|"])
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]

        for suffix, lam, lam_str, factor in SWEEP_ARMS:
            stem = f"{DELTA_PARENT}_{suffix}"
            config = f"configs/004_ProMoE_{stem}.yaml"
            semantic = f"scripts/corr_router/run_{stem}_train_sample_eval.sh"
            wrapper = RUNS / f"{stem}.sh"
            desc = RUNS / f"{stem}-describe.txt"
            output = f"outputs/{MODEL_NAME}/004_ProMoE_{stem}/"

            with self.subTest(stem=stem):
                actual = load_yaml(stem)
                clean = actual["DiT_B_config"]["clean_route_config"]
                self.assertIn(f"    align_lam: {lam_str}", (ROOT / config).read_text().splitlines())
                self.assertIsInstance(clean["align_lam"], float)
                self.assertAlmostEqual(clean["align_lam"], lam, places=12)

                expected = load_yaml(DELTA_PARENT)
                expected["DiT_B_config"]["clean_route_config"]["align_lam"] = lam
                self.assertEqual(actual, expected)
                self.assertEqual(actual["model_name"], MODEL_NAME)
                self.assertEqual(train.model_dict[MODEL_NAME], sample.model_dict[MODEL_NAME])
                self.assertEqual(actual["gpu_ids"], [0, 1, 2, 3])
                self.assertEqual(actual["total_train_batch_size"], 256)
                self.assertEqual(actual["latent_data_path"], EXPECTED_LATENT_PATH)
                self.assertEqual(actual["step_list_for_sample"], [300000, 500000])
                self.assertEqual(actual["guide_scale_list"], [1.0, 1.5])
                self.assertEqual(actual["corr_reference_velocity"], "cfg")

                guard = subprocess.run(
                    [sys.executable, "-B", "scripts/check_output_dir.py", "--config", config],
                    cwd=ROOT, text=True, capture_output=True, check=True,
                )
                self.assertIn("RESULT        : OK", guard.stdout)
                self.assertIn(output, guard.stdout)

                for path in (ROOT / wrapper, ROOT / semantic):
                    self.assertTrue(os.access(path, os.X_OK), path)
                    subprocess.run(["bash", "-n", str(path)], check=True)
                launch = (ROOT / wrapper).read_text()
                self.assertIn("Date group: 2026_12_22   GPUs needed: 4", launch)
                self.assertIn("promoe_claim_gpus 4", [line.strip() for line in launch.splitlines()])
                self.assertIn(f'exec bash "${{REPO_ROOT}}/{semantic}"', launch)
                script = (ROOT / semantic).read_text().splitlines()
                self.assertIn(f'CONFIG="{config}"', script)
                self.assertIn(f'LOG="${{REPO_ROOT}}/logs/log_{stem}_train_sample_eval.log"', script)
                self.assertIn('source "${SCRIPT_DIR}/_reference_dropout_train_sample_eval.sh"', script)

                matches = [cells for cells in rows if cells[2] == f"bash {wrapper}"]
                self.assertEqual(len(matches), 1)
                cells = matches[0]
                self.assertEqual(cells[1:], ["repa", f"bash {wrapper}", output])
                self.assertIn(lam_str, cells[0])
                self.assertIn(factor, cells[0])
                self.assertIn("4 卡", cells[0])

                description = (ROOT / desc).read_text()
                for value in (
                    f"Experiment: {stem}", f"model_name: {MODEL_NAME}  |  config: {config}",
                    "ProMoE-TC B", f"Parent: {DELTA_PARENT}", lam_str, factor,
                    "4 卡", "300K", "30.86", "9.73", "500K", output,
                ):
                    self.assertIn(value, description)


if __name__ == "__main__":
    unittest.main()
