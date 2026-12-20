"""CPU contracts for the 2026-12-21 B {e, h, delta_sigma} MSE and no-align batch."""
import copy
import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch
import torch.nn.functional as F
import yaml

from config import cfg
from models.auxiliary_loss import backward_with_auxiliary_loss
from models import models_ProMoE_TC_clean_route as clean_route
from models import models_ProMoE_TC_clean_route_dual_teacher as dual_teacher
from models import models_ProMoE_TC_clean_route_projector as align_projector
import sample
from test import test_models_ProMoE_TC_corr_router as h
import train
from utils import deep_update


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("scripts/_run_times/2026_12_21")
BASE_STEM = (
    "B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_"
    "drop1p0_ref_vel_no_corr_s1_null_ref_token"
)
DELTA_PARENT = f"{BASE_STEM}_delta_sigma"
PARENTS = (DELTA_PARENT,)
MODEL_NAME = "ProMoE_TC_B_clean_route_corr_router"
EXPECTED_LATENT_PATH = "/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz"

LOSS_VARIANTS = (
    ("align_mse", {"align_loss_type": "mse", "align_lam": 0.005}),
    ("no_align", {"align_lam": 0.0}),
)
# Launch order in commands.md: MSE metric ablation first, then Corr. Only no-align control.
ARMS = tuple(
    (parent, f"{parent}_{suffix}", overrides)
    for parent in PARENTS
    for suffix, overrides in LOSS_VARIANTS
)


def load_yaml(stem):
    return yaml.safe_load((ROOT / f"configs/004_ProMoE_{stem}.yaml").read_text())


def tiny_model(stem, *, full_depth=False, seed=0, perturb=True, clean_overrides=None, moe_overrides=None):
    merged = copy.deepcopy(cfg)
    deep_update(merged, load_yaml(stem))
    if clean_overrides:
        merged["DiT_B_config"]["clean_route_config"].update(clean_overrides)
    if moe_overrides:
        merged["DiT_B_config"]["MoE_config"].update(moe_overrides)
    cls, key = train.model_dict[merged.model_name]
    kwargs = dict(merged[key], **h.MODEL_KWARGS)
    if full_depth:
        kwargs["depth"] = merged[key]["depth"]
    kwargs.update(hidden_size=16, num_heads=2)
    moe = kwargs["MoE_config"]
    moe.moe_intermediate_size = moe.shared_expert_intermediate_size = 32
    torch.manual_seed(seed)
    model = cls(**kwargs)
    return h.perturb_correctors(h.perturb(model)) if perturb else model


def make_batch(seed=11, labels=(0, 1000, 2, 3)):
    torch.manual_seed(seed)
    n = len(labels)
    z = torch.randn(n, 4, 8, 8)
    noise = torch.randn_like(z)
    sigma = torch.linspace(0.15, 0.85, n)
    x = (1.0 - sigma[:, None, None, None]) * z + sigma[:, None, None, None] * noise
    t = sigma * 1000.0
    y = torch.tensor(labels, dtype=torch.long)
    return x, t, y, z, noise, sigma


class AlignLossTypeAndNoAlignModelTests(unittest.TestCase):
    def test_align_loss_type_validation_and_subclass_guards(self):
        base_clean = load_yaml(DELTA_PARENT)["DiT_B_config"]["clean_route_config"]
        base_clean_only = {
            k: v for k, v in base_clean.items()
            if k not in ("align_detach_base", "align_detach_correction", "teacher_input")
        }
        parsed_default = clean_route.parse_clean_route_config(base_clean_only)
        self.assertEqual(parsed_default["align_loss_type"], "kl")
        for loss_type in ("kl", "mse", "hard_ce"):
            parsed = clean_route.parse_clean_route_config({**base_clean_only, "align_loss_type": loss_type})
            self.assertEqual(parsed["align_loss_type"], loss_type)

        for invalid in (None, False, 1, ["mse"], "l1", "cosine", "KL"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "align_loss_type"):
                clean_route.parse_clean_route_config({**base_clean_only, "align_loss_type": invalid})

        # Subclasses with KL-specific overrides reject non-kl align_loss_type.
        merged = copy.deepcopy(cfg)
        deep_update(merged, load_yaml(DELTA_PARENT))
        moe = copy.deepcopy(merged["DiT_B_config"]["MoE_config"])
        moe.moe_intermediate_size = moe.shared_expert_intermediate_size = 32
        common = dict(h.MODEL_KWARGS)
        common.update(hidden_size=16, num_heads=2, MoE_config=moe)
        for bad_type in ("mse", "hard_ce"):
            with self.subTest(subclass="dual_teacher", bad_type=bad_type), self.assertRaisesRegex(
                ValueError, "align_loss_type"
            ):
                dual_teacher.DiT(
                    **common,
                    clean_route_config={**base_clean_only, "estimated_align_lam": 0.0005, "align_loss_type": bad_type},
                    reference_config={"skip_intervals": [1, 4]},
                )
            with self.subTest(subclass="projector", bad_type=bad_type), self.assertRaisesRegex(
                ValueError, "align_loss_type"
            ):
                align_projector.DiT(
                    **common,
                    clean_route_config={**base_clean_only, "align_loss_type": bad_type},
                    alignment_projector_config={"hidden_dim": 8},
                )

    def test_bit_identical_init_across_kl_no_align_and_mse(self):
        for parent in PARENTS:
            reference = dict(tiny_model(parent, seed=23, perturb=False).named_parameters())
            for suffix, _ in LOSS_VARIANTS:
                stem = f"{parent}_{suffix}"
                with self.subTest(stem=stem):
                    actual = dict(tiny_model(stem, seed=23, perturb=False).named_parameters())
                    self.assertEqual(list(reference), list(actual))
                    for name, param in reference.items():
                        self.assertEqual(param.shape, actual[name].shape, name)
                        self.assertTrue(torch.equal(param, actual[name]), f"init mismatch for {name}")

    def test_no_align_zero_teacher_gradient_and_passive_diagnostics(self):
        for parent in PARENTS:
            with self.subTest(parent=parent):
                self._check_no_align(parent)

    def _check_no_align(self, parent):
        x, t, y, z, noise, sigma = make_batch(seed=31)
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        def run_with_z(z_in):
            model = tiny_model(f"{parent}_no_align", full_depth=False, seed=5)
            model.train()
            torch.manual_seed(41)
            out = model(
                x, t, y,
                clean_route_z=z_in, clean_route_noise=noise, clean_route_sigma=sigma,
                corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(7),
                training_step=1,
            )
            backward_with_auxiliary_loss(out.square().mean(), scaler, 1)
            grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            return out.detach().clone(), grads, model

        out1, grads1, m1 = run_with_z(z)
        out2, grads2, _ = run_with_z(z * -3.5 + 1.2)
        self.assertTrue(torch.equal(out1, out2))
        for name in grads1:
            self.assertTrue(torch.equal(grads1[name], grads2[name]), f"no_align depended on teacher z in {name}")

        # Passive clean-teacher diagnostics remain populated with zero align loss.
        stats = train._collect_training_route_stats(m1, clean_route=True, corr_router=True)
        self.assertEqual(stats["clean_route_align_loss"], 0.0)
        self.assertEqual(stats["clean_route_align_weight"], 0.0)
        self.assertGreater(stats["clean_route_kl"], 0.0)
        self.assertGreaterEqual(stats["clean_route_agreement"], 0.0)
        self.assertLessEqual(stats["clean_route_agreement"], 1.0)
        for blk in m1.moe_blocks():
            self.assertIsNotNone(blk.last_sigma_bins)
            self.assertGreater(blk.last_sigma_bins[2].sum().item(), 0.0)

    def test_mse_exact_formula_tau_invariance_detach_base_and_diagnostics_toggle(self):
        for parent in PARENTS:
            with self.subTest(parent=parent):
                self._check_mse(parent)

    def _check_mse(self, parent):
        x, t, y, z, noise, sigma = make_batch(seed=43)
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        # 1. Exact formula against recorded float32 student/teacher cosines + tau invariance.
        def run_mse(tau, record_diagnostics=True, rc_lam=1.0, fm_scale=1.0):
            model = tiny_model(
                f"{parent}_align_mse", full_depth=False, seed=9,
                clean_overrides={"align_temperature": tau},
                moe_overrides={"routing_contrastive_lam": rc_lam},
            )
            for blk in model.moe_blocks():
                blk.keep_cosines = record_diagnostics
            model.train()
            torch.manual_seed(53)
            out = model(
                x, t, y,
                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(19),
                training_step=1, record_diagnostics=record_diagnostics,
            )
            loss = (out.square().mean() * fm_scale) if fm_scale > 0 else (out.sum() * 0.0)
            backward_with_auxiliary_loss(loss, scaler, 1)
            grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            return out.detach().clone(), grads, model

        out_a, grads_a, m_a = run_mse(0.07, record_diagnostics=True)
        out_b, grads_b, m_b = run_mse(0.50, record_diagnostics=True)
        out_nd, grads_nd, _ = run_mse(0.07, record_diagnostics=False)

        self.assertTrue(torch.equal(out_a, out_b))
        self.assertTrue(torch.equal(out_a, out_nd))
        for name in grads_a:
            self.assertTrue(torch.equal(grads_a[name], grads_b[name]), f"MSE grad changed with tau: {name}")
            self.assertTrue(torch.equal(grads_a[name], grads_nd[name]), f"MSE grad changed with diag toggle: {name}")

        # Diagnostic KL still reflects tau, while align_loss equals exact squared L2 distance.
        for blk_a, blk_b in zip(m_a.moe_blocks(), m_b.moe_blocks()):
            expected_mse = (blk_a.last_student_cosines - blk_a.last_teacher_cosines).square().sum(dim=1).mean()
            expected_align = blk_a.align_lam * expected_mse
            self.assertTrue(torch.allclose(blk_a.last_align_loss, expected_align, atol=1e-7, rtol=1e-6))
            self.assertTrue(torch.equal(blk_a.last_align_loss, blk_b.last_align_loss))
            self.assertFalse(torch.allclose(blk_a.last_kl, blk_b.last_kl))

        # 2. Pure alignment gradient (FM=0, RC=0): aligns corrector only, zero grad on cluster_centers (detach_base=True).
        _, grads_pure, m_pure = run_mse(0.07, record_diagnostics=True, rc_lam=0.0, fm_scale=0.0)
        for idx, blk in enumerate(m_pure.moe_blocks()):
            cc_name = f"blocks.{2 * idx + 1}.mlp.cluster_centers"
            self.assertEqual(grads_pure[cc_name].abs().max().item(), 0.0, f"base score leaked grad into {cc_name}")
            self.assertGreater(blk.corrector.out.weight.grad.abs().max().item(), 0.0)
            self.assertGreater(blk.corrector.reference_proj.weight.grad.abs().max().item(), 0.0)
            self.assertGreater(blk.corrector.token_proj.weight.grad.abs().max().item(), 0.0)
            self.assertEqual(blk.corrector.score_proj.weight.grad.abs().max().item(), 0.0)
            self.assertEqual(blk.corrector.condition_proj.weight.grad.abs().max().item(), 0.0)
            gap_grad = blk.corrector.reference_sigma_proj.weight.grad.abs().max().item()
            if parent == DELTA_PARENT:
                self.assertGreater(gap_grad, 0.0)
            else:
                self.assertEqual(gap_grad, 0.0)

    def test_hard_ce_exact_formula_and_diagnostics_toggle_combo_and_standalone(self):
        x, t, y, z, noise, sigma = make_batch(seed=61)
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        # Combo clean_route_corr_router with hard_ce under record_diagnostics=True vs False.
        def run_combo(record_diagnostics):
            model = tiny_model(
                DELTA_PARENT, full_depth=False, seed=13,
                clean_overrides={"align_loss_type": "hard_ce"},
            )
            for blk in model.moe_blocks():
                blk.keep_cosines = True
            model.train()
            torch.manual_seed(67)
            out = model(
                x, t, y,
                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(29),
                training_step=1, record_diagnostics=record_diagnostics,
            )
            backward_with_auxiliary_loss(out.square().mean(), scaler, 1)
            grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            return grads, model

        grads_on, m_on = run_combo(True)
        grads_off, _ = run_combo(False)
        for name in grads_on:
            self.assertTrue(torch.equal(grads_on[name], grads_off[name]), f"hard_ce combo diag mismatch: {name}")
        for blk in m_on.moe_blocks():
            expected_ce = F.cross_entropy(
                blk.last_student_cosines / blk.align_temperature,
                blk.last_teacher_cosines.argmax(dim=1),
            )
            self.assertTrue(torch.allclose(blk.last_align_loss, blk.align_lam * expected_ce, atol=1e-7, rtol=1e-6))

        # Standalone clean_route with hard_ce under record_diagnostics=False (exercises _record_teacher_only).
        merged = copy.deepcopy(cfg)
        deep_update(merged, load_yaml(DELTA_PARENT))
        base_clean = {
            k: v for k, v in merged["DiT_B_config"]["clean_route_config"].items()
            if k not in ("align_detach_base", "align_detach_correction", "teacher_input")
        }
        moe = copy.deepcopy(merged["DiT_B_config"]["MoE_config"])
        moe.moe_intermediate_size = moe.shared_expert_intermediate_size = 32
        standalone_kwargs = dict(h.MODEL_KWARGS)
        standalone_kwargs.update(hidden_size=16, num_heads=2, MoE_config=moe)

        def run_standalone(record_diagnostics):
            torch.manual_seed(17)
            m = clean_route.DiT(
                **standalone_kwargs,
                clean_route_config={**base_clean, "align_loss_type": "hard_ce"},
            )
            m = h.perturb(m).train()
            torch.manual_seed(71)
            out = m(
                x, t, y,
                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                training_step=1, record_diagnostics=record_diagnostics,
            )
            backward_with_auxiliary_loss(out.square().mean(), scaler, 1)
            return {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.requires_grad}

        g_st_on = run_standalone(True)
        g_st_off = run_standalone(False)
        for name in g_st_on:
            self.assertTrue(torch.equal(g_st_on[name], g_st_off[name]), f"hard_ce standalone diag mismatch: {name}")

    def test_full_depth_ddp_grads_all_uncond_and_sampling(self):
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        for parent, stem, _ in ARMS:
            for batch_name, labels in (("mixed", (0, 1000, 2, 3)), ("all_uncond", (1000, 1000))):
                with self.subTest(stem=stem, batch=batch_name):
                    x, t, y, z, noise, sigma = make_batch(seed=79, labels=labels)
                    model = tiny_model(stem, full_depth=True, seed=7)
                    self.assertEqual(len(model.moe_blocks()), 6)
                    self.assertEqual(model.reference_time_mode, "delta_sigma" if parent == DELTA_PARENT else "sigma_ref")
                    model.train()
                    torch.manual_seed(83)
                    out = model(
                        x, t, y,
                        clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                        corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(37),
                        training_step=1,
                    )
                    self.assertTrue(torch.isfinite(out).all())
                    backward_with_auxiliary_loss(out.square().mean(), scaler, 1)
                    for name, param in model.named_parameters():
                        if param.requires_grad:
                            self.assertIsNotNone(param.grad, f"missing grad for {name}")
                            self.assertTrue(torch.isfinite(param.grad).all(), f"non-finite grad for {name}")
                    for idx, blk in enumerate(model.moe_blocks()):
                        gap_grad = blk.corrector.reference_sigma_proj.weight.grad
                        expect_gap_grad = parent == DELTA_PARENT and batch_name == "mixed"
                        self.assertEqual(gap_grad.abs().max().item() > 0.0, expect_gap_grad, f"block {idx}")

            # 2-step CFG-fused sampling.
            with self.subTest(stem=stem, phase="sampling"):
                model = tiny_model(stem, full_depth=True, seed=7).eval()
                eval_cfg = copy.deepcopy(cfg)
                deep_update(eval_cfg, load_yaml(stem))
                eval_cfg.sample_steps = 2
                eval_cfg.use_gradient_checkpointing = False
                with torch.no_grad():
                    latents = sample.denoise_latents(
                        model, torch.randn(2, 4, 1, 8, 8), torch.tensor([1, 2]), torch.tensor([1000, 1000]),
                        eval_cfg, 1.5, torch.device("cpu"), uses_corr_reference=True,
                    )
                self.assertTrue(torch.isfinite(latents).all())


class Batch20261221ManifestTests(unittest.TestCase):
    def test_yaml_exact_diffs_and_output_guard(self):
        self.assertIn(MODEL_NAME, train.model_dict)
        self.assertEqual(sample.model_dict[MODEL_NAME], train.model_dict[MODEL_NAME])
        for parent, stem, clean_overrides in ARMS:
            cfg_path = ROOT / f"configs/004_ProMoE_{stem}.yaml"
            with self.subTest(stem=stem):
                actual = load_yaml(stem)
                expected = load_yaml(parent)
                expected["DiT_B_config"]["clean_route_config"].update(clean_overrides)
                self.assertEqual(actual, expected)
                corr = actual["DiT_B_config"]["corr_router_config"]
                if parent == DELTA_PARENT:
                    self.assertEqual(corr["reference_time_mode"], "delta_sigma")
                else:
                    self.assertFalse(corr["use_reference_sigma_input"])
                self.assertEqual(actual["model_name"], MODEL_NAME)
                self.assertEqual(actual["latent_data_path"], EXPECTED_LATENT_PATH)
                self.assertEqual(actual["gpu_ids"], [0, 1, 2, 3])
                self.assertEqual(actual["total_train_batch_size"], 256)
                self.assertEqual(actual["corr_reference_velocity"], "cfg")

                guard = subprocess.run(
                    [sys.executable, "scripts/check_output_dir.py", "--config", str(cfg_path)],
                    cwd=ROOT, text=True, capture_output=True, check=True,
                )
                self.assertIn("RESULT        : OK", guard.stdout)

    def test_commands_md_wrappers_describes_and_semantic_scripts(self):
        table = (ROOT / RUNS / "commands.md").read_text()
        self.assertNotIn("`", table)
        lines = table.splitlines()
        self.assertEqual(lines[:2], ["| 实验描述 | git分支 | 启动命令 | 输出位置 |", "|---|---|---|---|"])
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]
        self.assertEqual(len(rows), len(ARMS))
        self.assertTrue(all(len(row) == 4 for row in rows))

        expected_stems = [stem for _, stem, _ in ARMS]
        self.assertEqual({p.stem for p in (ROOT / RUNS).glob("*.sh")}, set(expected_stems))
        self.assertEqual(
            {p.name for p in (ROOT / RUNS).glob("*-describe.txt")},
            {f"{stem}-describe.txt" for stem in expected_stems},
        )

        for row, (parent, stem, _) in zip(rows, ARMS):
            with self.subTest(wrapper=stem):
                wrapper_rel = RUNS / f"{stem}.sh"
                sem_rel = f"scripts/corr_router/run_{stem}_train_sample_eval.sh"
                output = f"outputs/{MODEL_NAME}/004_ProMoE_{stem}/"
                self.assertEqual(row[1:], ["repa", f"bash {wrapper_rel}", output])
                self.assertIn("4 卡", row[0])
                wrapper_abs = ROOT / wrapper_rel
                self.assertTrue(os.access(wrapper_abs, os.X_OK))
                subprocess.run(["bash", "-n", str(wrapper_abs)], check=True)
                wrapper_txt = wrapper_abs.read_text()
                self.assertIn("Date group: 2026_12_21   GPUs needed: 4", wrapper_txt)
                self.assertIn("promoe_claim_gpus 4", [line.strip() for line in wrapper_txt.splitlines()])
                self.assertIn(f'exec bash "${{REPO_ROOT}}/{sem_rel}"', wrapper_txt)

                describe = ROOT / RUNS / f"{stem}-describe.txt"
                self.assertTrue(describe.is_file(), f"missing {describe}")
                desc_txt = describe.read_text()
                self.assertIn(output, desc_txt)
                self.assertIn(f"model_name: {MODEL_NAME}  |  config: configs/004_ProMoE_{stem}.yaml", desc_txt)
                self.assertIn(f"Parent: {parent}（", desc_txt)

                sem = ROOT / sem_rel
                self.assertTrue(os.access(sem, os.X_OK))
                subprocess.run(["bash", "-n", str(sem)], check=True)
                sem_txt = sem.read_text()
                self.assertIn('source "${SCRIPT_DIR}/_reference_dropout_train_sample_eval.sh"', sem_txt)
                self.assertIn(f'CONFIG="configs/004_ProMoE_{stem}.yaml"', sem_txt)
                self.assertIn(f'LOG="${{REPO_ROOT}}/logs/log_{stem}_train_sample_eval.log"', sem_txt)


if __name__ == "__main__":
    unittest.main()
