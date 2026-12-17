"""CPU contracts for the 2026-12-17 B/L corrector input subtraction and token-swap batch."""
import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch
import yaml

from config import cfg
from models.auxiliary_loss import backward_with_auxiliary_loss
from models.models_ProMoE_TC_corr_router import RoutingCorrector, parse_corr_router_config
import sample
from test import test_models_ProMoE_TC_corr_router as h
import train
from utils import deep_update


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("scripts/_run_times/2026_12_17")
BASE_STEM = "clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null"
MODEL_FOR_SCALE = {
    "B": "ProMoE_TC_B_clean_route_corr_router",
    "L": "ProMoE_TC_L_clean_route_corr_router",
}
CONFIG_KEY_FOR_SCALE = {"B": "DiT_B_config", "L": "DiT_L_config"}
MOE_WIDTH_FOR_SCALE = {"B": 1536, "L": 2048}
EXPECTED_LATENT_PATH = "/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz"

# (suffix, corr_router_config overrides relative to the s1_null mother)
ARMS = (
    ("no_score", {"use_score_input": False}),
    ("no_score_no_ref_sigma", {"use_score_input": False, "use_reference_sigma_input": False}),
    (
        "no_score_no_ref_sigma_no_cond",
        {"use_score_input": False, "use_reference_sigma_input": False, "use_condition_input": False},
    ),
    ("no_score_token_input", {"use_score_input": False, "use_token_input": True}),
)


def load_yaml(stem):
    return yaml.safe_load((ROOT / f"configs/004_ProMoE_{stem}.yaml").read_text())


def tiny_model(stem, *, full_depth=False, seed=0):
    merged = copy.deepcopy(cfg)
    deep_update(merged, load_yaml(stem))
    cls, key = train.model_dict[merged.model_name]
    kwargs = dict(merged[key], **h.MODEL_KWARGS)
    if full_depth:
        kwargs["depth"] = merged[key]["depth"]
    kwargs.update(hidden_size=16, num_heads=2)
    moe = kwargs["MoE_config"]
    moe.moe_intermediate_size = moe.shared_expert_intermediate_size = 32
    torch.manual_seed(seed)
    return h.perturb_correctors(h.perturb(cls(**kwargs)))


class CorrectorInputSubtractionModelTests(unittest.TestCase):
    def test_defaults_validation_and_bit_parity(self):
        base_cfg = load_yaml(f"B_{BASE_STEM}")["DiT_B_config"]["corr_router_config"]
        parsed = parse_corr_router_config(base_cfg)
        self.assertIs(parsed["use_condition_input"], True)
        self.assertIs(parsed["use_reference_sigma_input"], True)

        for flag in ("use_condition_input", "use_reference_sigma_input"):
            with self.assertRaises(ValueError):
                parse_corr_router_config({**base_cfg, flag: 1})
            with self.assertRaises(ValueError):
                RoutingCorrector(16, 4, 12, **{flag: 0})

        with self.assertRaises(ValueError):
            parse_corr_router_config({**base_cfg, "reference_time_mode": "log_gap", "use_reference_sigma_input": False})
        with self.assertRaises(ValueError):
            RoutingCorrector(16, 4, 12, reference_time_mode="log_gap", use_reference_sigma_input=False)

        # Explicit defaults match omitted keys bit-for-bit on forward and gradients.
        merged_a = copy.deepcopy(cfg)
        deep_update(merged_a, load_yaml(f"B_{BASE_STEM}"))
        merged_b = copy.deepcopy(merged_a)
        merged_b.DiT_B_config.corr_router_config.use_condition_input = True
        merged_b.DiT_B_config.corr_router_config.use_reference_sigma_input = True

        def build(m):
            cls, key = train.model_dict[m.model_name]
            kwargs = dict(m[key], **h.MODEL_KWARGS)
            kwargs.update(hidden_size=16, num_heads=2)
            kwargs["MoE_config"].moe_intermediate_size = kwargs["MoE_config"].shared_expert_intermediate_size = 32
            torch.manual_seed(11)
            return h.perturb_correctors(h.perturb(cls(**kwargs)))

        model_a = build(merged_a)
        model_b = build(merged_b)
        torch.manual_seed(12)
        z = torch.randn(3, 4, 8, 8)
        noise = torch.randn_like(z)
        sigma = torch.tensor([0.2, 0.5, 0.8])
        x = (1.0 - sigma[:, None, None, None]) * z + sigma[:, None, None, None] * noise
        t = sigma * 1000.0
        y = torch.tensor([1, 1000, 3])
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        torch.manual_seed(99)
        out_a = model_a(
            x, t, y, clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
            corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(7), training_step=0,
        )
        backward_with_auxiliary_loss(out_a.square().mean(), scaler, 1)

        torch.manual_seed(99)
        out_b = model_b(
            x, t, y, clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
            corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(7), training_step=0,
        )
        backward_with_auxiliary_loss(out_b.square().mean(), scaler, 1)

        self.assertTrue(torch.equal(out_a, out_b))
        for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
            self.assertEqual(na, nb)
            self.assertEqual(pa.grad is None, pb.grad is None, na)
            if pa.grad is not None:
                self.assertTrue(torch.equal(pa.grad, pb.grad), na)

    def test_routing_corrector_input_mask_invariance(self):
        torch.manual_seed(21)
        n_img, seq_len, dim, n_exp, hidden = 2, 4, 16, 4, 12
        ref = torch.randn(n_img * seq_len, dim)
        ref_alt = torch.randn_like(ref)
        scores = torch.randn(n_img * seq_len, n_exp)
        scores_alt = torch.randn_like(scores)
        cond = torch.randn(n_img, dim)
        cond_alt = torch.randn_like(cond)
        ref_sig = torch.randn(n_img, dim)
        ref_sig_alt = torch.randn_like(ref_sig)
        tok = torch.randn(n_img * seq_len, dim)
        tok_alt = torch.randn_like(tok)

        for suffix, overrides in ARMS:
            use_score = overrides.get("use_score_input", True)
            use_ref_sig = overrides.get("use_reference_sigma_input", True)
            use_cond = overrides.get("use_condition_input", True)
            use_tok = overrides.get("use_token_input", False)

            corr = RoutingCorrector(
                dim, n_exp, hidden,
                use_score_input=use_score,
                use_condition_input=use_cond,
                use_reference_sigma_input=use_ref_sig,
                use_token_input=use_tok,
            )
            corr.reset_parameters(torch.Generator().manual_seed(33))
            with torch.no_grad():
                corr.out.weight.normal_(std=0.25)
                corr.out.bias.normal_(std=0.1)

            for tpi in (None, seq_len):
                with self.subTest(arm=suffix, tokens_per_image=tpi):
                    def run(r, s, c, rs, tk):
                        sh = corr.sample_hidden(c, rs)
                        if tpi is None:
                            sh = sh[:, None, :].expand(-1, seq_len, -1).reshape(-1, hidden)
                        return corr(r, s, sh, tk if use_tok else None, tokens_per_image=tpi)

                    base = run(ref, scores, cond, ref_sig, tok)
                    # Scores are masked in all four arms.
                    self.assertTrue(torch.equal(base, run(ref, scores_alt, cond, ref_sig, tok)))
                    # Reference embedding is always active.
                    self.assertFalse(torch.equal(base, run(ref_alt, scores, cond, ref_sig, tok)))
                    # Reference sigma active only in arms 1 and 4.
                    rs_out = run(ref, scores, cond, ref_sig_alt, tok)
                    self.assertEqual(torch.equal(base, rs_out), not use_ref_sig)
                    # Condition active in arms 1, 2, 4; masked in arm 3.
                    c_out = run(ref, scores, cond_alt, ref_sig, tok)
                    self.assertEqual(torch.equal(base, c_out), not use_cond)
                    # Current token active in arm 4.
                    if use_tok:
                        self.assertFalse(torch.equal(base, run(ref, scores, cond, ref_sig, tok_alt)))

    def test_training_ddp_grads_eval_backbone_adaln_and_full_depth(self):
        torch.manual_seed(41)
        z = torch.randn(4, 4, 8, 8)
        noise = torch.randn_like(z)
        sigma = torch.tensor([0.15, 0.35, 0.65, 0.9])
        x = (1.0 - sigma[:, None, None, None]) * z + sigma[:, None, None, None] * noise
        t = sigma * 1000.0
        y = torch.tensor([0, 1000, 2, 3])
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        for scale in ("B", "L"):
            for suffix, overrides in ARMS:
                stem = f"{scale}_{BASE_STEM}_{suffix}"
                with self.subTest(stem=stem):
                    model = tiny_model(stem, full_depth=True, seed=5)
                    expected_moe = 6 if scale == "B" else 12
                    self.assertEqual(len(model.moe_blocks()), expected_moe)

                    model.train()
                    torch.manual_seed(55)
                    out = model(
                        x, t, y,
                        clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                        corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(9),
                        training_step=1,
                    )
                    self.assertTrue(torch.isfinite(out).all())
                    backward_with_auxiliary_loss(out.square().mean(), scaler, 1)

                    for name, param in model.named_parameters():
                        if param.requires_grad:
                            self.assertIsNotNone(param.grad, f"missing grad for {name}")
                            self.assertTrue(torch.isfinite(param.grad).all(), f"non-finite grad for {name}")

                    use_ref_sig = overrides.get("use_reference_sigma_input", True)
                    use_cond = overrides.get("use_condition_input", True)
                    use_tok = overrides.get("use_token_input", False)

                    for idx, blk in enumerate(model.moe_blocks()):
                        corr = blk.corrector
                        self.assertEqual(corr.score_proj.weight.grad.abs().max().item(), 0.0, f"block {idx} score_proj")
                        self.assertGreater(corr.reference_proj.weight.grad.abs().max().item(), 0.0)
                        if use_ref_sig:
                            self.assertGreater(corr.reference_sigma_proj.weight.grad.abs().max().item(), 0.0)
                        else:
                            self.assertEqual(corr.reference_sigma_proj.weight.grad.abs().max().item(), 0.0)
                        if use_cond:
                            self.assertGreater(corr.condition_proj.weight.grad.abs().max().item(), 0.0)
                        else:
                            self.assertEqual(corr.condition_proj.weight.grad.abs().max().item(), 0.0)
                        if use_tok:
                            self.assertIsNotNone(corr.token_proj)
                            self.assertGreater(corr.token_proj.weight.grad.abs().max().item(), 0.0)
                        else:
                            self.assertIsNone(corr.token_proj)

                    stats = train._collect_training_route_stats(model, clean_route=True, corr_router=True)
                    self.assertGreater(len(stats), 0)
                    for stat_key, stat_val in stats.items():
                        self.assertTrue(torch.isfinite(torch.as_tensor(stat_val)).all(), f"non-finite stat {stat_key}")

                    # Eval sampling via sample.denoise_latents (2 steps, CFG 1.5, corr_reference_velocity=cfg).
                    model.eval()
                    eval_cfg = copy.deepcopy(cfg)
                    deep_update(eval_cfg, load_yaml(stem))
                    eval_cfg.sample_steps = 2
                    eval_cfg.use_gradient_checkpointing = False
                    noise_eval = torch.randn(2, 4, 1, 8, 8)
                    y_eval = torch.tensor([1, 2])
                    y_null = torch.tensor([1000, 1000])
                    with torch.no_grad():
                        cfg_out = sample.denoise_latents(
                            model, noise_eval, y_eval, y_null, eval_cfg, 1.5,
                            torch.device("cpu"), uses_corr_reference=True,
                        )
                    self.assertTrue(torch.isfinite(cfg_out).all())

        # In arm 3 (use_condition_input=False), backbone adaLN still reacts to c = t + y,
        # while the corrector delta stays invariant when t or y changes at fixed reference.
        arm3 = tiny_model(f"B_{BASE_STEM}_no_score_no_ref_sigma_no_cond", full_depth=False, seed=7)
        arm3.eval()
        captured = []
        handles = []
        for blk in arm3.moe_blocks():
            def _hook(_mod, _inp, output, store=captured):
                store.append(output.detach().clone())
            handles.append(blk.corrector.register_forward_hook(_hook))
        try:
            x_eval = torch.randn(2, 4, 8, 8)
            ref_x0 = torch.randn(2, 4, 8, 8)
            ref_sigma = torch.tensor([0.7, 0.7])
            with torch.no_grad():
                captured.clear()
                out1 = arm3(x_eval, torch.tensor([200.0, 200.0]), torch.tensor([1, 2]),
                            corr_reference_x0=ref_x0, corr_reference_sigma=ref_sigma)
                deltas1 = list(captured)
                captured.clear()
                out2 = arm3(x_eval, torch.tensor([800.0, 800.0]), torch.tensor([7, 9]),
                            corr_reference_x0=ref_x0, corr_reference_sigma=ref_sigma)
                deltas2 = list(captured)
            self.assertGreater(len(deltas1), 0)
            self.assertEqual(len(deltas1), len(deltas2))
            for d1, d2 in zip(deltas1, deltas2):
                self.assertTrue(torch.equal(d1, d2))
            self.assertFalse(torch.allclose(out1, out2))
        finally:
            for handle in handles:
                handle.remove()


class CorrectorInputSubtractionManifestTests(unittest.TestCase):
    def test_yaml_exact_diffs_scale_parity_and_output_guard(self):
        for scale in ("B", "L"):
            model_name = MODEL_FOR_SCALE[scale]
            cfg_key = CONFIG_KEY_FOR_SCALE[scale]
            self.assertIn(model_name, train.model_dict)
            self.assertEqual(sample.model_dict[model_name], train.model_dict[model_name])
            mother = load_yaml(f"{scale}_{BASE_STEM}")

            for suffix, overrides in ARMS:
                stem = f"{scale}_{BASE_STEM}_{suffix}"
                cfg_path = ROOT / f"configs/004_ProMoE_{stem}.yaml"
                with self.subTest(stem=stem):
                    actual = load_yaml(stem)
                    expected = copy.deepcopy(mother)
                    expected[cfg_key]["corr_router_config"].update(overrides)
                    self.assertEqual(actual, expected)
                    self.assertEqual(actual["model_name"], model_name)
                    self.assertEqual(actual["latent_data_path"], EXPECTED_LATENT_PATH)
                    self.assertEqual(actual["gpu_ids"], [0, 1, 2, 3])
                    self.assertEqual(actual["total_train_batch_size"], 256)
                    self.assertEqual(actual["corr_reference_velocity"], "cfg")
                    self.assertIs(actual[cfg_key]["clean_route_config"]["align_detach_base"], True)
                    self.assertEqual(actual[cfg_key]["clean_route_config"]["teacher_input"], "clean")
                    corr_cfg = actual[cfg_key]["corr_router_config"]
                    self.assertIs(corr_cfg["previous_state_null_class"], True)
                    self.assertEqual(corr_cfg["reference_dropout_mode"], "null_class")
                    self.assertEqual(corr_cfg["no_reference_prob"], 1.0)
                    self.assertIs(corr_cfg["reference_velocity_use_corrector"], False)

                    if scale == "L":
                        b_scaled = load_yaml(f"B_{BASE_STEM}_{suffix}")
                        b_scaled["model_name"] = MODEL_FOR_SCALE["L"]
                        b_scaled["DiT_L_config"] = b_scaled.pop("DiT_B_config")
                        moe = b_scaled["DiT_L_config"]["MoE_config"]
                        moe["moe_intermediate_size"] = moe["shared_expert_intermediate_size"] = MOE_WIDTH_FOR_SCALE["L"]
                        self.assertEqual(actual, b_scaled)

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
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(len(row) == 4 for row in rows))

        expected_order = [
            (f"B_{BASE_STEM}_resume", "B", f"B_{BASE_STEM}", True),
            *((f"B_{BASE_STEM}_{suf}", "B", f"B_{BASE_STEM}_{suf}", False) for suf, _ in ARMS),
            *((f"L_{BASE_STEM}_{suf}", "L", f"L_{BASE_STEM}_{suf}", False) for suf, _ in ARMS),
        ]
        self.assertEqual({p.stem for p in (ROOT / RUNS).glob("*.sh")}, {item[0] for item in expected_order})

        for row, (wrapper_stem, scale, bucket, is_resume) in zip(rows, expected_order):
            with self.subTest(wrapper=wrapper_stem):
                model = MODEL_FOR_SCALE[scale]
                wrapper_rel = RUNS / f"{wrapper_stem}.sh"
                output = f"outputs/{model}/004_ProMoE_{bucket}/"
                self.assertEqual(row[1:], ["repa", f"bash {wrapper_rel}", output])
                self.assertIn("4 卡", row[0])
                if scale == "L":
                    self.assertIn("无 300K 停机门槛", row[0])
                wrapper_abs = ROOT / wrapper_rel
                self.assertTrue(os.access(wrapper_abs, os.X_OK))
                subprocess.run(["bash", "-n", str(wrapper_abs)], check=True)
                describe = ROOT / RUNS / f"{wrapper_stem}-describe.txt"
                self.assertTrue(describe.is_file(), f"missing {describe}")
                self.assertIn(output, describe.read_text())

                if not is_resume:
                    sem = ROOT / f"scripts/corr_router/run_{bucket}_train_sample_eval.sh"
                    self.assertTrue(os.access(sem, os.X_OK))
                    subprocess.run(["bash", "-n", str(sem)], check=True)
                    sem_txt = sem.read_text()
                    expected_shared = (
                        "_reference_dropout_train_sample_eval.sh"
                        if scale == "B"
                        else "_L_corr_router_train_sample_eval.sh"
                    )
                    self.assertIn(expected_shared, sem_txt)
                    self.assertIn(f"configs/004_ProMoE_{bucket}.yaml", sem_txt)

    def test_base_resume_wrapper_preflight_and_env(self):
        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td) / "repo"
            wrapper_dst = fake_root / RUNS / f"B_{BASE_STEM}_resume.sh"
            wrapper_dst.parent.mkdir(parents=True)
            shutil.copy2(ROOT / RUNS / f"B_{BASE_STEM}_resume.sh", wrapper_dst)

            (fake_root / "scripts/_run_times/claim_gpus.sh").write_text(
                "promoe_claim_gpus() { echo \"claim $1\"; PROMOE_CLAIMED_GPUS='0,1,2,3'; }\n"
            )
            sem_dst = fake_root / f"scripts/corr_router/run_B_{BASE_STEM}_train_sample_eval.sh"
            sem_dst.parent.mkdir(parents=True)
            sem_dst.write_text(
                "#!/usr/bin/env bash\n"
                "printf 'RAN resume=%s pin=%s gpus=%s\\n' \"$PROMOE_RESUME\" \"$PROMOE_PIN_RESUME_CHECKPOINT\" \"$PROMOE_GPU_IDS_OVERRIDE\"\n"
            )
            sem_dst.chmod(0o755)

            ckpt_dir = fake_root / "outputs" / MODEL_FOR_SCALE["B"] / f"004_ProMoE_B_{BASE_STEM}" / "checkpoints"
            env = {
                "PATH": os.environ["PATH"],
                "PROMOE_RESUME": "0",
                "PROMOE_PIN_RESUME_CHECKPOINT": "1",
            }
            # Missing checkpoint dir fails fast before claiming GPUs.
            res_missing = subprocess.run(["bash", str(wrapper_dst)], cwd=fake_root, env=env, text=True, capture_output=True)
            self.assertNotEqual(res_missing.returncode, 0)
            self.assertIn("no nonempty ckpt_step_*.pth found", res_missing.stderr)
            self.assertNotIn("claim ", res_missing.stdout)

            # Empty checkpoint file also fails fast before claiming GPUs.
            ckpt_dir.mkdir(parents=True)
            (ckpt_dir / "ckpt_step_450000.pth").touch()
            res_empty = subprocess.run(["bash", str(wrapper_dst)], cwd=fake_root, env=env, text=True, capture_output=True)
            self.assertNotEqual(res_empty.returncode, 0)
            self.assertNotIn("claim ", res_empty.stdout)

            # Nonempty checkpoint succeeds, claims 4 GPUs, and exports PROMOE_RESUME=1 + PROMOE_PIN_RESUME_CHECKPOINT=0.
            (ckpt_dir / "ckpt_step_450000.pth").write_bytes(b"saved")
            res_ok = subprocess.run(["bash", str(wrapper_dst)], cwd=fake_root, env=env, text=True, capture_output=True)
            self.assertEqual(res_ok.returncode, 0, res_ok.stdout + res_ok.stderr)
            self.assertIn("latest checkpoint ckpt_step_450000.pth", res_ok.stdout)
            self.assertIn("claim 4", res_ok.stdout)
            self.assertIn("RAN resume=1 pin=0 gpus=0,1,2,3", res_ok.stdout)


if __name__ == "__main__":
    unittest.main()
