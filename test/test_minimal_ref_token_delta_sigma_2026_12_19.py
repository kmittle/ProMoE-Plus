"""CPU contracts for the 2026-12-19 minimal {e, h} vs {e, h, delta_sigma} B/L batch."""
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
from models.modules import TimestepEmbedder
import sample
from test import test_models_ProMoE_TC_corr_router as h
import train
from utils import deep_update


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("scripts/_run_times/2026_12_19")
BASE_STEM = "clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null"
MODEL_FOR_SCALE = {
    "B": "ProMoE_TC_B_clean_route_corr_router",
    "L": "ProMoE_TC_L_clean_route_corr_router",
}
CONFIG_KEY_FOR_SCALE = {"B": "DiT_B_config", "L": "DiT_L_config"}
MOE_WIDTH_FOR_SCALE = {"B": 1536, "L": 2048}
EXPECTED_LATENT_PATH = "/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz"

ARMS = (
    (
        "ref_token_only",
        {
            "use_score_input": False,
            "use_reference_sigma_input": False,
            "use_condition_input": False,
            "use_token_input": True,
        },
    ),
    (
        "ref_token_delta_sigma",
        {
            "use_score_input": False,
            "use_condition_input": False,
            "use_token_input": True,
            "reference_time_mode": "delta_sigma",
        },
    ),
)


def load_yaml(stem):
    return yaml.safe_load((ROOT / f"configs/004_ProMoE_{stem}.yaml").read_text())


def tiny_model(stem, *, full_depth=False, seed=0, perturb=True):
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
    model = cls(**kwargs)
    return h.perturb_correctors(h.perturb(model)) if perturb else model


class MinimalRefTokenDeltaSigmaModelTests(unittest.TestCase):
    def test_validation_and_bit_identical_init_between_two_arms(self):
        base_cfg = load_yaml(f"B_{BASE_STEM}")["DiT_B_config"]["corr_router_config"]
        parsed = parse_corr_router_config({**base_cfg, "reference_time_mode": "delta_sigma"})
        self.assertEqual(parsed["reference_time_mode"], "delta_sigma")
        self.assertIs(parsed["use_reference_sigma_input"], True)

        for mode in ("log_gap", "delta_sigma"):
            with self.assertRaises(ValueError):
                parse_corr_router_config({**base_cfg, "reference_time_mode": mode, "use_reference_sigma_input": False})
            with self.assertRaises(ValueError):
                RoutingCorrector(16, 4, 12, reference_time_mode=mode, use_reference_sigma_input=False)

        # Arm 1 (ref_token_only) and Arm 2 (ref_token_delta_sigma) share identical parameter shapes and initial weights.
        for scale in ("B", "L"):
            m1 = tiny_model(f"{scale}_{BASE_STEM}_ref_token_only", full_depth=False, seed=17, perturb=False)
            m2 = tiny_model(f"{scale}_{BASE_STEM}_ref_token_delta_sigma", full_depth=False, seed=17, perturb=False)
            p1 = list(m1.named_parameters())
            p2 = list(m2.named_parameters())
            self.assertEqual(len(p1), len(p2))
            for (n1, t1), (n2, t2) in zip(p1, p2):
                self.assertEqual(n1, n2)
                self.assertEqual(t1.shape, t2.shape, n1)
                self.assertTrue(torch.equal(t1, t2), f"init mismatch for {scale} {n1}")

    def test_delta_sigma_encoding_shift_invariance_and_backbone_mlp_decoupling(self):
        model = tiny_model(f"B_{BASE_STEM}_ref_token_delta_sigma", full_depth=False, seed=3)
        model.eval()
        ref_x0 = torch.randn(3, 4, 8, 8)
        c = torch.randn(3, 16)
        has_ref = torch.ones(3, dtype=torch.bool)
        sample_sigma = torch.tensor([0.2, 0.5, 0.8])

        # Exact sinusoidal formula and non-negative clamping (including negative jitter).
        ref_sigma = torch.tensor([0.204, 0.520, 0.799])
        t = sample_sigma * 1000.0
        ctx = model._corr_context((ref_x0, ref_sigma, has_ref, sample_sigma), c, timestep=t)
        expected_gap = (ref_sigma - sample_sigma).clamp_min(0.0)
        expected_emb = TimestepEmbedder.timestep_embedding(expected_gap * 1000.0, dim=16).to(dtype=c.dtype)
        self.assertTrue(torch.equal(ctx["reference_sigma_embed"], expected_emb))

        # Exact shift invariance on dyadic gaps (bit-identical) and decimal 250-step gaps (fp32 close).
        t_dyadic = torch.tensor([125.0, 500.0, 750.0])
        rs_dyadic = torch.tensor([0.15625, 0.53125, 0.78125])
        ctx_d = model._corr_context((ref_x0, rs_dyadic, has_ref, t_dyadic / 1000.0), c, timestep=t_dyadic)
        self.assertTrue(torch.equal(ctx_d["reference_sigma_embed"][0], ctx_d["reference_sigma_embed"][1]))
        self.assertTrue(torch.equal(ctx_d["reference_sigma_embed"][1], ctx_d["reference_sigma_embed"][2]))

        t_a = torch.tensor([100.0, 500.0, 800.0])
        rs_a = torch.tensor([0.104, 0.504, 0.804])
        ctx_a = model._corr_context((ref_x0, rs_a, has_ref, t_a / 1000.0), c, timestep=t_a)
        self.assertTrue(torch.allclose(ctx_a["reference_sigma_embed"][0], ctx_a["reference_sigma_embed"][1], atol=1e-4))
        self.assertTrue(torch.allclose(ctx_a["reference_sigma_embed"][1], ctx_a["reference_sigma_embed"][2], atol=1e-4))

        # Completely decoupled from backbone t_embedder.mlp weights.
        before = ctx["reference_sigma_embed"].clone()
        with torch.no_grad():
            for param in model.t_embedder.mlp.parameters():
                param.add_(5.0)
        ctx_after = model._corr_context((ref_x0, ref_sigma, has_ref, sample_sigma), c, timestep=t)
        self.assertTrue(torch.equal(before, ctx_after["reference_sigma_embed"]))

        # Missing timestep is rejected.
        with self.assertRaises(ValueError):
            model._corr_context((ref_x0, ref_sigma, has_ref, sample_sigma), c, timestep=None)

    def test_full_depth_ddp_grads_sampling_and_delta_sigma_sensitivity(self):
        torch.manual_seed(61)
        z = torch.randn(4, 4, 8, 8)
        noise = torch.randn_like(z)
        sigma = torch.tensor([0.15, 0.35, 0.65, 0.90])
        x = (1.0 - sigma[:, None, None, None]) * z + sigma[:, None, None, None] * noise
        t = sigma * 1000.0
        y = torch.tensor([0, 1000, 2, 3])
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        for scale in ("B", "L"):
            for suffix, _ in ARMS:
                stem = f"{scale}_{BASE_STEM}_{suffix}"
                is_delta = suffix == "ref_token_delta_sigma"
                with self.subTest(stem=stem):
                    model = tiny_model(stem, full_depth=True, seed=9)
                    self.assertEqual(len(model.moe_blocks()), 6 if scale == "B" else 12)
                    model.train()
                    torch.manual_seed(77)
                    out = model(
                        x, t, y,
                        clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                        corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(13),
                        training_step=1,
                    )
                    self.assertTrue(torch.isfinite(out).all())
                    backward_with_auxiliary_loss(out.square().mean(), scaler, 1)

                    for name, param in model.named_parameters():
                        if param.requires_grad:
                            self.assertIsNotNone(param.grad, f"missing grad for {name}")
                            self.assertTrue(torch.isfinite(param.grad).all(), f"non-finite grad for {name}")

                    for idx, blk in enumerate(model.moe_blocks()):
                        corr = blk.corrector
                        self.assertEqual(corr.score_proj.weight.grad.abs().max().item(), 0.0, f"b{idx} score")
                        self.assertEqual(corr.condition_proj.weight.grad.abs().max().item(), 0.0, f"b{idx} cond")
                        self.assertGreater(corr.reference_proj.weight.grad.abs().max().item(), 0.0, f"b{idx} ref")
                        self.assertIsNotNone(corr.token_proj)
                        self.assertGreater(corr.token_proj.weight.grad.abs().max().item(), 0.0, f"b{idx} tok")
                        if is_delta:
                            self.assertGreater(corr.reference_sigma_proj.weight.grad.abs().max().item(), 0.0, f"b{idx} gap")
                        else:
                            self.assertEqual(corr.reference_sigma_proj.weight.grad.abs().max().item(), 0.0, f"b{idx} gap")

                    stats = train._collect_training_route_stats(model, clean_route=True, corr_router=True)
                    self.assertGreater(len(stats), 0)
                    for k, v in stats.items():
                        self.assertTrue(torch.isfinite(torch.as_tensor(v)).all(), f"non-finite stat {k}")

                    # 2-step CFG-fused sampling via sample.denoise_latents works cleanly.
                    model.eval()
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

        # Changing sigma_ref at fixed (x, t, y, reference_x0) changes delta in arm 2, leaves arm 1 bit-identical.
        for suffix, expect_change in (("ref_token_only", False), ("ref_token_delta_sigma", True)):
            model = tiny_model(f"B_{BASE_STEM}_{suffix}", full_depth=False, seed=19)
            model.eval()
            captured = []
            handles = [
                blk.corrector.register_forward_hook(lambda _m, _i, o, s=captured: s.append(o.detach().clone()))
                for blk in model.moe_blocks()
            ]
            try:
                x_e = torch.randn(2, 4, 8, 8)
                t_e = torch.tensor([400.0, 400.0])
                y_e = torch.tensor([1, 2])
                ref_x0 = torch.randn(2, 4, 8, 8)
                with torch.no_grad():
                    captured.clear()
                    model(x_e, t_e, y_e, corr_reference_x0=ref_x0, corr_reference_sigma=torch.tensor([0.404, 0.404]))
                    d1 = list(captured)
                    captured.clear()
                    model(x_e, t_e, y_e, corr_reference_x0=ref_x0, corr_reference_sigma=torch.tensor([0.450, 0.450]))
                    d2 = list(captured)
                for a, b in zip(d1, d2):
                    self.assertEqual(torch.equal(a, b), not expect_change)
            finally:
                for handle in handles:
                    handle.remove()


class MinimalRefTokenDeltaSigmaManifestTests(unittest.TestCase):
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
                    self.assertEqual(actual[cfg_key]["corr_router_config"]["hidden_dim"], 256)
                    self.assertEqual(actual[cfg_key]["corr_router_config"]["skip_intervals"], [1, 4, 5, 10, 20, 50])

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
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(len(row) == 4 for row in rows))

        expected_order = [
            (f"{scale}_{BASE_STEM}_{suf}", scale)
            for scale in ("B", "L")
            for suf, _ in ARMS
        ]
        self.assertEqual({p.stem for p in (ROOT / RUNS).glob("*.sh")}, {item[0] for item in expected_order})

        for row, (stem, scale) in zip(rows, expected_order):
            with self.subTest(wrapper=stem):
                model = MODEL_FOR_SCALE[scale]
                wrapper_rel = RUNS / f"{stem}.sh"
                output = f"outputs/{model}/004_ProMoE_{stem}/"
                self.assertEqual(row[1:], ["repa", f"bash {wrapper_rel}", output])
                self.assertIn("4 卡", row[0])
                if scale == "L":
                    self.assertIn("300K CFG 1.0 FID < 14.29 门控", row[0])
                wrapper_abs = ROOT / wrapper_rel
                self.assertTrue(os.access(wrapper_abs, os.X_OK))
                subprocess.run(["bash", "-n", str(wrapper_abs)], check=True)
                describe = ROOT / RUNS / f"{stem}-describe.txt"
                self.assertTrue(describe.is_file(), f"missing {describe}")
                desc_txt = describe.read_text()
                self.assertIn(output, desc_txt)
                if scale == "L":
                    self.assertIn("14.29", desc_txt)

                sem = ROOT / f"scripts/corr_router/run_{stem}_train_sample_eval.sh"
                self.assertTrue(os.access(sem, os.X_OK))
                subprocess.run(["bash", "-n", str(sem)], check=True)
                sem_txt = sem.read_text()
                expected_shared = (
                    "_reference_dropout_train_sample_eval.sh"
                    if scale == "B"
                    else "_L_corr_router_train_sample_eval.sh"
                )
                self.assertIn(expected_shared, sem_txt)
                self.assertIn(f"configs/004_ProMoE_{stem}.yaml", sem_txt)
                if scale == "L":
                    self.assertIn('CFG1_300K_FID_GATE_LIMIT="14.29"', sem_txt)

    def test_l_pipeline_cfg1_gate_stop_pass_and_resume_recheck(self):
        stem = f"L_{BASE_STEM}_ref_token_only"
        for case, fid1, fid15, ckpts, expect_rc, expect_train, expect_text in (
            ("stop_on_equality", "14.29", "2.0", (300000,), 0, False, "300K gate STOP"),
            ("recheck_on_saved_400k_ckpt", "14.29", "2.0", (300000, 400000), 0, False, "300K gate STOP"),
            ("pass_despite_saturated_cfg15", "5.01", "6.08", (300000,), 0, True, "300K gate PASS"),
            ("error_on_missing_cfg15_at_300k", "5.01", None, (300000,), 1, False, "ERROR:"),
            ("error_on_missing_cfg15_past_300k", "5.01", None, (300000, 400000), 2, False, "ERROR:"),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as td:
                fake = Path(td) / "repo"
                for rel in (
                    f"configs/004_ProMoE_{stem}.yaml",
                    f"scripts/corr_router/run_{stem}_train_sample_eval.sh",
                    "scripts/corr_router/_L_corr_router_train_sample_eval.sh",
                    "scripts/_eval_metric_helpers.sh",
                    "scripts/_resume_checkpoint_step.py",
                ):
                    dst = fake / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ROOT / rel, dst)

                # Stub _python_env.sh + fake train.py / sample.py so zero GPU work runs.
                (fake / "scripts/_python_env.sh").write_text(
                    f'PROMOE_TRAIN_PYTHON="{sys.executable}"\n'
                    f'PROMOE_EVAL_PYTHON="{sys.executable}"\n'
                )
                (fake / "train.py").write_text(
                    "import pathlib; pathlib.Path('TRAIN_INVOKED').write_text('ok')\n"
                )
                (fake / "sample.py").write_text(
                    "import pathlib; pathlib.Path('SAMPLE_INVOKED').write_text('ok')\n"
                )
                (fake / "evaluation").mkdir()
                (fake / "evaluation/run_eval.py").write_text("pass\n")

                out_dir = fake / "outputs" / MODEL_FOR_SCALE["L"] / f"004_ProMoE_{stem}"
                ckpt_dir = out_dir / "checkpoints"
                ckpt_dir.mkdir(parents=True)
                for st in ckpts:
                    (ckpt_dir / f"ckpt_step_{st}.pth").write_bytes(b"ckpt")
                if expect_train:
                    # Also stub 500K eval output so sample_and_eval_step 500000 passes after fake train.py.
                    for sc in ("1.0", "1.5"):
                        f500 = out_dir / "sample/step500000" / f"img256_cfg{sc}_seed0_FID50K_bs128_ema_corr_ref_cfg"
                        f500.mkdir(parents=True)
                        (f500 / "images_eval_openai.txt").write_text("FID: 3.5\nInception Score: 180.0\n")

                for sc, fid in (("1.0", fid1), ("1.5", fid15)):
                    if fid is None:
                        continue
                    f300 = out_dir / "sample/step300000" / f"img256_cfg{sc}_seed0_FID50K_bs128_ema_corr_ref_cfg"
                    f300.mkdir(parents=True)
                    (f300 / "images_eval_openai.txt").write_text(f"FID: {fid}\nInception Score: 150.0\n")

                env = {
                    "PATH": os.environ["PATH"],
                    "PROMOE_RESUME": "1",
                    "PROMOE_PIN_RESUME_CHECKPOINT": "0",
                    "CUDA_VISIBLE_DEVICES": "",
                    "PYTHONDONTWRITEBYTECODE": "1",
                }
                proc = subprocess.run(
                    ["bash", str(fake / f"scripts/corr_router/run_{stem}_train_sample_eval.sh")],
                    cwd=fake, env=env, text=True, capture_output=True, timeout=15,
                )
                self.assertEqual(proc.returncode, expect_rc, proc.stdout + proc.stderr)
                self.assertIn(expect_text, proc.stdout + proc.stderr)
                self.assertEqual((fake / "TRAIN_INVOKED").exists(), expect_train)


if __name__ == "__main__":
    unittest.main()
