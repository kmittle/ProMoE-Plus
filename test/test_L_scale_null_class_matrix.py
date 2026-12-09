"""CPU checks for the 2026-12-09 L-scale 2x2 factorial matrix + L baseline."""
import copy
import os
import re
import subprocess
import unittest
from pathlib import Path

import torch
import yaml

from config import cfg
from hw_monitor import STEP_TIMING_FWD_KEYS, StepForwardTimer, detect_teacher_kind
import sample
from test import test_models_ProMoE_TC_corr_router as h
from test.test_clean_route_mechanisms import record_runs
import train
from utils import deep_update


ROOT = Path(__file__).resolve().parents[1]
DATE_DIR = ROOT / "scripts/_run_times/2026_12_09"
L_ARMS = (
    ("L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p25", "clean", 0.25),
    ("L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75", "clean", 0.75),
    ("L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25", "estimated", 0.25),
    ("L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p75", "estimated", 0.75),
)
B_PAIR_FOR_L = {
    "L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p25": (
        "B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p25"
    ),
    "L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75": (
        "B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75"
    ),
    "L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25": (
        "B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25"
    ),
    "L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p75": (
        "B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p75"
    ),
}
TINY_L_KWARGS = dict(
    h.MODEL_KWARGS,
    hidden_size=16,
    depth=24,  # real L depth (12 interleaved MoE blocks)
    num_heads=2,
)


def _load_yaml(stem: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"004_ProMoE_{stem}.yaml").read_text())


class LScaleMatrixConfigAndWrapperTests(unittest.TestCase):
    def test_2x2_configs_are_exact_factorial_and_match_b_counterparts(self):
        anchor_name = L_ARMS[0][0]
        anchor = _load_yaml(anchor_name)
        for name, teacher_input, prob in L_ARMS:
            with self.subTest(name=name):
                data = _load_yaml(name)
                expected = copy.deepcopy(anchor)
                expected["DiT_L_config"]["clean_route_config"]["teacher_input"] = teacher_input
                expected["DiT_L_config"]["corr_router_config"]["no_reference_prob"] = prob
                self.assertEqual(data, expected)

                # Compare with the matched B-scale config: only model_name, DiT_L_config key,
                # and L FFN widths (2048 vs 1536) may differ.
                b_data = _load_yaml(B_PAIR_FOR_L[name])
                b_projected = copy.deepcopy(b_data)
                b_projected["model_name"] = "ProMoE_TC_L_clean_route_corr_router"
                dit_cfg = b_projected.pop("DiT_B_config")
                dit_cfg["MoE_config"]["moe_intermediate_size"] = 2048
                dit_cfg["MoE_config"]["shared_expert_intermediate_size"] = 2048
                b_projected["DiT_L_config"] = dit_cfg
                self.assertEqual(data, b_projected)

                cls, key = train.model_dict[data["model_name"]]
                self.assertEqual(sample.model_dict[data["model_name"]], (cls, key))
                self.assertEqual(key, "DiT_L_config")

    def test_l_baseline_config_matches_l_protocol_without_corr_router_keys(self):
        base = _load_yaml("L_baseline")
        arm = _load_yaml(L_ARMS[0][0])
        self.assertEqual(base["model_name"], "ProMoE_TC_L")
        self.assertNotIn("corr_reference_velocity", base)
        self.assertNotIn("clean_route_config", base["DiT_L_config"])
        self.assertNotIn("corr_router_config", base["DiT_L_config"])
        self.assertEqual(base["DiT_L_config"]["MoE_config"], arm["DiT_L_config"]["MoE_config"])
        for shared_key in (
            "gpu_ids", "image_size", "total_train_batch_size", "lr", "weight_decay",
            "global_seed", "img_num_workers", "prefetch_factor", "use_pre_latents",
            "use_encoded_latents", "latent_data_path", "resume_checkpoint",
            "log_interval", "num_steps", "save_ckpt_interval",
            "step_list_for_sample", "num_fid_samples", "sample_batch_size",
            "sample_steps", "sample_shift", "guide_scale_list",
            "save_img_num", "save_inception_features",
        ):
            self.assertEqual(base[shared_key], arm[shared_key], msg=shared_key)
        self.assertEqual(train.model_dict["ProMoE_TC_L"], sample.model_dict["ProMoE_TC_L"])

    def test_wrappers_have_no_300k_fid_gate_valid_syntax_and_clean_commands_table(self):
        l_names = ("L_baseline",) + tuple(name for name, _, _ in L_ARMS)
        helper_txt = (ROOT / "scripts/corr_router/_L_corr_router_train_sample_eval.sh").read_text()
        self.assertNotIn("promoe_300k_fid_gate", helper_txt)
        self.assertIn("step_already_evaluated 300000", helper_txt)
        subprocess.run(
            ["bash", "-n", str(ROOT / "scripts/corr_router/_L_corr_router_train_sample_eval.sh")],
            check=True,
        )

        cmd_txt = (DATE_DIR / "commands.md").read_text()
        self.assertNotIn("`", cmd_txt)
        cmd_rows = {}
        for line in cmd_txt.splitlines()[2:]:
            if not line.strip():
                continue
            parts = [p.strip() for p in line.strip("|").split("|")]
            self.assertEqual(len(parts), 4)
            cmd_rows[parts[2]] = (parts[0], parts[1], parts[3])

        for name in l_names:
            with self.subTest(name=name):
                wrapper = DATE_DIR / f"{name}.sh"
                desc = DATE_DIR / f"{name}-describe.txt"
                self.assertTrue(wrapper.is_file() and os.access(wrapper, os.X_OK))
                self.assertTrue(desc.is_file())
                subprocess.run(["bash", "-n", str(wrapper)], check=True)

                w_txt = wrapper.read_text()
                m_exec = re.search(r'exec bash "\$\{REPO_ROOT\}/([^"]+)"', w_txt)
                self.assertIsNotNone(m_exec)
                sem = ROOT / m_exec.group(1)
                self.assertTrue(sem.is_file() and os.access(sem, os.X_OK))
                subprocess.run(["bash", "-n", str(sem)], check=True)
                sem_txt = sem.read_text()
                self.assertNotIn("promoe_300k_fid_gate", sem_txt)

                m_cfg = re.search(r'^CONFIG="([^"]+)"', sem_txt, flags=re.M)
                self.assertIsNotNone(m_cfg)
                cfg_path = ROOT / m_cfg.group(1)
                self.assertTrue(cfg_path.is_file())
                cfg_data = yaml.safe_load(cfg_path.read_text())
                expected_out = f"outputs/{cfg_data['model_name']}/{cfg_path.stem}/"

                cmd = f"bash scripts/_run_times/2026_12_09/{name}.sh"
                self.assertIn(cmd, cmd_rows)
                self.assertEqual(cmd_rows[cmd][1], "repa")
                self.assertEqual(cmd_rows[cmd][2], expected_out)
                self.assertIn(f"实验 / Experiment: {name}", desc.read_text())
                self.assertIn(f"config: {m_cfg.group(1)}", desc.read_text())

    def test_l_scale_12_moe_block_models_train_and_log_all_12_blocks(self):
        # Verify real 12-MoE-block L models across clean, estimated, and baseline.
        for name, expected_passes, expected_slots in (
            ("L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75", [False, False, True], ("ref_prev", "ref_teacher", "student")),
            ("L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p75", [False, False, False, True], ("ref_prev", "ref_est", "teacher", "student")),
        ):
            with self.subTest(name=name):
                merged = copy.deepcopy(cfg)
                deep_update(merged, _load_yaml(name))
                cls, key = train.model_dict[merged.model_name]
                kwargs = dict(merged[key], **TINY_L_KWARGS)
                kwargs["MoE_config"].moe_intermediate_size = 32
                kwargs["MoE_config"].shared_expert_intermediate_size = 32
                model = h.perturb_correctors(h.perturb(cls(**kwargs)))
                self.assertEqual(len(model.moe_blocks()), 12)

                timer = StepForwardTimer(
                    device=torch.device("cpu"),
                    teacher_kind=detect_teacher_kind(model),
                    enabled=True,
                )
                timer.begin_step(active=True)
                timer.begin_microbatch_compute()
                with record_runs(model) as calls, timer.instrument_model(model):
                    out, grads = h.train_step(model, "clean_corr", autocast=True)
                metrics = timer.finish_step(grad_mix=1)

                self.assertTrue(bool(torch.isfinite(out).all()))
                self.assertEqual(set(grads), {n for n, p in model.named_parameters() if p.requires_grad})
                self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads.values()))
                self.assertEqual([c["grad"] for c in calls], expected_passes)
                observed = tuple(k for k in STEP_TIMING_FWD_KEYS if metrics[f"count_{k}"] > 0)
                self.assertEqual(observed, expected_slots)

                corr_stats = train._collect_corr_router_stats(model)
                clean_stats = train._collect_clean_route_stats(model)
                self.assertTrue(all(bool(torch.isfinite(v)) for v in corr_stats.values()))
                self.assertTrue(all(bool(torch.isfinite(v)) for v in clean_stats.values()))
                # All 12 L MoE blocks (b0..b11) have populated stats; b12..b13 stay 0.
                for b in range(12):
                    self.assertGreater(float(clean_stats[f"clean_route_student_max_share_b{b}"]), 0.0)
                self.assertEqual(float(clean_stats["clean_route_student_max_share_b12"]), 0.0)

        # Baseline ProMoE_TC_L (12 MoE blocks, no teacher timer)
        merged = copy.deepcopy(cfg)
        deep_update(merged, _load_yaml("L_baseline"))
        cls, key = train.model_dict[merged.model_name]
        kwargs = dict(merged[key], **TINY_L_KWARGS)
        kwargs["MoE_config"].moe_intermediate_size = 32
        kwargs["MoE_config"].shared_expert_intermediate_size = 32
        base_model = cls(**kwargs).train()
        self.assertIsNone(detect_teacher_kind(base_model))
        x, t, _, _, _ = h.batch()
        out = base_model(x, t, context=h.LABELS)
        self.assertTrue(bool(torch.isfinite(out).all()))
        out.float().square().mean().backward()
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in base_model.parameters() if p.requires_grad))


if __name__ == "__main__":
    unittest.main()
